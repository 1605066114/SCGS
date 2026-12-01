#
# Scatter-only training for SCGS (unimodal kernel).
#
# Same schedule / eval / early-stop machinery as train_scatter_only.py, but:
#   - model is SCGS (xyz + w per source, sigma shared or per-source)
#   - renderer is render
#
import os
import os.path as osp
import sys
import yaml
import torch
import numpy as np
from random import randint
from tqdm import tqdm
from argparse import ArgumentParser

sys.path.append("./")
from scgs.arguments import ModelParams, OptimizationParams, PipelineParams
from scgs.model import SCGS
from scgs.initialize import initialize
from scgs.render import render
from scgs.utils.general_utils import safe_state, t2a
from scgs.utils.cfg_utils import load_config
from scgs.utils.log_utils import prepare_output_and_logger
from scgs.dataset import Scene
from scgs.utils.loss_utils import l1_loss
from scgs.utils.image_utils import metric_proj


def mse_loss(pred, gt):
    return torch.mean((pred - gt) ** 2)


def tv_2d_loss(img, reduction="mean"):
    if img.dim() == 3:
        dh = torch.abs(img[:, 1:, :] - img[:, :-1, :])
        dw = torch.abs(img[:, :, 1:] - img[:, :, :-1])
    else:
        dh = torch.abs(img[1:, :] - img[:-1, :])
        dw = torch.abs(img[:, 1:] - img[:, :-1])
    tv = dh.sum() + dw.sum()
    if reduction == "mean":
        tv = tv / (dh.numel() + dw.numel())
    return tv


def _tv_S_schedule(iteration, start_iter, warmup_iter, lam_warmup, lam_final):
    delta = iteration - start_iter
    if delta <= 0:
        return lam_warmup
    if delta >= warmup_iter:
        return lam_final
    t = delta / warmup_iter
    return lam_warmup + (lam_final - lam_warmup) * t


def _save_scatter_dumps(scene, scatter_model, scanner_cfg, iteration, chunk_size):
    out_dir = osp.join(scene.model_path, "eval", f"iter_{iteration:06d}", "projections")
    os.makedirs(out_dir, exist_ok=True)
    for split_name, cams in (("train", scene.getTrainCameras()),
                             ("test", scene.getTestCameras())):
        if not cams:
            continue
        for cam in cams:
            with torch.no_grad():
                pkg = render(cam, scatter_model, scanner_cfg,
                                            chunk_size=chunk_size)
            name = cam.image_name
            np.save(osp.join(out_dir, f"{name}_scatter.npy"),
                    t2a(pkg["scatter"][0]))


def _eval_scatter(scene, scatter_model, scanner_cfg, iteration, chunk_size,
                  tb_writer):
    eval_dir = osp.join(scene.model_path, "eval", f"iter_{iteration:06d}")
    os.makedirs(eval_dir, exist_ok=True)
    torch.cuda.empty_cache()

    result = {"global_psnr_test": None, "global_psnr_train": None}

    test_cams = scene.getTestCameras() or []
    test_pmax = 0.0
    for cam in test_cams:
        if cam.original_image_scatter is not None:
            test_pmax = max(test_pmax, float(cam.original_image_scatter.max().item()))

    for split_name, cams in (("render_train", scene.getTrainCameras()),
                             ("render_test",  test_cams)):
        if not cams:
            continue
        preds, gts_sc = [], []
        for cam in cams:
            if cam.original_image_scatter is None:
                continue
            with torch.no_grad():
                pkg = render(cam, scatter_model, scanner_cfg,
                                            chunk_size=chunk_size)
            preds.append(pkg["scatter"].detach())
            gts_sc.append(cam.original_image_scatter.to("cuda"))
        if not preds:
            continue
        preds_t = torch.concat(preds, 0).permute(1, 2, 0)
        gts_t = torch.concat(gts_sc, 0).permute(1, 2, 0)
        psnr_s, _ = metric_proj(gts_t, preds_t, "psnr")
        ssim_s, _ = metric_proj(gts_t, preds_t, "ssim")

        preds_n = torch.concat(preds, 0)
        gts_n = torch.concat(gts_sc, 0)
        pmax = test_pmax if split_name == "render_test" else float(gts_n.max().item())
        mse_global = ((preds_n - gts_n) ** 2).mean().item()
        global_psnr = 10.0 * np.log10(max(pmax, 1e-8) ** 2 / max(mse_global, 1e-12))
        if split_name == "render_test":
            result["global_psnr_test"] = global_psnr
        else:
            result["global_psnr_train"] = global_psnr

        sigma_t = scatter_model.get_sigma.flatten()
        if sigma_t.numel() == 1:
            sigma_val = float(sigma_t.item())
            sigma_str = f"sigma={sigma_val:.4f}"
        else:
            sigma_val = float(sigma_t.median().item())
            sigma_str = (f"sigma_med={sigma_val:.4f} "
                         f"[min={sigma_t.min().item():.4f} max={sigma_t.max().item():.4f}]")
        summary = {
            "psnr_scatter_vs_gt": psnr_s,
            "ssim_scatter_vs_gt": ssim_s,
            "global_psnr": float(global_psnr),
            "global_mse": float(mse_global),
            "scatter_mean_pred": float(preds_t.mean().item()),
            "scatter_mean_gt": float(gts_t.mean().item()),
            "sigma": sigma_val,
            "K": int(scatter_model.num_gaussians),
        }
        with open(osp.join(eval_dir, f"eval2d_{split_name}.yml"), "w") as f:
            yaml.dump(summary, f, default_flow_style=False, sort_keys=False)
        if tb_writer:
            tb_writer.add_scalar(f"{split_name}/psnr_scatter", psnr_s, iteration)
            tb_writer.add_scalar(f"{split_name}/ssim_scatter", ssim_s, iteration)
            tb_writer.add_scalar(f"{split_name}/global_psnr", global_psnr, iteration)
        tqdm.write(
            f"[ITER {iteration}] {split_name}: psnr_perview={psnr_s:.3f} "
            f"global_psnr={global_psnr:.3f} ssim={ssim_s:.4f} "
            f"{sigma_str} K={scatter_model.num_gaussians} "
            f"S_mean pred={preds_t.mean():.4f} gt={gts_t.mean():.4f}"
        )
    torch.cuda.empty_cache()
    return result


def training(dataset, opt, pipe, tb_writer, args):
    scene = Scene(dataset, shuffle=False)
    scanner_cfg = scene.scanner_cfg
    bbox = scene.bbox

    n_train_cams = int(getattr(args, "n_train_cams", 0))
    all_train = scene.getTrainCameras()
    if n_train_cams > 0 and n_train_cams < len(all_train):
        stride = len(all_train) // n_train_cams
        train_cams_used = all_train[::stride][:n_train_cams]
        used_names = [c.image_name for c in train_cams_used]
        with open(osp.join(dataset.model_path, "train_cams_used.txt"), "w") as f:
            f.write("\n".join(used_names) + "\n")
        print(f"[4param-{n_train_cams}] subsampled train cams: "
              f"{len(train_cams_used)} / {len(all_train)} (stride={stride})")
    else:
        train_cams_used = all_train
        print(f"[4param] using all {len(all_train)} train cams")

    scatter_K = int(getattr(args, "scatter_K", 1000))
    scatter_lr_scale = float(getattr(args, "scatter_lr_scale", 1.0))
    scatter_chunk_size = int(getattr(args, "scatter_chunk_size", 2500))
    scatter_seed = int(getattr(args, "scatter_seed", 0))
    per_source_sigma = bool(getattr(args, "per_source_sigma", False))
    sigma_init = float(getattr(args, "scatter_sigma_init", 0.30))
    w_init = float(getattr(args, "scatter_w_init", 1e-4))
    print(f"[4param] per_source_sigma={per_source_sigma} "
          f"sigma_init={sigma_init} w_init={w_init}")

    prune_interval = int(getattr(args, "prune_interval", 0))
    prune_from_iter = int(getattr(args, "prune_from_iter", 500))
    prune_w_threshold = float(getattr(args, "prune_w_threshold", 1e-3))
    prune_fraction = float(getattr(args, "prune_fraction", 0.0))
    prune_min_K = int(getattr(args, "prune_min_K", 10))
    lambda_w_l1 = float(getattr(args, "lambda_w_l1", 0.0))
    if prune_interval > 0:
        frac_str = f", bottom {prune_fraction*100:.0f}%" if prune_fraction > 0 else ""
        print(f"[4param] auto-prune: every {prune_interval} iters from "
              f"{prune_from_iter}, w<{prune_w_threshold}{frac_str}, min_K={prune_min_K}")
    if lambda_w_l1 > 0:
        print(f"[4param] L1 sparsity on w: lambda={lambda_w_l1}")

    loss_type = str(getattr(args, "loss_type", "l1")).lower()
    use_stv = bool(getattr(args, "use_stv", True))
    if loss_type == "mse":
        render_loss_fn = mse_loss
    elif loss_type == "l1":
        render_loss_fn = l1_loss
    else:
        raise ValueError(f"unknown loss_type: {loss_type}")
    print(f"[4param] render loss = {loss_type}, use_stv = {use_stv}")

    lambda_STV_warmup = float(getattr(args, "lambda_STV_warmup", 0.5))
    lambda_STV_final = float(getattr(args, "lambda_STV_final", 0.05))
    STV_warmup_iter = int(getattr(args, "STV_warmup_iter", 1500))

    eval_interval = int(getattr(args, "eval_interval", 0))
    early_stop_patience = int(getattr(args, "early_stop_patience", 0))
    early_stop_min_delta = float(getattr(args, "early_stop_min_delta", 0.05))
    if eval_interval > 0:
        print(f"[4param] eval every {eval_interval} iters; "
              f"early-stop patience={early_stop_patience} "
              f"min_delta={early_stop_min_delta:.3f} dB")

    scatter_model = SCGS(per_source_sigma=per_source_sigma)
    initialize(
        scatter_model, bbox,
        n_init=scatter_K,
        sigma_init=sigma_init,
        w_init=w_init,
        spatial_lr_scale=1.0,
        seed=scatter_seed,
    )
    scatter_model.training_setup(args, lr_scale=scatter_lr_scale)
    print(f"[4param] scatter uniform init, K={scatter_model.num_gaussians}, xyz trainable")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    best_psnr = -float("inf")
    best_iter = 0
    best_ckpt_path = osp.join(scene.model_path, "point_cloud", "BEST_scatter_gaussians.pkl")
    iters_since_improve = 0
    early_stopped = False

    viewpoint_stack = None
    progress_bar = tqdm(range(0, opt.iterations), desc="Scatter4param", leave=False)

    for iteration in range(1, opt.iterations + 1):
        iter_start.record()
        scatter_model.update_learning_rate(iteration)

        if not viewpoint_stack:
            viewpoint_stack = list(train_cams_used)
        cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        gt_sc = cam.original_image_scatter
        assert gt_sc is not None
        gt_sc = gt_sc.to("cuda")

        scat = render(
            cam, scatter_model, scanner_cfg,
            chunk_size=scatter_chunk_size,
        )["scatter"]

        l_render = render_loss_fn(scat, gt_sc)
        loss = l_render

        lam_STV = _tv_S_schedule(
            iteration, 0, STV_warmup_iter,
            lambda_STV_warmup, lambda_STV_final,
        ) if use_stv else 0.0
        l_STV = None
        if lam_STV > 0:
            l_STV = tv_2d_loss(scat, reduction="mean")
            loss = loss + lam_STV * l_STV

        if lambda_w_l1 > 0:
            loss = loss + lambda_w_l1 * scatter_model.get_w.sum()

        loss.backward()
        iter_end.record()
        torch.cuda.synchronize()

        with torch.no_grad():
            if torch.isnan(loss):
                raise RuntimeError("NaN in loss")

            if iteration < opt.iterations:
                scatter_model.optimizer.step()
                scatter_model.optimizer.zero_grad(set_to_none=True)

            if (prune_interval > 0
                    and iteration >= prune_from_iter
                    and iteration % prune_interval == 0
                    and iteration < opt.iterations):
                w = scatter_model.get_w.flatten()
                if prune_fraction > 0.0:
                    k_keep = max(prune_min_K,
                                 int(round(w.numel() * (1.0 - prune_fraction))))
                    k_keep = min(k_keep, w.numel())
                    _, top_idx = torch.topk(w, k_keep)
                    keep = torch.zeros_like(w, dtype=torch.bool)
                    keep[top_idx] = True
                else:
                    keep = w >= prune_w_threshold
                n_keep = int(keep.sum().item())
                if n_keep < prune_min_K:
                    _, top_idx = torch.topk(w, prune_min_K)
                    keep = torch.zeros_like(w, dtype=torch.bool)
                    keep[top_idx] = True
                n_removed = scatter_model.prune(keep)
                if n_removed > 0:
                    tqdm.write(
                        f"[ITER {iteration}] pruned {n_removed} sources "
                        f"(K={scatter_model.num_gaussians})"
                    )

            do_periodic = (eval_interval > 0 and iteration % eval_interval == 0)
            is_final = iteration == opt.iterations
            if iteration in args.save_iterations or is_final or do_periodic:
                scatter_path = osp.join(
                    scene.model_path, "point_cloud",
                    f"iteration_{iteration}", "scatter_gaussians.pkl",
                )
                scatter_model.save(scatter_path)
                if iteration in args.save_iterations or is_final:
                    _save_scatter_dumps(scene, scatter_model, scanner_cfg,
                                        iteration, scatter_chunk_size)

            if iteration % 10 == 0:
                sig_t = scatter_model.get_sigma.flatten()
                sig_val = float(sig_t.median().item())
                postfix = {
                    "loss": f"{loss.item():.1e}",
                    "l1": f"{l_render.item():.1e}",
                    "S": f"{scatter_model.num_gaussians}",
                    "sig": f"{sig_val:.3f}",
                    "lam_STV": f"{lam_STV:.2e}",
                }
                progress_bar.set_postfix(postfix)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if tb_writer:
                tb_writer.add_scalar("train/loss_total", loss.item(), iteration)
                tb_writer.add_scalar("train/loss_l1", l_render.item(), iteration)
                if l_STV is not None:
                    tb_writer.add_scalar("train/loss_STV", l_STV.item(), iteration)
                tb_writer.add_scalar("train/lam_STV", lam_STV, iteration)
                tb_writer.add_scalar("train/S_mean", scat.mean().item(), iteration)
                tb_writer.add_scalar("train/K", scatter_model.num_gaussians, iteration)
                tb_writer.add_scalar("train/sigma",
                                     float(scatter_model.get_sigma.flatten().median().item()),
                                     iteration)

            if iteration in args.test_iterations or do_periodic:
                em = _eval_scatter(scene, scatter_model, scanner_cfg, iteration,
                                   scatter_chunk_size, tb_writer)
                cur = em.get("global_psnr_test")
                if cur is not None:
                    if cur > best_psnr + early_stop_min_delta:
                        best_psnr = cur
                        best_iter = iteration
                        iters_since_improve = 0
                        scatter_model.save(best_ckpt_path)
                        tqdm.write(f"[ITER {iteration}] new best global PSNR="
                                   f"{cur:.3f} dB (K={scatter_model.num_gaussians}); "
                                   f"saved BEST checkpoint")
                    else:
                        iters_since_improve += 1
                        tqdm.write(f"[ITER {iteration}] no improve "
                                   f"({iters_since_improve}/{early_stop_patience}); "
                                   f"best={best_psnr:.3f}@{best_iter}")
                    if (early_stop_patience > 0
                            and iters_since_improve >= early_stop_patience):
                        tqdm.write(
                            f"[ITER {iteration}] EARLY STOP: global PSNR did not "
                            f"improve by {early_stop_min_delta} dB for "
                            f"{early_stop_patience} evals. "
                            f"best={best_psnr:.3f}@{best_iter}"
                        )
                        early_stopped = True
                        break

    tqdm.write(f"[4param] finished at iteration {iteration}"
               f"{' (early stop)' if early_stopped else ''}; "
               f"best global test PSNR={best_psnr:.3f} at iter {best_iter}")
    with open(osp.join(scene.model_path, "early_stop.txt"), "w") as f:
        f.write(f"last_iter={iteration}\n")
        f.write(f"early_stopped={early_stopped}\n")
        f.write(f"best_global_psnr_test={best_psnr:.6f}\n")
        f.write(f"best_iter={best_iter}\n")
        f.write(f"per_source_sigma={per_source_sigma}\n")


if __name__ == "__main__":
    parser = ArgumentParser(description="Scatter-only training for SCGS")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--use_I0", type=bool, default=True)
    parser.add_argument("--data", type=str, help="Path to data.")
    args = parser.parse_args(sys.argv[1:])

    if args.data:
        args.source_path = args.data

    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)

    safe_state(args.quiet)

    args_dict = vars(args)
    if args.config is not None:
        print(f"Loading configuration file from {args.config}")
        cfg = load_config(args.config)
        for key in list(cfg.keys()):
            args_dict[key] = cfg[key]

    tb_writer = prepare_output_and_logger(args)
    print("Optimizing " + args.model_path)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), tb_writer, args)

    print("Scatter-only 4param training complete.")
