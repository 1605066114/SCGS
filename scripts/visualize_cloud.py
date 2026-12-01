"""Visualize the BEST SCGS checkpoint (K=185 @ iter 82000) as a 3D point cloud.

Each point is a scatter source at xyz, colored/sized by weight w.
Angular kernel sigma is not a spatial extent (it's an angular width),
so we don't draw it as a sphere. We DO annotate the 'background baseline'
source (the one with huge sigma2) specially.
"""
import os, sys, pickle
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

sys.path.append("./")
from scgs.dataset import Scene
from scgs.arguments import ModelParams, PipelineParams
from scgs.model import (
    SCGS, SIGMA_FLOOR, _unbounded_sigma,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(
    ROOT,
    "output/head_512_scatter_only_prune_frac_100view_100k/"
    "point_cloud/BEST_scatter_gaussians.pkl",
)
OUT_DIR = os.path.join(ROOT, "output/_scatter_only_compare")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    lp = ModelParams(parser); pp = PipelineParams(parser)
    args = parser.parse_args(["--source_path","data/head_512/0_head","--model_path",OUT_DIR,"--eval"])
    scene = Scene(lp.extract(args), shuffle=False)
    bbox = scene.bbox  # [2,3] (min,max)
    print("bbox:\n", bbox)

    scgs = SCGS(per_source_sigma=True)
    scgs.load(CKPT)
    xyz = scgs.get_xyz.detach().cpu().numpy()
    w = scgs.get_w.detach().cpu().numpy().flatten()
    sigma = scgs.get_sigma.detach().cpu().numpy().flatten()
    K = len(w)
    print(f"K={K}")
    print(f"w: min={w.min():.3e} med={np.median(w):.3e} max={w.max():.3e}")
    print(f"sigma: min={sigma.min():.3f} med={np.median(sigma):.3f} max={sigma.max():.3f}")

    # Identify near-dead sources (tiny w).
    dead_mask = w < (w.max() * 1e-3)
    n_dead = int(dead_mask.sum())
    print(f"near-dead sources (w < 1e-3 * wmax): {n_dead}")

    # 3D scatter: three orthographic views + one perspective view.
    fig = plt.figure(figsize=(16, 14))
    cmap = plt.cm.plasma
    # Use log-scale color so a wide range of w is visible.
    w_norm = np.log10(np.clip(w, 1e-10, None))
    sizes = 10 + 80 * (w_norm - w_norm.min()) / (w_norm.ptp() + 1e-9)

    views = [
        ("view XY (top-down, z=vertical)",   321, (90, -90, 0)),
        ("view XZ (AP, y=vertical)",         322, (0, -90, 0)),
        ("view YZ (lateral, x=vertical)",    323, (0, 0, 0)),
        ("3D perspective",                   324, (25, -60, 0)),
    ]
    for title, pos, view_init in views:
        ax = fig.add_subplot(pos, projection="3d")
        sc = ax.scatter(
            xyz[:, 0], xyz[:, 1], xyz[:, 2],
            c=w_norm, s=sizes, cmap=cmap,
            edgecolor="k", linewidth=0.3, depthshade=True,
        )
        # Mark near-dead sources with a gray x.
        if n_dead:
            ax.scatter(
                xyz[dead_mask, 0], xyz[dead_mask, 1], xyz[dead_mask, 2],
                marker="x", c="gray", s=20, linewidths=0.5,
                label=f"near-dead: {n_dead}",
            )
        # Bbox.
        lo, hi = bbox[0], bbox[1]
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.view_init(elev=view_init[0], azim=view_init[1])
        ax.set_title(title, fontsize=10)
        if n_dead:
            ax.legend(loc="upper right", fontsize=8)
    # Colorbar for w on the right of the figure.
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb = fig.colorbar(sc, cax=cbar_ax)
    cb.set_label("log10(w)  (source intensity)")
    fig.suptitle(
        f"SCGS scatter point cloud — K={K}, "
        f"{n_dead} near-dead, best checkpoint",
        fontsize=12,
    )
    out_png = os.path.join(OUT_DIR, "scatter_cloud_best.png")
    plt.savefig(out_png, dpi=130, bbox_inches="tight")
    print("Saved", out_png)

    # 2D projections onto the detector: overlay sources on a test-view GT.
    from scgs.geometry import render_scatter
    test_cams = scene.getTestCameras()
    cam = test_cams[0]
    with torch.no_grad():
        pred = render_scatter(cam, scgs, scene.scanner_cfg, chunk_size=200)["scatter"].squeeze(0).squeeze(0).cpu().numpy()
    gt = cam.original_image_scatter.squeeze(0).squeeze(0).cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(gt, cmap="gray"); axes[0].set_title("GT scatter (test view 0)")
    axes[1].imshow(pred, cmap="gray"); axes[1].set_title(f"SCGS pred (K={K})")
    err = np.abs(pred - gt)
    axes[2].imshow(err, cmap="inferno", vmin=0, vmax=np.percentile(err, 99))
    axes[2].set_title(f"|err|  MAE={err.mean():.4f}")
    for a in axes: a.axis("off")
    plt.tight_layout()
    out_png2 = os.path.join(OUT_DIR, "scatter_cloud_best_render.png")
    plt.savefig(out_png2, dpi=130, bbox_inches="tight")
    print("Saved", out_png2)

    # Weight histogram
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(np.log10(np.clip(w, 1e-10, None)), bins=30, color="tab:blue", alpha=0.7)
    ax.set_xlabel("log10(w)"); ax.set_ylabel("count")
    ax.set_title(f"Source weight distribution (K={K})")
    if n_halo:
        for hw in w[halo_mask]:
            ax.axvline(np.log10(max(hw, 1e-10)), color="red", ls="--", alpha=0.7,
                       label=f"halo w={hw:.3f}")
        ax.legend()
    plt.tight_layout()
    out_png3 = os.path.join(OUT_DIR, "scatter_cloud_weight_hist.png")
    plt.savefig(out_png3, dpi=120, bbox_inches="tight")
    print("Saved", out_png3)


if __name__ == "__main__":
    main()
