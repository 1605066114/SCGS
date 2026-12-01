#
# Scatter rendering — evaluates S(p) = sum_g w_g * f_g(theta_gp) purely in PyTorch.
#
# For each detector pixel p and each scatter Gaussian g:
#   theta_gp = angle between (x_g - source) and (pixel_p - x_g)
#   f_g(theta) = alpha_g * N(theta; 0, sigma1_g^2) + (1 - alpha_g) * N(theta; 0, sigma2_g^2)
#
# Detector pixel world positions are computed from the camera angle and scanner_cfg
# following the same conventions as r2_gaussian/dataset/dataset_readers.py:angle2pose
# and getProjectionMatrix. All lengths are in the normalized [-1, 1]^3 frame.
#
# The result is cached on the camera as `_scatter_pixel_world_cache` to avoid
# recomputation across iterations.
#
import math
import sys
import torch

sys.path.append("./")
from scgs.model import SCGS


_SQRT_2PI = math.sqrt(2.0 * math.pi)


def compute_detector_pixel_world(camera, scanner_cfg):
    """
    Return pixel_world [H*W, 3] and source_world [3] in world coordinates.

    Convention (matches angle2pose):
      source at DSO * [cos(angle), sin(angle), 0]
      detector center at -(DSD - DSO) * [cos(angle), sin(angle), 0]
      detector u-axis (horizontal, cols) = [-sin(angle), cos(angle), 0]
      detector v-axis (vertical,   rows) = [0, 0, 1]

    nDetector / dDetector / offDetector follow [v, u] ordering per the dataset
    readers ("Note, dDetector is [v, u] not [u, v]").
    """
    angle = float(camera.angle)
    DSD = float(scanner_cfg["DSD"])
    DSO = float(scanner_cfg["DSO"])
    nDet = scanner_cfg["nDetector"]  # [nV, nU]
    dDet = scanner_cfg["dDetector"]  # [dV, dU]
    offDet = scanner_cfg["offDetector"]  # [offV, offU]

    device = camera.camera_center.device if hasattr(camera, "camera_center") else "cuda"
    dtype = torch.float32

    H = int(nDet[0])
    W = int(nDet[1])
    dV = float(dDet[0])
    dU = float(dDet[1])
    offV = float(offDet[0])
    offU = float(offDet[1])

    c = math.cos(angle)
    s = math.sin(angle)

    src_dir = torch.tensor([c, s, 0.0], dtype=dtype, device=device)  # unit
    u_axis = torch.tensor([-s, c, 0.0], dtype=dtype, device=device)
    v_axis = torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=device)

    source_world = DSO * src_dir
    det_center = -(DSD - DSO) * src_dir + offU * u_axis + offV * v_axis

    ii = torch.arange(H, device=device, dtype=dtype) - (H - 1) / 2.0
    jj = torch.arange(W, device=device, dtype=dtype) - (W - 1) / 2.0
    v_coords = ii * dV  # [H]
    u_coords = jj * dU  # [W]

    # [H, W, 3]
    V = v_coords.view(H, 1).expand(H, W)
    U = u_coords.view(1, W).expand(H, W)
    pixels = (
        det_center.view(1, 1, 3)
        + U.unsqueeze(-1) * u_axis.view(1, 1, 3)
        + V.unsqueeze(-1) * v_axis.view(1, 1, 3)
    )
    return pixels.reshape(-1, 3), source_world


def _get_or_cache_pixel_world(camera, scanner_cfg):
    cache = getattr(camera, "_scatter_pixel_world_cache", None)
    if cache is not None:
        return cache
    pixel_world, source_world = compute_detector_pixel_world(camera, scanner_cfg)
    cache = (pixel_world, source_world)
    try:
        camera._scatter_pixel_world_cache = cache
    except Exception:
        pass  # some camera classes may block attribute setting; recompute each call
    return cache


def _gaussian_pdf(theta, sigma):
    """
    Gaussian pdf N(theta; 0, sigma^2).
    theta, sigma broadcastable.
    """
    return torch.exp(-0.5 * (theta / sigma) ** 2) / (sigma * _SQRT_2PI)


def render_scatter(
    camera,
    scatter_model: SCGS,
    scanner_cfg,
    chunk_size: int = 500,
):
    """
    Render the scatter signal S for a single view.

    Returns dict with:
      "scatter": tensor [1, H, W]  — additive intensity contribution
    """
    H = int(camera.image_height)
    W = int(camera.image_width)

    if scatter_model.num_gaussians == 0:
        return {"scatter": torch.zeros((1, H, W), device="cuda")}

    pixel_world, source_world = _get_or_cache_pixel_world(camera, scanner_cfg)
    # pixel_world: [P, 3], source_world: [3]
    P = pixel_world.shape[0]

    xyz = scatter_model.get_xyz          # [N, 3]
    alpha = scatter_model.get_alpha      # [N, 1]
    sigma1 = scatter_model.get_sigma1    # [N, 1]
    sigma2 = scatter_model.get_sigma2    # [N, 1]
    w = scatter_model.get_w              # [N, 1]

    N = xyz.shape[0]
    device = xyz.device
    accum = torch.zeros(P, dtype=torch.float32, device=device)

    eps = 1e-8
    xyz_frozen = not xyz.requires_grad
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        xyz_c = xyz[start:end]              # [B, 3]
        alpha_c = alpha[start:end]          # [B, 1]
        sigma1_c = sigma1[start:end]        # [B, 1]
        sigma2_c = sigma2[start:end]        # [B, 1]
        w_c = w[start:end]                  # [B, 1]

        # Geometry (theta) depends only on xyz + camera. When xyz is frozen we
        # can compute it outside the autograd graph — massive memory savings
        # since theta / d_out / cos_theta will not be retained for backward.
        geom_ctx = torch.no_grad() if xyz_frozen else torch.enable_grad()
        with geom_ctx:
            d_in = xyz_c - source_world.view(1, 3)
            d_in_norm = torch.linalg.vector_norm(d_in, dim=1, keepdim=True).clamp_min(eps)
            d_in_hat = d_in / d_in_norm  # [B, 3]

            d_out = pixel_world.view(1, P, 3) - xyz_c.view(-1, 1, 3)
            d_out_norm = torch.linalg.vector_norm(d_out, dim=2).clamp_min(eps)

            cos_theta = torch.einsum("bd,bpd->bp", d_in_hat, d_out) / d_out_norm
            cos_theta = cos_theta.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            theta = torch.acos(cos_theta)  # [B, P] in [0, pi]

        # Bimodal Gaussian: f = alpha * N(0, s1) + (1-alpha) * N(0, s2)
        f1 = _gaussian_pdf(theta, sigma1_c)   # [B, P]
        f2 = _gaussian_pdf(theta, sigma2_c)   # [B, P]
        f = alpha_c * f1 + (1.0 - alpha_c) * f2  # [B, P]

        # weighted contribution  → sum over B
        contrib = (w_c * f).sum(dim=0)  # [P]
        accum = accum + contrib

    scatter_img = accum.view(1, H, W)
    return {"scatter": scatter_img}
