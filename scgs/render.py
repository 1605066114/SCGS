#
# Scatter rendering for SCGS — unimodal angular kernel.
#
# For each detector pixel p and each scatter source g:
#   theta_gp = angle between (x_g - source) and (pixel_p - x_g)
#   S(p)     = sum_g w_g * N(theta_gp; 0, sigma_g^2)
#
# sigma may be a global scalar [1] (shared across all sources) or a per-source
# vector [N,1]; either broadcasts correctly against theta [B, P].
#
# Detector pixel world positions are computed identically to render_scatter.py
# and cached on the camera as `_scatter_pixel_world_cache`.
#
import math
import sys
import torch

sys.path.append("./")
from scgs.model import SCGS
from scgs.geometry import (
    compute_detector_pixel_world,
    _get_or_cache_pixel_world,
)


_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _gaussian_pdf(theta, sigma):
    """Gaussian pdf N(theta; 0, sigma^2). theta and sigma broadcastable."""
    return torch.exp(-0.5 * (theta / sigma) ** 2) / (sigma * _SQRT_2PI)


def render(
    camera,
    scatter_model: SCGS,
    scanner_cfg,
    chunk_size: int = 500,
):
    """
    Render the scatter signal S for a single view.

    Returns dict with "scatter": tensor [1, H, W].
    """
    H = int(camera.image_height)
    W = int(camera.image_width)
    device = "cuda"

    if scatter_model.num_gaussians == 0:
        return {"scatter": torch.zeros((1, H, W), device=device)}

    pixel_world, source_world = _get_or_cache_pixel_world(camera, scanner_cfg)
    P = pixel_world.shape[0]

    xyz = scatter_model.get_xyz          # [N, 3]
    w = scatter_model.get_w              # [N, 1]
    sigma_full = scatter_model.get_sigma  # [1] shared or [N,1] per-source

    N = xyz.shape[0]
    shared_sigma = (sigma_full.shape[0] == 1)

    accum = torch.zeros(P, dtype=torch.float32, device=device)

    eps = 1e-8
    xyz_frozen = not xyz.requires_grad
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        xyz_c = xyz[start:end]    # [B, 3]
        w_c = w[start:end]        # [B, 1]
        if shared_sigma:
            sigma_c = sigma_full  # [1], broadcasts across [B, P]
        else:
            sigma_c = sigma_full[start:end]  # [B, 1]

        geom_ctx = torch.no_grad() if xyz_frozen else torch.enable_grad()
        with geom_ctx:
            d_in = xyz_c - source_world.view(1, 3)
            d_in_norm = torch.linalg.vector_norm(d_in, dim=1, keepdim=True).clamp_min(eps)
            d_in_hat = d_in / d_in_norm

            d_out = pixel_world.view(1, P, 3) - xyz_c.view(-1, 1, 3)
            d_out_norm = torch.linalg.vector_norm(d_out, dim=2).clamp_min(eps)

            cos_theta = torch.einsum("bd,bpd->bp", d_in_hat, d_out) / d_out_norm
            cos_theta = cos_theta.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
            theta = torch.acos(cos_theta)  # [B, P]

        f = _gaussian_pdf(theta, sigma_c)  # [B, P]
        contrib = (w_c * f).sum(dim=0)     # [P]
        accum = accum + contrib

    scatter_img = accum.view(1, H, W)
    return {"scatter": scatter_img}
