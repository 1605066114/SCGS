#
# Random initialization for SCGS: uniformly sample point sources inside
# the reconstruction bbox and give them small initial weights. Sigma is global
# (or per-source), so the caller passes a scalar init value.
#
import sys
import numpy as np
import torch

sys.path.append("./")
from scgs.model import SCGS


def initialize(
    scatter_model: SCGS,
    bbox,
    n_init: int = 1000,
    sigma_init: float = 0.30,
    w_init: float = 1e-4,
    spatial_lr_scale: float = 1.0,
    seed: int = 0,
):
    """bbox: torch.Tensor [2,3] = [min_xyz, max_xyz] (from Scene.bbox)."""
    rng = np.random.default_rng(seed)
    bbox_np = bbox.detach().cpu().numpy() if isinstance(bbox, torch.Tensor) else np.asarray(bbox)
    lo, hi = bbox_np[0], bbox_np[1]

    xyz = rng.uniform(low=lo, high=hi, size=(n_init, 3)).astype(np.float32)
    w = np.full((n_init,), w_init, dtype=np.float32)

    scatter_model.create_from_values(
        xyz=xyz,
        w=w,
        sigma_init=sigma_init,
        spatial_lr_scale=spatial_lr_scale,
    )
    mode = "per-source" if scatter_model.per_source_sigma else "shared"
    print(
        f"Initialize SCGS with {n_init} random sources "
        f"(sigma={mode}, sigma_init={sigma_init:.4f}, "
        f"w_init={w_init:.2e})."
    )
