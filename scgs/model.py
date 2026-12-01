#
# SCGS — simplified unimodal angular-kernel scatter branch.
#
# Per source (4 scalar trainables): xyz[3] + w[1].
# Global: sigma[1] OR per-source sigma[N,1].
#
#   S(p) = sum_g w_g * N(theta_gp; 0, sigma_g^2)
#
# Relative to SCGS (gaussian_scatter.py) this drops the bimodal structure:
#   - alpha removed (sigma1 ~= sigma2 in the trained K=185 cloud, so alpha was dead)
#   - sigma2 removed (the halo sources with sigma2 > pi/2 are unnecessary)
#
# Sigma mode (constructor flag `per_source_sigma`):
#   - False (default): one GLOBAL sigma scalar shared by all sources. Per-source
#     params = 4 (xyz+w). Total params = 4N + 1.
#   - True: per-source sigma [N,1]. Per-source params = 5 (xyz+w+sigma).
#     Total params = 5N. This is an ablation to test whether the global
#     sharing loses accuracy; cross-source CV was ~10% in the K=185 fit so the
#     shared mode is expected to be sufficient, but verify empirically.
#
# Activations:
#   w     = softplus(_w_raw)                 strictly positive
#   sigma = softplus(_sigma_raw) + floor     strictly positive, unbounded above
#
import os
import sys
import pickle
import torch
from torch import nn

sys.path.append("./")
from scgs.utils.gaussian_utils import (
    inverse_softplus,
    get_expon_lr_func,
)


SIGMA_FLOOR = 1e-3  # rad, prevents sigma collapsing to a delta

# Default init value — sigma near the median of the trained unbounded K=185
# cloud (0.30 rad).
DEFAULT_SIGMA_INIT = 0.30


def _unbounded_sigma(raw):
    return torch.nn.functional.softplus(raw) + SIGMA_FLOOR


def _inverse_unbounded_sigma(val):
    return torch.log(torch.expm1(torch.clamp(val - SIGMA_FLOOR, min=1e-6)))


class SCGS:
    """Unimodal point-source scatter Gaussians: xyz+w per source, sigma shared or per-source."""

    VERSION = "scgs4param_v2"  # v2: added per_source_sigma flag

    def __init__(self, per_source_sigma: bool = False):
        self.per_source_sigma = bool(per_source_sigma)
        self._xyz = torch.empty(0)         # [N, 3]   per-source
        self._w_raw = torch.empty(0)       # [N, 1]   per-source
        # [1] global, OR [N,1] if per_source_sigma.
        self._sigma_raw = torch.empty(0)
        self.optimizer = None
        self.spatial_lr_scale = 0.0
        self._training_args = None
        self._lr_scale = 1.0
        self.w_activation = nn.Softplus()
        self.w_inverse_activation = inverse_softplus

    # -------- getters (apply activations) --------
    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_w(self):
        return self.w_activation(self._w_raw)

    @property
    def get_sigma(self):
        """Angular width. Shape [1] if shared, [N,1] if per-source. Renderer broadcasts either way."""
        return _unbounded_sigma(self._sigma_raw)

    @property
    def num_gaussians(self):
        return self._xyz.shape[0]

    # -------- initialization --------
    def _build_sigma_raw(self, n, sigma_init, device):
        sigma_init = float(sigma_init) if sigma_init is not None else DEFAULT_SIGMA_INIT
        if self.per_source_sigma:
            shape = (n, 1)
        else:
            shape = (1,)
        sigma_t = torch.full(shape, sigma_init, dtype=torch.float, device=device)
        return nn.Parameter(
            _inverse_unbounded_sigma(sigma_t).requires_grad_(True)
        )

    def create_from_values(
        self, xyz, w, sigma_init=None, spatial_lr_scale=1.0
    ):
        self.spatial_lr_scale = spatial_lr_scale
        device = "cuda"

        xyz_t = torch.as_tensor(xyz, dtype=torch.float, device=device)
        w_t = torch.as_tensor(w, dtype=torch.float, device=device).view(-1, 1)
        w_raw = self.w_inverse_activation(torch.clamp(w_t, min=1e-8))

        self._xyz = nn.Parameter(xyz_t.requires_grad_(True))
        self._w_raw = nn.Parameter(w_raw.requires_grad_(True))
        self._sigma_raw = self._build_sigma_raw(xyz_t.shape[0], sigma_init, device)

    def create_from_shared_xyz(
        self, xyz_frozen, w, sigma_init=None, spatial_lr_scale=1.0
    ):
        """Scatter positions come from a snapshot of the mu Gaussian field (frozen, no grad)."""
        self.spatial_lr_scale = spatial_lr_scale
        device = "cuda"

        xyz_t = torch.as_tensor(xyz_frozen, dtype=torch.float, device=device).detach()
        xyz_t.requires_grad_(False)

        w_t = torch.as_tensor(w, dtype=torch.float, device=device).view(-1, 1)
        w_raw = self.w_inverse_activation(torch.clamp(w_t, min=1e-8))

        self._xyz = xyz_t  # NOT an nn.Parameter
        self._w_raw = nn.Parameter(w_raw.requires_grad_(True))
        self._sigma_raw = self._build_sigma_raw(xyz_t.shape[0], sigma_init, device)

    # -------- optimizer / LR --------
    def training_setup(self, training_args, lr_scale=1.0):
        """
        Param groups: xyz_scatter (optional), w_scatter, sigma_scatter.
        Expected attrs (with defaults):
          scatter_xyz_lr_init / _final / _max_steps
          scatter_w_lr, scatter_sigma_lr
        """
        get = lambda name, default: float(getattr(training_args, name, default))

        self._training_args = training_args
        self._lr_scale = lr_scale

        xyz_trainable = isinstance(self._xyz, nn.Parameter)
        w_lr = get("scatter_w_lr", 1e-2) * lr_scale
        sigma_lr = get("scatter_sigma_lr", 5e-3) * lr_scale

        param_groups = []
        if xyz_trainable:
            pos_lr_init = get("scatter_xyz_lr_init", 1.6e-4) * lr_scale * self.spatial_lr_scale
            pos_lr_final = get("scatter_xyz_lr_final", 1.6e-6) * lr_scale * self.spatial_lr_scale
            pos_max_steps = int(get("scatter_xyz_lr_max_steps", 30000))
            param_groups.append(
                {"params": [self._xyz], "lr": pos_lr_init, "name": "xyz_scatter"}
            )
            self.xyz_scheduler = get_expon_lr_func(
                lr_init=pos_lr_init, lr_final=pos_lr_final, max_steps=pos_max_steps
            )
        else:
            self.xyz_scheduler = None

        param_groups.extend([
            {"params": [self._w_raw],      "lr": w_lr,     "name": "w_scatter"},
            {"params": [self._sigma_raw],  "lr": sigma_lr, "name": "sigma_scatter"},
        ])

        self.optimizer = torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)

    def update_learning_rate(self, iteration):
        if self.xyz_scheduler is None:
            return
        for g in self.optimizer.param_groups:
            if g["name"] == "xyz_scatter":
                g["lr"] = self.xyz_scheduler(iteration)

    def set_lr_scale(self, factor):
        for g in self.optimizer.param_groups:
            g["lr"] = g["lr"] * factor

    def zero_grad(self, set_to_none=True):
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=set_to_none)

    # -------- pruning --------
    def prune(self, keep_mask):
        """In-place remove sources where keep_mask is False.

        xyz and w are always per-source (sliced). sigma is sliced only if
        per_source_sigma; a shared sigma is global (preserved).
        """
        keep_mask = keep_mask.bool().flatten()
        n_keep = int(keep_mask.sum().item())
        if n_keep == self._xyz.shape[0]:
            return 0
        assert n_keep > 0, "prune would remove all sources"

        n = self._xyz.shape[0]
        saved_state = {}
        if self.optimizer is not None:
            for g in self.optimizer.param_groups:
                p = g["params"][0]
                st = self.optimizer.state.get(p, {})
                if "exp_avg" not in st:
                    continue
                if st["exp_avg"].shape[0] == n:
                    # per-source param (xyz, w, or per-source sigma) -> slice
                    saved_state[g["name"]] = {
                        "step": st["step"],
                        "exp_avg": st["exp_avg"][keep_mask].detach().clone(),
                        "exp_avg_sq": st["exp_avg_sq"][keep_mask].detach().clone(),
                    }
                else:
                    # global param (shared sigma) -> preserve whole
                    saved_state[g["name"]] = {
                        "step": st["step"],
                        "exp_avg": st["exp_avg"].detach().clone(),
                        "exp_avg_sq": st["exp_avg_sq"].detach().clone(),
                    }

        def _slice(t):
            return nn.Parameter(t[keep_mask].detach().clone().requires_grad_(True))

        xyz_trainable = isinstance(self._xyz, nn.Parameter)
        self._xyz = _slice(self._xyz) if xyz_trainable else self._xyz[keep_mask].detach().clone()
        self._w_raw = _slice(self._w_raw)
        if self.per_source_sigma:
            self._sigma_raw = _slice(self._sigma_raw)

        if self.optimizer is not None and self._training_args is not None:
            self.training_setup(self._training_args, lr_scale=self._lr_scale)
            for g in self.optimizer.param_groups:
                if g["name"] in saved_state:
                    p = g["params"][0]
                    ss = saved_state[g["name"]]
                    st = self.optimizer.state[p]
                    st["step"] = ss["step"]
                    st["exp_avg"] = ss["exp_avg"]
                    st["exp_avg_sq"] = ss["exp_avg_sq"]

        return int((~keep_mask).sum().item())

    # -------- save / load / capture --------
    def capture(self):
        return {
            "version": self.VERSION,
            "per_source_sigma": self.per_source_sigma,
            "xyz": self._xyz.detach().cpu(),
            "xyz_frozen": not isinstance(self._xyz, nn.Parameter),
            "w_raw": self._w_raw.detach().cpu(),
            "sigma_raw": self._sigma_raw.detach().cpu(),
            "optimizer": self.optimizer.state_dict() if self.optimizer else None,
            "spatial_lr_scale": self.spatial_lr_scale,
        }

    def restore(self, state, training_args, lr_scale=1.0):
        device = "cuda"

        def _P(t):
            return nn.Parameter(t.to(device).float().requires_grad_(True))

        self.per_source_sigma = bool(state.get("per_source_sigma", False))
        if state.get("xyz_frozen", False):
            self._xyz = state["xyz"].to(device).float().detach()
            self._xyz.requires_grad_(False)
        else:
            self._xyz = _P(state["xyz"])
        self._w_raw = _P(state["w_raw"])
        self._sigma_raw = _P(state["sigma_raw"])
        self.spatial_lr_scale = state.get("spatial_lr_scale", 1.0)
        self.training_setup(training_args, lr_scale=lr_scale)
        if state.get("optimizer") is not None:
            self.optimizer.load_state_dict(state["optimizer"])

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.capture(), f, pickle.HIGHEST_PROTOCOL)

    def load(self, path, training_args=None, lr_scale=1.0):
        with open(path, "rb") as f:
            state = pickle.load(f)
        ckpt_pss = bool(state.get("per_source_sigma", False))
        if ckpt_pss != self.per_source_sigma:
            raise ValueError(
                f"checkpoint per_source_sigma={ckpt_pss} but model constructed with "
                f"per_source_sigma={self.per_source_sigma}; reconstruct with matching flag"
            )
        if state.get("version") not in (self.VERSION, "scgs4param_v1"):
            print(
                f"[SCGS] warning: checkpoint version {state.get('version')!r} "
                f"!= {self.VERSION!r}; attempting to load anyway",
                file=sys.stderr,
            )
        if training_args is None:
            device = "cuda"
            if state.get("xyz_frozen", False):
                self._xyz = state["xyz"].to(device).float().detach()
                self._xyz.requires_grad_(False)
            else:
                self._xyz = nn.Parameter(state["xyz"].to(device).float().requires_grad_(True))
            self._w_raw = nn.Parameter(state["w_raw"].to(device).float().requires_grad_(True))
            self._sigma_raw = nn.Parameter(state["sigma_raw"].to(device).float().requires_grad_(True))
            self.spatial_lr_scale = state.get("spatial_lr_scale", 1.0)
        else:
            self.restore(state, training_args, lr_scale=lr_scale)
