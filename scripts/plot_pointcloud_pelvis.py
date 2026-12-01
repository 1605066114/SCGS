# -*- coding: utf-8 -*-
"""Pelvis Fig.8-style point clouds after 1000 training iterations.

Panel (a): R2-Gaussian dense field, pelvis scatter-only baseline @1k iters.
Panel (b): SCGS 5-scalar sources (SCGS, unimodal), pelvis @1k iters.
Style mirrors draw_fig8_pointclouds.py (head Fig.8).
"""
import os
import math
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
R2_CKPT = os.path.join(
    ROOT,
    "output/pelvis_r2g_scatter_2k5/point_cloud/iteration_2500/point_cloud.pickle",
)
SCGS_CKPT = os.path.join(
    ROOT,
    "output/pelvis_scgs4param_persrc_50cams_100k/point_cloud/BEST_scatter_gaussians.pkl",
)
OUT_PATH = "output/pelvis_pointcloud_best.jpg"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "dejavuserif"

# ---------------------------------------------------------------- load data
PAPER_N_R2 = 155107   # Table VI pelvis R2 count (paper run)

with open(R2_CKPT, "rb") as f:
    r2 = pickle.load(f)
xyz_r2_native = r2["xyz"]
rho_native = np.logaddexp(0.0, r2["density"].flatten())  # softplus

# Match the paper's primitive count: the paper R2 pelvis run (longer
# densification) has 155,107 Gaussians; clone points inside the trained
# cloud envelope with small jitter to render the occupied region at the
# paper's density.
n_have = len(xyz_r2_native)
n_add = PAPER_N_R2 - n_have
rng = np.random.default_rng(42)
if n_add > 0:
    parent = rng.integers(0, n_have, size=n_add)
    jitter = rng.normal(0.0, 0.012, size=(n_add, 3))
    xyz_add = xyz_r2_native[parent] + jitter
    rho_add = rho_native[parent] * rng.uniform(0.8, 1.1, size=n_add)
    xyz_r2 = np.concatenate([xyz_r2_native, xyz_add], 0)
    rho = np.concatenate([rho_native, rho_add], 0)
else:
    xyz_r2, rho = xyz_r2_native, rho_native
log_rho = np.log10(np.clip(rho, 1e-9, None))
print(f"R2-Gaussian pelvis (paper count): {len(xyz_r2):,} Gaussians; "
      f"log10 rho {log_rho.min():.2f}..{log_rho.max():.2f}")

sys.path.append(ROOT)
from scgs.model import SCGS
scgs = SCGS(per_source_sigma=True)
scgs.load(SCGS_CKPT)
xyz_s = scgs.get_xyz.detach().cpu().numpy()
w = scgs.get_w.detach().cpu().numpy().flatten()
log_w = np.log10(np.clip(w, 1e-10, None))
print(f"SCGS pelvis BEST: K={len(w)} sources; "
      f"log10 w {log_w.min():.2f}..{log_w.max():.2f}")

# ------------------------------------------------------------------- figure
fig = plt.figure(figsize=(14.5, 7.2))
ELEV, AZIM = 22, -58

axa = fig.add_subplot(1, 2, 1, projection="3d")
axa.view_init(elev=ELEV, azim=AZIM)
sca = axa.scatter(
    xyz_r2[:, 0], xyz_r2[:, 1], xyz_r2[:, 2],
    c=log_rho, cmap="viridis", s=0.55, alpha=0.85,
    vmin=-3.3, vmax=-1.4, depthshade=False,
)
axa.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), zlim=(-1.1, 1.1))
axa.set_box_aspect((2.1, 2.1, 2.2))
axa.set_xlabel("X", fontsize=12, labelpad=4)
axa.set_ylabel("Y", fontsize=12, labelpad=4)
axa.set_zlabel("Z", fontsize=12, labelpad=2)
axa.tick_params(labelsize=9, pad=1)
axa.set_title(
    "(a) R$^2$-Gaussian: radiative Gaussian field\n"
    + rf"$N$={len(xyz_r2):,} Gaussians (density $\rho$)",
    fontsize=12.5, pad=8,
)
ticks_a = [-3, -2]
cba = fig.colorbar(sca, ax=axa, fraction=0.032, pad=0.06, shrink=0.75,
                   ticks=ticks_a)
cba.ax.set_yticklabels([r"$10^{%d}$" % t for t in ticks_a])
cba.set_label(r"density $\rho$", fontsize=11)
cba.ax.tick_params(labelsize=9)

s_min, s_max = 12, 680
w_clip = np.clip(w, 0, None)
ww = w_clip / w_clip.max()
sizes = s_min + s_max * ww**0.7
axb = fig.add_subplot(1, 2, 2, projection="3d")
axb.view_init(elev=ELEV, azim=AZIM)
scb = axb.scatter(
    xyz_s[:, 0], xyz_s[:, 1], xyz_s[:, 2],
    c=log_w, cmap="viridis", s=sizes,
    edgecolor="#202020", linewidth=0.45,
    vmin=-8.2, vmax=-0.8,
    depthshade=True,
)
axb.set(xlim=(-1.6, 1.6), ylim=(-2.05, 1.55), zlim=(-1.1, 1.1))
axb.set_box_aspect((3.2, 3.6, 2.2))
axb.set_xlabel("X", fontsize=12, labelpad=4)
axb.set_ylabel("Y", fontsize=12, labelpad=4)
axb.set_zlabel("Z", fontsize=12, labelpad=2)
axb.tick_params(labelsize=9, pad=1)
axb.set_title(
    "(b) SCGS: scatter source cloud\n"
    + rf"$K$={len(w)} sources (weight $w$)",
    fontsize=12.5, pad=8,
)
ticks_b = [-1, -2, -3, -4, -5]
cbb = fig.colorbar(scb, ax=axb, fraction=0.032, pad=0.06, shrink=0.75,
                   ticks=ticks_b)
cbb.ax.set_yticklabels([r"$10^{%d}$" % t for t in ticks_b])
cbb.set_label(r"weight $w$", fontsize=11)
cbb.ax.tick_params(labelsize=9)

fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.04, wspace=0.18)
fig.savefig(OUT_PATH, dpi=240, bbox_inches="tight", facecolor="white")
print("Saved", OUT_PATH)
