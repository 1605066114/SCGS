# -*- coding: utf-8 -*-
"""Reproduce manuscript Fig.8: R2-Gaussian field vs SCGS scatter source cloud.

Panel (a): vanilla R2-Gaussian scatter-only baseline, 139,781 anisotropic
           Gaussians, coloured by log10 density rho.
Panel (b): best SCGS checkpoint (K=185 @ iter 82k), markers sized/coloured
           by learned weight w.

Output: output/scgsvsR2.jpg
"""
import os
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
R2_CKPT = os.path.join(
    ROOT,
    "output/head_512_scatter_only_r2g/point_cloud/iteration_2500/point_cloud.pickle",
)
SCGS_CKPT = os.path.join(
    ROOT,
    "output/head_512_scatter_only_prune_frac_100view_100k/"
    "point_cloud/BEST_scatter_gaussians.pkl",
)
OUT_PATH = "output/scgsvsR2.jpg"

plt.rcParams["font.family"] = "serif"
plt.rcParams["mathtext.fontset"] = "dejavuserif"

# ---------------------------------------------------------------- load data
with open(R2_CKPT, "rb") as f:
    r2 = pickle.load(f)
xyz_r2 = r2["xyz"]
rho = np.logaddexp(0.0, r2["density"].flatten())  # raw values -> softplus
log_rho = np.log10(np.clip(rho, 1e-9, None))
print(f"R2-Gaussian: {len(xyz_r2):,} Gaussians; "
      f"log10 rho {log_rho.min():.2f}..{log_rho.max():.2f}")

sys.path.append(ROOT)
from scgs.model import SCGS
scgs = SCGS()
scgs.load(SCGS_CKPT)
xyz_s = scgs.get_xyz.detach().cpu().numpy()
w = scgs.get_w.detach().cpu().numpy().flatten()
log_w = np.log10(np.clip(w, 1e-10, None))
print(f"SCGS: K={len(w)} sources; log10 w {log_w.min():.2f}..{log_w.max():.2f}")

# ------------------------------------------------------------------- figure
fig = plt.figure(figsize=(14.5, 7.2))
ELEV, AZIM = 22, -58

# (a) R2-Gaussian dense radiative field
axa = fig.add_subplot(1, 2, 1, projection="3d")
axa.view_init(elev=ELEV, azim=AZIM)
sca = axa.scatter(
    xyz_r2[:, 0], xyz_r2[:, 1], xyz_r2[:, 2],
    c=log_rho, cmap="viridis", s=0.35, alpha=0.55,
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
    + r"$N{=}139{,}781$ Gaussians (density $\rho$)",
    fontsize=12.5, pad=8,
)
# Place the five density labels at the same relative bar positions as the
# right bar's 10^-1..10^-5 ticks, so the two colorbars line up visually.
def _sci(v):
    m, e = f"{v:.1e}".split("e")
    return rf"${m}\!\times\!10^{{{int(e)}}}$"

fracs = [(t + 8.2) / 7.4 for t in (-1, -2, -3, -4, -5)]
ticks_a = [-3.3 + 1.9 * f for f in fracs]
labels_a = [_sci(10.0**t) for t in ticks_a]
cba = fig.colorbar(sca, ax=axa, fraction=0.032, pad=0.06, shrink=0.75,
                   ticks=ticks_a)
cba.ax.set_yticklabels(labels_a)
cba.set_label(r"density $\rho$", fontsize=11)
cba.ax.tick_params(labelsize=9)

# (b) SCGS pruned source cloud; marker area ~ weight (log spread visible)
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
    vmin=-8.2, vmax=-0.8, depthshade=True,
)
axb.set(xlim=(-1.6, 1.6), ylim=(-2.05, 1.55), zlim=(-1.1, 1.1))
axb.set_box_aspect((3.2, 3.6, 2.2))
axb.set_xlabel("X", fontsize=12, labelpad=4)
axb.set_ylabel("Y", fontsize=12, labelpad=4)
axb.set_zlabel("Z", fontsize=12, labelpad=2)
axb.tick_params(labelsize=9, pad=1)
axb.set_title(
    "(b) SCGS: scatter source cloud\n"
    + r"$K{=}185$ sources (weight $w$)",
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
