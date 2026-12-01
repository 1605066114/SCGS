#
# Prepare head_512 Gaussian dataset:
#   Input  (proj):    projwithscatter/*.raw
#   Label  (scatter): compton1 + multi + rayleigh (summed)
#   Geometry:         fdk3.in
#   Angles:           600.txt
#   Flat field:       I0.raw
#
import os
import os.path as osp
import numpy as np
import json
from tqdm import tqdm

SOURCE_DIR = r"F:\pythonsource\R2Gaussianfordoubao\r2_gaussian-main\data\head_512"
OUTPUT_DIR = osp.join(SOURCE_DIR, "0_head")

# ---- Geometry (from fdk3.in) ----
SID = 1300.0
SAD = 700.0
DET_PIXELS = [512, 512]          # NI_XY, NI_Z
DET_PIXSIZE = [0.847, 0.847]     # PIXSIZE_XY, PIXSIZE_Z [mm]
NUM_VOXELS = [256, 256, 256]     # NP_XY, NP_XY, NP_Z
VOXEL_SIZE = [1.0, 1.0, 1.0]     # VOXSIZE_XY, VOXSIZE_Z [mm]
TOTAL_PROJ = 600

# Train / test split
NUM_TRAIN = 500
NUM_TEST = 100

PROJ_SHAPE = (DET_PIXELS[1], DET_PIXELS[0])  # (H, W) = (Z, XY)


def load_raw(path, shape=PROJ_SHAPE):
    return np.fromfile(path, dtype=np.float32).reshape(shape)


def load_scatter_sum(idx):
    """Sum compton1 + multi + rayleigh at projection index."""
    fname = f"head.dat_{idx:04d}.raw"
    c = load_raw(osp.join(SOURCE_DIR, "compton1", fname))
    m = load_raw(osp.join(SOURCE_DIR, "multi",    fname))
    r = load_raw(osp.join(SOURCE_DIR, "rayleigh", fname))
    return c + m + r


def main():
    print("=" * 60)
    print("Preparing head_512 scatter-label dataset")
    print(f"  Input : projwithscatter/")
    print(f"  Label : compton1 + multi + rayleigh")
    print(f"  Out   : {OUTPUT_DIR}")
    print("=" * 60)

    proj_train_dir    = osp.join(OUTPUT_DIR, "proj_train")
    proj_test_dir     = osp.join(OUTPUT_DIR, "proj_test")
    scatter_train_dir = osp.join(OUTPUT_DIR, "scatter_train")
    scatter_test_dir  = osp.join(OUTPUT_DIR, "scatter_test")
    for d in (proj_train_dir, proj_test_dir, scatter_train_dir, scatter_test_dir):
        os.makedirs(d, exist_ok=True)

    # Angles (deg -> rad)
    angles_deg = np.loadtxt(osp.join(SOURCE_DIR, "600.txt"))
    assert len(angles_deg) == TOTAL_PROJ, f"Expected {TOTAL_PROJ} angles, got {len(angles_deg)}"
    angles_rad = np.deg2rad(angles_deg)
    print(f"Angles: {len(angles_rad)}, {angles_deg.min():.2f}~{angles_deg.max():.2f} deg")

    # Flat field
    I0 = load_raw(osp.join(SOURCE_DIR, "I0.raw"))
    np.save(osp.join(OUTPUT_DIR, "I0.npy"), I0.astype(np.float32))
    print(f"I0: shape={I0.shape}, min={I0.min():.4f}, max={I0.max():.4f}")

    # Train/test split: every 6th index -> test (100), rest -> train (500)
    test_indices  = list(range(0, TOTAL_PROJ, TOTAL_PROJ // NUM_TEST))[:NUM_TEST]
    train_indices = [i for i in range(TOTAL_PROJ) if i not in set(test_indices)][:NUM_TRAIN]
    print(f"Train: {len(train_indices)}  |  Test: {len(test_indices)}")

    def process_split(indices, split_name, proj_out_dir, scatter_out_dir):
        meta_proj, meta_scatter = [], []
        print(f"\n[{split_name}]")
        for idx, orig_idx in enumerate(tqdm(indices)):
            fname = f"head.dat_{orig_idx:04d}.raw"

            # Input: with-scatter projection
            proj = load_raw(osp.join(SOURCE_DIR, "projwithscatter", fname))
            proj_dst = osp.join(proj_out_dir, f"proj_{split_name}_{idx:04d}.npy")
            np.save(proj_dst, proj.astype(np.float32))

            # Label: summed scatter
            scat = load_scatter_sum(orig_idx)
            scat_dst = osp.join(scatter_out_dir, f"scatter_{split_name}_{idx:04d}.npy")
            np.save(scat_dst, scat.astype(np.float32))

            angle = float(angles_rad[orig_idx])
            meta_proj.append({
                "file_path": f"proj_{split_name}/proj_{split_name}_{idx:04d}.npy",
                "scatter_label_path": f"scatter_{split_name}/scatter_{split_name}_{idx:04d}.npy",
                "angle": angle,
                "original_index": int(orig_idx),
            })
            meta_scatter.append({
                "file_path": f"scatter_{split_name}/scatter_{split_name}_{idx:04d}.npy",
                "angle": angle,
                "original_index": int(orig_idx),
                "components": ["compton1", "multi", "rayleigh"],
            })
        return meta_proj, meta_scatter

    proj_train_meta, scatter_train_meta = process_split(train_indices, "train",
                                                        proj_train_dir, scatter_train_dir)
    proj_test_meta,  scatter_test_meta  = process_split(test_indices,  "test",
                                                        proj_test_dir,  scatter_test_dir)

    meta = {
        "vol": "vol_gt.npy",
        "domain": "intensity",
        "note": "Projections in intensity domain (not -log). Scatter labels are the sum of compton1+multi+rayleigh.",
        "scanner": {
            "mode": "cone",
            "filter": None,
            "SID": SID,
            "SAD": SAD,
            "DSD": SID,
            "DSO": SAD,
            "nDetector": DET_PIXELS,
            "dDetector": DET_PIXSIZE,
            "sDetector": [DET_PIXELS[0] * DET_PIXSIZE[0], DET_PIXELS[1] * DET_PIXSIZE[1]],
            "nVoxel": NUM_VOXELS,
            "dVoxel": VOXEL_SIZE,
            "sVoxel": [NUM_VOXELS[0] * VOXEL_SIZE[0],
                       NUM_VOXELS[1] * VOXEL_SIZE[1],
                       NUM_VOXELS[2] * VOXEL_SIZE[2]],
            "offOrigin": [0.0, 0.0, 0.0],
            "offDetector": [0.0, 0.0],
            "accuracy": 0.5,
            "totalAngle": float(angles_deg.max() - angles_deg.min() + (angles_deg[1] - angles_deg[0])),
            "startAngle": float(angles_deg.min()),
            "noise": True,
        },
        "bbox": [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
        "init": {
            "init_type": "basic",
            "recon_method": "fdk",
            "n_points": 10000,
            "density_thresh": 0.05,
            "grad_thresh": 1.0,
            "density_rescale": 0.15,
        },
        "I0": {
            "file": "I0.npy",
            "mean": float(I0.mean()),
            "min": float(I0.min()),
            "max": float(I0.max()),
            "description": "flat-field (unattenuated beam), H x W float32",
        },
        "scatter_label": {
            "components": ["compton1", "multi", "rayleigh"],
            "operation": "sum",
            "description": "Per-pixel scatter ground truth = compton1 + multi + rayleigh",
        },
        "proj_train": proj_train_meta,
        "proj_test": proj_test_meta,
        "scatter_train": scatter_train_meta,
        "scatter_test": scatter_test_meta,
    }

    with open(osp.join(OUTPUT_DIR, "meta_data.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 60)
    print("Done.")
    print(f"  {OUTPUT_DIR}")
    print(f"    ├── meta_data.json")
    print(f"    ├── I0.npy")
    print(f"    ├── proj_train/    ({len(train_indices)})")
    print(f"    ├── proj_test/     ({len(test_indices)})")
    print(f"    ├── scatter_train/ ({len(train_indices)})")
    print(f"    └── scatter_test/  ({len(test_indices)})")


if __name__ == "__main__":
    main()
