#
# Prepare head_512 scatter dataset for SCGS training
# Converts .raw projections to standard SCGS dataset format
#
import os
import os.path as osp
import numpy as np
import json
from tqdm import tqdm
import shutil

# Paths
SOURCE_DIR = r"F:\pythonsource\R2Gaussianfordoubao\r2_gaussian-main\data\head_512"
OUTPUT_DIR = osp.join(SOURCE_DIR, "0_head")

# Geometry parameters (from fdk3.in).
# Physical values in mm; R2Gaussian's readBlenderInfo normalizes to a [-1,1]^3
# scene by scene_scale = 2 / max(sVoxel). head_704 stores meters (sVoxel=0.5),
# so we follow the same convention here: divide mm values by 1000.
_MM = 1.0 / 1000.0
SID = 1300.0 * _MM  # Source-to-detector distance [m]
SAD = 700.0  * _MM  # Source-to-axis distance   [m]
DET_PIXELS = [512, 512]                                    # Number of pixels [v, u]
DET_PIXSIZE = [0.847 * _MM, 0.847 * _MM]                   # Pixel size [m]
VOXEL_SIZE  = [1.0   * _MM, 1.0   * _MM, 1.0   * _MM]      # Voxel size [m]
NUM_VOXELS  = [256, 256, 256]


def load_raw_projection(filepath, shape=(512, 512)):
    """Load raw float32 projection file."""
    proj = np.fromfile(filepath, dtype=np.float32).reshape(shape)
    return proj


def main():
    print("=" * 60)
    print("Preparing head_512 scatter dataset")
    print("=" * 60)

    # Create output directories
    proj_train_dir = osp.join(OUTPUT_DIR, "proj_train")
    proj_test_dir = osp.join(OUTPUT_DIR, "proj_test")
    os.makedirs(proj_train_dir, exist_ok=True)
    os.makedirs(proj_test_dir, exist_ok=True)

    # Load angles
    angles_deg = np.loadtxt(osp.join(SOURCE_DIR, "600.txt"))
    angles_rad = np.deg2rad(angles_deg)
    print(f"Loaded {len(angles_rad)} angles: {angles_rad.min():.3f} ~ {angles_rad.max():.3f} rad")

    # Load I0 (flat field)
    I0 = load_raw_projection(osp.join(SOURCE_DIR, "I0.raw"))
    np.save(osp.join(OUTPUT_DIR, "I0.npy"), I0.astype(np.float32))
    print(f"I0 loaded: {I0.shape}, min={I0.min():.4f}, max={I0.max():.4f}")

    # Split train/test: every 6th projection reserved for test (100 test / 500 train).
    total_proj = 600
    test_indices = list(range(0, total_proj, 6))          # 100 views
    train_indices = [i for i in range(total_proj) if i not in set(test_indices)]  # 500 views

    print(f"\nTrain set: {len(train_indices)} projections")
    print(f"Test set:  {len(test_indices)} projections")

    # Process training projections
    print("\nProcessing training projections...")
    proj_train_meta = []
    for idx, orig_idx in enumerate(tqdm(train_indices)):
        src_path = osp.join(SOURCE_DIR, f"projwithscatter/head.dat_{orig_idx:04d}.raw")
        dst_path = osp.join(proj_train_dir, f"proj_train_{idx:04d}.npy")

        proj = load_raw_projection(src_path)
        # Keep in intensity domain (no -log) for scatter modeling
        np.save(dst_path, proj.astype(np.float32))

        proj_train_meta.append({
            "file_path": f"proj_train/proj_train_{idx:04d}.npy",
            "angle": float(angles_rad[orig_idx]),
            "original_index": orig_idx,
        })

    # Process test projections
    print("\nProcessing test projections...")
    proj_test_meta = []
    for idx, orig_idx in enumerate(tqdm(test_indices)):
        src_path = osp.join(SOURCE_DIR, f"projwithscatter/head.dat_{orig_idx:04d}.raw")
        dst_path = osp.join(proj_test_dir, f"proj_test_{idx:04d}.npy")

        proj = load_raw_projection(src_path)
        np.save(dst_path, proj.astype(np.float32))

        proj_test_meta.append({
            "file_path": f"proj_test/proj_test_{idx:04d}.npy",
            "angle": float(angles_rad[orig_idx]),
            "original_index": orig_idx,
        })

    # Also copy noscatter projections if available
    noscatter_dir = osp.join(SOURCE_DIR, "projnoscatter")
    if osp.exists(noscatter_dir):
        print("\nCopying no-scatter projections (primary)...")
        proj_noscatter_train_dir = osp.join(OUTPUT_DIR, "proj_train_noscatter")
        proj_noscatter_test_dir = osp.join(OUTPUT_DIR, "proj_test_noscatter")
        os.makedirs(proj_noscatter_train_dir, exist_ok=True)
        os.makedirs(proj_noscatter_test_dir, exist_ok=True)

        for idx, orig_idx in enumerate(train_indices):
            src_path = osp.join(noscatter_dir, f"head.dat_{orig_idx:04d}.raw")
            if osp.exists(src_path):
                proj = load_raw_projection(src_path)
                np.save(osp.join(proj_noscatter_train_dir, f"proj_train_{idx:04d}.npy"),
                       proj.astype(np.float32))

        for idx, orig_idx in enumerate(test_indices):
            src_path = osp.join(noscatter_dir, f"head.dat_{orig_idx:04d}.raw")
            if osp.exists(src_path):
                proj = load_raw_projection(src_path)
                np.save(osp.join(proj_noscatter_test_dir, f"proj_test_{idx:04d}.npy"),
                       proj.astype(np.float32))

    # Create meta_data.json
    meta = {
        "vol": "vol_gt.npy",
        "domain": "intensity",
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
            "sVoxel": [NUM_VOXELS[0] * VOXEL_SIZE[0], NUM_VOXELS[1] * VOXEL_SIZE[1], NUM_VOXELS[2] * VOXEL_SIZE[2]],
            "offOrigin": [0.0, 0.0, 0.0],
            "offDetector": [0.0, 0.0],
            "accuracy": 0.5,
            "totalAngle": 360.0,
            "startAngle": 0.0,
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
        "proj_train": proj_train_meta,
        "proj_test": proj_test_meta,
    }

    with open(osp.join(OUTPUT_DIR, "meta_data.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Placeholder vol_gt.npy: readBlenderInfo() unconditionally np.load()s this.
    # Real GT is unknown for real scanner data; a zeros volume lets the loader
    # succeed and makes 3D-PSNR metrics meaningless (as expected). Overwrite
    # with recon_head512_fdk.py output if TIGRE becomes available.
    vol_gt_path = osp.join(OUTPUT_DIR, "vol_gt.npy")
    if not osp.exists(vol_gt_path):
        vol_placeholder = np.zeros(NUM_VOXELS, dtype=np.float32)
        np.save(vol_gt_path, vol_placeholder)
        print(f"Wrote placeholder vol_gt.npy (zeros, shape {tuple(NUM_VOXELS)})")
    else:
        print(f"vol_gt.npy already exists, keeping it.")

    # Also create intensity-domain meta (no -log conversion)
    meta_intensity = meta.copy()
    meta_intensity["domain"] = "intensity"
    meta_intensity["note"] = "Projections are in intensity domain (not -log), suitable for scatter modeling"
    with open(osp.join(OUTPUT_DIR, "meta_data_intensity.json"), "w") as f:
        json.dump(meta_intensity, f, indent=2)

    print("\n" + "=" * 60)
    print("Dataset created successfully!")
    print("=" * 60)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"  ├── meta_data.json")
    print(f"  ├── meta_data_intensity.json")
    print(f"  ├── I0.npy")
    print(f"  ├── proj_train/  ({len(train_indices)} projections)")
    print(f"  └── proj_test/   ({len(test_indices)} projections)")

    if osp.exists(osp.join(SOURCE_DIR, "compton1")):
        print(f"\nAlso found scatter components:")
        print(f"  ├── compton1/  (Compton scatter)")
        print(f"  ├── rayleigh/  (Rayleigh scatter)")
        print(f"  └── multi/     (Multi-energy scatter)")

    print("\nTo train SCGS scatter model:")
    print(f"  python train_ddgs_scatter.py --source_path data/head_512/0_head "
          f"--model_path output/head_512_ddgs_scatter --iterations 30000")


if __name__ == "__main__":
    main()
