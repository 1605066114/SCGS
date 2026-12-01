#
# Reconstruct head_512 volume using TIGRE FDK
# Output: ground truth volume for SCGS initialization
#
import os
import numpy as np
import sys

# Add TIGRE to path
sys.path.append(r"F:\pythonsource\TIGRE\Python")

try:
    import tigre
    from tigre.algorithms import fdk
except ImportError:
    print("TIGRE not found! Please install TIGRE first.")
    print("Get it from: https://github.com/CERN/TIGRE")
    sys.exit(1)

# Data path
DATA_DIR = r"F:\pythonsource\R2Gaussianfordoubao\r2_gaussian-main\data\head_512"
OUTPUT_DIR = os.path.join(DATA_DIR, "0_head")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Geometry parameters from fdk3.in
SID = 1300.0  # Source-to-detector distance [mm]
SAD = 700.0   # Source-to-axis distance [mm]
DSD = SID - SAD  # Detector-to-axis distance

# Detector parameters [x, z] order (horizontal, vertical)
# From fdk3.in: 512 x 512 pixels, 0.847 mm pixel size
nDetector = np.array([512, 512], dtype=np.int32)
dDetector = np.array([0.847, 0.847], dtype=np.float64)

# Volume parameters
nVoxel = np.array([256, 256, 256], dtype=np.int32)
dVoxel = np.array([1.0, 1.0, 1.0], dtype=np.float64)
sVoxel = dVoxel  # size of voxel

# Offsets
offOrigin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
offDetector = np.array([0.0, 0.0], dtype=np.float64)

# Load angles (degrees)
angles_deg = np.loadtxt(os.path.join(DATA_DIR, "600.txt"))
angles = np.deg2rad(angles_deg)
print(f"Loaded {len(angles)} angles: {angles.min():.3f} ~ {angles.max():.3f} rad")

# Setup TIGRE geometry
geo = tigre.geometry(mode="cone", nVoxel=nVoxel)

# Set geometry parameters
geo.DSO = SAD  # Distance Source Origin / Center (SAD)
geo.DSD = SID  # Distance Source Detector
geo.nDetector = nDetector
geo.dDetector = dDetector
geo.sDetector = nDetector.astype(np.float64) * dDetector  # total size of detector
geo.nVoxel = nVoxel
geo.sVoxel = nVoxel * dVoxel  # total size of the volume in mm
geo.dVoxel = dVoxel
geo.offOrigin = offOrigin
geo.offDetector = offDetector

print("\nTIGRE Geometry:")
print(f"  nVoxel: {geo.nVoxel}")
print(f"  sVoxel: {geo.sVoxel} mm")
print(f"  dVoxel: {geo.dVoxel} mm")
print(f"  nDetector: {geo.nDetector}")
print(f"  dDetector: {geo.dDetector} mm")
print(f"  DSO (SAD): {geo.DSO} mm")
print(f"  DSD: {geo.DSD} mm")

# Load projections
print("\nLoading projections...")
num_proj = len(angles)
projections = np.zeros((num_proj, nDetector[1], nDetector[0]), dtype=np.float32)

for i in range(num_proj):
    filepath = os.path.join(DATA_DIR, f"projwithscatter/head.dat_{i:04d}.raw")
    proj = np.fromfile(filepath, dtype=np.float32).reshape(nDetector[1], nDetector[0])
    projections[i] = proj

print(f"Projections shape: {projections.shape}")
print(f"  Intensity range: [{projections.min():.4f}, {projections.max():.4f}]")

# Convert from intensity to attenuation (line integral)
# I = I0 * exp(-∫μdx) -> ∫μdx = -log(I / I0)
print("\nConverting to attenuation domain...")
I0 = np.fromfile(os.path.join(DATA_DIR, "I0.raw"), dtype=np.float32).reshape(nDetector[1], nDetector[0])
print(f"I0 range: [{I0.min():.4f}, {I0.max():.4f}]")

# Normalize and apply -log, avoid log(0)
eps = 1e-6
proj_normalized = np.clip(projections / I0[None, :, :], eps, 1.0 - eps)
proj_attenuation = -np.log(proj_normalized)

print(f"Attenuation range: [{proj_attenuation.min():.4f}, {proj_attenuation.max():.4f}]")

# Run FDK reconstruction
print("\nRunning FDK reconstruction...")
vol_recon = fdk(proj_attenuation, geo, angles)
print(f"Reconstructed volume shape: {vol_recon.shape}")
print(f"  Volume range: [{vol_recon.min():.4f}, {vol_recon.max():.4f}]")

# Save volume
vol_path = os.path.join(OUTPUT_DIR, "vol_gt.npy")
np.save(vol_path, vol_recon.astype(np.float32))
print(f"\nVolume saved to: {vol_path}")

# Also save as raw for viewing
vol_raw_path = os.path.join(OUTPUT_DIR, "vol_gt.raw")
vol_recon.astype(np.float32).tofile(vol_raw_path)
print(f"Volume (raw) saved to: {vol_raw_path}")

# Save some slices for preview
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    slice_mid_x = vol_recon[int(nVoxel[0]//2), :, :].T
    slice_mid_y = vol_recon[:, int(nVoxel[1]//2), :].T
    slice_mid_z = vol_recon[:, :, int(nVoxel[2]//2)].T

    vmin, vmax = np.percentile(vol_recon, [1, 99])

    im = axes[0].imshow(slice_mid_x, cmap='gray', vmin=vmin, vmax=vmax)
    axes[0].set_title('Mid X-slice')
    axes[0].axis('off')
    plt.colorbar(im, ax=axes[0])

    im = axes[1].imshow(slice_mid_y, cmap='gray', vmin=vmin, vmax=vmax)
    axes[1].set_title('Mid Y-slice')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])

    im = axes[2].imshow(slice_mid_z, cmap='gray', vmin=vmin, vmax=vmax)
    axes[2].set_title('Mid Z-slice')
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2])

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "volume_preview.png"), dpi=150)
    print(f"Preview image saved to: {os.path.join(OUTPUT_DIR, 'volume_preview.png')}")
except ImportError:
    print("matplotlib not available, skipping preview")

print("\nDone! Ready for SCGS training.")
