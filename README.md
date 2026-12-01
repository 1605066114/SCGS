# SCGS: Modeling X-ray Scatter Fields with Gaussian Splatting

SCGS represents the CBCT scatter field with a compact set of learnable virtual
point sources. Each source has five scalar parameters (3D position, weight,
angular width). A geometry-only renderer computes the scatter image of any view
directly from scanner geometry, without any image input. The sources are fitted
to Monte Carlo scatter labels and periodically pruned by weight; at inference
the rendered scatter is subtracted from the measured projections before FDK
reconstruction.

## Repository layout

```
scgs/                     Core Python package
  model.py                SCGS model (5 scalars per source)
  initialize.py           Random initialization in the reconstruction volume
  render.py               Unimodal angular-kernel rendering
  geometry.py             Detector-pixel and scattering-angle geometry helpers
  arguments.py            CLI parameter groups
  dataset/                Camera/scene loading
  utils/                  Training, metric and I/O utilities
scripts/
  train.py                Training with periodic score-based pruning
  visualize_cloud.py      Trained source-cloud visualization
  reconstruct.py          FDK reconstruction from corrected projections
  plot_pointcloud.py      Fig.8-style head point-cloud figure
  plot_pointcloud_pelvis.py
  prepare_dataset.py      Projection-to-dataset conversion
  prepare_scatter_label.py
configs/
  head.yaml               Head-phantom training configuration
  pelvis.yaml             Clinical-pelvis training configuration
```

## Installation

Requires Python 3.10+ and CUDA-capable PyTorch.

```bash
pip install -r requirements.txt
```

## Data preparation

Convert raw CBCT projections into the SCGS dataset format and prepare the
Monte Carlo scatter labels:

```bash
python scripts/prepare_dataset.py
python scripts/prepare_scatter_label.py
```

## Training

```bash
# Head phantom (100 training views)
python scripts/train.py --config configs/head.yaml

# Clinical pelvis (50 training views)
python scripts/train.py --config configs/pelvis.yaml
```

Each run starts from 1000 sources and applies periodic score-based pruning
(starting at 20,000 iterations, every 4,000 iterations, removing the weakest
10% by weight, with a floor of 20 sources). Training runs for 100,000 iterations
with periodic evaluation and early stopping on the global test PSNR; the best
checkpoint is saved under `output/<name>/point_cloud/BEST_scatter_gaussians.pkl`.

## Reconstruction and visualization

```bash
python scripts/reconstruct.py
python scripts/visualize_cloud.py
python scripts/plot_pointcloud.py
python scripts/plot_pointcloud_pelvis.py
```

## Citation

If you use SCGS in your research, please cite our paper.

## License

This project is released under the MIT License.
