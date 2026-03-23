# 3D VisionMamba-3 Repository

This repository packages a **3D VisionMamba-3 regression backbone** for volumetric medical imaging tasks such as:

- brain age prediction
- quantitative biomarker regression
- disease severity scoring from 3D MRI or CT

It bundles the **Mamba-3 source tree** under `third_party/mamba-main` so the project is self-contained.

## What is included

- `models/vision_mamba3d.py`  
  A hierarchical 3D VisionMamba-3 model with a scalar regression head.
- `demos/demo_brainage_regression_3d.py`  
  A runnable synthetic brain-age-style regression demo.
- `third_party/mamba-main/`  
  Bundled Mamba-3 dependency source tree.
- `references/upstream_vision_mamba/`  
  Selected 2D vision-Mamba-style reference files from the uploaded repository.

## Repository structure

```text
VisionMamba3D_Repo/
├── models/
│   ├── __init__.py
│   └── vision_mamba3d.py
├── demos/
│   └── demo_brainage_regression_3d.py
├── third_party/
│   └── mamba-main/
├── references/
│   └── upstream_vision_mamba/
└── README.md
```

## Model summary

The model is a **hierarchical 3D encoder**:

1. patch embedding with `Conv3d`
2. multiple stages of 3D Mamba-3 token mixing
3. progressive downsampling
4. global average pooling
5. regression head

This design is appropriate when the output is **global** rather than dense, for example:

- predicted brain age
- disease burden score
- cognitive score regression
- treatment response estimation

## Installation notes

The model file automatically adds the bundled `third_party/mamba-main` folder to `sys.path`.

You still need a working environment for Mamba-3 runtime dependencies. In practice, that usually means:

- Python 3.10+
- PyTorch
- CUDA-capable GPU
- Triton
- `einops`
- `numpy`

If you want to install the bundled Mamba source explicitly, use:

```bash
cd third_party/mamba-main
pip install -e .
```

## Quick start

From the repository root:

```bash
python demos/demo_brainage_regression_3d.py --device cuda --epochs 1
```

## Minimal model usage

```python
from models.vision_mamba3d import VisionMamba3DRegressor, VisionMamba3DConfig
import torch

cfg = VisionMamba3DConfig(
    in_channels=1,
    out_channels=1,
    patch_size=4,
    dims=(64, 128, 256, 384),
    depths=(1, 1, 2, 2),
    d_state=64,
    expand=2,
    headdim=32,
    chunk_size=64,
)

model = VisionMamba3DRegressor(cfg)
x = torch.randn(2, 1, 96, 96, 96)
y = model(x)
print(y.shape)
```

## Adapting to a real BrainAGE pipeline

To move from the demo to a real dataset:

1. Replace the synthetic dataset in `demos/demo_brainage_regression_3d.py` with your MRI loader.
2. Standardize input volumes and align them in a common anatomical space.
3. Start with single-channel T1 MRI and a scalar age target.
4. Add evaluation metrics such as MAE, Pearson correlation, and age-bias correction.
5. Extend the head to multi-task outputs if needed, such as age plus cognitive score.

## Upstream references

See:

- `third_party/mamba-main/README.md`
- `references/upstream_vision_mamba/README.md`
