# Environment

This document separates what is **confirmed** about the historical training
environment (with its evidence) from what is only a reasonable, unverified
guess, and gives install commands for reproducing it.

## Confirmed historical training/benchmark environment

| Package | Version | Evidence |
|---|---|---|
| Python | 3.10 | `hpc/setup_env.sh` (`micromamba create -n kiln -c conda-forge python=3.10 pip`), `hpc/README.md` |
| torch | 2.1.2+cu121 | `hpc/setup_env.sh`; independently confirmed by a value recorded at benchmark run time in the companion Zenodo archive, `diagnostic_experiments/benchmark/speed_v100_A5_s42_cuda.json` (`"torch": "2.1.2+cu121"`) |
| torch_geometric (PyG) | 2.4.0 | same two sources, including the same benchmark JSON (`"torch_geometric": "2.4.0"`) |
| CUDA | 12.1 | `hpc/setup_env.sh` (wheel index `torch-2.1.2+cu121`); benchmark JSON (`"cuda": "12.1"`) |
| cuDNN | 8902 | benchmark JSON (`"cudnn": 8902`) — informational only, not separately installed |
| GPU used for training/benchmarking | Tesla V100-SXM2-16GB | `hpc/README.md`, benchmark JSON |
| numpy | pinned `<2.0`; historical value 1.26.4 | `hpc/setup_env.sh` (`"numpy<2.0"`), `hpc/README.md` ("torch/PyG | torch 2.1.2+cu121 / PyG 2.4.0 / numpy 1.26.4") |

No other dependency version is independently confirmed by a run-time record.
Everything below this line is either inherited unpinned from the upstream
project or installed without a version pin in `hpc/setup_env.sh`.

## UNVERIFIED (reasonable compatible ranges, not historical facts)

| Package | requirements.txt pin | Status |
|---|---|---|
| h5py | `==3.6.0` | Inherited from the upstream `echowve/meshGraphNets_pytorch` `requirements.txt` unchanged; never independently re-verified against the actual HPC run. A compatible range is `h5py>=3.6,<4`. |
| matplotlib | unpinned | `hpc/setup_env.sh` installs this without a version pin. Any recent 3.x release is expected to work; used only for figure generation, not training/inference numerics. |
| opencv-python-headless | unpinned | Same as above. |
| Pillow | unpinned | Same as above. |
| scipy | `>=1.7` | Lower bound inherited from the pre-existing `requirements.txt`; exact historical value not recorded anywhere found. |
| tqdm | unpinned | Cosmetic progress-bar dependency only; version is not expected to matter. |

Do **not** read the table above as "the historical experiment environment" —
only the first table is substantiated by a real record. This second table is
a best-effort compatible range for reproducing results, not a historical fact.

## This repository's own CPU test environment (for this release-prep pass only)

A lightweight CPU-only smoke test of parts of this pipeline (checkpoint
loading, forward pass — see `PUBLIC_RELEASE_FINAL_AUDIT.md` at the repo root
for exact results) was run in an environment with `torch==2.15.0+cpu`
(`torch.cuda.is_available()` → `False`), which is **not** the historical
training environment above and is far newer than it. This is disclosed for
transparency about how those specific smoke tests were run; it is not a
recommended or verified environment for training, and GPU-dependent behavior
could not be tested in it at all.

## Install commands

### GPU (CUDA 12.1), matching the historical environment exactly

```bash
# 1. Python 3.10 environment (conda/mamba/micromamba; venv works too if you
#    already have a Python 3.10 interpreter).
conda create -n kiln python=3.10 pip -y
conda activate kiln

# 2. PyTorch 2.1.2 for CUDA 12.1, from PyTorch's own official install channel.
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121

# 3. PyTorch Geometric itself.
pip install torch-geometric==2.4.0

# 4. PyG's compiled companion package this code actually imports
#    (torch_scatter — see "Which PyG companion packages are needed" below),
#    from PyG's own per-build wheel index. The URL must match your torch+CUDA
#    combination exactly (here: torch 2.1.2, CUDA 12.1).
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.1.2+cu121.html

# 5. Remaining dependencies.
pip install -r requirements.txt
```

### CPU-only

```bash
conda create -n kiln python=3.10 pip -y
conda activate kiln

pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric==2.4.0
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.1.2+cpu.html
pip install -r requirements.txt
```

These commands follow the install-matrix pattern that PyTorch
(`download.pytorch.org/whl/<cuda-or-cpu>`) and PyTorch Geometric
(`data.pyg.org/whl/torch-<version>+<cuda-or-cpu>.html`) have documented for
this torch/PyG generation, and mirror what `hpc/setup_env.sh` actually ran on
the training cluster (via `pip` inside a `micromamba`-provisioned Python
3.10, rather than `conda`/`pip --index-url` directly — functionally
equivalent). **If you are installing this far in the future and these exact
URLs or flags have changed on PyTorch's / PyG's side, consult their current
official install-matrix pages rather than trusting this snippet verbatim** —
this was not re-verified against a live network install in this pass, only
cross-checked against what the training cluster's own setup script used.

## Which PyG companion packages are needed

`torch_scatter` is directly imported in this codebase:
- `model/blocks.py`: `from torch_scatter import scatter_add`
- `utils/physics.py`: also imports from `torch_scatter`

`torch-sparse` is installed by `hpc/setup_env.sh` alongside `torch-scatter`,
but a search of this codebase found no direct `import torch_sparse` anywhere
— PyTorch Geometric itself may use it internally for some operations, which
would explain why the training environment installed it defensively even
without a direct import here. `torch-cluster` and `pyg-lib` are not installed
by `hpc/setup_env.sh` and are not imported anywhere in this codebase.

**Conclusion:** `torch-scatter` is required. `torch-sparse` is optional but
matches the historical training environment; installing it costs little and
removes any risk from PyG's internal use of it. `torch-cluster` and `pyg-lib`
are not needed.
