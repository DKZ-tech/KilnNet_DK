# KilnNet

**A control-volume-conservation graph neural network surrogate for transient CFD flow and temperature fields in an industrial rotary kiln.**

KilnNet is built on [MeshGraphNets](https://arxiv.org/abs/2010.03409) (Pfaff et al., ICLR 2021) and targets autoregressive, transient prediction of the velocity and temperature fields on the central cross-section (`plane-zx`) of an industrial rotary kiln, as a surrogate for a 3D CFD solve. Single-step inference is about 23.9 ms end-to-end (graph construction + forward pass + time integration, Tesla V100), versus roughly 217.6 s per physical time step for the reference 3D Fluent solve — an approximate 9,100x per-step speed-up under the specific benchmark described in the paper (Methods/Results); see the manuscript for the exact scope of that comparison.

> This is a research-code release accompanying a journal submission. It is a derivative of [echowve/meshGraphNets_pytorch](https://github.com/echowve/meshGraphNets_pytorch), adapted for the rotary-kiln use case — this repository's git history is in fact forked directly from that project (see "Acknowledgements and code provenance" below). This code is publicly available on GitHub under the Apache License, Version 2.0 (matching the upstream project's own license), and the companion dataset will be made publicly available on Zenodo under CC BY 4.0 (both authorized for public release by the author, who generated and owns the underlying CFD simulation) — see "Data" and "Citation and license" below.

---

## What this repository is, and isn't

This repository contains the **code** used to produce the paper's results: the model, the physics-constraint operators (A1–A6), the multi-step pushforward training objective (A7), the training/evaluation/rollout scripts, the statistical-analysis and figure-generation code, and the HPC submission scripts (as SLURM templates, with the original account/email/absolute-path information removed — see `REPRODUCIBILITY.md`).

It does **not** contain the training data, the full set of trained checkpoints, or the original 3D Fluent simulation. Those live in a separate, citable data archive (Zenodo); see "Data" below. Of the paper's 161 training runs (49 for A0–A6, 91 for A7's Phase A/B, 21 for the A7+constraint combination experiments), only **one surviving checkpoint** (`B5l_s42`, A7's k=8/batch=1/last_only reference configuration) is included in the data archive — the rest were not retained during the compute campaign. `REPRODUCIBILITY.md` documents exactly what that means for what a third party can and cannot directly reproduce without retraining.

---

## Data

Training requires the paper's dataset, which is **not** bundled with this code repository. The author (Dongkuan Zhang), who personally generated and owns the underlying industrial rotary-kiln CFD simulation, has authorized public release of the processed 2D dataset, and it is publicly downloadable from a companion Zenodo archive under a CC BY 4.0 license: [10.5281/zenodo.24864994](https://doi.org/10.5281/zenodo.24864994). Once downloaded, place it at `data/datapkls/{train,valid,test}.h5`, or point `--dataset` at wherever you extracted it.

| Item | Value |
|---|---|
| Frames | 517 (310 train / 103 valid / 104 test, time-ordered, no shuffling) |
| Nodes | 5,066 |
| Edges | 22,616 (directed) |
| Fields | `pos`, `edge_index`, `node_type`, `pressure`, `temperature`, `velocity` |
| Model I/O | 12-dim input (velocity (2) + temperature (1) + node_type one-hot (9)); 3-dim output (velocity (2) + temperature (1)). `pressure` is stored in the data but is not a model input/output. |

Mesh topology and boundary-condition flags are not separate files — they are the `pos`/`edge_index`/`node_type` fields inside the `.h5` files themselves.

---

## Installation

See `ENVIRONMENT.md` for exact install commands (GPU and CPU-only), and for which versions are confirmed from the actual HPC training run versus which are unverified best-effort ranges. In short:

```bash
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121   # or .../cpu for CPU-only
pip install torch-geometric==2.4.0
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.1.2+cu121.html  # match your torch+CUDA build
pip install -r requirements.txt
```

A conda/mamba `environment.yml` is also provided. `torch_scatter` is required (directly imported by `model/blocks.py` and `utils/physics.py`); it is not listed in `requirements.txt` directly because its correct wheel depends on your torch/CUDA build — see `ENVIRONMENT.md` for why `torch-sparse`, `torch-cluster`, and `pyg-lib` are not needed here.

---

## Quick start

```bash
# 1. Install dependencies (see above)

# 2. Train (reads data/datapkls by default; see --help for all options)
python train_kiln_full.py --dataset data/datapkls --epochs 600 --batch 8

# 3. Train with a physics-informed constraint (A1-style strong-form example)
python train_kiln_full.py --dataset data/datapkls --physics --phys_form pointwise

# 4. Train with multi-step pushforward (A7 reference configuration: k=8, batch=1, last_only)
python train_kiln_full.py --dataset data/datapkls --batch 1 --train_rollout_k 8 --pushforward_mode last_only

# 5. Autoregressive rollout evaluation against a checkpoint
python rollout_kiln.py --ckpt <path-to-checkpoint>.pth --dataset data/datapkls

# 6. Visualize a rollout (temperature field by default)
python tools/render_kiln.py
```

**All seven A0–A6 ablation configurations, 7 seeds each**: `python run_ablation.py --preset formal --dataset data/datapkls` (a smaller `--preset dev` is available for a local smoke test).

**HPC / SLURM**: see `hpc/*.sbatch`. These are the actual templates used to launch the paper's training runs, with the original account email and absolute paths removed (replaced by `<HPC_USER>`, `$KILNNET_ROOT`, `$KILNNET_DATA_ROOT` placeholders, and a blank `--mail-user=` to fill in yourself). `hpc/env.sh` / `hpc/setup_env.sh` / `hpc/check_data.sh` set up and sanity-check the environment on a SLURM cluster using micromamba.

---

## The seven single-frame configurations (A0–A6) and multi-step pushforward (A7)

| Config | What it adds relative to A0 | Where it lives |
|---|---|---|
| A0 | Data-only baseline | `train_kiln_full.py` default |
| A1 | Pointwise strong-form physics residual | `--physics --phys_form pointwise` |
| A2 | Huber robust reduction of the residual | `--physics --robust huber` |
| A3 | Control-volume (finite-volume) conservation form | `--physics --phys_form integral` |
| A4 | Source-term supervision | `--source_term --src_sup <weight>` |
| A5 | Source-term consistency coupling | `--source_term --src_cons <weight>` |
| A6 | AB2-inspired second-order time integration | `--integrator ab2 --ab2_target centered` |
| A7 | Multi-step pushforward training | `--train_rollout_k <k> --pushforward_mode {detach_all,last_only}` |

A7's naming in `hpc/b_series_v2.sbatch` / `b_series_phaseb.sbatch` / `b_series_combo.sbatch` follows a `B<n><c|d|l>` convention (`c`=single-step control, `d`=detach_all, `l`=last_only) and a `C-A<n>` convention for A7 combined with A1/A3/A5's constraint term. The exact `(k, batch size)` behind every one of these tags, and the evidence that confirms the mapping, is in the data archive's `B_SERIES_CONFIG_MAP.md` (condensed from the authors' internal recovery audit) — the short version is in the table below:

| Tag | k | batch | loss placement |
|---|---|---|---|
| B3c / B3d / B3l | 2 | 4 | control / detach_all / last_only |
| B4c / B4d / B4l | 4 | 2 | control / detach_all / last_only |
| B5c / B5d / B5l | 8 | 1 | control / detach_all / last_only |
| B6l | 3 | 4 | last_only |
| B7l | 6 | 2 | last_only |
| B8l | 16 | 1 | last_only |
| B9l | 8 | 2 | last_only |
| C-A1 / C-A3 / C-A5 | 8 | 1 | last_only, plus A1 / A3 / A5's constraint term |

`B5l` (k=8, batch=1, last_only) is the paper's A7 reference configuration; `B5l_s42` is the one checkpoint from this entire sweep that survives (see Data / `REPRODUCIBILITY.md`).

---

## Script navigation

### Main entry points (repository root)

| Script | Purpose |
|---|---|
| `train_kiln_full.py` | Main training entry point (single-step and A7 multi-step pushforward, all A1–A6 physics-constraint flags) |
| `evaluate_kiln.py` | Unified evaluation (single-step / autoregressive rollout / conservation residual ratio / source-term R²) |
| `rollout_kiln.py` | Autoregressive rollout (prediction vs. ground truth) |
| `run_ablation.py` | Orchestrates the seven A0–A6 configurations across seeds (`--preset formal`/`dev`) |
| `intervene_gradient.py` | Spatial-damping intervention experiment (Figure 5) |
| `bad_node_precheck.py` | Bad-node vs. good-node rollout-error decomposition |
| `oracle_source_rollout.py` | Oracle source-term rollout control |
| `diagnose_smoothness.py` | High-frequency-roughness diagnostic (Supplementary Note N6) |
| `benchmark_speed.py` | Inference-speed benchmark underlying the paper's computational-efficiency figure |

### `tools/` (aggregation, diagnostics, figure data)

Statistical aggregation (`aggregate_b_series_v2.py`, `aggregate_intervention.py`, `aggregate_precheck.py`), physics/source-term diagnostics (`diagnose_physics.py`, `diagnose_source_term.py`, `probe_source_learnability.py`, `identify_bad_nodes.py`, `spatial_coherence.py`, `spectral_ab2.py`, `predictive_horizon.py`, `validate_conservation.py`), and rendering (`render_kiln.py`, `render_vector_kiln.py`, `render_ablation_compare.py`, `render_a0_vs_a7_compare.py`). `make_paper_figures.py` and `make_method_paper_figures.py` are the top-level entry points for the two figure sets below.

### `figures/code/` (manuscript figure generation)

Individual, independently runnable scripts for the main-manuscript figures (`Fig1_architecture.py`, `Fig3_source_term.py`, `Fig4_diagnostics.py`, `Fig5_ablation.py`, `Fig6_rollout_curves.py`, `Fig7_prediction_vs_truth.py`, `Fig8_gradient_diagnosis.py`, `Fig9_gradient_field.py`, `Fig09_residual_comparison_v2.py`, `Fig10_computational_efficiency.py`, `Fig10_intervention.py`, `FigB1_badnode_precheck.py`, `FigB2_growth_law.py`, `FigB3_training_dynamics.py`) plus shared helpers (`_common.py`). `Fig09_residual_comparison_v2.py` is the authoritative, current script behind the manuscript's Table 7 / Figure 9 control-volume-vs-pointwise residual comparison (see "A note on a retracted number," below); an older, superseded script for the same comparison was intentionally not included in this release.

**Known gap, now verified against the current `manuscript_en.md` (2026-12-05) — most scripts' on-disk numbers do NOT match the final figure numbers.** The manuscript was renumbered at least once during revision; most scripts still carry the old number in their filename and docstring. Verified correspondence, by matching each script's documented content against the image each manuscript figure actually embeds:

| Manuscript figure | Embedded image | Generating script | Script's own (stale) label |
|---|---|---|---|
| Figure 1 | `Fig01_architecture.png` | `Fig1_architecture.py` | matches (this script also auto-copies its output to the `Fig01_` name) |
| Figure 2 | `Fig02_computational_efficiency.png` | `Fig10_computational_efficiency.py` | mismatch — script calls itself "图 10" |
| Figure 3 | `Fig04_rollout_curves.png` | `Fig6_rollout_curves.py` | mismatch — script calls itself "图 6" |
| Figure 4 | `Fig05_gradient_diagnosis.png` | `Fig8_gradient_diagnosis.py` | mismatch — script calls itself "图 8" |
| Figure 5 | `Fig06_intervention.png` | `Fig10_intervention.py` | mismatch — script calls itself "图 10" (a different script from Figure 2's, also stale) |
| Figure 6 | `Fig07_gradient_field.png` | `Fig9_gradient_field.py` | mismatch — script calls itself "图 9" |
| Figure 7 | `FigM6_phaseAB_combined.png` | `make_method_paper_figures.py` (M-series) | matches |
| Figure 8 | `FigM7_final_combined.png` | `make_method_paper_figures.py` (M-series) | matches |
| Figure 9 | `Fig09_pointwise_vs_conservation.png` | `Fig09_residual_comparison_v2.py` | matches |
| Figure 10 | `Fig10_source_term.png` | `Fig3_source_term.py` | mismatch — script calls itself "图 3" |

`Fig4_diagnostics.py` ("pointwise strong-form constraint failure modes") and `Fig5_ablation.py` ("seven-way ablation metrics") and `Fig7_prediction_vs_truth.py` ("temperature field truth/prediction/error") do not correspond to any of the 10 current main-text figures by content — they may be folded as sub-panels into `FigM6`/`FigM7`'s composite images, or may be figures from an earlier draft that are no longer used. This was not resolved further in this release pass; treat these three scripts' output as unplaced relative to the current manuscript rather than assuming they are unused. Each script is independently runnable and documents its own (possibly stale) output filename in its docstring — use the table above, not the filename, to find the script behind a specific manuscript figure number.

### `tests/`

`test_physics.py`, `test_conservation.py`, `test_source_term.py`, `test_integrator.py` — unit tests for the physics-constraint operators, the control-volume conservation form, the source-term module, and the time-integration schemes.

### `starter_code/` (CFD export → training-data pipeline)

`01_inspect_export.py` through `10_verify_pipeline.py` convert a Fluent EnSight export into the `.h5` format consumed by the training scripts, with validation at each stage. `config.example.yaml` documents the configuration schema (cross-section origin/axis/normal in the Fluent global coordinate system); copy it to `config.yaml` and fill in your own export's paths and geometry before running the pipeline.

### Library code

```
model/       Encoder-Processor-Decoder GNN backbone
utils/       physics.py / conservation.py / source_term.py / integrator.py / robust.py / normalization.py / noise.py
dataset/     kiln.py dataset loader
hpc/         SLURM submission templates (sanitized, see REPRODUCIBILITY.md)
```

---

## A note on a retracted number: control-volume vs. pointwise residual

An earlier internal draft of this project reported that reformulating the physics residual from a pointwise strong form into a control-volume (finite-volume) flux-integral form reduced the residual on the reference CFD field by very large factors (quoted at various points as roughly 490x–7753x, depending on sampling). **That result does not hold** under a fair, unit-consistent comparison on the same node subset, and the current manuscript reports the corrected finding:

| Statistic | Pointwise strong form | Area-normalized control-volume form |
|---|---|---|
| Mean (s⁻¹) | 6.44 | 9.78 |
| Median (s⁻¹) | 1.46 | 1.84 |
| Share from top 5% of nodes | 94.3% | 96.0% |

On the 2,213 interior nodes that have a valid dual-cell control volume under this mesh's construction (20 frames sampled uniformly from the reference CFD field), the control-volume residual's mean and median are **higher**, not lower, than the pointwise residual's, and its error concentration is essentially unchanged. The corrected comparison is produced by `figures/code/Fig09_residual_comparison_v2.py` and its underlying statistics are archived alongside the data (see Zenodo archive, `figures_source_data/Fig09_residual_comparison_v2_stats.json`). **Do not cite the old 490x/508x/7753x/3389x-style numbers** — they are retracted. See the manuscript's Section 4.3 ("Two formal attempts at addressing the limitations above") for the full discussion, including why this negative operator-level result does not by itself generalize to other control-volume constructions.

---

## Acknowledgements and code provenance

This project extends [echowve/meshGraphNets_pytorch](https://github.com/echowve/meshGraphNets_pytorch), a PyTorch implementation of MeshGraphNets (Pfaff et al., ICLR 2021). This repository's own git history was forked directly from that project at its commit `a65b6097...` ("Update fpc.py", 2022-09-21) — confirmed by exact commit-hash match against the live upstream repository. `model/blocks.py`, `model/model.py`, and `model/simulator.py` are upstream-derived files modified for KilnNet (each carries a short header noting this); `model/__init__.py`, `utils/__init__.py`, `utils/noise.py`, `utils/normalization.py`, and `dataset/fpc.py` are unmodified copies of the upstream implementation. Everything else — the A1-A6 physics-constraint modules, the A7 pushforward/B-series training framework, the kiln-specific dataset loader, and the evaluation/statistics/figure pipeline — is original work for this project. See `NOTICE` for the full, file-by-file breakdown.

## Citation and license

This code is released under the Apache License, Version 2.0 (`LICENSE`), matching the license of the upstream project it derives from (see "Acknowledgements and code provenance" above). See `NOTICE` for the required attribution to the upstream project and a summary of this project's own contributions. If you use it, please cite the accompanying paper (citation details to be added by the author on publication).

The companion dataset is released separately under CC BY 4.0 via Zenodo (see "Data" above and the dataset's own `LICENSE`); it is not covered by this Apache-2.0 code license. The one included model checkpoint (`checkpoint/B5l_s42_best.pth`, via the Zenodo archive) has its own explicit license statement — see the companion dataset's `README_DATA.md`, "License and provenance" section — rather than inheriting either license automatically.

## Reproducibility

See `REPRODUCIBILITY.md` (in the top-level release bundle, alongside this `github_code/` directory and the companion `zenodo_data/`) for a precise statement of what is and is not reproducible from the released materials without retraining, what confirms the one surviving checkpoint, and the resolution of a 7-seed standard-deviation discrepancy between this repository's aggregation scripts and an ad hoc recomputation.
