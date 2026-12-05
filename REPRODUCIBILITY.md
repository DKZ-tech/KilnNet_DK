# Reproducibility notes

This file applies to both `github_code/` and `zenodo_data/` in this release bundle. It is a factual statement of what survives from the original compute campaign, what that evidence does and does not establish, and which of the paper's reported numbers a third party can recompute from the released materials alone versus which would require retraining from scratch. It is derived from the authors' own internal Stage 1/Stage 2 audit of the original project tree (file inventory and checkpoint-recovery investigation); only the operative conclusions are repeated here.

## 1. What is not part of this release

The original 3D Fluent simulation of the full rotary kiln (the source of the 2D cross-section used to build `data/datapkls`) is **not included**. It was not found on the machine used to prepare this release, and its current location (if it still exists) was not established. Everything in this release is downstream of the already-exported 2D, 517-frame dataset. `data/cylinder_flow` (the third-party MeshGraphNets benchmark used only during framework validation, unrelated to the kiln) is likewise excluded, as is all industrially-identifying information beyond what the manuscript already discloses.

## 2. Checkpoint survival: what's gone, what's not, and why that's confirmed rather than assumed

Of 175 total training runs in the paper's campaign (the manuscript's Methods §2.6 states the full account as 140 main-comparison runs plus 14 noise-background controls plus the 21 combination runs = 175):

| Run family | Total runs | Checkpoints that survive | Missing |
|---|---|---|---|
| A0–A6 (7 configs × 7 seeds) | 49 | **0** | 49 |
| A7 Phase A (9 configs × 7 seeds, `b_series_v2`) | 63 | **1** (`B5l_s42`) | 62 |
| A7 Phase B (4 configs × 7 seeds, `b_series_phaseb`) | 28 | 0 | 28 |
| A7 + constraint combinations (3 configs × 7 seeds, `b_series_combo`) | 21 | 0 | 21 |
| Noise-background controls (B1/B2, input-noise 0 and 0.1 m/s, otherwise A0) | 14 | 0 | 14 |
| **Total** | **175** | **1** | **174** |

No amount of searching recovers these: the directories that ever held them were never under git version control (checkpoints are `.gitignore`d), a full search of the machine that trained them — sibling folders, other drives, and the complete git history (which cannot contain files that were never tracked) — turned up nothing beyond this single file, and no Slurm stdout/stderr, TensorBoard log, or experiment-manifest file was ever retained either. Six additional `.pth` files exist in an unrelated `checkpoint/` folder in the original project tree; they predate the A0–A7 campaign by over a month, lack the `phys_config` metadata field the campaign's checkpoints carry, and were trained for 1–20 epochs versus the hundreds the campaign ran — they are early development artifacts, not results, and are **not included** in this release.

The 14 noise-background control runs deserve their own note. They are the B1/B2 series (`hpc/b_series.sbatch`, Slurm job 6331363): input-noise standard deviation set to 0 m/s (B1) and 0.1 m/s (B2), otherwise identical to A0, 7 seeds each (42–48). The 0.02 m/s level is A0 itself, so only these two additional levels required 14 new runs. The project log records that their `metrics_test.json` files were checked seed-by-seed against disk at the time, so these runs were real and their numbers are not placeholders: B1 gives 122.57 ± 17.47 K and B2 gives 101.93 ± 7.70 K on the 100-step temperature RMSE, against A0's own 103.92 ± 7.97 K (these figures appear only in the manuscript's Supplementary Note N3, not in a main-text table or figure). Their `best.pth` and `metrics_test.json` files are not present in this release bundle and could not be recovered from the machine; they are listed above as 14 missing runs for that reason. This is the same pattern as the A7 Phase A/B losses described throughout this document, not a separate anomaly: checkpoint products from the original campaign were largely overwritten or removed during later repository reorganization, and only the single `B5l_s42` file survived.

### What specifically confirms the one surviving checkpoint (`B5l_s42`, i.e., A7's reference configuration)

This is not an inference from the filename. Loading the checkpoint directly (`torch.load`, CPU) shows:

1. **`phys_config`** is present and every physics-constraint weight in it (`w_cont`, `w_mom`, `w_energy`, `wc_int`, `we_int`, `src_sup`, `src_cons`) is `0.0` — confirming this is a pure multi-step pushforward (A7) run, not one of the `C-A1`/`C-A3`/`C-A5` combination runs.
2. **Architecture**: the state dict has 15 message-passing layers (`model.processer_list.0` through `.14`) at hidden width 128, matching the manuscript's Methods table ("Width / number of message-passing layers: 128 / 15") exactly.
3. **Update-count consistency**: the saved Adam optimizer state has `step=4530` at `epoch=15`; `4530 / 15 = 302` updates/epoch, matching the manuscript's own stated update budget for k=8/batch=1 pushforward training (≈302 updates/epoch, derived independently in the manuscript's Methods §2.4 from the dataset size and batch size). This is an internal-consistency check the checkpoint could not pass by accident.
4. **Normalizers are populated, not default**: `_output_normalizer` and `_node_normalizer` both carry non-zero accumulation counts in the hundreds of thousands to hundreds of millions — this is a normalizer that has actually seen training data, not a freshly initialized one.
5. **Cross-reference against the metrics file**: `metrics_test.json` in the same directory records its own source checkpoint path, which resolves to this exact file. Re-aggregating all 7 seeds of this configuration from their `metrics_test.json` files independently reproduces the manuscript's Table 4/5/6 entry for A7 (k=8, batch=1, last_only): 23.62 K mean 100-step RMSE$_T$ (see §4 below for why the released standard deviation differs by design from an earlier internal recomputation, not from the manuscript's own number).

### What is still **not** established about this checkpoint

No `run_config.json` or `train.log` ever existed alongside it (the `b_series_v2` directories were never configured to save either) — the facts above come from the checkpoint's own saved tensors and the co-located `metrics_test.json`, not from a logged training configuration. Nobody has re-run `rollout_kiln.py`/`evaluate_kiln.py` against this checkpoint to byte-for-byte reproduce `metrics_test.json`'s numbers from a fresh forward pass; that is a cheap, low-risk check (a few minutes of inference, no training) left for whoever picks up this release to run if they want end-to-end confirmation rather than the architecture/metadata-level confirmation above.

## 3. Normalization protocol and manuscript-disclosed limitations (summary, not a re-litigation)

The model uses the EMA-style online normalizer standard to MeshGraphNets-derived architectures (`utils/normalization.py`); `B5l_s42`'s saved normalizer statistics are consistent with a full training run, as above. For everything else about what is and is not established by this project's results — the sublinear-but-not-necessarily-globally-stable error growth, the 2D-reduction-induced missing closure term, the non-factorial Phase B batch/k sweep, the node-coverage limitation of the control-volume construction (50.96% of interior nodes), and the explanatory framework offered for why A1–A6 failed and A7 did not — see the manuscript's Discussion, Section 4 (especially §4.2 "Three categories of factors" and §4.3 "Two formal attempts"), which this note does not repeat or re-argue.

## 4. The 23.62 ± 1.92 vs. 23.62 ± 2.08 discrepancy: resolved, ddof convention

An internal recomputation of the B5l (A7 reference) configuration's 7-seed standard deviation, done ad hoc from the raw `metrics_test.json` files during the authors' Stage 2 audit, produced 23.62 ± 2.08 against the manuscript's reported 23.62 ± 1.92. Recomputing both ways from the identical 7 raw values:

```
raw 100-step RMSE_T values (K): [24.0664, 24.8277, 22.5321, 27.3781, 21.5060, 21.5189, 23.5229]
mean               = 23.6217
sample std (ddof=1) = 2.0760   <- matches the ad hoc Stage 2 recomputation (23.62 ± 2.08)
population std (ddof=0) = 1.9220  <- matches the manuscript (23.62 ± 1.92)
```

**This fully explains the discrepancy.** The manuscript's own convention is **population standard deviation (ddof=0, i.e., NumPy's default `ndarray.std()`, dividing by n rather than n−1)**. The aggregation script included in this release, `tools/aggregate_b_series_v2.py` (→ `github_code/tools/aggregate_b_series_v2.py`), already uses `np.array(...).std()` — NumPy's default, ddof=0 — and therefore **already matches the manuscript's convention without modification**. No code change was needed; the mismatch was in a one-off script used only during the internal audit, not in any script included in this release. Anyone re-aggregating the released `metrics_test.json` files should use population standard deviation (ddof=0) to match every mean±std figure quoted in the manuscript.

## 5. What can be reproduced from the released materials alone, and what needs retraining

**Reproducible by re-aggregating the released metrics files (no training or GPU needed):**
- Every mean ± std entry in manuscript Tables 3, 4, 5, 6 (the A0–A6 and A7 Phase A/B/combo 100-step and single-step RMSE figures) — reaggregate from `zenodo_data/ablation_results/`, `zenodo_data/a7_b_series_results/`.
- The intervention experiment (Figure 5), the bad-node/good-node decomposition, the smoothness/roughness diagnostic, and the computational-efficiency benchmark number — reaggregate from `zenodo_data/diagnostic_experiments/`.
- Table 7 / Figure 9 (pointwise vs. control-volume residual on the reference CFD field) — this comparison is computed directly from the raw `data/datapkls/train.h5` field values, **not from any trained model**, so it is fully reproducible from the dataset alone via `github_code/figures/code/Fig09_residual_comparison_v2.py`; the archived `figures_source_data/Fig09_residual_comparison_v2_stats.json` lets you skip even that step and just check the numbers.

**Reproducible only for the one surviving checkpoint, otherwise requires retraining:**
- Regenerating an actual predicted field (e.g., for a Figure-7-style prediction-vs-truth panel, or to re-verify a `metrics_test.json` entry from a live forward pass) is only possible for `B5l_s42` (A7, k=8/batch=1/last_only, seed 42) using the included checkpoint. The archived `rollout_comparison/A0_s42_rollout.pkl` and `A5_s42_rollout.pkl` are **pre-computed, static rollout dumps** from checkpoints that no longer exist (A0 and A5, seed 42) — they can still be used to reproduce the exact figure panels that used them, but they cannot be independently re-verified or regenerated, since the model weights that produced them are gone.
- Every other individual configuration/seed's predicted field (all of A0–A6's 49 runs except the two static A0/A5 seed-42 dumps above, the 14 noise-background runs, and all of A7's 112 runs — 63 Phase A, 28 Phase B, 21 combinations) would require retraining from scratch using `train_kiln_full.py` with the configuration recovered in §2 above (or, for A0–A6, from the `run_config.json` files that do survive for seeds 42–44 in `zenodo_data/ablation_results/`).
