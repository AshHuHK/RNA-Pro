# Phase 1b Pairwise Ranking Head (`$HUB/node4090/phase1b_ranking/`)

Zero-leakage, inference-only Pairwise Ranking Head codebase ready for one-command fitting on `f2_rank_fit` (`81` targets / `39` `inner_val_v3_comp_id` clusters) and frozen scoring on `f0_dev_screen` (`99` targets / `39` clusters), strictly adhering to `PLAN_AND_PROTOCOL.md`, `specs/interface305.json`, and `COMMAND_LOG.md §15`.

## Architecture
- `contracts.py`: Locked `f0`/`f2` manifest SHAs (`a0e562ff...` / `ab84b82b...`), hard forbidden-split & post-cutoff guards (blocks `f1`, `2025h2`, `E=2026`, `Sealed71`, `Lockbox`, `MC-BlindTest`), atomic file writers & `SHA256SUMS`.
- `io_adapters.py`: Dual input adapter auto-detecting both Node C's `interface305` S10/S5 bank (`targets/*.npz` + `sidecars/*.json` + isolated `labels/*.labels.npz`) and H800's `eval_f0_v3.py` bank (`predictions/<tag>/*.npz` + `*.meta.json` + `*_eval.json`), plus strictly inference-only `BioTopology` extraction (NEVER reads `atom_array.coord` or `atom_array.is_resolved`).
- `features.py`: Strictly inference-only, prefix-isolated (`S in {1, 3, 5, 10}`, zero peeking at draws `>= S`) 4-family (`55`-feature) extractor:
  1. **Native Protenix confidence** (`ranking_score`, `ptm`, `iptm`, `gpde`, `plddt_mean_0_100` + optional `rna_mean_plddt`, `mean_pae`, `iface_mean_pae`, explicit presence bitmaps, within-target relative/z-score features);
  2. **Physical geometry** (`clash_lt2_per_atom`, `clash > 0.005` flag & excess, `clash_rna_lt2_per_atom`, covalent `O3'-P` bad fraction & deviation, RNA `Rg` & deviation from pool median `Rg`);
  3. **Candidate pool self-consistency** across the `S-1` peer draws (`C1'` & RNA heavy-atom pairwise lDDT mean/median/max/min, RNP/MIXED interface consensus lDDT, median Kabsch `C1'` RMSD);
  4. **Zero-MSA `RFMcoFold-v3` 2D consistency** via `RFMv3PriorProvider(mode="eval_train_full")` (`PHYSICALLY_DISABLED_ZERO_MSA_CACHE` verified!) scoring 3D geometric base-pair probability (`C1'-C1'` kernel + nucleobase heavy-atom H-bond proximity) against `v3_train_full` `rfm_pair[..., 0]` (`soft_f1`, `hard_soft_f1`, active BCE NLL, `p>=0.5` log-likelihood/recall/precision).
- `models.py`: Fold-local median imputation + standard scaling (`FoldLocalPreprocessor`), antisymmetric informative pairwise builder (`|u_i - u_j| >= 0.005`), 4 model families (`native_baseline`, `linear_bt`, `mlp_ranknet`, `gbdt_pairwise`), and 4 `clash > 0.005` penalty ablations (`none`, `soft_linear`, `soft_step`, `hard_lexicographic`).
- `nested_cv.py`: Deterministic domain-stratified 5-fold outer × 4-fold inner out-of-component nested CV strictly grouped by `inner_val_v3_comp_id` (asserting 0 component overlap on every fold), full `Top-1 / Mean-S / Oracle-S / Regret / pairAcc_301 / clash / O3'-P` evaluation, `interface305.json` `ranker_output.jsonl`, and immutable locked model bundle serialization.
- `cli.py`: One-command CLI (`extract-features`, `fit-cv`, `score`) with default `f2` stdout label secrecy.
- `tests/test_phase1b_ranking.py`: Full end-to-end test suite (real Node C `4xw7` parity & prefix isolation + forbidden-split guards + `f0/f2` RFM-v3 coverage audit + 81-target / 39-cluster synthetic nested CV & CLI round-trip).

## One-Command Usage (`protenix` Python)
```bash
PY=$RNAPRO_USER_ROOT/anaconda3/envs/protenix/bin/python
ROOT=$RNAPRO_HUB_DIR/node4090/phase1b_ranking

# 1. Fit 5-fold out-of-component nested CV on f2_rank_fit (S=5 primary) & freeze locked best ranker:
"$PY" "$ROOT/cli.py" fit-cv \
  --bank_dir /path/to/f2_predictions_dir \
  --split f2_rank_fit \
  --prefix_draws 5 \
  --out_dir "$ROOT/runs/f2_s5_fit"

# 2. Score frozen f0_dev_screen with the locked f2 ranker (and evaluate against isolated labels):
"$PY" "$ROOT/cli.py" score \
  --bank_dir /path/to/f0_predictions_dir \
  --split f0_dev_screen \
  --prefix_draws 5 \
  --model_bundle "$ROOT/runs/f2_s5_fit/locked_best_ranker.pkl" \
  --evaluate \
  --out_dir "$ROOT/runs/f0_s5_scored"
```
