# Wave-2 Four-Arm `f0_dev_screen (99)` Unified Audit & Paired Bootstrap Decision Engine (`$HUB/node4090/wave2_eval_suite/`)

Read-only decision & auditing CLI for Wave-2 (`RAW`, `1a-Ctrl`, `1a-V2A`, `1a-V2A+RNet2`) on `f0_dev_screen.jsonl` (`99` targets / `39` `inner_val_v3_comp_id` clusters, SHA `a0e562ff...`), strictly enforcing zero leakage (`f1 / D / E=2026` hard-blocked).

## Capabilities
- **Unified Format Support**: Reads both `eval_f0_v3.py` (`*_eval.json` + optional `pred_npz`) and Node C `interface305.json` S10/S5 banks (`targets/*.npz + sidecars/*.json + labels/*.labels.npz + audits/*.template_audit.json`), plus optional `--ranker ARM=ranker_output.jsonl` override from `$HUB/node4090/phase1b_ranking/`.
- **Automatic Hard Gates**: Verifies `Protenix_v3` path lock, `1,692`-PDB template deny SHA (`5c735cfe...`) with `0` banned/self/post-`2025-06-30` template hits, `f0` manifest SHA (`a0e562ff...`), exact `99/99` denominator, `0` NaN/Inf, and `0` forbidden-split touches.
- **Metrics & `comp_id`-Clustered Paired Bootstrap (`B=2000`, fixed seed `250630`)**: Top-1 / Mean / Oracle RNA lDDT, `C1'` lDDT, Complex & Interface lDDT, RNA TM-score, `clash_R` mean & `>0.005` violation rate, covalent `O3'-P` violation rate, `Rg` ratio, Ranker `Regret`, and `pairAcc_301` (`|u_i - u_j| >= 0.005`).
- **Diagnostic Slices**: `ALL (99)`, `RNA / RNP / MIXED`, `L <= 384 / 385..1024 / > 1024`, `rnet2_hit vs rnet2_miss`, `rfm_mc vs rfm_sc vs rfm_off`, `short_nmr_rna vs regular_rna`.
- **Deliverables**: `wave2_decision_report.json` + plain-Chinese `WAVE2_F0_DECISION_REPORT.md` + `SHA256SUMS`.

## One-Command Usage
```bash
PY=$RNAPRO_USER_ROOT/anaconda3/envs/protenix/bin/python
SUITE=$RNAPRO_HUB_DIR/node4090/wave2_eval_suite

"$PY" "$SUITE/cli.py" \
  --arm RAW=/path/to/raw_f0_dir \
  --arm 1a-Ctrl=/path/to/ctrl_eval.json \
  --arm 1a-V2A=/path/to/v2a_eval.json \
  --arm 1a-V2A+RNet2=/path/to/rnet2_eval.json \
  --prefix_draws 5 --bootstrap_B 2000 --seed 250630 \
  --out_dir /path/to/wave2_decision_report
```
