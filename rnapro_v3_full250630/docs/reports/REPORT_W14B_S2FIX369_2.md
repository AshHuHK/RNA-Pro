# W14b `S2-FIX-369.2` End-to-End Closure Delivery Report (`w14b_stage2_s2fix369_2`)

**Node**: `agy_4090` (`2× RTX 4090 24GB`) · **Ticket**: `W14b_4090_S2FIX369_2_END_TO_END_CLOSURE` (`§53 -> §54`)  
**Authoritative Contracts Closed**:
- Codex #2 `§369` (`CONTRACT369.md` `30e12f1c...`, `spec369.json` `9e7b31ad...`, `RCCD369.json` `9d05790a...`, `tfg_id_crosswalk369.jsonl` `91196abc...`, `metrics369.py` `a740fa51...`, `rgeom369.py` `218eef3e...`)
- Node C `§17` `C-S0-8` (`verify_stage2_fixes_adversarial.py` `d886d0b3...`)
- Codex #2 `§377` (`VERDICT377.md` `bfc1d45e...`, `NEXT377.md` `24909953...`)
- Master Plan (`RNAPRO_V3_STAGE1_15_CONF_MASTER_PLAN_FINAL.md` `af3a92a6...`)

**Read-Only & Hold Guarantees**:
- Zero modifications to `w4..w14/`, `phase0_full250630/`, `nodeA/`, `nodeC_stage0/`, or any sealed/forbidden split (`D_2025H2 / E=2026 / Sealed71 / Lockbox / MC-BlindTest / Rfam 15.1 / SHARC / Tb-seq`).
- Stage 1 and production Stage 2 remain under **HOLD** (`production_authorized: False`). All local GPU smokes carry explicit `NON_PRODUCTION_DEBUG` markers and filenames.
- `python -O` resilient: **`0` `ast.Assert` statements across ALL 10 `.py` files (`9,612` lines)**; identical **`121/121` PASS** across ALL **`9/9` `NEXT377.md` rows** under BOTH `python` and `python -O`, with `cuda_initialized = False` and `any_prod_file_emitted_on_neg = False`.

---

## 1. Exact Closure Map for All 7 `VERDICT377.md` Findings

| # | `VERDICT377.md` Gap | W14b (`S2-FIX-369.2`) Code & Verification Closure |
|---|---|---|
| **1** | **Frozen real-PDB replay (`§二.1`)**: W14 defaulted to `freeze01`, lacked CLI anchors, allowed empty anchor fallback & path-length-only PKL check | `build_stage2_mixed_schedule_v3.py` uniquely binds `freeze02_3500` (`SHA256SUMS=35949c1d...`, `schedule=ee85a78e...`, `source=515e150b...`, `folds=e33c61c9...`, replay-order `8e9b008a...`, sorted-ID `62e8d753...`); performs multi-threaded full on-disk SHA-256 readback across all `10,389` unique PKLs (`8,516` main / `1,873` onehop, benchmarked `5.90s`); checks 11-field duplicate-ID consistency; blocks empty anchor, `freeze01` without explicit `--allow_legacy_freeze01_replay 1` (forbidden in production), and unsigned subset caps (`max_real_*`). |
| **2** | **TBM Production Lock (`§二.2`)**: `eval` retained legacy `freeze01/tbm/accepted` path | `eval_flagship_v3_j2_v1_4.py` & `build_stage2_mixed_schedule_v3.py` lock `--enable_tbm 0` by default; `core.verify_tbm_approval_artifact` rejects any unapproved TBM request AND explicitly bans `freeze01/tbm/accepted` (future 1.5B requires explicit signed approval binding A35, `pool_k=20`, build ID, catalog SHA, and bridge weights SHA). |
| **3** | **TFG & Rfam `ERROR` vs `REJECT` Separation + Authentic Rfam Positive (`§三`)**: W14 absorbed corrupt TFG/Rfam records into `ACCEPT`/`REJECT`, lacked Rfam `ACCEPT` chain, lacked W4 A3M external SHA & independent TFG selector replay | `build_stage2_mixed_schedule_v3.py` strictly separates integrity `ERROR` (hard raise / stop batch) from quality `REJECT`: audits ALL `S=4` draws (incl. non-winning `per_atom_plddt_01_fp32` & `pred_coords` NaN/elements/dup bonds), strict-bool sub-gates, `per_draw_records`, `pins`, `teacher_signature`, and `<f4` PKL byte closure BEFORE quality gate; for TFG, independently derives expected mode sets & chain SHAs from `tier1_hints_index.jsonl` + `tfg_id_crosswalk369.jsonl` and replays float64 selectors (`xsi_bimodal_f64`, `deer_strict_partition_f64`, `dance_diff2d`, `probing_1d_f64`). Both generators enforce external A3M/MSA contracts (W4 `SHA256SUMS` `1bc52fcc...` for Rfam; signed manifest OR signed `msa_off_approval_json` for TFG — CLI alone blocked!), preflight duplicate/shard/empty-out-dir checks, `topo_*` elements/bonds in NPZ, `diff_tape_draw_digests`, `msa_tape_sha256`, `msa_feature_sha256`, `same_seq_pair_evidence`, error-no-seal, and live `core.require_teacher_signature` Call nodes (`rfam_gen L257`, `tfg_gen L397`, `scheduler L348/360`). Live RTX 4090 GPU produced BOTH authentic **Rfam `ACCEPT` (`RF00167`, `L=102`, `plddt=70.946`, `sym_pw=0.8773`, `top1_sup=0.8838`, `rccd=True(0/0/0/0)`)** AND authentic **TFG dual-mode `ACCEPT` + atomic paired-mode `REJECT` (`T1_XSI_KTA_PMC4755865`, `hpolish=False`)**! |
| **4** | **Prefetch Real Distilled MSA & True Raw Counters (`§四.1`)**: W14 forced `force_rna_msa=False` on `rfam15`/`tier1_tfg`, back-calculated `nonq+1`, and routed RFM by prefix | `stage2_prefetch_worker_v1_3.py` abolishes forced `False` (`resolve_slot_msa_plan` passes `None` or pinned bool into `build_sample` — verified by exact `routes377` probe `{rfam15: None, tier1_tfg: None, real_pdb: None}`); `verify_and_build_distilled_a3m_features` builds real Protenix MSA features from verified per-chain A3Ms without reading `357` (verified on `RF01315`: `raw=19, nonq=18, hex=0x1.36b41f33d2bd9p-2`, cross-family mismatch blocked!); `core.extract_msa_raw_int_counters` reads true integer `rna_unpair_num_alignments` directly from `input_feature_dict`; `DualRouteRFMv4Provider` validates `source_kind` vs `pdb_id` prefix, `rfm_key`, OOF `expected_route` + `teacher` fold, window layout, and unobserved corners; adds `worker_cpu_v1` outer per-slot RNG isolation and full 64-hex `full_input_sha256`. |
| **5** | **Student Preflight, 0-ULP Multipliers, Parent Contract & 64-Hex Replay (`§四.2–3`)**: W14 had `1,285/8,400` `5.55e-17` multiplier ULP drift, weak schedule preflight, optional anchors/contract, 16-char short hashes | `train_rnapro_v3_stage2_distill_ddp_v1_3.py` and `build_stage2_mixed_schedule_v3.py` call the SINGLE shared primitive `core.compute_step_loss_multipliers` (`scheduler L1411`, `train L173`) with 0-ULP `.hex()` parity (`0/8,400` drift across 1,000 synthetic steps; 1-ULP drift blocked!); `validate_schedule_dir_strict` rejects source SHA conflict, duplicate steps/slots, missing ranks, misordered `local_mi`, 1-ULP CLI weight override, missing fields, and tampered `slot_sha256`; `validate_and_load_parent_ema_strict` mandates external parent & head SHAs, non-empty `contract` with matching step/arm/dir/host/switches, and `core.require_teacher_signature` (`L391`); `verify_replay_records_strict_64` enforces full 64-hex `live_sha256`, `ema_sha256`, `full_input_sha256` (64th-char flip blocked!), raw `loss_hex`, `gstats_raw_hex`, and cursor. |
| **6** | **Eval Real `Full6107` Hard Gate & Pre-Read Panel Check (`§四.4`)**: W14 allowed empty Full RFM, unsigned OOF, legacy RNet2, optional PKL SHA & reopen after hash | `eval_flagship_v3_j2_v1_4.py` defaults to signed `Full6107` (`05a91abd...`) + `Stage2StrictRNet2Provider`, locks TBM OFF, blocks unsigned `train_oof` and empty `rfm_provider`, enforces `preflight_eval_panel_before_any_read` (cutoff/sealed/64-hex `pkl_sha256`) BEFORE opening any PKL, deserializes via `load_verified_bioassembly_bytes_only` (no disk reopen), calls `core.require_teacher_signature` (`L502`) + post-infer `verify_confidence_head_sha256`, and isolates debug/repaired outputs from production tag names. |
| **7** | **Shared IO S-RNet2 Per-Seq Inventory & Core Boundaries (`§四.5`)**: W14 allowed empty `items: []` S-RNet2 manifest & tensor swap, `1e400` overflow, duplicate `draw_id` in XSI/DEER, dropped elements & silently deduped covalent bonds | `Stage2StrictRNet2Provider` binds every sequence to a signed per-chain inventory (`manifest.json["items"]` or sibling `SHA256SUMS` for `nodeA`), rejects empty `items: []` and unlisted sequences, checks `npz_sha256` before `np.load` (catches `0.0 -> 1.0` same-manifest swap!), detects dual-dir conflicts, and emits `chain_receipts` (`npz_path`, `npz_sha256`, `fp16_tensor_sha256`); `core.strict_json_loads` rejects `1e400`/`-1e400` overflow; `select_xsi_bimodal_indices` & `select_deer_bimodal_indices` reject duplicate `draw_id`; `extract_atom_topology_with_elements` validates canonical RNA elements (`C/N/O/P`) and preserves/rejects duplicate covalent bond edges without silent dedup! |

---

## 2. Verification Matrix Summary (`NEXT377.md` 9/9 Rows + Node C 4 Suites + Live GPU + E2E CLI)

1. **Node C Official 4-Suite Adversarial Harness (`nodec_4suites_w14b_report.json`)**:
   - Adapter `w14b_nodec_cpu_adapter.py` (`53ae60fd7ece977ef63674db1f61e4889c6ff2b4fa33ec3bcc0e6e4224bccc7c`) -> **`nodec_4suites_w14b_report.json` (`8cde165e6144e65e44535597a43897b4b0878fa01dca14981d833eb6d3e5a32c`)**:
   - **Suite 1 PASS (`68/68`) · Suite 2 PASS (`192/192`) · Suite 3 PASS (`235/235`) · Suite 4 PASS (`196/196`) · Controls PASS · Overall `passed = True` (`691/691`)**.
2. **`run_w14b_full_closure_verification.py` (CPU-only, `CUDA_VISIBLE_DEVICES=""`, `PYTHONHASHSEED=0`)**:
   - Normal `python`: **`121 / 121` PASS** (`w14b_full_closure_normal.json` = `fabafd11b4709b21441ba584494a63cdf2346f83f128a7cd81d9ad671d42c1cf`, `cuda_initialized=False`, `any_prod_file_emitted_on_neg=False`).
   - Optimized `python -O`: **`121 / 121` PASS** (`w14b_full_closure_optO.json` = `c921d58ded4b96e6a61739c932e5139b5a7f31eb753551c3c00982f73ebb9dda`, `cuda_initialized=False`, `any_prod_file_emitted_on_neg=False`).
   - Coverage across all 9 `NEXT377.md` rows: `1_freeze_replay (8)` · `2_global_approval (11)` · `3_tfg (21)` · `4_rfam (17)` · `5_msa (9)` · `6_conditioning (11)` · `7_student_resume (23)` · `8_eval_debug (12)` · `9_delivery (9)` (includes bit-exact `metrics369`/`rgeom369`, `W6` 10-pkg `2/10` + `37 vs 30` clashes + `10/10` mirrors, `35` RNAs `4,940/4,940` mirrors with `0` FP, `739/739` crosswalk, `26` same-seq pairs, and CLI `-O` hard-blocks).
3. **Live RTX 4090 `n_step=200` FP32 `TF32=False` `NON_PRODUCTION_DEBUG` GPU Smokes (`gpu_smoke_out/`)**:
   - **Rfam `ACCEPT` Probe (`gpu_smoke_out/rfam_v3_accept_probe`)**: **`RF00167` (`L=102`, `nonq=132`, `df=0.5039`, `plddt=70.9455`, `sym_pw=0.8773`, `top1_sup=0.8838`, `rccd=True(0/0/0/0)`) -> `ACCEPT`**; `RF00162, RF00059, RF00504, RF03160` -> `REJECT` (`manifest=3d3f4833...`, `sealed=True`).
   - **Rfam `REJECT` + `INELIGIBLE` Smoke (`gpu_smoke_out/rfam_v3_smoke`)**: `RF00005` (`REJECT`), `RF01315` (`REJECT`), `RF02334` (`INELIGIBLE`) (`manifest=fa384eb4...`, `sealed=True`).
   - **TFG Dual-Mode `ACCEPT` (`gpu_smoke_out/tfg_v3_smoke_accept`, `n_cycle=4`, `hpolish=False`, signed `NON_PRODUCTION_DEBUG_tfg_msa_off_approval.json` `4c214f70...`)**: `T1_XSI_KTA_PMC4755865` `low_mode` & `high_mode` BOTH `rccd=True(ch=0,b=0,o3p=0,nb=0)` -> atomic **`ACCEPT`** (bit-exact with W14!) + `ETOBCR` (`INELIGIBLE`) (`manifest=e5e26fbe...`, `summary=a1285b50...`, `sealed=True`).
   - **TFG Atomic Paired-Mode `REJECT` (`gpu_smoke_out/tfg_v3_smoke`, `hpolish=False`)**: `low_mode rccd=True(0/0/0/0)` + `high_mode rccd=False(nb=10)` -> clean whole-pair **`REJECT`** + `ETOBCR` (`INELIGIBLE`) (`manifest=31f7d755...`, `sealed=True`).
4. **End-to-End CLI Schedule -> Trainer Preflight Proof (`gpu_smoke_out/sched_v3_cli_smoke`)**:
   - `build_stage2_mixed_schedule_v3.py` (`freeze02_3500` full `10,389`-PKL byte verify + live `RF00167 ACCEPT` + live `T1_XSI_KTA_PMC4755865 ACCEPT`, `--stage_tag STAGE2_DEBUG_SMOKE --unsafe_debug_only 1`) -> `NON_PRODUCTION_DEBUG_stage2_schedule.json` (`2df58c894970eb5c...`), `steps` (`e742e3bc091c6d18...`), `source` (`b4ef2b4f11ef2047...`) -> validated by `train_v13.validate_schedule_dir_strict` + `compute_and_verify_step_multipliers_exact` (**0-ULP PASS**!).

---

## 3. Independent Reproduction Commands (Hub / Node C `C-S0-9` / Codex #2 `§378+`)

```bash
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
W14B=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w14b_stage2_s2fix369_2
NODEC=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/nodeC_stage0/qa_stage2_precheck_audit

# 1. Verify W14b vault integrity
(cd "$W14B" && sha256sum --strict --quiet -c SHA256SUMS)

# 2. Re-run Node C official 4-suite adversarial harness (CPU-only, zero mutation)
ADAPTER_SHA=$(sha256sum "$W14B/w14b_nodec_cpu_adapter.py" | awk '{print $1}')
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 "$PY" -B "$NODEC/verify_stage2_fixes_adversarial.py" \
  --candidate "$W14B/w14b_nodec_cpu_adapter.py" --candidate-sha256 "$ADAPTER_SHA" > /tmp/w14b_nodec_repro.json
cmp -s /tmp/w14b_nodec_repro.json "$W14B/nodec_4suites_w14b_report.json" && echo "NODEC_BITEXACT_PASS"

# 3. Re-run W14b 121-case end-to-end closure suite under BOTH python and python -O (CPU-only)
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 "$PY" -B "$W14B/run_w14b_full_closure_verification.py" --out_json /tmp/w14b_repro_norm.json
CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 "$PY" -O -B "$W14B/run_w14b_full_closure_verification.py" --out_json /tmp/w14b_repro_optO.json
```
