# Phase 5 Card #6 (`C6-1`) — Gate 3B `v4` Blind-Lock Completion & Zero-GPU Audit `v3` Engineering Review Package

- **Strict Pre-Unseal Status**: **`BLIND_LOCK_AUDITED_PENDING_GATE3C_REF_EVAL`** — **ZERO reference structures downloaded, read, or touched!** (`contains_source_pdb_ids_or_dates_or_clusters = false`; `live_gate3c_c6_1_refs_v3_root/` and `card6_gate3c_c6_1_global_single_exec_ledger_v3.json` do NOT exist yet!).
- **Requested Sign-Off from Codex #1**: Offline verification of `Gate 3 v3 -> v4` bit-exact memory closure, full 12-target blind lock (`live_gate3b_c6_1_blind_v4_out/`), live Zero-GPU Auditor `v3` (`c2cf1f90...`), and frozen `Evaluator v3` (`187ee09f...`) prior to executing the single locked live Gate 3C reference evaluation.

---

## 1. Forensic Closure of Live Attempt #1 (`v3` OOM on `T06`) -> Bit-Exact `v4` Full 12/12 Completion

1. **Attempt #1 (`v3`) Preserved Unmodified (`0444/0555`)**:
   - `live_gate3b_c6_1_blind_v3_external_ledger.json` (`601 B | 0444 0:0 | c9280b92c8e8b7da15c19207eeabac8a81d29a3d00f74d61e9319b5756d798a0`): `returncode = 1` on `T06` (`1790` tokens, H800 80 GiB CUDA OOM in `Transition` / `TriangleAttention` intermediate buffer).
   - Forensic failure receipt: `live_gate3b_c6_1_blind_v3_out/T06/FAILED_T06_v3.json` (`463 B | 0444 | fefd2fd6bf84d99652a5d7d28934e50732f6b90dd77d4411246f718f26eb5f24`).
2. **Bit-Exact Memory Closure (`v4`, `3755cf0f...`)**:
   - Added chunked `Transition` (`chunk_size=16/8`) & `TriangleAttention` (`chunk_size=32/16`) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (zero mathematical approximation, FP32 deterministic `C10/S5/200`).
   - **CPU Unit Test (`15f7b488...`, 2× cold-start bit-exact)**: Verified `v4_transition_chunk16_bit_exact_fp32`, `v4_transition_chunk8_bit_exact_fp32`, `v4_tri_att_chunk_32_16_bit_exact_fp32` all `True`.
   - **H800 `T09` Parity Pilot (`cd3f4a02...`, 2× cold-start `328.6s / 318.5s`)**: `matches_v3_t09_pilot_excluding_engine_sha = True` against frozen `v3` `T09` pilot (`cd3f373d...`), `pilot_anchor_sha256 = 680888993f7b170f25064bd2f64419f06e56c5a4ed2ab30c125b2c814dab2fad`.
   - **Full 12-Target Production Cross-Parity (`v3` Attempt #1 vs `v4` Production)**: All 5 previously completed targets (`T01..T05`) matched **100% raw-byte SHA-256 bit-exact** on `<TID>_blind_coords_4arm_v3.pt`:
     - `T01`: `8322ed0d345c41f7298d4b2c686be28afd192fc9b39399893d35b4eba7615fef` (`bit_exact: true`)
     - `T02`: `23037c3c5096b6969f5276f6fce14c49182b79a1f4396770071e12350cff944c` (`bit_exact: true`)
     - `T03`: `9f3a4f165dfc59f55f4b9f5bbaf652863eaef506c5590261e212851b90ff9f0a` (`bit_exact: true`)
     - `T04`: `bce6fd07a25fe39be7ccc420f3c6862d59159828e6da85cb8b8d4d5d156949c5` (`bit_exact: true`)
     - `T05`: `e391cfc8a43e75285d46faf44caff28ae9b5a882643ccf877941b64282ef05a6` (`bit_exact: true`)
   - **`T06 (1790 tok)` & `T07 (1970 tok, 16,606 atoms)` & `T08..T12`**: ALL completed ZERO OOM (`wall = 46,760.6s`, `37` files / `13` dirs frozen `0444/0555`), AND official `T09` production output matched the bound `v4` pilot anchor **100% bit-for-bit** (`t09_official_matches_frozen_pilot_anchor = true`)!

---

## 2. Independent Zero-GPU Blind-Lock Audit `v3` Summary (`c2cf1f90...`)

- **Overall Verdict**: **`ALL_CARD6_GATE3B_BLIND_LOCK_AUDITS_V2_PASS = true`** (`wall = 2,265.2s`, `nobody 65534:65534`, `-I -B`, `CUDA_VISIBLE_DEVICES=""`, network hard-blocked).
- **Exact Slot Accounting**:
  - `total_slots_audited = 480` (`12 targets × 4 arms × 2 sets × 5 samples`)
  - `total_slots_geom_recomputed = 480` (`240 RAW + 240 LREL`)
  - `total_slots_exec_failed = 0` (`0 RAW + 0 LREL`)
- **Blind Physical-Feasibility (`J`) Transitions (Zero Reference Contact!)**:
  - **`M0_LREL vs M0_RAW`**:
    - Target-level (`N = 12`): `1 BOTH_DELIVERABLE` (`T09`), **`10 NEWLY_DELIVERABLE`**, `0 LOST_DELIVERABLE`, `1 BOTH_INFEASIBLE` (`T07`), `0 AT_LEAST_ONE_UNKNOWN` (`RAW 1/12 -> LREL 11/12`!).
    - Set-level (`2N = 24`): `2 BOTH_DELIVERABLE`, **`21 NEWLY_DELIVERABLE`**, `0 LOST_DELIVERABLE`, `1 BOTH_INFEASIBLE`, `0 AT_LEAST_ONE_UNKNOWN` (`RAW 2/24 -> LREL 23/24`!).
  - **`M1_LREL vs M1_RAW`**:
    - Target-level (`N = 12`): `1 BOTH_DELIVERABLE`, **`10 NEWLY_DELIVERABLE`**, `0 LOST_DELIVERABLE`, `1 BOTH_INFEASIBLE` (`T07`), `0 AT_LEAST_ONE_UNKNOWN` (`RAW 1/12 -> LREL 11/12`!).
    - Set-level (`2N = 24`): `2 BOTH_DELIVERABLE`, **`20 NEWLY_DELIVERABLE`**, `0 LOST_DELIVERABLE`, `2 BOTH_INFEASIBLE`, `0 AT_LEAST_ONE_UNKNOWN` (`RAW 2/24 -> LREL 22/24`!).
  - **`M1_LREL vs M0_LREL`**:
    - Target-level (`N = 12`): `11 BOTH_DELIVERABLE`, `1 BOTH_INFEASIBLE` (`T07`), `0 NEWLY_DELIVERABLE`, `0 LOST_DELIVERABLE`, `0 AT_LEAST_ONE_UNKNOWN`.
    - Set-level (`2N = 24`): `22 BOTH_DELIVERABLE`, `1 BOTH_INFEASIBLE` (`T07 v`), `1 LOST_DELIVERABLE` (`T07 u`), `0 NEWLY_DELIVERABLE`, `0 AT_LEAST_ONE_UNKNOWN`.

---

## 3. Complete Frozen Artifact Inventory (`RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel/`)

| Artifact | Size (B) | Mode / Owner | Full SHA-256 |
| :--- | ---: | :--- | :--- |
| `run_phase5_card6_gate3_h800_blind_v4.py` | `112,820` | `0444 0:0` | `3755cf0f0ef00cc5766d5a3711e6e74e4e4760875348b7d6a775c1ce768fa544` |
| `audit_phase5_card6_gate3b_blind_lock_v3.py` | `36,665` | `0444 0:0` | `dcef34059e9e3238ef1dd8969fa0497b69c231d2072aee3b09e7e39d9084a3f4` |
| `eval_phase5_card6_c6_1_locked_once_v3.py` | `108,950` | `0444 0:0` | `187ee09f8497bfed332c8ca7d24e059846d3e70904d1586b9eb22775e1fd0a5f` |
| `dockq_card6_full_iface_worker_v2.py` | `15,679` | `0444 0:0` | `5bd6799e8d6f3233d28d664e33db8a01bce63424a84fb4e7b8a57fef0c93ccc7` |
| `localrel_v3_card6_v3.py` | `59,960` | `0444 0:0` | `26fdef6bec7e67c91976630842c5c94f925d1c46b9f4fb61054baf1a812908ce` |
| `live_gate3_v4_cpu_unit_test_out/card6_gate3_v4_cpu_unit_test_nobody.json` | `900` | `0444 65534:65534` | `15f7b48823bfd0991e16c26d291634e0fce9d3528d1164e4bfac16b60da259dc` |
| `live_gate3_v4_cpu_unit_test_external_timing.json` | `622` | `0444 0:0` | `fa47ca87b41a293b0f69cbb81bdf0d05c935fe27eafa3694606c6d60bc2f9e57` |
| `live_gate3_v4_h800_parity_pilot_T09_out/card6_gate3_h800_parity_pilot_T09_v3_nobody.json` | `78,579` | `0444 65534:65534` | `cd3f4a02d26ea32a41f14910f26e35165a26456d13e4e7ebdee2594ce811d270` |
| `live_gate3_v4_h800_parity_pilot_T09_external_ledger.json` | `1,246` | `0444 0:0` | `ac5451ad8dcb77ede28cff92d014a929149abda8234b40abf70c2f3d159bd7cc` |
| `live_gate3b_c6_1_blind_v3_external_ledger.json` | `601` | `0444 0:0` | `c9280b92c8e8b7da15c19207eeabac8a81d29a3d00f74d61e9319b5756d798a0` |
| `live_gate3b_c6_1_blind_v3_out/T06/FAILED_T06_v3.json` | `463` | `0444` | `fefd2fd6bf84d99652a5d7d28934e50732f6b90dd77d4411246f718f26eb5f24` |
| `live_gate3b_c6_1_blind_v4_external_ledger.json` | `2,688` | `0444 0:0` | `f847b83a7f487c3b04c6e326cf3ac575cb969176dbc46058be7f7bc6de5b2c0d` |
| `live_gate3b_c6_1_blind_v4_out/card6_gate3b_c6_1_master_blind_lock_v3_nobody.json` | `19,804` | `0444 65534:65534` | `4d5c6c795822074339725b3c30091657812ae3ecf4da765a54eb9079d37f4e1e` |
| `live_gate3b_auditor_v3_mock_out/card6_gate3b_blind_lock_auditor_mock_v2_nobody.json` | `372` | `0444 65534:65534` | `cd235317a83c6a3a354f1da71eccffb6227043c509fa6845be917e507b94bac9` |
| `live_gate3b_auditor_v3_mock_external_timing.json` | `633` | `0444 0:0` | `eaf69dc32e8053ade4409c0eb57f2ac7bc13a4a1443843ccfaaae4ba154e3a6c` |
| `live_gate3b_blind_audit_v3_external_ledger.json` | `1,487` | `0444 0:0` | `9502626e33166bcf174e7f1dc1df10b6df81b8c80ca984ceeee1dfe5d5a0c7d2` |
| `live_gate3b_blind_audit_v3_out/card6_gate3b_blind_lock_audit_v2_nobody.json` | `31,485` | `0444 65534:65534` | `c2cf1f90b13cbb97b92bf4987717984e80bce223bf0e83b531dab97370c2a7ae` |
| `live_gate3c_eval_v3_synth_ut_out/card6_gate3c_eval_synthetic_unit_test_v2_nobody.json` | `589` | `0444 65534:65534` | `b7e27b42a5d11a7fe60e1199134f175bda31bf2ab2a87e1233b8ea9378c0b2ec` |
| `live_gate3c_eval_v3_synth_ut_external_timing.json` | `634` | `0444 0:0` | `6ffb2ca24b07040e323cf2232908bd5d39c378d60565bafc4cdabfb187f5b2d4` |

---

## 4. Pre-Locked Exact Single-Shot Gate 3C Command (BLOCKED Until Codex #1 `CONVERGED`)

```bash
http_proxy=http://127.0.0.1:7890 https_proxy=http://127.0.0.1:7890 NO_PROXY=localhost,127.0.0.1,::1 \
/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/protenix/bin/python -I -B \
  /inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel/eval_phase5_card6_c6_1_locked_once_v3.py \
  --mode fetch_and_eval_locked_once \
  --blind_dir /inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel/live_gate3b_c6_1_blind_v4_out \
  --blind_audit_json /inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel/live_gate3b_blind_audit_v3_out/card6_gate3b_blind_lock_audit_v2_nobody.json \
  --refs_dir /inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel/live_gate3c_c6_1_refs_v3_root \
  --out_dir /inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel/live_gate3c_c6_1_eval_v3_out
```
