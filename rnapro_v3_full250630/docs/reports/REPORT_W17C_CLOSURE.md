# W17c (`W14c_S2FIX389_W17C`) Final Closure Report — Cache PKL Snapshot Binding, Online Audit Loop Fix & `check_injection` Recomputation

> **Vault**: `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17c_w14c_cache_and_loop_closure/`
> **Ticket**: `W17C_4090_W14C_CACHE_BIND_AND_LOOP_FIX` (`agy_bus` `§63` -> `§64`, responding to Codex #2 `§389` `VERDICT389.md` / `NEXT389.md` / `isolated389.sh`)
> **Stage 2 Production Status**: **HOLD** (`NON_PRODUCTION_DEBUG = True`, `production_authorized = False` — Node 4090 is patch author; awaiting Codex #2 `§390` independent sign-off + Node A 2×H800 `crop=512` 3-step student dry-run at Stage 1 Step 2,500 mid-check window)
> **Zero-Mutation & Zero-Leak**: Read-only `W17b` (`3f71df9e...`), `W17a` (`87920feb...`), `C-W1-6` (`5de69b2b...`), `phase0_full250630`, `nodeC_stage0`, and all sealed sets (`E=2026`, `D=2025H2`, `Sealed71`, `Lockbox`, `MC-BlindTest`) untouched; **0/1,399** banned PDB IDs in plaintext anywhere under this vault; **0** `ast.Assert` statements across all 29 Python files (`-B` and `-O -B` identical).

---

## 1. Executive Summary & Cryptographic Anchors

All 2 blocking surgical fixes and 1 enhancement from Codex #2 `§389` (`NEXT389.md` & `isolated389.sh`) are implemented cleanly inside an isolated new vault `w17c_w14c_cache_and_loop_closure/` without mutating `W17b`, `W17a`, or `C-W1-6`.

| Artifact | Path (relative to `$W17C`) | SHA-256 |
|---|---|---|
| W17c Authority JSON (`NON_PRODUCTION_DEBUG=True`) | `authority/NON_PRODUCTION_DEBUG_authority.json` | `11313247de9b5375fa6c75a3eb3ec5786e8a2acc08a31b59c1816f5ca4746c38` |
| Externally Anchored Positive Template Snapshot (`81` chains, `crop=384`∪`crop=512`) | `authority/NON_PRODUCTION_DEBUG_template_snapshot.json` | `dd5e836bb208113876bc932aae8fdb3769f7d00020f352485ff98d5a414b49cf` |
| External Zero-Leak Ban Cross-Attestation (pinned read-only from W17a) | `.../w17a.../ban_cross_attestation_250630_v1.json` | `bf72d873a31d635a6f39d81d9f4bd4d52cd45ca992fc360be739842265412a48` |
| Diff `W17b/src -> W17c/src` | `diffs/w17b_to_w17c_src.diff` | `241beddd4f9746e391d0ff80dc8b7896524d6ac3e133699f562048b01d6f1ae4` |
| Diff `C-W1-6/src -> W17c/src` | `diffs/cw16_to_w17c_src.diff` | `6ff688bb2c04255a214db3f1a03e7238ca2d7576c397fd0a136820554d664e1d` |
| Dual-Mode Fixes Suite (`-B`, `74/74`) | `tests/NON_PRODUCTION_DEBUG_w17c_fixes_normal.json` | `6fe97b0f160d7ca72c195918adc66fa67f3438c2c518aeefb9daa024ba548d3b` |
| Dual-Mode Fixes Suite (`-O -B`, `74/74`, `0` parity diffs) | `tests/NON_PRODUCTION_DEBUG_w17c_fixes_optO.json` | `b8e693e1b07f08c63516fb39e06653e75f57afa43142cc7bf4f0c6cbe3a2e562` |
| Full 8-Suite Dual-Mode Regression Summary (`1,737` execs) | `tests/NON_PRODUCTION_DEBUG_w17c_full_regression_summary.json` | `5c60c2d69858ee3130bbe92a86431c80d3ce49dd29336240d701b9db2327b7a8` |
| Matching-Code Dual-4090 GPU Verification Summary | `gpu_4090/NON_PRODUCTION_DEBUG_gpu4090_summary.json` | `30e7b70c325034649d001955137efa1acc685d3ca25a450acc45419d4edfcbe3` |

**Pinned Template Parser Version**:
`protenix_template_v1|template_utils=ba75f5242614e2572445ddbed8060c2f9370f6d218757b9570013ddf5ee6f3b8|template_parser=80c02ce0e444f4b5427d0b8b749896e158b6dcbef75fc036f231840268ef3a77|gemmi=0.6.7`

---

## 2. Detailed Closure of All 3 `§389` (`NEXT389.md`) Findings

### 2.1 Fix 1 (`NEXT389.md` #1 & `isolated389.sh`): Externally Anchored Positive Template Snapshot Binding Actual Loaded Cache PKL Bytes (Zero-TOCTOU) + Resume Contract

- **Baseline Reproduction (Read-Only against `W17b`)**:
  - Executed `isolated389.sh` read-only in a temporary directory: reproduced Codex #2's exact digest `f7ed0eb24a08285c7cec8d1bfe6c3867c33a6b6e217aada7a51e598a9e003522` in both `-B` and `-O -B`, confirming `W17b` allowed: (a) perturbing `6spb_4.pkl` by `+0.125 Å` without changing `6spb.cif`, (b) case-insensitive/unpinned chain identity, and (c) fresh-gate receipt reissue after same-day mmCIF mutation.
- **Root-Cause Closure Implemented in `W17c`**:
  1. **Externally Anchored 81-Entry Snapshot (`authority/NON_PRODUCTION_DEBUG_template_snapshot.json`, SHA `dd5e836b...`)**:
     - Covers the exact union of all legal protein template chains touched across all 26 schedule slots at **both `crop=384` (`69` selected / `74` touched) and `crop=512` (`73` selected / `78` touched)** (`81` unique case-sensitive `(entry_id, chain_id)` chains), ensuring zero surprises for the upcoming Node A H800 `crop=512` dry-run as well as current `crop=384` regression.
     - Each entry cryptographically binds `domain` (case-sensitive `{entry_id}_{chain_id}`), `entry_id`, `chain_id`, `cache_pkl_sha256`, `cache_pkl_bytes`, `mmcif_sha256`, `cache_release_date`, `mmcif_first_revision_date`, `effective_release_date`, `pkl_header_release_date`, `pkl_chain_ids`, `date_rule`, `parser_version`, and per-entry `snapshot_entry_sha256`.
     - Cross-binds top-level `public_dates_sha256`, `obsolete_map_sha256`, `ban_attestation_sha256`, `cutoff_date = 2025-06-30`, and `parser_version`; verified fail-closed in `consume381.verify_template_snapshot()` BEFORE any template read.
  2. **Zero-TOCTOU Verified-Bytes Deserialization (`consume381.PublicDates.load_verified_cache_pkl` & `install_template_version_gate`)**:
     - Reads `{pdb}_{chain_id}.pkl` **once** into memory (`raw_bytes`), verifies exact `len(raw_bytes) == cache_pkl_bytes` and `sha256(raw_bytes) == cache_pkl_sha256` against the externally anchored snapshot AND verifies live `mmcif_sha256` & `first_revision_date` against the snapshot, then deserializes directly via `pickle.loads(raw_bytes)` (eliminating double-read TOCTOU between check and `pickle.load`).
     - Verifies deserialized `mmcif_object.file_id == pdb`, case-sensitive `chain_id in chain_to_seqres` & exact `pkl_chain_ids`, `header["release_date"] == pkl_header_release_date`, post-alignment `actual_chain_id == chain_id`, and `template_domain_names == f"{pdb}_{chain_id}"`.
     - **Fail-Closed Absent-Cache Boundary (`6z1p_AE`)**: During real online slot 19 prefetch (`strict=False`), HMM search emits one uncached non-anchored hit `6z1p_AE` whose `.pkl` file does not exist in `prot_template_cache/` (which Protenix `template_utils.py:685-691` skips with `SingleHitResult(None, None, None, None)`). `guarded_process` skips **only** when all 5 conditions hold simultaneously: `(not strict) and (not os.path.lexists(raw_pkl_p)) and (not pkl_p.exists()) and (dom not in entries) and (not any(k.split('_', 1)[0] == p for k in entries))`. Any anchored chain missing from disk, any chain case mismatch (`1b9h_a`), any wrong chain on an anchored PDB (`6spb_A`), any unlisted `.pkl` present on disk (`C1_08b`), or `strict=True` **hard-raises `ValueError`**.
  3. **End-to-End Authority, Preflight, Worker, Audit & Resume Contract Binding**:
     - Bound in `w14c_authority.py` (`PIN_TEMPLATE_SNAPSHOT_{PATH,SHA,SCHEMA,N_ENTRIES}`, `PIN_TEMPLATE_PARSER_VERSION`, `EXPECTED_TEMPLATE_SNAPSHOT_BLOCK`, `step2()`, `legacy()`, `_verify_cli_template_snapshot()`, `verify_student()`), `consume381.check_cfg()`, `stage2_prefetch_worker_v1_3.py`, `train_rnapro_v3_stage2_distill_ddp_v1_3.py` (`--template_snapshot_json`, `--expected_template_snapshot_sha256`, and `manifest_contract["template_snapshot_sha256"]` / `template_parser_version` / `template_snapshot_n_entries` enforced on resume), and `audit_templates()` (recording `cache_pkl_sha256`, `mmcif_sha256`, `parser_version`, `template_snapshot_sha256`, and `selection_record_sha256`).
- **Verification Evidence (`test_w17c_fixes_dual.py`, `W17c_Fix1_CachePKLSnapshot` = `11/11` in `-B` & `-O -B`, `0` parity diffs)**:
  - `C1_01`: Exact `isolated389` baseline (`7og4` / `6spb_4`) passes with verified `cache_pkl_sha256` & `mmcif_sha256`.
  - `C1_02`: Perturbing 1 atom coordinate in `6spb_4.pkl` by `+0.125 Å` (leaving `6spb.cif` intact) -> **REJECTED** before feature extraction (`W14c: template cache_pkl_sha256 mismatch on 6spb_4: live=1927e801... != snap=9b358919...`).
  - `C1_03a` / `C1_03b`: Chain case mismatch (`1b9h_a`) and wrong chain (`6spb_A`) -> **REJECTED** (`not in externally anchored snapshot (case-sensitive)`).
  - `C1_04a` / `C1_04b`: Same-day mmCIF comment appended -> **REJECTED** both in-process AND with a fresh `PublicDates` instance (no receipt reissue: `template mmCIF digest drift vs anchored snapshot on 6spb_4`).
  - `C1_05`: Forged/unpinned template snapshot -> **REJECTED** (`forged or unpinned template_snapshot anchor`).
  - `C1_06`: Switching `template_snapshot_sha256` in `manifest_contract` on DDP resume -> **REJECTED** (`contract mismatch on resume!`).
  - `C1_07`: All `81/81` anchored cache PKLs pass zero-TOCTOU verified load.
  - `C1_08a` / `C1_08b`: Real uncached non-anchored hit `6z1p_AE` skips cleanly with zero cache reads under `strict=False`, whereas placing a rogue unlisted `6z1p_AE.pkl` on disk immediately hard-raises `not in externally anchored snapshot (case-sensitive): 6z1p_AE`.

### 2.2 Fix 2 (`NEXT389.md` #2): Eliminate Empty Loop in `tests/harnesses/consumer_on_cases.py`

- **Baseline Reproduction (Read-Only against `W17b`)**:
  - Confirmed `W17b/tests/harnesses/consumer_on_cases.py` iterated `cr.get("selected_templates", [])` (wrong key -> `0` iterations) while the real receipt key was `cr["templates"]` (`69` items across `19` protein chains and `26` slots), returning `(19, 0, 69)` in both `-B` and `-O -B`.
- **Root-Cause Closure Implemented in `W17c`**:
  - Completely rewrote `tests/harnesses/consumer_on_cases.py` with `verify_online_template_receipts()` — **zero `.get(..., [])` silent fallbacks**, strict schema key checking on `tpl_audit`, every `chain_record`, and every `template` entry (`domain`, `pdb`, `chain_id`, `effective_release_date`, `cache_release_date`, `mmcif_first_revision_date`, `pkl_header_release_date`, `mmcif_sha256`, `cache_pkl_sha256`, `parser_version`, `date_rule`, `selection_record_sha256`).
  - Explicitly counts and asserts (via fail-closed `need()`, zero `ast.Assert`): `n_online_slots == 26`, `total_protein_chains_audited == 19`, `total_templates_audited_with_mmcif_and_cache_sha256 == 69`, and **`inner_template_checks_executed == 69`**.
  - Added 4 mandatory fail-closed negative tests inside `consumer_on_cases.py` (bringing `online` suite from `37` -> `41` cases in both `-B` and `-O -B`):
    1. `tpl_audit_neg_missing_one_template` (drop 1 template from a chain receipt -> caught!)
    2. `tpl_audit_neg_wrong_sha` (corrupt `cache_pkl_sha256` -> caught!)
    3. `tpl_audit_neg_one_day_late` (`effective_release_date` 1 day after cutoff -> caught!)
    4. `tpl_audit_neg_missing_required_field` (remove `templates` key -> caught!)
- **Verification Evidence**:
  - `-B`: `PASS 41 (online=26 chains=19 templates=69 inner_checks=69 negs=4)` (`out_json_sha256 = eeb7f71b9c69102c...`)
  - `-O -B`: `PASS 41 (online=26 chains=19 templates=69 inner_checks=69 negs=4)` (`out_json_sha256 = 0841b73920aa5a05...`)

### 2.3 Enhancement 3 (`NEXT389.md`): Recompute `ratio = residual_rms / max(host_rms, 1e-12)` in `consume381.check_injection`

- **Root-Cause Closure Implemented in `src/consume381.py`**:
  - Upgraded `check_injection(diag, cap)` to reject `bool`/non-numeric/non-finite/negative `host_rms`, `residual_rms`, and `ratio`, recompute `recomputed = residual_rms / max(host_rms, 1e-12)` (matching `rnet2_s_only_branch.py:174-179` exact IEEE-754 float64 formula), enforce `math.isclose(rep_ratio, recomputed, rel_tol=1e-12, abs_tol=1e-15)`, and enforce both `rep_ratio <= cap` and `recomputed <= cap`.
- **Verification Evidence (`test_w17c_fixes_dual.py`, `W17c_Enh3_CheckInjection` = `9/9` in `-B` & `-O -B`, `0` parity diffs)**:
  - `C3_01`: Exact `NEXT389.md` synthetic forgery (`host_rms=0.5, residual_rms=0.4, ratio=0.1, cap=0.75`) -> **REJECTED** (`W14c: RNet2 injection ratio mismatch: reported=0.1 != recomputed=0.8`).
  - `C3_02..C3_06b`: Valid consistent ratio in cap, consistent over-cap (`0.8 > 0.75`), negative `host_rms`/`residual_rms`, `NaN`, `bool`, `(0, 0, 0)` pass, and `(host=0.0, res=1e-6, reported=0.0)` fake-zero forgery (`recomputed=1000000.0`) -> all `9/9` exact pass/reject parity!

---

## 3. Complete Verification Matrix (`1,885` Verified Test Executions, `0` Failures)

| Suite | Mode `-B` | Mode `-O -B` | Exact Parity | Key Coverage |
|---|---:|---:|---|---|
| **W17c Fixes (`test_w17c_fixes_dual.py`)** | `74/74` | `74/74` | `74/74` (`0` diffs) | Fix1(17) + W17c_CachePKL(11) + Fix2(18) + Fix3(2) + Fix4(17) + W17c_Enh3(9) |
| **1. `nodec_4suites` (691)** | `691/691` | — (adapter) | — | C-W1-6 inherited 4 core suites (`68 + 192 + 235 + 196`) |
| **2. `native_parent` (52)** | `52/52` | `52/52` | `52/52` | `smoke_ckpt_step_0002` (`0.25`) & `step_0253` (`0.75`) native parents + template snapshot controls |
| **3. `teacher_auth` (110)** | `110/110` | `110/110` | `110/110` | `30` §381 + `35` supplemental + `6` CLI + `39` real W17c-4090 step2 controls |
| **4. `student_worker` (65)** | `65/65` | `65/65` | `65/65` | `58` C-W1-6 + `4` W17b + `3` W17c `template_snapshot` worker/CLI controls |
| **5. `online` (41)** | `41/41` | `41/41` | `41/41` | `26` real slots (`19` chains, `69` templates, **`inner_checks=69`**) + `11` TFG + `4` audit negatives |
| **6. `closure` (179)** | `179/179` | `179/179` | `179/179` | `W14c_S2FIX389_W17C` closure verification (`156` negs audited, `9/9` rows) |
| **7. `external_cli` (61)** | `61/61` | `61/61` | `61/61` | External CLI preflight (`61` cases incl. `template_snapshot` & `ban_attestation` tampering) |
| **8. `direct_eval_api` (15)** | `15/15` | `15/15` | `15/15` | Direct `eval_flagship_v3_j2_v1_4` API contracts (`0.25` & `0.75` parents) |
| **TOTAL** | **`1,288/1,288`** | **`597/597`** | **`100%` (`8/8` dual)** | **`1,885` total test executions, `0` failures, `0` AST asserts across `29` `.py` files** |

---

## 4. Matching-Code Dual RTX 4090 (24 GB) GPU Verification (`authority = 11313247...`)

- **Phase 1 (Parallel GPU 0 + GPU 1, FP32, `TF32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `LAYERNORM_TYPE=torch`)**:
  - **GPU 0 (`RF00167` Rfam teacher)**: PASS in `97.52s`, `ACCEPT = ['rfam15_rf00167']`, `manifest_sha256 = 9dd9e38347e39c2e...`, `summary_sha256 = 112cac882c477efa...`.
  - **GPU 1 (`W15` 4-target TFG roster)**: PASS in `166.61s`, `ACCEPT = ['tfg_t1_rmdb_classic_002_add71_std_0001_dms_guided_top1']`, `manifest_sha256 = 1e6cb6aa84646910...`, `summary_sha256 = 234e2c2a5423c1f6...`.
- **Phase 2 (CPU Matching-Code W17c 3-Step / 26-Slot Schedule)**:
  - PASS in `6.9s`: `schedule_sha = df3df7a7d697992e...`, `source_sha = 4882ec809bbeabf2...`, `steps_sha = bc98b7c9c912d908...`.
- **Phase 3 (Parallel GPU 0 vs GPU 1 Deterministic `6u79` Eval, 10 cycles / 5 samples / 200 steps)**:
  - GPU 0 (`80.3s`) vs GPU 1 (`81.4s`): **`11/11` `.npz` arrays byte-for-byte identical**, `pred_coords max_abs = 0.0 Å`, `pred_npz_sha256 = dcb0435a225892e541d7fa25e88eabbf1162953960ca5edd9547417e39c58919` (byte-identical to W17b's `6u79` output!).
  - Transparent cross-hardware delta vs Node C H800 `eval_03` (`1aec0aed...`): `max_abs = 3.109e-4 Å`, `mean_abs = 3.069e-5 Å`.
- **Transparent VRAM Disclosure**: Full `crop=512` 2-GPU DDP 3-step student dry-run peaks at `28.5 GiB` allocated VRAM (`> RTX 4090 24 GB`); per Hub `§61`, NOT forced to OOM on 4090 and reserved for Node A `2× H800` Stage 1 Step 2,500 mid-check window (where all `crop=512` template chains are ALREADY covered by W17c's `81`-entry snapshot!).

---

## 5. Independent Verification Commands for Codex #2 (`§390` Final Audit)

```bash
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
W17C=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17c_w14c_cache_and_loop_closure

# 1. Cryptographic seal verification
(cd "$W17C" && sha256sum --strict --quiet -c SHA256SUMS && echo "SHA256SUMS OK")

# 2. Read-only independent validator in BOTH -B and -O -B (0 writes, 0 AST asserts, checks W17b/W17a/C-W1-6 intact)
CUDA_VISIBLE_DEVICES="" $PY -B "$W17C/qa/validate_w17c.py"
CUDA_VISIBLE_DEVICES="" $PY -O -B "$W17C/qa/validate_w17c.py"

# 3. Direct re-check of W17c online receipt counts (confirm 19 chains, 69 inner checks, 69 templates — no empty loop!)
$PY -B -c "
import json
for m in ('normal', 'optO'):
    d = json.load(open('$W17C/tests/regression_runs/NON_PRODUCTION_DEBUG_online_' + m + '/NON_PRODUCTION_DEBUG_on_cases.json'))
    print(m, d['n_cases'], d['n_online_slots'], d['total_protein_chains_audited'], d['total_templates_audited_with_mmcif_and_cache_sha256'], d['inner_template_checks_executed'], d['n_tpl_audit_negatives'])
"
```
