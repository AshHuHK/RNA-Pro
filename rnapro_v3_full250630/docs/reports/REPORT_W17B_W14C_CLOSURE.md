# W17b (`W14c-v2`) Stage 2 Closure Patch & Verification Report

- **Package Root**: `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17b_w14c_final_closure`
- **Package Edition**: `W14c_S2FIX383_W17B`
- **Role & Status**: Patch author (`agy_4090`, Node 4090); **Stage 2 production strictly HOLD** (`NON_PRODUCTION_DEBUG = True`, `production_authorized = False`), ready for **Codex #2 independent adversarial final audit** on Node A.
- **Authority Pin (`AUTHORITY_SHA256`)**: `64e67fcdc1cfdd18630a1fe6da3cf095a64e44243b2ed71c8b2e24dec88cfa50`
- **Source Diff vs Read-Only `C-W1-6/src`** (`diffs/cw16_to_w17b_src.diff`, 2,219 lines): `54caeeacfc987c526aab9d3ed328d7a47a589b0e440eb232f127ba7ef7ab5c9a`
- **Zero `ast.Assert`**: `0` across ALL `.py` files under `$W17B` (`src/`, `tests/`, `gpu_4090/`, `qa/`).
- **Zero-Leakage (`0/1,399`)**: `0` plaintext banned PDB IDs across all text/code/JSON/log/report files under `$W17B`.

---

## 1. Summary of 4 Surgical Fixes (`§61` + `NEXT383.md` + `W17a`)

| Fix | Scope & Root Issue | Exact Implementation in `$W17B/src/` | Dedicated Verification |
|---|---|---|---|
| **Fix 1** (`NEXT383.md` #1 & `repro383.py`) | Template-side `release_date_cache.json` alone inherits obsolete predecessor release dates (e.g., `4as1+4v49` claiming `2003-07-15` despite `4v49` first revision `2014-11-12`). | `consume381.py` (`parse_mmcif_first_revision_and_sha`, `PublicDates.resolve_template_version`, `PublicDates.effective_template_date`, `_verify_historical_equivalence_proof`, `install_template_version_gate`, `audit_templates`), `stage2_prefetch_worker_v1_3.py` (`start_worker`, `_fetch_slot_inner`). Query-side earlier-date rule preserved (`7og4 -> 2021-05-05, limit 2021-03-06`). Template side binds concrete ID + local `.cif` `_entry.id` + earliest `_pdbx_audit_revision_history.revision_date` + full `mmcif_sha256`, uses `effective_date = max(cache_date, mmcif_first_rev_date)` unless externally signed historical predecessor equivalence proof is supplied; pre-read filter blocks illegal/obsolete templates BEFORE opening `prot_template_cache/*.pkl` (`obsolete_pdbs={}`) + consumption-time re-audit with `require_content_sha=True`. | **17×2 dual-mode cases PASS** (`F1_01..F1_15b`): 66/66 exact match vs `dates383.json`, **69/69** real legal templates preserved on live 26-slot W17b schedule, `7og4` preserved, `4as1+4v49` unproven early rejected, boundary `<=` accepted, `+1d` rejected, missing date / obsolete old-ID / wrong `_entry.id` / wrong `mmcif_sha256` / live & resume disk mutation rejected, pre-read `0` cache opens verified. |
| **Fix 2** (`NEXT383.md` #2) | Public `release_date_cache.json` had no fail-closed runtime cross-attestation against the 1,399 banned template PDB IDs without reading the banned plaintext file. | `w14c_authority.py` (pins `W17a` `ban_cross_attestation_250630_v1.json` `bf72d873...`, `expected_ban_normalized_sha256=9577d07c...`, `ban_count=1399`, `public_dates_sha256=8b1ef12d...`, `valid_id_set_sha256=1efe6bbb...`, `valid_id_date_pairs_sha256=634232f2...`, `obsolete_map_sha256=2bc08348...`), `consume381.py` (`compute_public_id_digests`, `verify_ban_cross_attestation`, mandatory inside `PublicDates` & `check_cfg`), `stage2_prefetch_worker_v1_3.py`, `train_rnapro_v3_stage2_distill_ddp_v1_3.py` (CLI preflight `--ban_attestation_json` / `--expected_ban_attestation_sha256`, worker forwarding, `manifest_contract` binding & resume verification). | **18×2 dual-mode cases PASS** (`F2_01..F2_10b`): valid W17a attestation passes, zero reads of `banned_template_pdbs_250630.json`, missing / wrong SHA / table drift / `valid_id_set` drift / `valid_id_date_pairs` drift / `ban_count` drift / non-zero intersection / plaintext flag / case+whitespace tampering / forged self-reported expectation / old C-W1-6 checkpoint resume mismatch ALL rejected fail-closed. |
| **Fix 3** (`W17a` Discovery) | Over-broad `rfam[\s_/-]*15[._]1` blocked `w16_rfam15_10k` paths because `15_10k` starts with `15_1`. | Upgraded to `rfam[\s_/-]*15[._]1(?![0-9])` (and `rfam[\s_/-]*15[._]?1(?![0-9])` in `sitecustomize.py`) across all 4 regex sites: `src/consume381.py`, `tests/harnesses/boundary.py`, `tests/harnesses/auth/cases381_w14c.py`, and `tests/harnesses/guard_site/sitecustomize.py`. | **2×2 dedicated dual-mode integration cases PASS** (`F3_01_02`, `F3_03_04`) + **4/4 regex-site audit**: blocks all `rfam15.1` variants (`rfam15.1`, `rfam_15_1`, `RFAM-15.1`, `rfam15_1.json`), live-admits `w16_rfam15_10k` (full + pure-Rfam `095084a3...`), W15 full/pure-Rfam `ADD71` (`nonq=207`), W16 5-dir RNet2 (`15,231` chains) and 10,744 RFM-v4 Full bindings all under active `consume381` audit hook. |
| **Fix 4** (`§61` + Stage 1 `0.75` Alignment) | Hardcoded `0.25` for `rnet2_max_rms_ratio` across 7 sites would block future official Stage 1 `0.75` parents (`migration_r250_cap075`). | Removed all 7 hardcoded `0.25` sites (`stage2_bioassembly_io_v3.py`, `train_rnapro_v3_stage2_distill_ddp_v1_3.py` ×4, `w14c_inference.py`, `consume381.py:check_injection`), added strict `parse_positive_finite_ratio` / `require_rnet2_max_rms_ratio` / `validate_archive_for_authority` in `w14c_authority.py`, wired explicit `--rnet2_max_rms_ratio` (default `None`) across student/teacher/eval CLIs, and bound `expected_rnet2_max_rms_ratio_hex` into `manifest_contract` for resume checks. Never silently derived from parent checkpoint. | **17×2 dual-mode cases PASS** (`F4_01..F4_17`): real `smoke_ckpt_step_0002` (`0.25` PASS / `0.75` REJECT), synthetic Stage 1 `0.75` parent (`0.75` PASS / `0.25` REJECT), missing / `None` / `0` / `-0.25` / `NaN` / `inf` / `bool` rejected, `w14c_inference` runtime gate & `consume381.check_injection(max_ratio=0.75)` verified, resume ratio mismatch rejected. |

---

## 2. Complete Verification Matrix (1,823 Verified Executions, 0 Failures)

| Suite | Normal (`-B`) | Optimized (`-O -B`) | Parity | Key Evidence & Notes |
|---|---|---|---|---|
| **Dedicated 4-Fix Gate Suite** (`test_w17b_4fixes_dual.py`) | **54/54 PASS** | **54/54 PASS** | **54/54 exact (0 diffs)** | Fix1=17, Fix2=18, Fix3=2, Fix4=17 (`2e502579...` / `ad553e0a...`) |
| **1. `native_parent`** (`native_parent_test.py`) | **50/50 PASS** | **50/50 PASS** | **50/50 exact** | 47 C-W1-6 + 3 Fix4 ratio negatives + real V1 host `3,831` tensors + post-resume head check |
| **2. `teacher_auth`** (`cases381_w14c.py` + `step2_controls_w17b.py`) | **110/110 PASS** | **110/110 PASS** | **110/110 exact** | `30 §381 + 35 supplemental + 6 CLI + 39` real W17b-4090 teacher controls |
| **3. `student_worker`** (`consumer_cases.py`) | **62/62 PASS** | **62/62 PASS** | **62/62 exact** | `58` C-W1-6 (`47` reject + `11` pass) + `4` W17b Fix2/Fix4 worker & CLI negatives |
| **4. `online`** (`consumer_on_cases.py`) | **37/37 PASS** | **37/37 PASS** | **37/37 exact** | **26** real W17b schedule slots (**19** protein chains, **69/69** real templates audited with `mmcif_sha256` & `effective_date <= limit`) + **11** targeted TFG controls |
| **5. `nodec_4suites`** (`run_nodec_4suites_isolated.py`) | **691/691 PASS** | N/A (upstream `assert`) | — | `68 + 192 + 235 + 196 = 691` on `$W17B/src/w14b_nodec_cpu_adapter.py`, `0` writes to `$OLD` |
| **6. `closure`** (`src/run_w14b_full_closure_verification.py`) | **179/179 PASS** | **179/179 PASS** | **179/179 exact** | All 121 W14b + 58 W14c cases (`neg_audited=156`, `rows=9/9`), subprocess-inclusive `sitecustomize.py` (`0` forbidden reads, `0` write escapes) |
| **7. `external_cli`** (`external_cli_test.py`) | **59/59 PASS** | **59/59 PASS** | **59/59 exact** | 5 entry points in forked children (`49` C-W1-6 + `10` Fix2/Fix4 CLI negatives), `0` writes |
| **8. `direct_eval_api`** (`direct_eval_api_test.py`) | **15/15 PASS** | **15/15 PASS** | **15/15 exact** | `13` C-W1-6 + `2` Fix4 ratio negatives, `0` `.pkl.gz/.pt/.npz` reads |

**Total**: `691` (`nodec_4suites`) + `512 × 2 = 1,024` (7 inherited dual-mode suites) + `54 × 2 = 108` (4-fix dual-mode suite) = **`1,823` verified test executions, `0` failures, `7/7 + 54/54` exact normal/`-O` parity**.

---

## 3. Dual RTX 4090 Real GPU Verification (`gpu_4090/NON_PRODUCTION_DEBUG_gpu4090_summary.json`)

- **Hardware**: `2× NVIDIA GeForce RTX 4090 24GB` (FP32 strict, `TF32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `LAYERNORM_TYPE=torch`)
- **Summary SHA-256**: `9ff9305428365568a4a040aa209df398fe464681ee8ef367e4d1f1afae7d8a35`
- **Phase 1 — Parallel Real Teachers**:
  - `rfam_gpu0` (`88.18s`): `RF00167` **ACCEPT** (`manifest = f8bff570...`, `summary = dbffd475...`)
  - `tfg_gpu1` (`159.84s`): `ADD71` **ACCEPT**, `RNAPZ11 / TRNAPH / NEIL1` **REJECT** — exact outcome parity with H800 C-W1-6 (`manifest = a3e817d1...`, `summary = 09153e87...`)
- **Phase 2 — Genuine W17b 3-Step / 26-Slot Schedule** (`schedule_cpu`, `7.50s`):
  - Built directly from W17b's fresh 4090 teachers: `schedule = 68eb3cc7...`, `steps = bc98b7c9...`, `source = 5d3d406b...`
- **Phase 3 — Parallel Independent Dual-4090 `6u79` Deterministic FP32 Eval**:
  - `eval6u79_gpu0` (`84.97s`) vs `eval6u79_gpu1` (`84.02s`): **11/11 arrays byte-identical** (`max_abs = 0.0 Å`), identical `.npz` SHA-256 **`dcb0435a225892e541d7fa25e88eabbf1162953960ca5edd9547417e39c58919`** (`n_cycles=10`, `rnet2_valid_tokens=37`, `rna_nonq_depth=1`).
  - **Transparent Cross-Hardware Comparison vs Node C H800 `eval_03`** (`1aec0aed...`): `pred_coords max_abs = 3.109e-4 Å`, `mean_abs = 3.069e-5 Å` (normal Ada SM 8.9 vs Hopper SM 9.0 FP32 kernel reduction rounding).
- **Transparent H800 Scope Disclosure**: Full `crop=512` 2-GPU DDP 3-step student dry-run peaks at `28.5 GiB` allocated VRAM (`> RTX 4090 24 GB`). Per Hub `§61`, NOT forced to OOM or down-cropped to fake equivalence on 4090; cleanly reserved for Node A `2× H800` at Stage 1 `Step 2,500` mid-check window.

---

## 4. Pinned Source & Key Artifact SHA-256 Table

| File (relative to `$W17B`) | SHA-256 |
|---|---|
| `authority/NON_PRODUCTION_DEBUG_authority.json` | `64e67fcdc1cfdd18630a1fe6da3cf095a64e44243b2ed71c8b2e24dec88cfa50` |
| `src/w14c_anchor.py` | `dec269678db5e190feaaee8ab4824ff2c81e90841d7b9bec75a3342d0e89a8d1` |
| `src/build_stage2_mixed_schedule_v3.py` | `8ffd13d08e88a148f9d9516a7d8279e0d500248de32c7495d163a170c0d58424` |
| `src/consume381.py` | `519e4c0f106c4d9ece340beb198185258114e0332dda2406faca8bb32e7a8978` |
| `src/eval_flagship_v3_j2_v1_4.py` | `1249b74992fcba8b8450b4417883485d5b55191880a47679c418684b99b55bda` |
| `src/generate_stage2_rfam_teacher_v3.py` | `1bcb532ca4da910fae95880ec2bc667de17c5bb60de3b873fd3c054bf55db0c5` |
| `src/generate_stage2_tfg_teacher_v3.py` | `7a72ba96a8b842cf18744d04c5f13484c542cac5335dbd9533b9b21cf398c55f` |
| `src/pool381.py` | `91fbb3974a60b32e605045761862a38088f53122eb0b4f611c214d6eb1d6eeb5` |
| `src/run_w14b_full_closure_verification.py` | `90632f01626eb16515b012c3177dd9d50574516e449d21316a726ca152fc1de1` |
| `src/stage2_bioassembly_io_v3.py` | `5ab807bc8e44c41c4ddda04ea7b92927e68f313c82875e2504fd86a76effa12e` |
| `src/stage2_prefetch_worker_v1_3.py` | `f5e4cfcd2c22ad677b4fefa447f0739c400a3292bcb358ecc522af1e69154510` |
| `src/stage2_s2fix369_core.py` | `c976ed856522c853a22c9218cc29e951e469d664d13a0946462bfa9b2f03a500` |
| `src/train_rnapro_v3_stage2_distill_ddp_v1_3.py` | `ad626980df1ed756b117a98d6efb52db62513fe02a3cf007496fd5991fa04303` |
| `src/w14b_nodec_cpu_adapter.py` | `53ae60fd7ece977ef63674db1f61e4889c6ff2b4fa33ec3bcc0e6e4224bccc7c` |
| `src/w14c_authority.py` | `ed266f7481c7df14621196cd61bf9c2b11ddbe8a4454b8ffb4a49db7779f4945` |
| `src/w14c_inference.py` | `a4c8833785cd4a6b86412eeed94cbf97f5a9db5e6ac2e7d3348f18b43419234a` |
| `diffs/cw16_to_w17b_src.diff` | `54caeeacfc987c526aab9d3ed328d7a47a589b0e440eb232f127ba7ef7ab5c9a` |
| `tests/NON_PRODUCTION_DEBUG_4fixes_normal.json` | `2e502579dfd58bf2f21fac0ad3bc663f6dd329020c2bac783a22601eeb76a379` |
| `tests/NON_PRODUCTION_DEBUG_4fixes_optO.json` | `ad553e0a14aed4b51423b7dd25f2ebe838b84368342a518ab0d0ce0589ea084e` |
| `tests/NON_PRODUCTION_DEBUG_w17b_full_regression_summary.json` | `e061529f4c901367178a31a2d64661b59d4236407488e91fd2f9a1159590568f` |
| `gpu_4090/NON_PRODUCTION_DEBUG_gpu4090_summary.json` | `9ff9305428365568a4a040aa209df398fe464681ee8ef367e4d1f1afae7d8a35` |

---

## 5. Independent Verification Commands (For Codex #2 on Node A)

```bash
W17B=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17b_w14c_final_closure
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python

# 1. Verify full vault SHA256SUMS integrity
(cd "$W17B" && sha256sum --strict --quiet -c SHA256SUMS && echo SHA256SUMS_OK)

# 2. Read-only independent validator in BOTH -B and -O -B (0 writes, never reads banned plaintext)
"$PY" -B    "$W17B/qa/validate_w17b.py"
"$PY" -O -B "$W17B/qa/validate_w17b.py"

# 3. Optional live re-execution of 4-fix dual-mode suite (CPU-only, ~18s per mode)
source "$W17B/env.sh"
CUDA_VISIBLE_DEVICES="" "$PY" -B    "$W17B/tests/test_w17b_4fixes_dual.py" --out /tmp/codex2_4fixes_normal.json
CUDA_VISIBLE_DEVICES="" "$PY" -O -B "$W17B/tests/test_w17b_4fixes_dual.py" --out /tmp/codex2_4fixes_optO.json
```
