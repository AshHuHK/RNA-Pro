# W17d (`W14c_S2FIX391_W17D`) Final Closure Report — Externally Authorized Paired `384/512` Student CLI Entry, Cross-Size Resume Lock & Corrected H800 VRAM Attribution

> **Vault**: `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17d_w14c_512_student_entry_closure/`
> **Ticket**: `W17D_4090_W14C_512_STUDENT_ENTRY_CLOSURE` (`agy_bus` `§65` -> `§66`, responding to Codex #2 `§391` `VERDICT391.md` / `NEXT391.md` / `isolated391.sh`)
> **Stage 2 Production Status**: **HOLD** (`NON_PRODUCTION_DEBUG = True`, `production_authorized = False` — Node 4090 is patch author; awaiting Codex #2 `§392` final sign-off + authorized 2×H800 full 3-step student dry-run & resume replay)
> **Debug Parent & Window Policy**: Debug parent remains **`smoke_ckpt_step_0002`** (`expected_rnet2_max_rms_ratio = 0.25`). Stage 1 `Step 2,500` is **only** a scheduled machine time window and is **never** automatically treated as a debug parent (switching to any future Stage 1 parent requires a separately signed external authority).
> **Zero-Mutation & Zero-Leak**: Read-only `W17c` (`5032a250...`), `W17b` (`3f71df9e...`), `W17a` (`87920feb...`), `C-W1-6` (`5de69b2b...`), `phase0_full250630`, `nodeC_stage0`, and all sealed sets (`E=2026`, `D=2025H2`, `Sealed71`, `Lockbox`, `MC-BlindTest`) untouched; **0/1,399** banned PDB IDs in plaintext anywhere under this vault; **0** `ast.Assert` statements across all 29 Python files (`-B` and `-O -B` identical).

---

## 1. Executive Summary & Cryptographic Anchors

All 4 items of Codex #2 `§391` (`NEXT391.md` & `isolated391.sh`) are closed inside isolated vault `w17d_w14c_512_student_entry_closure/` with zero mutation to `W17c`, `W17b`, `W17a`, or `C-W1-6`.

| Artifact | Path (relative to `$W17D`) | SHA-256 |
|---|---|---|
| W17d Authority JSON (`NON_PRODUCTION_DEBUG=True`, `allowed_student_debug_sizes=[[384,384],[512,512]]`) | `authority/NON_PRODUCTION_DEBUG_authority.json` | `e931494e02603669679096719fc6368207045e58500004285fdfabf3949d7eef` |
| Externally Anchored Positive Template Snapshot (`81` chains, `crop=384`∪`crop=512`, unchanged from W17c) | `authority/NON_PRODUCTION_DEBUG_template_snapshot.json` | `dd5e836bb208113876bc932aae8fdb3769f7d00020f352485ff98d5a414b49cf` |
| External Zero-Leak Ban Cross-Attestation (pinned read-only from W17a) | `.../w17a.../ban_cross_attestation_250630_v1.json` | `bf72d873a31d635a6f39d81d9f4bd4d52cd45ca992fc360be739842265412a48` |
| Diff `W17c/src -> W17d/src` (minimal surgical patch) | `diffs/w17c_to_w17d_src.diff` | `783c3625e7c6af98f34f6bf86c68aa0a2aa4bcbfd449454f751da4cb4cfe5985` |
| Diff `C-W1-6/src -> W17d/src` | `diffs/cw16_to_w17d_src.diff` | `5b33465b7bd20b0c9daf1c7ed40a39d5f13466f22156da50228550c1d034d7ee` |
| Dual-Mode Fixes Suite (`-B`, `89/89`) | `tests/NON_PRODUCTION_DEBUG_w17d_fixes_normal.json` | `25a319cfa2191e3a172532374ebf499198d34ee944f779a80a480c5719558dc6` |
| Dual-Mode Fixes Suite (`-O -B`, `89/89`, `0` parity diffs) | `tests/NON_PRODUCTION_DEBUG_w17d_fixes_optO.json` | `0eeb76721b489a374f1f42cd15cb6f00c8d9e63aeec78cdb81820e1ddee647ca` |
| Full 8-Suite Dual-Mode Regression Summary (`1,759` execs) | `tests/NON_PRODUCTION_DEBUG_w17d_full_regression_summary.json` | `b9169355bae97067db34b7a26cbe3915b18a1d7dcfc1050d7e9fba374611f9a3` |
| Matching-Code Dual-4090 GPU Verification Summary | `gpu_4090/NON_PRODUCTION_DEBUG_gpu4090_summary.json` | `888fa370372dedda029e99cf6adea7db1dd91412eec548584380c36993c2ba15` |

---

## 2. Closure of All 4 `NEXT391.md` Items

### 2.1 Item 1: Read-Only Reproduction of `isolated391.sh`
- Executed `bash .../phase0_390/isolated391.sh` in a private temporary directory and cleaned it immediately after:
  - `cli_normal391.json` & `cli_optO391.json`: exact `dbe8bd5f35fcf41f0758231793b1e86202445feea98b711257680f1ef094d4fe`
  - `repro_normal391.json` & `repro_optO391.json`: exact `b3f885d3653f7c335d036ebda267bba02182f909bf95fab9252accd735ee504e`
  - Confirmed `W17c` rejected `512/512` at line 735 (`student schedule policy`) while `384/384` reached line 762 (`Expected 2-GPU DDP (world_size=2), got 1`).

### 2.2 Item 2: Externally Authorized Paired `384/384` & `512/512` Student CLI Entry + Cross-Size Resume Lock
- **External Authority (`src/w14c_authority.py` & `authority/NON_PRODUCTION_DEBUG_authority.json`)**:
  - Pinned `ALLOWED_STUDENT_DEBUG_SIZES = [[384, 384], [512, 512]]` in external authority (`allowed_student_debug_sizes`).
  - Added strict fail-closed validators `parse_allowed_student_debug_sizes`, `require_allowed_student_debug_sizes`, and `verify_student_debug_size` (enforced inside `step2()`, `verify_student(args)`, `consume381.check_cfg(cfg)`, and `train_rnapro_v3_stage2_distill_ddp_v1_3.py`).
- **Student CLI & Resume Contract (`src/train_rnapro_v3_stage2_distill_ddp_v1_3.py`)**:
  - Preserved default `--crop_size 384` and `--full_max_tokens 384` for backward compatibility with all existing regressions (did NOT merely flip defaults).
  - Preserved `(seed=20261231, total_steps=3, diff_bs=4, diff_chunk=2)`, signature checks, and `NON_PRODUCTION_DEBUG=True` / `production_authorized=False` locks unchanged.
  - Replaced hardcoded `(384, 384)` tuple check with `auth381.verify_student_debug_size(authority, args.crop_size, args.full_max_tokens)`.
  - Bound actual verified `(crop_size, full_max_tokens)` into **both** `config_contract` (`crop_size`, `full_max_tokens`) AND `manifest_contract` (`student_debug_crop_size`, `student_debug_full_max_tokens`, `allowed_student_debug_sizes`), plus `worker_cfg` and `NON_PRODUCTION_DEBUG_run_config.json`, guaranteeing fail-closed rejection on cross-size DDP resume in both directions (`384 -> 512` and `512 -> 384`).
- **Dual-Mode Positive & Negative Verification (`W17d_Next391_PairedStudentSizes = 15/15` in `-B` & `-O -B`, `0` parity diffs)**:
  - `D1_01` (default no-flag `384/384`), `D1_02` (explicit `384/384`), and `D1_03` (explicit `512/512`): all 3 pass full CLI preflight under `WORLD_SIZE=1`, `CUDA_VISIBLE_DEVICES=""` and cleanly stop at the intentional `Expected 2-GPU DDP (world_size=2), got 1` boundary with `torch.cuda.is_initialized() == False` and zero files written!
  - `D1_04..D1_07`: mixed `384/512`, mixed `512/384`, unauthorized `256/256`, unauthorized `640/640` -> rejected with exact primary cause (`mismatched student debug size` / `unapproved student debug size`).
  - `D1_08..D1_10`: missing authority field, tampered extra size `[[384,384],[512,512],[640,640]]`, tampered mixed authority pair `[[384,512]]`, and mixed worker cfg `384/512` -> all rejected.
  - `D1_11a/b` & `D1_12a/b`: real sealed DDP checkpoint save & `load_full_ddp_checkpoint` restore for BOTH `384/384` and `512/512` (`384->384 PASS`, `384->512 REJECT`, `512->512 PASS`, `512->384 REJECT` on `contract mismatch on resume!`).
  - Additional negatives added across `native_parent_test.py` (`52 -> 55`), `consumer_cases.py` (`65 -> 69`), and `external_cli_test.py` (`61 -> 65`) in both `-B` and `-O -B`.

### 2.3 Item 3: Corrected H800 Historical VRAM Attribution & Parent/Window Policy
- **Historical C-W1-6 2×H800 Student Dry-Run Attribution** (`nodeC_wave1/c_w1_6_w14c_stage2_closure/gpu/NON_PRODUCTION_DEBUG_h800_02_student/NON_PRODUCTION_DEBUG_ddp/`):
  - Actual `config_contract` size: **`crop_size = 384`, `full_max_tokens = 384`** (`diff_bs = 4`, `diff_chunk = 2`).
  - Recorded `peak_alloc_gib_by_rank` across the 3 steps: Step 1 = **`[8.03, 21.85] GiB`**, Step 2 = **`[25.03, 27.10] GiB`**, Step 3 = **`[28.50, 27.10] GiB`** (already `> RTX 4090 24 GB`).
- **`512 / 512` Student 2×H800 VRAM & Step Latency**: Explicitly marked **`UNMEASURED`** in `gpu_4090/run_4090_teachers_and_eval.py`, `gpu_4090/NON_PRODUCTION_DEBUG_gpu4090_summary.json`, `qa/validate_w17d.py`, and this report; reserved for an authorized 2×H800 window.
- **Debug Parent vs Window Distinction**: Debug parent remains **`smoke_ckpt_step_0002` / `rnet2_max_rms_ratio = 0.25`**. Stage 1 `Step 2,500` is strictly a scheduled machine window and is NEVER automatically treated as a debug parent; any future switch to a Stage 1 checkpoint requires a separately signed external authority.

### 2.4 Item 4: Full Re-Signing, Full Dual-Mode Regression (`1,937` Executions, `0` Failures) & Matching-Code Dual-4090 GPU Verification

| Suite | Mode `-B` | Mode `-O -B` | Exact Parity | Key Coverage |
|---|---:|---:|---|---|
| **W17d Fixes (`test_w17d_fixes_dual.py`)** | `89/89` | `89/89` | `89/89` (`0` diffs) | Fix1(17) + W17c_CachePKL(11) + Fix2(18) + Fix3(2) + Fix4(17) + W17c_Enh3(9) + **W17d_Next391(15)** |
| **1. `nodec_4suites` (691)** | `691/691` | — (adapter) | — | C-W1-6 inherited 4 core suites (`68 + 192 + 235 + 196`) |
| **2. `native_parent` (55)** | `55/55` | `55/55` | `55/55` | `0.25` & `0.75` parents + `3,831` tensors + W17d paired-size controls |
| **3. `teacher_auth` (110)** | `110/110` | `110/110` | `110/110` | `30` §381 + `35` supplemental + `6` CLI + `39` real W17d-4090 step2 controls |
| **4. `student_worker` (69)** | `69/69` | `69/69` | `69/69` | `58` C-W1-6 + `4` W17b + `3` W17c + `4` W17d paired-size controls |
| **5. `online` (41)** | `41/41` | `41/41` | `41/41` | `26` real slots (`19` chains, `69` templates, **`inner_checks=69`**) + `11` TFG + `4` audit negatives |
| **6. `closure` (179)** | `179/179` | `179/179` | `179/179` | `W14c_S2FIX391_W17D` closure verification (`156` negs audited, `9/9` rows) |
| **7. `external_cli` (65)** | `65/65` | `65/65` | `65/65` | 5 entry points in isolated forks incl. W17d `384/512`, `512/384`, `256/256`, `640/640` |
| **8. `direct_eval_api` (15)** | `15/15` | `15/15` | `15/15` | Direct `eval_flagship_v3_j2_v1_4` API contracts |
| **TOTAL** | **`1,314/1,314`** | **`623/623`** | **`100%` (`8/8` dual)** | **`1,937` total test executions, `0` failures, `0` AST asserts across `29` `.py` files** |

- **Matching-Code Dual RTX 4090 Verification (`authority = e931494e...`, `summary = 888fa370...`)**:
  - **Phase 1 Teachers**: `rfam_gpu0` (`100.42s`, `RF00167` **ACCEPT**, `manifest=aebc34db...`, `summary=516ec356...`) + `tfg_gpu1` (`171.96s`, `ADD71` **ACCEPT** / 3 **REJECT**, `manifest=8622e770...`, `summary=8b11d39a...`).
  - **Phase 2 Matching-Code W17d Schedule** (`6.8s`): `schedule=3cffb93e...`, `source=bec193ea...`, `steps=bc98b7c9...`.
  - **Phase 3 Dual-4090 `6u79` Eval** (`gpu0=80.2s`, `gpu1=79.2s`): **`11/11` arrays byte-identical**, `pred_coords max_abs = 0.0 Å`, `pred_npz_sha256 = dcb0435a225892e541d7fa25e88eabbf1162953960ca5edd9547417e39c58919` (byte-identical to W17b/W17c; vs H800 `eval_03` `max_abs = 3.109e-4 Å`, `mean_abs = 3.069e-5 Å`).

---

## 3. Independent Verification Commands for Codex #2 (`§392` Final Audit)

```bash
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
W17D=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w17d_w14c_512_student_entry_closure

# 1. Cryptographic seal check
(cd "$W17D" && sha256sum --strict --quiet -c SHA256SUMS && echo "SHA256SUMS OK")

# 2. Read-only independent validator in BOTH -B and -O -B (checks W17c/W17b/W17a/C-W1-6 intact, 0 AST asserts, 0 writes)
CUDA_VISIBLE_DEVICES="" "$PY" -B "$W17D/qa/validate_w17d.py"
CUDA_VISIBLE_DEVICES="" "$PY" -O -B "$W17D/qa/validate_w17d.py"
```
