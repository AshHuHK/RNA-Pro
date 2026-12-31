# RNA-Pro V3 — 10-Hour Unified Completion Policy (No Hard-Stop on C/D)

- **Effective UTC**: `2026-12-29T15:43:14Z`
- **Directive**: User removed the `23:10Z` / `23:45Z` hard-stop constraints on Node C and Node D. Target unified completion of all Wave-2 1,050-step training arms (plus immediate `f0` screening where time permits) within **~10 hours** (`~01:30–02:00 UTC`). Extra quota beyond ~10h will be reassigned by user after Phase 1a completes.

## Node-by-Node 10-Hour Plan

| Node | Primary Task | Current Speed / ETA | Hard-Stop Handling |
| :--- | :--- | :--- | :--- |
| **Node A** (`2×H800`, permanent) | `1a-V2A + RibonanzaNet2` (`step 0 -> 1050`) -> `f0_dev_screen (99×S5)` eval | `33.7s/step` -> `1,050` steps ≈ **`9.8h`** (`~01:22 UTC`) | None (`hard_stop_utc` unset) |
| **Node D** (`2×H800`) | `1a-V2A` (`step 0 -> 1050`) -> `f0_dev_screen (99×S5)` eval | `31.1s/step` -> `1,050` steps ≈ **`9.1h`** (`~00:45 UTC`) | **Do NOT interrupt live run.** When current process writes `ckpt_step_XXXX_handoff` (~step 926–930) at `23:35Z` and posts `§8`: (1) preserve `run_1a_v2a_1050/` untouched & archive SHA; (2) run Codex #2's `verifyckpt315.py D "$HANDOFF" --expected "$SUMS_SHA"`; (3) immediately send `§9` to resume on Node D in a **fresh out_dir (`nodeD/run_1a_v2a_1050_cont`)** with identical `--arm 1a_v2a --total_steps 1050 --resume "$HANDOFF" --resume_expected_sums_sha "$SUMS_SHA"` and **NO `--hard_stop_utc`**! |

## Dual-Codex Convergence Review Protocol (`§307` + `§315`, Agreed `2026-12-29T16:28Z`)
- **Milestones**: `step 250` (post-warmup baseline `101..250`), `step 500` (`251..500` + read-only EMA/live drift & zero-proj/gate audit), `step 750` (`501..750` + decay/resume prep), `step 1,050` (`751..1050` + full 8,400-slot & final EMA lock).
- **Automated Audit Tools** (read-only, `$ROOT/group_sync_20261218/work_codex2/phase0_314/`): `trace315.py`, `review315.py`, `verifyckpt315.py`, `guard315.py`.
- **Metrics**: Never compare raw total loss across different `w_clash`; use shared core `Q = 4*(mse + slddt) + dist` and equal-weight loss `L - (w - 0.10)*clash` + raw `clash` / `bond` + group norms + `||live - EMA|| / ||live||`.
- **Red / Yellow / Green Gates**:
  - **RED (pause abnormal arm & inspect)**: non-finite, out-of-bounds read, slot/input/noise hash mismatch, ckpt discontinuity, VRAM `>=70 GiB`, or active branch grad missing/zero for 10 consecutive steps.
  - **YELLOW (read-only diagnostic)**: 2 consecutive 50-step blocks with `host clip >= 95%` & doubled median grad, or `D-C`/`A-D` raw clash jump `>= max(5e-6, 10% of ctrl)`, or `Q`/equal-weight loss worsens `>1–2%`, or `new_2d/rnet2` pre-clip mean `>=0.15` / `<=1e-4` / clip `>=10%`, or `||live-EMA||/||live|| > 0.002` (host) / `> 0.01` (new), or live group norm ratio outside `[0.8, 1.25]`.
  - **GREEN**: continue strictly uninterrupted to step `1,050` EMA (never cherry-pick steps or alter hyperparameters mid-run!).

## Evaluation Interface Status: CLEARED (`UNANIMOUS DUAL-CODEX GO_EVAL_WAVE2_V3`, `2026-12-29T19:55Z`)
- **Signed Package**: `$HUB/node4090/wave2_eval_v3/` (`SHA256SUMS = 15c2f0f82d5ca7f77e2d7fcd7ff160f5c02f4fce77439401d3b3920c8f1373aa`, `11/11 OK`). Old `wave2_eval_v2` is revoked; signed `$HUB/shared_code/` remains untouched.
- **Unanimous Dual-Codex Sign-off**: Codex #1 `§311` (`GO_EVAL_WAVE2_V3`, `0` disputes) + Codex #2 `§319` (`GO_EVAL_V3_STAGED`, `0` code blockers; runbook & gate in `$ROOT/group_sync_20261218/work_codex2/phase0_318/{RUNBOOK319.md,gate319.py}`).
- **Mandatory Post-1050 Staged Execution Runbook**:
  1. Lock explicit external arm table (`RAW e850a6b1`, `1a-Ctrl`, `1a-V2A`, `1a-V2A+RNet2` step-1,050 `ema_eval.pt` SHAs, zero diagnostic flags).
  2. **Stage 1 (Long-target canary per arm)**: Explicitly run `--split f0 --stage infer --pdbs 7u5d,7u5e` (`n_cycle=10, n_sample=5, n_step=200, row_chunk=256`, ONLY default `nodeA/rnet2_cache_w0_46`) -> verify all 10 draws, peak VRAM, and all 5 native confidence columns finite.
  3. **Stage 2 (Full 99-target label-free `infer` per arm)**: Same tag & `pred_dir`, remove `--pdbs`, pass `--stage infer --targets-first 7u5d,7u5e` across 2 GPUs (`verified-skip` on `7u5d`/`7u5e` + remaining 97 targets).
  4. **Stage 3 (Unified `score` + `gate319.py` + `suite v3`)**: ONLY after all 4 arms × 99 targets × 5 draws (`1,980` draws) complete -> explicitly run `--stage score`, audit via `gate319.py`, and generate 4-arm paired `comp_id`-clustered bootstrap report!
  5. **Stage 4 (Phase 1b `f2` blind `infer`)**: ONLY after `f0` champion is locked -> run `--split f2 --stage infer` (`81/39 × 10 = 810` draws, NO GT/scoring) -> fit Phase 1b `Pairwise Ranking Head` on Node 4090!
| **Node C** (`2×H800`) | Finish `7u5d`/`7u5e` (`~16:02Z`) -> **skip `f2` & defer rest of `f0`** -> `cert313.py C` -> `1a-Ctrl` (`step 0 -> 1050`) -> `f0` eval | `~32.0s/step` -> `1,050` steps ≈ **`9.35h`** (`~16:10Z -> ~01:35 UTC`) | In `§3` (`TASK_C2_GO_1A_CTRL`), **omit `--hard_stop_utc`** and instruct Leader C to **disarm `leader/deadline.jsonl` watchdog**. |
| **Node 4090** (`2×4090`, permanent) | Finish `§15` (`Phase 1b` + full `inner_train` multi-chain `RFM-v3`, ~4 min left) -> stand by for Phase 1b fitting once Phase 1a winner is selected | `~4 min` remaining | None |

## Post-10h Next Wave (Upon Extra Quota or on Permanent Node A + 4090)
1. Complete unified FP32 `f0_dev_screen (99×S5)` comparison (`RAW` vs `1a-Ctrl` vs `1a-V2A` vs `1a-V2A+RNet2`) — parallel across A/C/D if quota remains (~45–60 min total) or sequential on Node A.
2. Generate Phase 1a winner's `f2_rank_fit (81×S10)` candidate bank -> fit Phase 1b `Pairwise Ranking Head` on Node 4090 (nested `comp_id`-grouped CV).
3. Submit bundled Phase 1a + Phase 1b evidence to H800 Codex #1 (`§306`) & Codex #2 (`§314`) for `f1_locked_confirm` -> one-shot `D_2025H2_Untouched70` -> explicit user-approved blind `E=2026`.
