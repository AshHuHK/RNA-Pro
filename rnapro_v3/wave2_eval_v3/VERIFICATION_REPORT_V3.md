# Wave-2 Safe Evaluation Release Verification Report (`wave2_eval_v3.0`)

> **Release Scope**: Independent, self-contained final hardened Wave-2 evaluation package under `$HUB/node4090/wave2_eval_v3/` integrating **100% of Dual-Codex (`§309` + `§315` + `§317`) fixes** (`prediff317.patch`, `offload317.patch` + `row_chunk=256`, `bank317.py` 8-way attribution/anti-tamper/pre-conversion checks, strict split/draw/cache/mode locks, and `--targets-first 7u5d,7u5e`) — with **ZERO modifications** to `$HUB/shared_code/`, `wave2_eval_v2/`, `diag_long_conf_7u5d/`, `Protenix_v3/`, `nodeA/`, `nodeC/`, `nodeD/`, or any previously signed vault!
> **Target Action**: Ready for H800 Dual-Codex (`§310` / `§318`) review at the `20:25 UTC` (`step 500`) checkpoint to issue formal evaluation `GO` and lift the evaluation `HOLD`.

## 1. Summary of All `v2 -> v3` Fixes (Resolving Every `§309` / `§317` Finding)

| Fix ID | Upstream Finding | Resolution in `wave2_eval_v3` |
|---|---|---|
| **Fix 1 (`prediff317.patch`)** | `v2` omitted trained scalar protein gate `ctx["g"]` in `sparse_prediff_refine` (`0.129` drift on trained RNP/MIXED). | `long_target_safe_eval_v3.py` explicitly multiplies `z_sub + ctx["g"] * (z_sub_out - z_sub)` (raises `KeyError` if `g` omitted). Furthermore, `L <= 2000` (all `97/99` short/medium `f0` targets) executes native dense `rnet2_s/z_inj`, lazy per-block dense `rfm_head_blocks` (`12x` less VRAM than `precompute_block_deltas`), and `base.refine_pair` for **`0.0` bitwise exactness**, while `L > 2000` executes the `parity317`-verified (`<= 4.77e-7`) sparse kernels! |
| **Fix 2 (`offload317.patch` + `row_chunk=256`)** | Outer caller kept `z_diff` alive during diffusion (`8.0313 GiB` leaked on `L=4104`); default `row_chunk=512` sat near `511` cap. | Single-owner handoff `z_diff_owner = [z_diff]; del z_diff` pops & frees GPU `z_diff` (`8.0313 GiB`) during diffusion; `prepare_cache_safe` and `run_diffusion_and_confidence_long_safe` lock default `row_chunk = 256` (`max_tile_numel = 268,959,744 << 2^29`, `4090`-verified `18.115 GiB`). |
| **Fix 3 (`bank317.py` + `§309` 8-way locks)** | `stage_score` checked only 5 fields & read `pred_npz` path from meta; `resume` missed 4 auxiliary/template tamper cases; `loaders.py` converted dicts & sliced before multiplicity checks. | `guard315_v3.py::verify_bank_strict` & `exact_raw_rows` enforce ALL 8+1 tamper checks (`run`, `step`, `tape`, `path`, `native`, `auxiliary`, `new template`, `secondary count`, `nan_auxiliary_gpde`) in **BOTH** `stage_infer` (resume & pre-commit) AND `stage_score` from trusted config/inputs/bank_root; `loaders.py` calls `exact_raw_rows` BEFORE dict conversion or slicing; `suite/` adds single-arm uniformity + `audit_cross_arm_consistency` (shared inputs/tapes/templates, distinct `run_config_sha256`). |
| **Fix 4 (Split / Draw / Cache / Mode / Step / Priority Locks)** | `f0` and `f2` allowed swapping `S=5/10`; `f2` defaulted to `both` (silently computing GT); `f0` mounted `f2` RNet2 cache by default. | `--split f0` strictly locks `n_sample=5` and mounts `nodeA/rnet2_cache_w0_46` ONLY (hard-rejects `f2` cache); `--split f2` strictly locks `n_sample=10`, mounts `nodeA+f2`, and defaults `--stage` to pure label-free **`infer`** (blocks `score`/`both` unless `--authorize_f2_score` is explicitly passed); formal steps locked to `{0, 1050}` (diagnostic steps require `--allow_diag_step`); `--targets-first 7u5d,7u5e` prioritizes long targets at indices `0, 1`; strict 5-col finite native export (`zero NaN placeholders`). |

## 2. Independent Verification Results (`verification_v3.json`, `all_pass = true`, `990.29s`)

### T1 — Real `ckpt_step_0250/ema_eval.pt` Parity (`Node A / D / C`, `24/24` + `5` Chunk Widths)
- Verified read-only `SHA256SUMS` on all three step-250 checkpoints:
  - `A`: `69aacbac2dd92629...` (`g = 0.501977`) · `D`: `7c2dbc5de7b46122...` (`g = 0.501894`) · `C`: `107f414dc24edb4f...` (`g = 0.501826`)
- **`24/24` cases (`A/D/C` × `{near, far}` × `{protein=True, False}` × `{dense, forced-sparse}`) PASS**:
  - `max_fixed_prediff_diff = 4.77e-7` (eliminated `v2`'s `0.129381` drift!), `max_rfm12_diff = 4.77e-7`, `max_rnet2_diff = 0.0`, `max_outside_rna_diff = 0.0`, explicit `ctx["g"]` required (`KeyError` on omission).
- **`prepare_cache_safe` 5 chunk widths (`1, 7, 16, 47, 67`) vs native `DiffusionConditioning`**: **`0.0` rel err** on all 5 widths.

### T2 — `guard315` (`32+5`) + `bank317` (`9/9` + `2/2` Raw) + Full-99 `suite` (`495/495` + `15/15` + Cross-Arm) + CLI Locks
- **`guard315_v3` vs read-only `regression315.json`**: Exact **`32/32` negative + `5/5` positive** match.
- **`bank317` `verify_bank_strict` attacks**: **`9/9` rejected** (`run`, `step`, `tape`, `path`, `native`, `auxiliary`, `new template`, `secondary count`, `nan_auxiliary_gpde`); **`exact_raw_rows`** rejected **`2/2`** (`raw_duplicate_uid`, `raw_extra_6th_draw_before_slice`).
- **Full-99 `suite v3`**: Positive panel **`495/495` valid draws / `39/39` components** (including `11` zero-protein `MIXED` targets); **`15/15` adversarial mutations rejected** (including `mixed_run_config_within_arm` & `disallowed_step250_formal`); `audit_cross_arm_consistency` passed paired arms and rejected both duplicate `run_config_sha256` across arms and mismatched `diff_tape_sha256`.
- **CLI & Split Locks**: Verified `f0` rejects `S=10` & `f2` RNet2 cache; `f2` defaults to `--stage infer`, rejects `S=5`, rejects unauthorized `score`/`both`, resolves `f2`-only chain `0036912744b4` (`81` targets); `--targets-first 7u5d,7u5e` places `7u5d, 7u5e` at `[0, 1]`; `6/6` forbidden splits blocked.

### T3 — `offload317` WeakRef Lifetime (`4/4`) + FRESH Live RTX 4090 `L=4104` FP32 `row_chunk=256` (Zero Reuse of D7 JSON!)
- **WeakRef lifetime (`N in {5, 10}`, short/long)**: `live_during_diffusion == [False]*N` on BOTH `N=5` and `N=10` long paths (`z_diff` fully freed during diffusion!), `conf_batch == [1]*N`, exact order preserved, invalid empty owner rejected.
- **Fresh GPU `L=4104` benchmark**:
  - PyTorch `2.7.1` native `LayerNorm` `uint32` overflow freshly reproduced (`0` bad before `2^32`, exact **`16,793,600`** NaN after `2^32` → `safe_layer_norm`: **`0 NaN`**);
  - Real `DiffusionConditioning` FP32 `prepare_cache_safe(..., row_chunk=256)` at `L=4104`: **`0 NaN`**, `peak_vram = 18.115 GiB`, `1.65s`, `max_tile_numel = 268,959,744 <= 2^29`, independent tail row parity **`5.25e-6`**.

### T4 — Live RTX 4090 FP32 Real Trained `Node A step-250` EMA Parity vs Untouched Native `T001ModelWithRNet2` + Downstream

| Target | Domain (`L`) | Trained Gate `g` | `rfm` / `rnet2` | `wave2_eval_v3` Top-1 RNA / Prot / Iface lDDT | `v3` Peak VRAM | Untouched Native `T001ModelWithRNet2` Parity (`max\|Δxyz\|` / `max\|Δrk\|` / `max\|Δaux4\|`) |
|---|---|---:|---|---|---:|---|
| `4xw7` | `RNA` (`127`) | `1.000000` | `True` / `True` | `0.97149` / `null` / `null` (`rk=0.56833`) | `1.921 GiB` | **`0.0` / `0.0` / `0.0`** (bitwise exact!) |
| `1biv` | `RNP` (`45`) | `0.501977` | `True` / `True` | `0.56336` / `0.39731` / `0.22532` (`rk=0.39769`) | `1.653 GiB` | **`0.0` / `0.0` / `0.0`** (bitwise exact!) |
| `5z9x` | `RNP` (`421`, `tpl=4`) | `0.501977` | `True` / `True` | `0.79951` / `0.79199` / `0.80339` (`rk=0.89288`) | `5.592 GiB` | **`0.0` / `0.0` / `0.0`** (bitwise exact!) |
| `6vrc` | `RNP` (`1186`, `tpl=2`) | `0.501977` | `True` / `True` | `0.63432` / `0.76842` / `0.61538` (`rk=0.72843`) | `16.228 GiB` | Native `precompute_block_deltas` (`8.05 GiB`) OOMs 24GB 4090; **`v3` succeeds cleanly!** |
| **`1biv` (Forced-Long `thr=20`)** | `RNP` (`45`, `offload_large=True`) | `0.501977` | `True` / `True` | `0.56337` / `0.39731` / `0.22532` (`top1_idx` exact match!) | `1.47 GiB` | **`7.71e-4 Å` / `1.79e-7`** (full sparse+offload+`row_chunk=256`+`draw_bs=1` end-to-end verified!) |

- **Live Integrity & Downstream Gates**: `4/4 VERIFIED-SKIP` on resume; live cross-arm rejection (`Node D` ckpt scoring `Node A` bank -> nonzero exit); live formal step-lock rejection (missing `--allow_diag_step` on step-250 -> nonzero exit); `wave2_eval_v3/suite/` hard gate (`strict_raw_check=True, verify_banks=True`) **PASS**; `phase1b_ranking` (`4/4` targets × `5/5` native columns present × `55` strictly finite features) **PASS**!

## 3. Ready-to-Run H800 Formal Invocation Commands (Post-1,050 Steps, After Dual-Codex `GO`)

```bash
# 1. Formal f0_dev_screen (99/39, S=5 locked, nodeA RNet2 cache ONLY, 7u5d/7u5e FIRST!):
PYTHONDONTWRITEBYTECODE=1 NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 LAYERNORM_TYPE=torch \
  python3 $HUB/node4090/wave2_eval_v3/eval_f0_v3_safe.py \
    --stage infer --split f0 --tag <ARM_TAG> --ckpt <STEP1050_EMA_PT> \
    --targets-first 7u5d,7u5e --out_dir <OUT_DIR> --shard_idx <S> --num_shards <N> --device cuda:0

# 2. Independent bank317-verified scoring (pass exact same --ckpt so expected run_config_sha256 is trusted!):
python3 $HUB/node4090/wave2_eval_v3/eval_f0_v3_safe.py \
  --stage score --split f0 --tag <ARM_TAG> --ckpt <STEP1050_EMA_PT> --out_dir <OUT_DIR>

# 3. Four-arm hardened decision engine (99/39/495 + bank317 + cross-arm consistency + comp_id bootstrap):
python3 $HUB/node4090/wave2_eval_v3/suite/cli.py \
  --arm RAW=<RAW_EVAL_JSON> --arm 1a-Ctrl=<CTRL_EVAL_JSON> \
  --arm 1a-V2A=<V2A_EVAL_JSON> --arm 1a-V2A+RNet2=<RNET2_EVAL_JSON> --out_dir <DECISION_DIR>

# 4. Post-freeze champion f2_rank_fit (81/39, S=10 locked, default pure label-free `--stage infer`!):
python3 $HUB/node4090/wave2_eval_v3/eval_f0_v3_safe.py \
  --split f2 --tag <CHAMP_F2_S10> --ckpt <CHAMP_STEP1050_EMA_PT> \
  --out_dir <F2_OUT_DIR> --shard_idx <S> --num_shards <N> --device cuda:0
```
