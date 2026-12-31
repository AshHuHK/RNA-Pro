# W6 Delivery Report: Stage-2 Strong-Teacher Joint Distillation Engine (`Rfam 15.0` + `Tier-1 5-Modality TFG`), Three-Bucket / TBM Contract Patch (`v1.1`), & Zero-Modification DDP Replay Verification

- **Ticket**: `W6_4090_STAGE2_DISTILL_ENGINE_AND_TFG_SMOKE` (`agy_bus` `§35 → §36`)
- **Executor**: `agy_4090` (`2× RTX 4090 24GB`, strict FP32, `TF32=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `LAYERNORM_TYPE=torch`, Math SDPA)
- **Vault Root**: `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w6_stage2_distill_engine/`
- **Read-Only Hygiene**: Zero bytes modified in locked `w4_pae_and_stage2_prep/`, `w5_eval_v3_and_tfg_pack/`, `phase0_full250630/`, `shared_code/`, or any prior vault (`20 / 20` vaults PASS).
- **Zero-Leakage Compliance**: Strictly `<= 2025-06-30` & `Rfam 15.0`; hard-asserted zero overlap with `banned_template_pdbs_250630.json` (`9577d07c...`, 1,399 future PDBs) and zero touch of `f0/f1/f2`, `D_2025H2`, `E=2026`, `Sealed71`, `Lockbox`, `MC-BlindTest`, `Rfam 15.1`, `SHARC`, `Tb-seq` (`R09`).

---

## 1. Executive Summary & Production Artifacts

| Component | File | SHA-256 (prefix) | Status |
|---|---|---|---|
| Patched Unified Evaluator (`v1.1`) | `eval_flagship_v3_j2_v1_1.py` | `c672d8f00b772731` | **PASS** (fixes `provider347.attach_verified` + `_extract_c1p_center_mask` + post-init `allow_tf32=False` re-lock without mutating `w5/`) |
| Task 1 Three-Bucket & TBM Driver | `task1_three_bucket_and_tbm_smoke.py` | `4eed2712c3121766` | **PASS** (`9fco` `L=1404`, `3j28` `L=1533`, `7kud` `K=4` TBM `0 vs 1`) |
| Shared Stage-2 Bioassembly I/O | `stage2_bioassembly_io.py` | `ed6d0b241f951a9a` | **PASS** (multi-dir S-only RNet2, deterministic `ref_pos` seeding, canonical `.pkl.gz` serializer, `v3_tfg_core` bridge) |
| Track A Rfam 15.0 Teacher Engine | `generate_stage2_rfam_teacher.py` | `0c609176812bed2b` | **PASS** (`--ckpt_path`, `--rfm_v4_bindings`, `--shard_id/--num_shards`, pre-repair gates + secondary pure repair) |
| Track B Tier-1 5-Modality TFG Engine | `generate_stage2_tfg_teacher.py` | `2cc9a20fc699ffd3` | **PASS** (all 5 Tier-1 modalities, paired `U` vs `TFG+Hpolish`, hard geometry gate, multi-conformer `.pkl.gz` export) |
| Stage-2 DDP Replay Verifier | `verify_stage2_distill_replay.py` | `49420a741d015d6c` | **PASS** (**10 / 10** exported `.pkl.gz` pass `T001BioassemblyFeaturizer` + `RNet2CacheProvider` + FP32 forward/backward) |

### Three Real Bugs Caught & Fixed During W6 Verification
1. **`provider347.attach_verified` & `_extract_c1p_center_mask` mismatch in locked `w5/eval_flagship_v3_j2.py`**: `w5` v1.0 carried a legacy 9-arg TBM stub and unpacked `_extract_c1p_center_mask` as a tuple. Fixed cleanly in `w6/eval_flagship_v3_j2_v1_1.py` (exact `phase0_348/provider347.py` contract; zero mutation of `w5/`).
2. **`Protenix.__init__` silently resets Python `allow_tf32=True`**: Caught by `v3_tfg_core.check_fp32_deterministic()` immediately after `build_flagship_j2_model()` (while shell `NVIDIA_TF32_OVERRIDE=0` kept cuBLAS hardware TF32 off, cuDNN/PyTorch flags were flipped). Re-locked `cfg.enable_tf32 = False` + `lock_fp32_deterministic()` immediately post-init across `eval_flagship_v3_j2_v1_1.py`, `generate_stage2_rfam_teacher.py`, `generate_stage2_tfg_teacher.py`, and `verify_stage2_distill_replay.py`.
3. **Unseeded `ref_pos` random rotation inside Protenix `SampleDictToFeatures`**: Caused `1.29` pLDDT run-to-run drift on identical Rfam seeds (`max_abs_diff(ref_pos) = 12.38 Å`). Fixed inside `stage2_bioassembly_io.build_rna_ifd_and_bio()` by deterministically seeding `random`/`np.random`/`torch` from `sha256(name|seqs|refpos)` and restoring RNG state afterward.

---

## 2. Task 1 — Three-Bucket Length Routing & `--enable_tbm 0|1` Contract Smoke

Source JSON: `task1_contract_smoke/task1_contract_report.json` (`852ca0e19c56faf6`, `all_task1_contracts_passed = true`, wall `245.01s` on GPU 0).

| Target (≤2025-06-30) | Domain / Length Bucket | Mode | RNet2 S-Only Telemetry (`rnet2_z_allocated=False`) | TBM Telemetry (`freeze01/tbm/accepted`) | Peak VRAM / Time | Verdict |
|---|---|---|---|---|---|---|
| **`9fco`** (`2025-03-19`) | RNP, `L=1404` (`max_rna=1046 ∈ [1025,1500]`) | `trunk_only`, `n_cycle=1` | `has_rnet2=True`, `n_valid=1038`, `n_masked_dup=180`, `n_masked_overlen=0` | `attempted=False`, `tbm_applied=False` | `16.12 GiB` / `95.1s` | **PASS** (finite `s_max=5065.85, z_max=2532.36`) |
| **`3j28`** (`2013-01-16`) | RNA, `L=1533` (`>1500` OFF) | `trunk_only`, `n_cycle=1` | `has_rnet2=False`, `n_valid=0`, `n_masked_overlen=1533` | `attempted=False`, `tbm_applied=False` | `17.32 GiB` / `118.7s` | **PASS** (clean OFF, finite `s_max=3545.75, z_max=1059.78`) |
| **`7kud`** (`2022-06-01`) | RNA, `L=13` (`<=1024`, `K=4` templates) | Full `10 cyc / 2 samp / 200 step`, `--enable_tbm 0` | `has_rnet2=True`, `n_valid=13`, `n_masked_overlen=0` | `attempted=False`, `tbm_applied=False` | `1.50 GiB` / `10.9s` | **PASS** (`pred_npz_sha=7fab1895...`) |
| **`7kud`** (`2022-06-01`) | RNA, `L=13` (`<=1024`, `K=4` templates) | Full `10 cyc / 2 samp / 200 step`, `--enable_tbm 1` | `has_rnet2=True`, `n_valid=13`, `n_masked_overlen=0` | `attempted=True`, `tbm_has=True`, `n_kept=4`, `tbm_applied=True` | `1.50 GiB` / `10.8s` | **PASS** (Step-0 `W0=0` max abs diff = **`0.0`** on coords & all 10 scalars, bit-exact SHA!) |

---

## 3. Task 2A — Rfam 15.0 Strong-Teacher Distillation Micro-Smoke (Raw `V1-0630` + Step-0 J2 Wrapper)

Source JSON: `rfam_teacher_smoke/rfam_teacher_summary.json` (`975eb65cd8d10e16`), manifest `rfam_teacher_smoke/rfam_teacher_manifest.jsonl` (`8ccaa4d03733bf47`), GPU 0 (`44s` total, `n_cycle=10, n_sample=4, n_step=200`, genuine Rfam 15.0 A3M + `RNet2 s-only`).

| Rfam AC (`id`) | `L` / `A3M rows` | Top-1 `rna_mean_plddt` (`0..100`) | Cross-Seed `pw_c1_lddt` / `pw_rna_tm` (6 pairs) | `SS_cons` 2D Sat | Pre-Repair Native Geometry (`clash<2.0Å` / `o3p[1.45,1.78]` / `o3p[1.52,1.70]` / `chiral`) | Secondary `physics_repair_v3_pure` (All 4 draws `clash<2.0Å` & Top-1 post-repair) | Quality Gate Diagnosis (`pLDDT≥70 & pw_lDDT≥0.65`) |
|---|---|---|---|---|---|---|---|
| **`RF03160`** (`twister-P1`) | `70` / `508` | **`71.90`** (`PASS`) | **`0.8455`** / **`0.8416`** (`PASS`) | **`86.4%`** (`0.49Å` viol) | `12` / `0` / `0` / `0` | **`28 → 0`** clashes (`chiral=0`, `o3p[1.45,1.78]=0`, `o3p[1.52,1.70]=2`, `max_bond_drift=0.020Å`, `passes_hard_gate=True`) | **True Positive** (well-folded ribozyme passes confidence + cross-seed; needs Stage-1 teacher or pure-repair for 0 clashes) |
| **`RF00012`** (`U3` snoRNA) | `215` / `82` | **`35.17`** (`REJECT`) | **`0.4323`** / **`0.3698`** (`REJECT`) | `41.0%` (`14.84Å` viol) | `18` / `0` / `2` / `0` | **`98 → 0`** clashes (`chiral=0`, `o3p[1.45,1.78]=0`, `o3p[1.52,1.70]=2`, `max_bond_drift=0.020Å`, `passes_hard_gate=True`) | **True Negative** (flexible snoRNA cleanly quarantined by pre-repair pLDDT & cross-seed gates) |

---

## 4. Task 2B — Tier-1 5-Modality Wet-Lab TFG + Hpolish Micro-Smoke (`U` vs `TFG` Paired Comparison)

Source JSON: `tfg_teacher_smoke/tfg_unguided_vs_guided_summary.json` (`a858de17493ae512`), manifest `tfg_teacher_smoke/tfg_teacher_manifest.jsonl` (`98471513bc881306`), GPU 1 (`4m15s` total, `n_cycle=10, n_step=200`, identical `DiffusionTape`s between `U` and `TFG`).

**All `5 / 5` Tier-1 modalities improved on experimental & independent held-out metrics, and all `8 / 8` exported conformers passed `hpolish_direct_pass` directly (`0` clashes `<2.0Å`, `0` canonical `O3'-P` breaks `[1.45,1.78]`, `0` chirality flips, ZERO pure-repair fallback required)!**

| # | Tier-1 Target (`Modality`) | `L` (`B`) | Unguided (`U`) Baseline | TFG + Hpolish (`G`) Result | Independent / Out-of-Sample Delta | Exported Conformers & Honest `Hpolish` Geometry Audit (`clash<2.0Å` / `o3p[1.45,1.78]` / `o3p[1.52,1.70]` / `chiral`) |
|---|---|---|---|---|---|---|
| 1 | **`T1_DANCE_MAP_ADD112_GSE182552`** (`multiconf_diff2d`) | `112` (`4`) | `S0_sat=0.1979`, `S1_sat=0.8594` | `TFG-S0`: `S0_sat=0.3854` (`+0.1875`), `S1_sat=0.6875`; `TFG-S1`: `S1_sat=1.0000`, `S0_sat=0.0000` | Genuine 2-state switch: **`S0 vs S1 C1' RMSD = 14.86 Å`** | `2` `.pkl.gz` (`hpolish_direct_pass`): `S0` `0 / 0 / 24 / 0` (tight shoulder disclosed); `S1` `0 / 0 / 0 / 0` |
| 2 | **`T1_XSI_KTA_PMC4755865`** (`bimodal_w2::XSI_KTA`, 2 chains) | `51` (`8`) | `W2=32.21 Å` (unimodal `[38.8..44.3Å]`, `gap=2.33Å`) | **`W2=0.98 Å`** (`low4=52.76Å, high4=85.88Å, gap=33.11Å`) | **`W2 Δ = -31.24 Å`** (`97.0%` error drop), `low vs high RMSD = 14.79 Å` | `2` `.pkl.gz` (`hpolish_direct_pass`): `low` `0 / 0 / 0 / 0`; `high` `0 / 0 / 0 / 0` (all 8/8 draws 0 even in tight `[1.52,1.70]`!) |
| 3 | **`T1_DEER_ADD_5E54_5SWE_BIMODAL`** (`bimodal_w2::DEER`) | `71` (`8`) | `work W2=9.96 Å`, **`held 6-pair W2=3.92 Å`**, `std=0.85Å` | `work W2=0.59 Å`, **`held 6-pair W2=2.77 Å`**, exact `4/4` A/B split (`std=8.37Å`) | **Independent 6-pair `held W2 Δ = -1.15 Å`**, `A vs B RMSD = 3.96 Å` | `2` `.pkl.gz` (`hpolish_direct_pass`): `modeA` `0 / 0 / 0 / 0`; `modeB` `0 / 0 / 0 / 0` |
| 4 | **`T1_RMDB_CLASSIC_043_ADD71_STD_0001_shape`** (`1d_shape`) | `71` (`4`) | `shape_2d=0.9773`, **held DMS AUROC=`0.8411`**, `r=0.3873`, `ρ=0.1226` | `shape_2d=0.9886`, **held DMS AUROC=`0.8691`**, `r=0.4770`, `ρ=0.2366` | **Independent held-out DMS AUROC `+0.0280`** (`r +0.0897, ρ +0.1140`) | `1` `.pkl.gz` (`hpolish_direct_pass`): `0 / 0 / 0 / 0` |
| 5 | **`T1_ARCHII609_000_5s_Acidithiobacillus-ferrooxidans-1`** (`dual_2a3_dms`) | `118` (`4`) | `2a3_2d=0.4527`, `ref_2d=0.4848`, **held DMS AUROC=`0.7045`**, `r=0.3294` | `2a3_2d=0.6351`, `ref_2d=0.6212`, **held DMS AUROC=`0.7716`** (Top-1 `0.7778`), `r=0.5189` | **Independent held-out DMS AUROC `+0.0671`** (`r +0.1895, ref_2d +0.1364`) | `1` `.pkl.gz` (`hpolish_direct_pass`): `0 / 0 / 10 / 0` (tight shoulder disclosed) |

> **Honest `Hpolish` O3'-P Disclosure**: Across all `8 / 8` exported TFG conformers, `nb_clash_20 == 0`, `o3p_bad_145_178 == 0`, and `chiral_flips == 0` directly out of `Hpolish`. Six of 8 conformers ALSO hit `0` violations in the strict narrow `[1.52, 1.70] Å` band; the two heavier-pulling 2D targets (`DANCE-MaP State-0`: `24/111`, `ArchiveII 5s`: `10/117`) show small `[1.45,1.52) / (1.70,1.78]` shoulder residuals because `hpolish_step` guards `Rg_ratio ∈ [0.995, 1.005]`. Both bands are explicitly logged in every manifest record.

---

## 5. Task 2C — Zero-Modification Stage-2 DDP Replay Verification (`10 / 10` PASS)

Source JSON: `stage2_replay_verification.json` (`ad52ed698aa9406b`, GPU 0, `50s` total, FP32 `TF32=False`, `UnifiedFlagshipV3J2Model`, `rnet2_z_params = 0`).

Every single exported `.pkl.gz` (`2` Rfam 15.0 + `8` Tier-1 TFG conformers, including the 2-chain heteroduplex `XSI KtA`) passed `T001BioassemblyFeaturizer.load_bioassembly` + `build_sample(domain="RNA", crop_size=384, training=True, include_gt_labels=True)` + `Stage2MultiDirRNet2Provider.build_rnet2_cond` (`100%` valid tokens, ZERO `z` allocation) + 1-step FP32 forward, Stage-1/2 composite loss (`MSE + smooth_lddt + Distogram + Clash/Bond + Rg`), and `loss.backward()` with finite non-zero gradients on both `host` and `rnet2_s_branch` and intact frozen host weights (`frozen_sha256 = 8e48623f...`):

| Exported `.pkl.gz` (`pdb_id`) | `L` / `Atoms` | `RNet2 valid` (`z=False`) | Total Loss (`MSE / sLDDT / Dist`) | `host_grad_norm` | `rnet2_s_grad_norm` | Peak VRAM / Time |
|---|---|---|---|---|---|---|
| `rfam15_rf03160` | `70` / `1494` | `70/70` | `2.8837` (`0.037 / 0.234 / 1.797`) | `17.088` | `0.0413` | `3.21 GiB` / `4.8s` |
| `rfam15_rf00012` | `215` / `4572` | `215/215` | `1.9497` (`0.020 / 0.274 / 0.773`) | `2.538` | `0.0311` | `6.72 GiB` / `4.1s` |
| `tfg_t1_dance_map_add112_gse182552_state0` | `112` / `2371` | `112/112` | `2.5672` (`0.035 / 0.260 / 1.387`) | `2.713` | `0.0265` | `3.83 GiB` / `2.4s` |
| `tfg_t1_dance_map_add112_gse182552_state1` | `112` / `2371` | `112/112` | `1.8856` (`0.014 / 0.242 / 0.860`) | `2.044` | `0.0507` | `3.83 GiB` / `2.1s` |
| `tfg_t1_xsi_kta_pmc4755865_low_mode` | `51` / `1099` | `51/51` | `1.8077` (`0.004 / 0.238 / 0.838`) | `2.563` | `0.0738` | `3.06 GiB` / `2.0s` |
| `tfg_t1_xsi_kta_pmc4755865_high_mode` | `51` / `1099` | `51/51` | `2.6125` (`0.011 / 0.253 / 1.553`) | `3.384` | `0.0523` | `3.05 GiB` / `1.9s` |
| `tfg_t1_deer_add_5e54_5swe_bimodal_modeA_5e54` | `71` / `1503` | `71/71` | `2.4392` (`0.017 / 0.231 / 1.445`) | `2.587` | `0.0352` | `3.23 GiB` / `2.1s` |
| `tfg_t1_deer_add_5e54_5swe_bimodal_modeB_5swe` | `71` / `1503` | `71/71` | `2.3221` (`0.008 / 0.298 / 1.101`) | `1.968` | `0.0523` | `3.24 GiB` / `2.6s` |
| `tfg_t1_rmdb_classic_043_add71_std_0001_shape_guided_top1` | `71` / `1500` | `71/71` | `2.7243` (`0.013 / 0.303 / 1.462`) | `4.381` | `0.1135` | `3.24 GiB` / `2.3s` |
| `tfg_t1_archii609_000_5s_acidithiobacillus_ferrooxida_guided_top1` | `118` / `2507` | `118/118` | `2.6464` (`0.030 / 0.255 / 1.505`) | `3.738` | `0.0485` | `3.92 GiB` / `2.4s` |

---

## 6. Ready-to-Run Stage-2 Sharded Launch Commands (Post Stage-1 `ema_eval.pt` Completion)

```bash
PY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python
W6=/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/w6_stage2_distill_engine
CKPT=/path/to/stage1_flagship_v3_ema_eval.pt

# Track A: Sharded Rfam 15.0 Strong Teacher (e.g. 8 shards across 6xH800 + 2x4090)
CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch \
$PY $W6/generate_stage2_rfam_teacher.py \
  --ckpt_path "$CKPT" --shard_id $SHARD --num_shards 8 \
  --n_cycle 10 --n_sample 4 --n_step 200 --run_pure_repair 1 \
  --out_dir /path/to/stage2_rfam_teacher/shard_$SHARD

# Track B: Sharded Tier-1 5-Modality Wet-Lab TFG + Hpolish Teacher (736 hints)
CUDA_VISIBLE_DEVICES=$GPU CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 LAYERNORM_TYPE=torch \
$PY $W6/generate_stage2_tfg_teacher.py \
  --ckpt_path "$CKPT" --shard_id $SHARD --num_shards 8 \
  --n_cycle 10 --n_step 200 \
  --out_dir /path/to/stage2_tfg_teacher/shard_$SHARD
```
