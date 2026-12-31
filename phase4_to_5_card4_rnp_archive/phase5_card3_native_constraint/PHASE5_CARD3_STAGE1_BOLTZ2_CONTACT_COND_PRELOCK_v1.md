# Phase 5 Card #3 Stage-1 Pre-Lock v1: Local `Boltz-2` Force-Free Native `ContactConditioning` Blind Functional-Coupling Probe & Offline Synthetic Verification Plan

> **Governing Status**: Text Pre-Lock & Offline CPU Synthetic Verification Plan ONLY (per Codex #1 §126). **NO GPU execution, real-target inference, unblinding, or reference evaluation is authorized until this Pre-Lock is approved AND the offline `nobody` CPU synthetic test suite passes independent audit.**
>
> **Stage-0 Continuity & Honest Qualifications**:
> - Follows Stage-0 offline audit (`PHASE5_CARD3_STAGE0_NATIVE_CONSTRAINT_AUDIT_PRELOCK_v1.md` `d56dd1c7`, `audit_native_constraint_paths_v2.py` `18154c7d`, `stage0_native_constraint_audit_v2_nobody.json` `6603e6f3`, verified independently by Codex #1 §126).
> - Stage-0 closed as an **offline audit with a negative potential-gradient finding**: upstream `boltz 2.2.1` `Potential.compute_gradient` (`boltz/model/potentials/potentials.py:165`) uses `1 + union_lambda * (energy - f)` instead of `1 - union_lambda * (energy - f)` (producing `0.803` error on 2-pair distinct-energy unions, triggered even by a single multi-atom residue-residue contact), AND exhibits direct FP32 exponential underflow zeroing (`Z == 0 -> energy = 0, grad = 0` at L86/L153, e.g., `e=(60,61), t=0.5`).
> - Accordingly, **Stage-1 strictly excludes stock `force=True`, merged-union potentials, FK steering, physical guidance, and substitute potentials**. Stage-1 isolates **pure `ContactConditioning` (`force=False`)** in the trunk + clean 200-step diffusion (`fk_steering=False`, `physical_guidance_update=False`, `contact_guidance_update=False`, zero template force).
> - **Evidentiary & Training-Cutoff Boundaries**:
>   - Local `boltz2_conf.ckpt` (`090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`, `epoch=37, global_step=23750`; unused `boltz2_aff.ckpt` `dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e`) contains **NO verifiable training-date cutoff** in `hyper_parameters`.
>   - `9N9C` is ONE previously exposed dev target (`0` unexposed independent targets). Stage-1 is strictly an **exploratory blind functional-coupling diagnostic** — NO prospective generalization claim, NO cross-model superiority claim (`Boltz-2` vs `Protenix-v2`), NO reference evaluation, NO reading of sealed directories (`late >= 2025-07-01`) or labels, NO expansion to `8CBO`, and NO upstream code edits.

---

## 1. Scientific Question

On unmodified local `Boltz-2` (`boltz 2.2.1`, `boltz2_conf.ckpt` `090e82ac...`) with **zero diffusion-time force, zero FK steering, zero physical guidance, and zero VJP**, does injecting 5 blind cross-chain residue-pair contact restraints (`d_upper = 18.0 Å`, `force = False`) into native `ContactConditioning` (`z_init` → 4 trunk cycles × 64 Pairformer blocks):
1. Produce a measurable background shift (`B - U`, `UNSPECIFIED → UNSELECTED`) when zero contacts are present?
2. Couple through trunk `s, z, pdistogram` and `diffusion_conditioning` to move clean 200-step diffusion coordinates toward the original blind packet `C(p)` **relative to both the matched `UNSELECTED` background (`B`) AND the same-packet fixed-endpoint-marginal zero-overlap mismatch control (`W`)**, averaged symmetrically across homomer copies `A` and `B`, without distorting internal chain folds or spiking `< 1.5 Å` close contacts?

---

## 2. Offline Model, Input, Topology & Determinism Contract

### 2.1 Hermetic Offline Execution & Deterministic FP32
- **Runtime**: `boltz2` conda Python (`boltz 2.2.1`, `torch 2.9.1+cu128`), OS user `nobody` (`UID 65534`), single H800 (`CUDA_VISIBLE_DEVICES=0` in Stage-1 real run; `CUDA_VISIBLE_DEVICES=''` in CPU smoke).
- **Network Hard-Block**: Direct Python instantiation via `Boltz2.load_from_checkpoint(boltz2_conf.ckpt, strict=True, map_location="cpu", ...)` + `parse_boltz_schema(..., mol_dir=gx/data/boltz-cache/mols, boltz_2=True)` (NEVER invoking `boltz.main.predict` / `download_boltz2`). Runtime `_BlockedSocket` + `urllib` blocking active; CPU smoke additionally verifies seccomp/network-free offline behavior including local `mols/` loading and explicit error on missing molecule/MSA files (zero fallback downloads!).
- **Exact Frozen Model Configuration** (matching `boltz/main.py:78-158, 1315-1328` official inference defaults, with steering explicitly OFF and kernels disabled):
  - `diffusion_process_args = Boltz2DiffusionParams()` (`gamma_0=0.8, gamma_min=1.0, noise_scale=1.003, rho=7, step_scale=1.5, sigma_min=0.0001, sigma_max=160.0, sigma_data=16.0, coordinate_augmentation=True, alignment_reverse_diff=True, synchronize_sigmas=True`);
  - `pairformer_args = PairformerArgsV2()` (`num_blocks=64, num_heads=16, dropout=0.0, activation_checkpointing=False, offload_to_cpu=False, v2=True`);
  - `msa_args = MSAModuleArgs()` (`msa_s=64, msa_blocks=4, msa_dropout=0.0, z_dropout=0.0, use_paired_feature=True, subsample_msa=False, num_subsampled_msa=1024`);
  - `steering_args = {"fk_steering": False, "num_particles": 1, "fk_lambda": 4.0, "fk_resampling_interval": 3, "physical_guidance_update": False, "contact_guidance_update": False, "num_gd_steps": 0}` (explicitly overriding default `contact_guidance_update=True` to **`False`**!);
  - `ema = False`, **`use_kernels = False`** (pure PyTorch deterministic path, no cuEquivariance kernels), `recycling_steps = 3` (`4` cycles `0..3`), `sampling_steps = 200`, `diffusion_samples = 5` (`S=5`), `override_method = None` (records resolved `method_feature` in lock JSON), zero templates, `model.float().to(device).eval().requires_grad_(False)`, `torch.autocast("cuda", enabled=False)` everywhere (pure FP32!).
  - Determinism locks: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `NVIDIA_TF32_OVERRIDE=0`, `torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.deterministic=True`, `torch.backends.cudnn.benchmark=False`, `torch.set_float32_matmul_precision("highest")`.

### 2.2 Frozen Offline Inputs & Topology Cross-Check (`9N9C set u`)
- **Verified Blind Anchors** (checked by SHA-256 before any compute; ZERO probing of sealed paths):
  - `boltz2_conf.ckpt`: `090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`
  - `9N9C_blind_packets.json`: `260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4` (selected packets: `pkt_01, pkt_03, pkt_04, pkt_06`; each `K=5`, `d_upper = 18.0 Å`, `denom_k = 5.0`, `unique_a = 5`, `unique_b = 5`)
  - `9n9c_6fdc57ce/non_pairing.a3m`: `fba454ed9de89fad6e1c79b8b9c25da5f855948ceb793a704054d2f467f464c5` (`2,426` lines; shared identically by both protein copies `A, B` per `schema.py:1115`); RNA chain `C` uses single-sequence (`msa = -1`, per `a3m.py:70` & `schema.py:1108`).
  - `sparse_dist_ops.py` (`65d28aad...`), `local_em_ops.py` (`9d17573b...`), `9N9C` blind manifest sequences (`entity 0`: protein `len=365, count=2`, `seq_sha256=6fdc57ce...`; `entity 1`: RNA `len=93, count=1`, `seq_sha256=7cfa2e16...`).
- **Offline Topology Verification (Fail-Closed)**:
  - Assert Boltz-2 parsed tokens match `N_tok = 823` (`730` protein = `365 × 2` on `asym_id ∈ {0, 1}`, `93` RNA on `asym_id = 2`, `0` non-polymer, `token_pad_mask.sum() == 823`), exact entity IDs (`0` for chains `A, B`, `1` for chain `C`), exact 1-based packet `res_a / res_b` → 0-based `res_idx = res - 1` alignment against the exact `9N9C` sequence characters, and exact resolution of BOTH `(CA, C1')` atoms (primary) AND `token_to_rep_atom` + heavy-atom residue sets (secondary) directly from Boltz-2's parsed atom array (recording `n_atoms_boltz2` & `atom_names` digest; note Boltz-2 atom ordering/count comes from `boltz-cache/mols/` and is NOT assumed identical to Protenix's `8,016` atoms!).
- **Shared Base Feature Tensor `feats_U`**:
  - Build `feats_U` ONCE using `Boltz2Featurizer.process(..., random=np.random.default_rng(20261229), training=False, inference_pocket_constraints=None, inference_contact_constraints=None, compute_constraint_features=True)`.
  - Verify `feats_U["contact_pair_index"].shape[-1] == 0` and record SHA-256 of EVERY non-constraint tensor in `feats_U`.
  - Construct every arm's `feats_arm` strictly by shallow-cloning `feats_U` and replacing ONLY `contact_conditioning` and `contact_threshold`, asserting bit-identical SHAs on ALL other tensors (including `msa`, `profile`, `ref_pos`, `atom_to_token`, `rel_pos`, `contact_pair_index` empty).

### 2.3 Shared Per-Sample Diffusion Noise Tape (`S = 5`, `N_step = 200`)
- Pre-generate ONCE on CPU from fixed seed `base_seed = 202629300` for shape `[5, N_atom_boltz2, 3]` and `200` steps:
  - `sigmas` (`[201]`), `gammas` (`[201]`) matching `AtomDiffusion.sample_schedule(200)` + `gamma_min`/`gamma_0`;
  - `eps0` (`[5, N_atom, 3]`, initial Gaussian draw);
  - `random_R` (`[200, 5, 3, 3]`, proper SO(3) `det=+1`) and `random_tr` (`[200, 5, 3]`) matching `compute_random_augmentation`;
  - `eps` (`[200, 5, N_atom, 3]`, per-step Gaussian noise).
- Run clean 200-step diffusion strictly inside `torch.no_grad()` consuming the exact tape tensors in-order, verifying **pre-step-0 and post-step-199 SHA-256** of ALL 6 tape tensors (`sigmas, gammas, eps0, random_R, random_tr, eps`), verifying `torch.is_grad_enabled() == False` on every denoiser call (`200/200`), and verifying zero potential/steering invocations (`get_potentials` empty / uncalled, `contact_pair_index` length `0`).

---

## 3. Experimental Arms, Mirror-Pairing & Fixed-Marginal Mismatch `W` (Per Codex #1 §126)

### 3.1 Exact Six-Condition Arm Structure (`18` Formal + `1` Quarantined R2 Repeat = `19` Trunks & Diffusions)
Let `valid_mask = feats_U["token_pad_mask"][0].bool()` (`[N_tok]`) and `valid_pair = valid_mask[:, None] & valid_mask[None, :]`. On all padded entries (`~valid_pair`), `contact_conditioning` MUST remain exact all-zero vector `[0,0,0,0,0]` and `contact_threshold == 0.0`.

1. **`U` (`Base_UNSPECIFIED`)** (`1` trunk + `1` diffusion): Native empty input (`valid_pair` all class `0 = UNSPECIFIED`, `contact_threshold = 0.0`).
2. **`B` (`BgOnly_UNSELECTED`)** (`1` trunk + `1` diffusion): Artificial zero-hit control (`valid_pair` all class `1 = UNSELECTED`, `0` `CONTACT` entries, `contact_threshold = 0.0`). Cannot be constructed via empty list due to `featurizerv2.py:1018`. **`B - U`** is reported separately as the pure global background-flip effect.
3. **`C_A` & `C_B` (`ContactCond_MirrorA` / `ContactCond_MirrorB`)** (`4` packets × `2` mirrors = `8` trunks + `8` diffusions):
   - For packet `p ∈ {pkt_01, pkt_03, pkt_04, pkt_06}`, map all `K=5` restraints `(entity_a=0, res_a) <-> (entity_b=1, res_b)` (`d_upper = 18.0 Å`) to protein copy `A` (`asym_id=0`, `C_A`) or protein copy `B` (`asym_id=1`, `C_B`) paired with RNA (`asym_id=2`), `force=False`:
     - Exactly `10` directed pairs `(i, j)` and `(j, i)` set to class `4 = CONTACT` with `contact_threshold = 18.0`;
     - All other `valid_pair` entries (`N_valid^2 - 10`) set to class `1 = UNSELECTED` with `contact_threshold = 0.0`;
     - Fail-closed pre-trunk assertion verifies exact counts (`CONTACT=10`, `UNSELECTED=N_valid^2-10`, `UNSPECIFIED=0`, `POCKET>BINDER=0`, `BINDER>POCKET=0`), exact matrix symmetry (`CC == CC.T`, `thr == thr.T`), exact threshold values (`18.0` on `CONTACT`, `0.0` elsewhere), exact padding zeros, and exact `contact_pair_index` length `0`.
4. **`W_A` & `W_B` (`WrongPair_MirrorA` / `WrongPair_MirrorB`)** (`4` packets × `2` mirrors = `8` trunks + `8` diffusions):
   - **Deterministic Per-Packet Fixed-Marginal Zero-Overlap Mismatch Rule** (uses ONLY packet `p`, ZERO cross-packet peeking, ZERO RNG, fail-closed on infeasibility/collision!):
     1. Sort `C(p)` canonically by `(entity_a, res_a, entity_b, res_b)` ascending → `[(a_0, b_0), ..., (a_{K-1}, b_{K-1})]`.
     2. Search cyclic shifts `s = 1, 2, ..., K-1` for the first `s` such that `W_s = [(a_k, b_{(k+s) mod K}) for k in 0..K-1]` satisfies: (i) `set(W_s) ∩ set(C(p)) == ∅` (zero overlap with `C(p)`) AND (ii) `len(set(W_s)) == K` (no internal duplicate pairs).
     3. If no cyclic shift satisfies (i)–(ii) (e.g., synthetic packet with repeated endpoints), search all `K!` permutations `π` in lexicographic order for the lexicographically first `π` satisfying (i)–(ii); if NONE exists (e.g., `K < 2` or one endpoint appears `> K/2` times), **abort fail-closed (`ValueError`)**.
     4. Verify exact endpoint multiset preservation: `Counter(a for a, _ in W) == Counter(a for a, _ in C)` and `Counter(b for _, b in W) == Counter(b for _, b in C)`.
     5. On `pkt_01/03/04/06` (`unique_a = 5, unique_b = 5`), `s = 1` succeeds uniquely with zero ties.
   - Map `W(p)` to copy `A` (`W_A`) and copy `B` (`W_B`) with identical `d_upper = 18.0 Å`, identical `10` directed `CONTACT` entries, identical `UNSELECTED` background, `force=False`.
   - **Evidentiary Label**: `W` is strictly a **fixed-marginal mismatch control (错配对照)**, NOT a "known true negative".
5. **Quarantined Gate R2 Repeat (`pkt_01 C_A`)** (`1` trunk + `1` diffusion, strictly excluded from all 20-slot summary statistics and saved in separate `r2_repeat_excluded_coords.pt`).

### 3.2 Mirror Aggregation & Scope Boundary
- Every arm (`U, B, C_A, C_B, W_A, W_B`) is scored on the **SAME original packet `C(p)`** copy-symmetric restraint potential!
- For each `(packet p, sample s ∈ {0..4})`, compute the equal-weight mirror mean:
  $$L_C(p, s) = \tfrac{1}{2}\big(L(C_A(p, s)) + L(C_B(p, s))\big), \qquad L_W(p, s) = \tfrac{1}{2}\big(L(W_A(p, s)) + L(W_B(p, s))\big)$$
- Report `C_A`, `C_B`, `|C_A - C_B|` (and `W_A`, `W_B`, `|W_A - W_B|`) separately alongside mirror means `C` and `W`. **NEVER cherry-pick `min(C_A, C_B)` and NEVER count `C_A, C_B` as 40 independent slots** (remains `20` slots across 4 packets sharing 5 noise indices, with leave-one-sample-out descriptive sensitivity reported!).
- **Scope Boundary**: Mirror-paired single-copy assignment measures the **average single-copy-assignment response** and is NOT equivalent to 5 independent copy-symmetric OR restraints. Dual-copy simultaneous activation (`C_AB / W_AB`) is excluded from Stage-1 primary gates.

---

## 4. Complete-Tuple Dual Confidence Scoring Contract (Addressing Codex #1 §126 Discovery #1)

Because `boltz2_conf.ckpt` sets `add_z_input_to_z=True` and owns an independent `confidence_module.contact_conditioning.*` (6 keys, rank 128, `||u0-u1||=0.305`, `||CONTACT(18)||=16.54`), scoring `x_pred` with `U`'s trunk while retaining `feats_arm` would STILL leak contact conditioning directly into the confidence head! Therefore:
- Every arm's `x_pred` (`[5, N_atom, 3]`) is scored **TWICE** by `ConfidenceModule` (`use_kernels=False`, `run_sequentially=True` for deterministic single-sample execution):
  1. **`conf_base_U_full`**: Fixed `x_pred` scored with the COMPLETE **`U` tuple** `(s_inputs_U, s_U, z_U, pdistogram_U, feats_U)` (verified via SHA-256 of ALL 5 inputs, explicitly proving `feats_U["contact_conditioning"]` is all-`UNSPECIFIED`!).
  2. **`conf_arm_full`**: The SAME `x_pred` scored with the COMPLETE **arm tuple** `(s_inputs_arm, s_arm, z_arm, pdistogram_arm, feats_arm)` (verified via SHA-256 of ALL 5 inputs!).
  - For `U` itself, run TWO independent `conf_base_U_full` calls (verifying `<= 1e-6` determinism across all 8 scalar confidence fields!).
- **Standalone Direct-Head Swap Diagnostic (`conf_head_direct_swap`, descriptive ONLY, `2` extra calls, non-gating)**:
  - Score `U`'s `x_pred` AND `pkt_01 C_A`'s `x_pred` with **mixed `(s_inputs_U, s_U, z_U, pdistogram_U, feats_pkt01_CA)`** vs **`conf_base_U_full`** to isolate the standalone direct effect of `confidence_module.contact_conditioning` at fixed `(x_pred, trunk_U)`!
- **All 8 Verified Scalar Confidence Fields per Sample** (exact `boltz2.py:1085-1105` & `confidencev2.py:461-494`):
  `confidence_score`, `complex_plddt`, `complex_iplddt`, `complex_pde`, `complex_ipde`, `ptm`, `iptm`, `protein_iptm` (all strictly finite, `5 × 8 = 40` scalars per call!).
- **Primary Metric Non-Circularity**: Primary endpoints aggregate ALL `S=5` samples (`20` slots); NEVER select samples using arm-internal confidence. Secondary fixed-top1 diagnostic uses `fixed_top1_idx_U = argmax(conf_base_U_full["confidence_score"])` from `U` ONLY.

---

## 5. Three-Layer Diagnostics (L1 / L2 / L3) & Pre-Locked Technical + Functional Stop Gates

### 5.1 Three-Layer Diagnostics
- **L1 (Trunk Distogram Readout)**: Boltz-2 `pdistogram` (`64` bins, `2.0–22.0 Å`, proxy mask `bin_center <= 18.0 Å`, explicitly noting proxy vs exact `18 Å` CDF) evaluated on active `(copy A, RNA)`, `(copy B, RNA)`, and non-active cross-chain pairs for `B vs U`, `C_A/C_B vs B`, and `W_A/W_B vs B`.
- **L2 (Trunk & Diffusion-Conditioning Coupling)**: `max_abs_diff` and JSON-safe `rel_l2_diff` (`rel_l2_defined` flag) vs `U` and vs `B` on: `z_init_cc`, trunk `s`, trunk `z`, `pdistogram`, and all 6 `diffusion_conditioning` tensors (`q, c, atom_enc_bias, atom_dec_bias, token_trans_bias`; verify `to_keys` unchanged).
- **L3 (Blind 200-Step Diffusion Coordinates — All Arms Scored on Original Packet `C(p)`)**:
  - **Primary restraint endpoint**: Copy-symmetric Huber loss (`δ = 4.0 Å`, `d_upper = 18.0 Å`, `denom_k = 5.0`) on `(CA, C1')` atoms + satisfaction count `/5` (`<= 18.0 Å`).
  - **Parallel secondary restraint diagnostics (non-gating)**:
    1. Boltz-2 `token_to_rep_atom` copy-symmetric Huber loss & sat count `/5`;
    2. Minimum heavy-atom residue-residue copy-symmetric Huber loss & sat count `/5` (matching Boltz-2's training contact distance definition);
    3. Copy-specific single-copy loss (`C_A` on copy A, `C_B` on copy B) and `W_A/W_B` self-loss on `W(p)` (descriptive obedience check).
  - **Geometry & Steric Integrity (All vs `U`)**:
    - Per-chain backbone proper Kabsch RMSD (`det(R)=+1`: `CA` on chains `0, 1`, `C1'` on chain `2`);
    - Strict `< 1.5 Å` close-contact set diffs vs `U`: `added_sn` (same-type non-local) and `pr_lt15_added` (cross-type protein-RNA);
    - Global all-atom Kabsch RMSD vs `U` and vs `B` (descriptive).

### 5.2 Technical Gates (Hard Fail-Closed)
- **Gate R1 (Base & Background Integrity)**: `strict=True` ckpt load with `0` non-finite params; `use_kernels=False`; all steering flags `False`; `contact_pair_index` length `0`; `U` dual 8-field confidence max diff `<= 1e-6`; `feats_B` differs from `feats_U` ONLY in `contact_conditioning` (every non-constraint tensor SHA bit-identical).
- **Gate R2 (Quarantined `pkt_01 C_A` Repeatability, Excluded from 20 Slots)**:
  - Original 4 tensor diffs (`s, z, pdistogram, x_raw`) each `<= 1e-5`;
  - Separately reported 8-field dual confidence diffs (`conf_base_U_full`, `conf_arm_full`) each `<= 1e-5`;
  - ALL 6 checks hard-gated (`R2_pass = all`).
- **Gate R3 (Dynamic Independent Audit — No Blind Boolean Trust)**:
  - Exact call counts: `19` trunks, `19` diffusions (`19 × 200 = 3,800` `no_grad` denoiser calls, `19/19` pre/post noise-tape SHA verified, `0` steering/potential calls), `38 + 2 = 40` finite confidence calls (`40/40` exact 5-input tuple SHA verified, rejecting any mixed trunk/feats except the explicitly tagged `2` `conf_head_direct_swap` diagnostics);
  - Exact feature-matrix invariants verified for `U`, `B`, all `16` `C_A/C_B/W_A/W_B`, and R2 repeat; `W(p) ∩ C(p) == ∅` and exact marginal match verified for all `4` packets; `reaggregate_gates_from_lock_dict` exact match on disk round-trip.

### 5.3 Functional Blind Stop Gates (ALL Required for `stage1_blind_pass == True`; Otherwise `STOP_AT_BLIND_DIAGNOSTIC`)
1. **Technical Gates**: `R1 & R2 & R3 == True`.
2. **Coupling vs Background `B` (Equal-Weight Mirror Mean `C` vs `B`, `mean20(B) > 1e-6`)**:
   - Relative loss drop `rel_drop_C_vs_B = (mean20(B) - mean20(C)) / mean20(B) >= 0.20` (`>= 20%`);
   - Per-packet win rate: `C` strictly lower than `B` on **`>= 3 / 4` packets** (5-sample mirror mean).
   - *(Reported in parallel: `rel_drop_C_vs_U`, `B - U`, and leave-one-sample-out descriptive sensitivity across the 5 shared noise indices!)*
3. **Pairing Specificity vs Fixed-Marginal Mismatch `W` (`C` vs `W`, scored on original `C(p)`)**:
   - `C` strictly lower than `W` on **`>= 3 / 4` packets** AND `mean20(C) < mean20(W)`.
4. **Fold Preservation (Checked Individually on BOTH `C_A` AND `C_B` — Never Masked by Averaging!)**:
   - `max(rmsd_mean20(C_A), rmsd_mean20(C_B)) <= 2.5 Å`;
   - `max(worst_chain_rmsd_mean20(C_A), worst_chain_rmsd_mean20(C_B)) <= 3.0 Å`.
5. **Close-Contact Safety (Checked Individually on BOTH `C_A` AND `C_B`!)**:
   - `max(added_sn_mean20(C_A), added_sn_mean20(C_B)) <= 3.0` AND `max(added_sn_pos_count(C_A), added_sn_pos_count(C_B)) <= 10 / 20`;
   - `max(pr_lt15_added_mean20(C_A), pr_lt15_added_mean20(C_B)) <= 3.0`.
6. **Hard Stop & Publish Integrity**:
   - Uses atomic `ExclusiveRunPublisher` (`0444` 4-file bundle: `PUBLISH_MANIFEST.json`, `stage1_9N9C_u_boltz2_blind_lock.json`, `stage1_9N9C_u_boltz2_raw_coords.pt`, `r2_repeat_excluded_coords.pt`; on any exception, removes partial outputs & manifest leaving ONLY `0444 RUN_FAILED.json`).
   - **Stops strictly at blind lock or failure archive**: ZERO reference evaluation, ZERO auto-retry on failure, ZERO unblinding, ZERO expansion to second target.

---

## 6. Mandatory Offline Pure-CPU Synthetic Verification Plan (Step 1 Before Any GPU Sign-Off)

Before requesting any H800 execution, we will deliver a frozen (`0444`) Stage-1 runner and run two independent `nobody` (`UID 65534`) hidden-GPU (`CUDA_VISIBLE_DEVICES=''`) offline CPU synthetic subprocesses (seccomp/network-free, zero real checkpoint loading, zero real target/MSA/coordinate reads, zero sealed-path references, `-O` and overwrite rejected, byte-identical output JSON) verifying:
1. **Feature-Matrix & Padding Contract (`U / B / C_A / C_B / W_A / W_B`)**:
   - Synthetic 3-chain homodimer+RNA complex (`2` identical 4-aa protein chains + `1` 4-nt RNA chain) parsed through real `parse_boltz_schema` + `Boltz2Featurizer` using local `boltz-cache/mols/` under `_BlockedSocket` (proving offline mol loading & explicit fail-closed on missing residue `.pkl`);
   - Non-zero padding case (`N_valid = 12, N_pad = 16`): verifies `U` all `UNSPECIFIED` on valid & `0` on pad, `B` all `UNSELECTED` on valid & `0` on pad (NOT reverted to `UNSPECIFIED`), `C_A/C_B` mirror indices & exact `18.0 Å` thresholds, `contact_pair_index` empty (`force=False`);
   - `W` fixed-marginal zero-overlap derangement: verifies exact marginals & `W ∩ C == ∅` on distinct endpoints, lexicographic fallback on repeated-endpoint feasible case, and fail-closed rejection on infeasible (`K=1`, majority-repeated endpoint), out-of-range, or colliding packets.
2. **Diffusion Tape & Zero-Steering Runtime Guards**:
   - Tiny synthetic `Boltz2` trunk + `AtomDiffusion` + `ConfidenceModule` (`add_z_input_to_z=True`, own `contact_conditioning`):
     - Rejects tampered `sigmas`, `gammas`, `eps0`, `random_R`, `random_tr`, or `eps` BEFORE denoiser step 0 (`0` denoiser calls);
     - Rejects `contact_guidance_update=True`, `fk_steering=True`, `physical_guidance_update=True`, or non-empty `contact_pair_index` BEFORE step 0;
     - Proves `torch.is_grad_enabled() == False` on every denoiser call.
3. **Complete-Tuple Dual Confidence Isolation**:
   - Proves `conf_base_U_full` SHA guard REJECTS passing `(trunk_U, feats_arm)` (stale arm `contact_conditioning` leak!) while `conf_head_direct_swap` cleanly measures non-zero direct head shift when `feats_arm` replaces `feats_U` at fixed `(x_pred, trunk_U)`;
   - Proves 8-field finite check rejects NaN/Inf/missing keys on non-ranking fields (`complex_ipde`, `protein_iptm`, etc.) and dual comparison rejects non-ranking drift.
4. **Mirror Aggregation, Gate Logic, Dynamic R3 & Atomic Publish Rollback**:
   - Proves `C` is equal-weight `0.5*(C_A + C_B)` (cherry-picking `min` rejected);
   - Proves a fold/clash violation on `C_B` alone fails the gate even when `C_A` passes;
   - Proves `C` fails when `B - U` explains the entire drop (`C` vs `B` fails) OR when `W` matches `C` (`C` vs `W` fails);
   - Proves dynamic R3 rejects missing counts, tampered scalars, R2 slot leak, or missing `W ∩ C == ∅`;
   - Proves all 4 `ExclusiveRunPublisher` fault modes (including persistent manifest `os.chmod` failure) leave exact `["RUN_FAILED.json"]` (`0444`).
