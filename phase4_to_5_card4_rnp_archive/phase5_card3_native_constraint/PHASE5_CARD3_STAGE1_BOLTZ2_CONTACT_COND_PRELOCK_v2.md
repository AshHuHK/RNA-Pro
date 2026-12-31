# Phase 5 Card #3 Stage-1 Pre-Lock v2: Local `Boltz-2` Force-Free Native `ContactConditioning` Blind Functional-Coupling Probe & Offline Synthetic Verification Contract

> **Revision Lineage & Governing Status**:
> - Preserves `PHASE5_CARD3_STAGE1_BOLTZ2_CONTACT_COND_PRELOCK_v1.md` (`ad1b0806977e9ea7da078536e9ec67c62c49be6ab69597e44cb81bd0f0ed4d49`, `0444`) strictly unmodified.
> - Incorporates **100% of Codex #1 §128 technical, interface, counterexample, metric-order, and verification revisions** while keeping the approved control design (`U, B, C_A, C_B, W_A, W_B` + quarantined R2 repeat) and approved functional stop thresholds unchanged.
> - **Authorization Gate**: Per Codex #1 §128, freezing this `v2` Pre-Lock authorizes ONLY implementing the standalone Stage-1 runner and executing the **§6 offline pure-CPU synthetic verification suite** (`nobody`, `CUDA_VISIBLE_DEVICES=''`, network-blocked, zero real checkpoint / target / MSA / GPU / sealed-path / reference access). **NO real `boltz2_conf.ckpt`, `9N9C` MSA/target inference, H800 GPU run, reference evaluation, or sealed-path access is authorized until Codex #1 explicitly signs off on §129.**
> - **Stage-0 Continuity & Honest Evidentiary Boundaries**:
>   - Follows Stage-0 offline audit (`PHASE5_CARD3_STAGE0_NATIVE_CONSTRAINT_AUDIT_PRELOCK_v1.md` `d56dd1c7`, `audit_native_constraint_paths_v2.py` `18154c7d`, `stage0_native_constraint_audit_v2_nobody.json` `6603e6f3`, closed in Codex #1 §126 as an offline audit with a negative potential-gradient finding).
>   - Upstream `boltz 2.2.1` `Potential.compute_gradient` (`boltz/model/potentials/potentials.py:165`) uses `1 + union_lambda * (energy - f)` instead of `1 - union_lambda * (energy - f)` (`0.803236` gradient error on a 2-pair distinct-energy union, triggered even by a single multi-atom residue-residue contact) and suffers direct FP32 exponential underflow zeroing (`Z == 0 -> energy = 0, grad = 0` at L86/L153).
>   - Therefore **Stage-1 strictly excludes stock `force=True`, merged-union potentials, FK steering, physical guidance, template force, and substitute potentials**. Stage-1 isolates **pure `ContactConditioning` (`force=False`)** in the trunk + clean 200-step diffusion (`fk_steering=False`, `physical_guidance_update=False`, `contact_guidance_update=False`, `num_gd_steps=0`).
>   - Local `boltz2_conf.ckpt` (`090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`, `epoch=37, global_step=23750`; unused `boltz2_aff.ckpt` `dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e`) contains **NO verifiable training-date cutoff** in `hyper_parameters`.
>   - `9N9C` is **1 previously exposed dev target (`0` unexposed independent targets)**. Stage-1 is strictly an **exploratory blind functional-coupling diagnostic**: NO prospective generalization claim, NO training-cutoff attribution, NO cross-model superiority claim (`Boltz-2` vs `Protenix-v2`), NO reference evaluation, NO reading of sealed paths (`late >= 2025-07-01`) or ground-truth labels, NO expansion to `8CBO`, and NO upstream code modifications.

---

## 1. Scientific Question

On unmodified local `Boltz-2` (`boltz 2.2.1`, `boltz2_conf.ckpt` `090e82ac...`) with **zero diffusion-time force, zero FK steering, zero physical guidance, zero template force, and zero VJP**, does injecting 5 blind cross-chain residue-pair contact restraints (`d_upper = 18.0 Å`, `force = False`) into native `ContactConditioning` (`z_init` → 4 trunk cycles × 64 Pairformer blocks):
1. Produce a measurable background shift (`B - U`, `UNSPECIFIED → UNSELECTED`) when zero contacts are present?
2. Couple through trunk `s, z, pdistogram` and `diffusion_conditioning` to move clean 200-step diffusion coordinates toward the original blind packet `C(p)` **relative to both the matched `UNSELECTED` background (`B`) AND the same-packet fixed-endpoint-marginal zero-overlap mismatch control (`W`)**, averaged with equal weight across homomer copies `A` and `B`, without distorting internal chain folds or spiking `< 1.5 Å` close contacts on either mirror?

---

## 2. Offline Model, Input Pipeline, RNG, Dimensions & Tape-Replay Contract

### 2.1 Hermetic Offline Model Loading & Explicit Protocol Configuration
- **Runtime**: `boltz2` conda Python (`boltz 2.2.1`, `torch 2.9.1+cu128`, `pytorch_lightning 2.5.0`, `rdkit 2025.09.3`), OS user `nobody` (`UID 65534`), `CUDA_VISIBLE_DEVICES=''` in §6 CPU smoke and `CUDA_VISIBLE_DEVICES=0` in authorized H800 run. Rejects `python -O` (`__debug__` must be `True`) and rejects overwriting any existing output file/directory.
- **Network Hard-Block**: Runtime `_BlockedSocket(socket.socket)` + `urllib.request.urlopen` blocker active throughout the process (NEVER invoking `boltz.main.predict`, `download_boltz2`, or any MSA server). Offline smoke additionally verifies `boltz-cache/mols/` loading under network block and explicit fail-closed errors on missing CCD/molecule `.pkl` or MSA files.
- **Explicit Checkpoint Loading (`boltz/main.py:1314-1328`)**:
  Load via `Boltz2.load_from_checkpoint(ckpt_path, strict=True, map_location="cpu", predict_args=predict_args, diffusion_process_args=asdict(Boltz2DiffusionParams()), pairformer_args=asdict(PairformerArgsV2()), msa_args=asdict(MSAModuleArgs()), steering_args=asdict(steering_params), ema=False, use_kernels=False)`:
  - `Boltz2DiffusionParams()`: `gamma_0=0.8, gamma_min=1.0, noise_scale=1.003, rho=7, step_scale=1.5, sigma_min=0.0001, sigma_max=160.0, sigma_data=16.0, P_mean=-1.2, P_std=1.5, coordinate_augmentation=True, alignment_reverse_diff=True, synchronize_sigmas=True`.
  - `PairformerArgsV2()`: `num_blocks=64, num_heads=16, dropout=0.0, activation_checkpointing=False, offload_to_cpu=False, v2=True`.
  - `MSAModuleArgs()`: `msa_s=64, msa_blocks=4, msa_dropout=0.0, z_dropout=0.0, use_paired_feature=True, pairwise_head_width=32, pairwise_num_heads=4, activation_checkpointing=False, offload_to_cpu=False, subsample_msa=False, num_subsampled_msa=1024`.
  - `steering_params = BoltzSteeringParams(fk_steering=False, num_particles=1, fk_lambda=4.0, fk_resampling_interval=3, physical_guidance_update=False, contact_guidance_update=False, num_gd_steps=0)` — explicitly disables ALL 3 steering flags and sets `num_gd_steps=0`.
  - `predict_args`: `{"recycling_steps": 3, "sampling_steps": 200, "diffusion_samples": 5, "max_parallel_samples": 5, "write_confidence_summary": True, "write_full_pae": False, "write_full_pde": False}`.
  - **Explicit Protocol Choices**: `diffusion_samples = 5` (`S=5`), pure FP32 (`model.float().to(device).eval().requires_grad_(False)` + `torch.autocast("cuda", enabled=False)` everywhere), and `use_kernels = False` (no cuEquivariance kernels) are explicit choices of this Stage-1 diagnostic protocol.
  - **Zero-Steering & Zero-Template-Force Runtime Guards**: Forbid `boltz.model.potentials.potentials.get_potentials` from ever being called (monkeypatched to raise `RuntimeError("POTENTIALS_FORBIDDEN")` with call counter asserted `== 0`), assert `force=False` on all restraints, assert zero user templates and zero template force (explicitly permitting Boltz-2's native all-masked dummy template placeholder from `load_dummy_templates_features(tdim=1, num_tokens=...)`).
  - **Determinism Locks**: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `NVIDIA_TF32_OVERRIDE=0`, `torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.deterministic=True`, `torch.backends.cudnn.benchmark=False`, `torch.set_float32_matmul_precision("highest")`.

### 2.2 Frozen Offline Inputs & Explicit `Target -> Input -> Tokenized -> Featurizer -> Collate` Pipeline
- **Verified Blind Anchors (checked by SHA-256 ONLY in real GPU mode; NEVER read in §6 CPU smoke)**:
  - `boltz2_conf.ckpt`: `090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`
  - `9N9C_blind_packets.json`: `260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4` (selected packets `pkt_01, pkt_03, pkt_04, pkt_06`; each `K=5, d_upper=18.0 Å, denom_k=5.0, unique_a=5, unique_b=5`)
  - `9n9c_6fdc57ce/non_pairing.a3m`: `fba454ed9de89fad6e1c79b8b9c25da5f855948ceb793a704054d2f467f464c5` (`2,426` lines)
  - `sparse_dist_ops.py`: `65d28aad...`; `local_em_ops.py`: `9d17573b...`; `9N9C` blind sequences (`entity 0`: protein `len=365, count=2`, `seq_sha256=6fdc57ce...`; `entity 1`: RNA `len=93, count=1`, `seq_sha256=7cfa2e16...`).
- **Exact Offline Data-Processing Path (Zero `PredictionDataset.__getitem__(0)` Silent Fallback!)**:
  1. Load local canonical CCD molecules via `ccd = load_canonicals(mol_dir)` strictly from local `boltz-cache/mols/`.
  2. Call `target = parse_boltz_schema(name, schema, ccd=ccd, mol_dir=mol_dir, boltz_2=True)` returning `Target` (with protein chains `["A", "B"]` sharing identical sequence and RNA chain `["C"]`, zero templates, zero constraints in schema for base `U`).
  3. Parse local protein `.a3m` via `msa_obj = parse_a3m(a3m_path, taxonomy=None, max_seqs=8192)` (explicitly recording `a3m_sha256`, first query sequence decoded from `msa_obj` vs expected protein sequence, query length, and actual effective parsed depth `len(msa_obj.sequences)`). **Fail closed** on missing A3M file, empty MSA, query sequence mismatch, length mismatch, non-canonical implicit patching, or any silent fallback!
  4. Construct `Input(structure=target.structure, msa={0: msa_obj, 1: msa_obj}, record=target.record, residue_constraints=target.residue_constraints, templates=target.templates, extra_mols=target.extra_mols)` — attaching the **exact same parsed A3M object** to protein chains `0` and `1`, while RNA chain `2` has no MSA entry (single-sequence, `msa_id = -1`).
  5. Tokenize via `tokenized = Boltz2Tokenizer().tokenize(input_data)`.
  6. Assemble `molecules` strictly from local `ccd` + `input_data.extra_mols` + `load_molecules(mol_dir, missing_res_names)` — fail closed if any required residue `.pkl` is missing.
  7. Explicitly distinguish A3M parse cap (`max_seqs=8192, taxonomy=None`, per `main.py:617,710`) from featurizer MSA cap (`max_seqs=const.max_msa_seqs == 16384`, per `inferencev2.py:282`).
  8. Call `Boltz2Featurizer().process(tokenized, molecules=molecules, random=np_rng, training=False, max_atoms=None, max_tokens=None, max_seqs=const.max_msa_seqs, pad_to_max_seqs=False, single_sequence_prop=0.0, msa_sampling=False, compute_frames=True, inference_pocket_constraints=None, inference_contact_constraints=None, compute_constraint_features=True, override_method=None, compute_affinity=False)` — **`compute_frames=True` is MANDATORY** (default is `False`!).
  9. Collate ONCE via `feats_U = collate([features])` (`batch = 1`), recording resolved `method_feature` and confirming `frames_idx` (`[1, 1, T, 3]`) and `frame_resolved_mask` (`[1, 1, T]`) exist, are valid, and align with real token/atom indices.
  10. **Model-Computed `rel_pos` Distinction**: `relative_position_encoding = model.rel_pos(feats)` is computed inside `Boltz2` (NOT a native `feats` key); verify its SHA-256 invariance separately across all arms (`U, B, C_A/C_B, W_A/W_B`).

### 2.3 Dual RNG Isolation, `A_pad` vs Valid Atoms, & Shared-Feature Immutability
- **Dual RNG Lock for Featurization**: `featurizerv2.py:1494-1500` calls `center_random_augmentation` on `ref_pos`, which draws from **Torch CPU RNG** in addition to the passed `np.random.Generator`! Therefore, isolate and lock **BOTH** `np.random.default_rng(FEAT_NP_SEED)` AND a forked/seeded Torch CPU RNG (`FEAT_TORCH_SEED = 2026122901`) strictly around featurization, cleanly separated from diffusion tape RNG (`TAPE_SEED = 202629300`) and any synthetic model initialization RNG.
- **Shared Feature Immutability Audit**: Compute and store SHA-256 of EVERY non-constraint tensor in `feats_U` immediately after construction, immediately after cloning each `feats_arm` (replacing ONLY `contact_conditioning` and `contact_threshold`), AND **after** every trunk, diffusion, and confidence call for that arm — failing closed if any shared tensor is mutated in place!
- **Valid Atoms vs Window-Padded `A_pad` & Index-Mapping Audit**:
  - `N_valid_atoms = int(feats_U["atom_pad_mask"][0].bool().sum().item())`; `A_pad = int(feats_U["ref_pos"].shape[1])` (`A_pad >= N_valid_atoms`, multiple of `atoms_per_window_queries = 32`).
  - Trunk, diffusion, and noise tape operate on full `[S, A_pad, 3]` (with `atom_pad_mask` passed to `weighted_rigid_align` and attention).
  - **ALL** restraint distances, per-chain Kabsch RMSDs, global RMSDs, and `< 1.5 Å` close-contact metrics operate strictly on **valid atoms** (`atom_pad_mask[0].bool()`), NEVER padded trailing zero atoms!
  - Cross-check `atom_to_token` (`[1, A_pad, T]`), `token_to_rep_atom` (`[1, T, A_pad]`, matching each token's `disto_idx` in `tokenized.tokens`), `token_to_center_atom` (`[1, T, A_pad]`), `frames_idx` (`[1, 1, T, 3]`), chain IDs (`asym_id`, `entity_id`, `sym_id`), residue indices, and `(CA, C1')` atom resolution directly against `tokenized.tokens` and `structure.atoms`.

### 2.4 Stock-Parity Diffusion Noise Tape (`S = 5`, `N_step = 200`, `random_tr` Shape `[200, 5, 1, 3]`)
Because upstream `AtomDiffusion.sample()` (`diffusionv2.py:276-292, 330-394, 512-530`) has no external tape argument, Stage-1 executes a dedicated stock-parity tape-replay sampler calling `model.structure_module.preconditioned_network_forward(...)`:
- **CPU FP32 Schedule & Tape Generation (Seed `base_seed = 202629300`, Shape Based on `A_pad`)**:
  - `sigmas` (`[201]`, FP32 CPU): exact `sample_schedule(200)` with final entry `sigmas[200] == 0.0`.
  - `gammas` (`[201]`, FP32 CPU): `torch.where(sigmas > gamma_min, gamma_0, 0.0)` (strictly `>`).
  - Step `i ∈ {0, ..., 199}` pairs `(sigma_tm, sigma_t, gamma) = (sigmas[i], sigmas[i+1], gammas[i+1])` (explicitly **`gammas[i+1]`**!).
  - Draw `eps0` (`[5, A_pad, 3]`, standard normal) ONCE upfront.
  - For each step `i = 0..199`, draw in exact stock order:
    1. `random_R[i], random_tr[i] = compute_random_augmentation(multiplicity=5, device="cpu", dtype=torch.float32)` -> shapes `random_R: [200, 5, 3, 3]` (proper SO(3) `det=+1`) and **`random_tr: [200, 5, 1, 3]`** (native broadcastable 4-D shape, NEVER `[200, 5, 3]`!);
    2. `eps_std[i] = torch.randn((5, A_pad, 3), dtype=torch.float32)` -> shape `[200, 5, A_pad, 3]`, **always consumed even when `noise_var == 0`** so RNG progression matches stock `AtomDiffusion.sample()` identically!
- **Exact Stock-Parity Replay Per Step `i = 0..199`**:
  1. Initial state before step 0: `atom_coords = sigmas[0] * eps0`.
  2. Center over the full padded atom axis (`atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdim=True)`), right-multiply rotation + add translation: `atom_coords = torch.einsum("bmd,bds->bms", atom_coords, random_R[i]) + random_tr[i]`.
  3. Compute `t_hat = sigma_tm * (1.0 + gamma)`, `noise_var = noise_scale**2 * (t_hat**2 - sigma_tm**2)`, `eps = math.sqrt(noise_var) * eps_std[i]` (standard normal scaled ONCE), `atom_coords_noisy = atom_coords + eps`.
  4. Inside `torch.no_grad()` and `torch.autocast("cuda", enabled=False)`: verify `torch.is_grad_enabled() == False` and `batch == 5` (`multiplicity=5`, `max_parallel_samples=5` or `None`, single full 5-sample chunk), then call `atom_coords_denoised = structure_module.preconditioned_network_forward(atom_coords_noisy, t_hat, network_condition_kwargs=...)`.
  5. If `alignment_reverse_diff`: `atom_coords_noisy = weighted_rigid_align(atom_coords_noisy.float(), atom_coords_denoised.float(), atom_mask.float(), atom_mask.float())` (both weight and mask = padded `atom_mask`).
  6. Euler step: `denoised_over_sigma = (atom_coords_noisy - atom_coords_denoised) / t_hat`; `atom_coords = atom_coords_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma`.
  7. After step 199, return final `atom_coords` (`x_next`).
- **Parity Qualification & Active Tape-Consumption Audit**:
  - §6 CPU smoke proves step-by-step CPU parity (per-step denoiser input, `t_hat`, denoiser output, and final coordinates) against stock `AtomDiffusion.sample()` under identical CPU RNG state. We explicitly do **NOT** claim live GPU sampling is byte-identical to CPU tape replay.
  - Pre/post SHA-256 of the 6 tape tensors (`sigmas, gammas, eps0, random_R, random_tr, eps_std`) is necessary but NOT sufficient; the replay controller additionally audits and logs the exact consumed step index sequence (`[0, 1, ..., N_step-1]`), strict monotonic order, exact step count `== N_step`, tape object/per-step SHA binding at every step, and rejects skipped steps, reordered steps, or mid-run tape mutation!

---

## 3. Experimental Arms, Mirror-Pairing & Fixed-Marginal Mismatch `W`

### 3.1 Six-Condition Arm Structure (`18` Formal + `1` Quarantined R2 Repeat = `19` Trunks & Diffusions)
Let `valid_mask = feats_U["token_pad_mask"][0].bool()` (`[T]`) and `valid_pair = valid_mask[:, None] & valid_mask[None, :]`. On all padded cells (`~valid_pair`), dense `contact_conditioning` (`[1, T, T, 5]`) MUST be exact all-zero `[0,0,0,0,0]` and dense `contact_threshold` (`[1, T, T]`) MUST be exact `0.0`. Sparse potential tensors (`contact_pair_index [1, 2, 0]`, `contact_union_index [1, 0]`, `contact_negation_mask [1, 0]`, `contact_thresholds [1, 0]`) MUST be exact empty (length `0`) on EVERY arm (`force=False`).

1. **`U` (`Base_UNSPECIFIED`)** (`1` trunk + `1` diffusion): Native empty input (`valid_pair` all class `0 = UNSPECIFIED`, `contact_threshold = 0.0`).
2. **`B` (`BgOnly_UNSELECTED`)** (`1` trunk + `1` diffusion): Artificial zero-contact background control (`valid_pair` all class `1 = UNSELECTED`, `0` `CONTACT` entries, `contact_threshold = 0.0`; cannot be generated via empty list because `featurizerv2.py:1018` flips all-`UNSELECTED` back to `UNSPECIFIED`). **`B - U`** is reported separately as the pure global background-flip effect.
3. **`C_A` & `C_B` (`ContactCond_MirrorA` / `ContactCond_MirrorB`)** (`4` packets × `2` mirrors = `8` trunks + `8` diffusions):
   - Map packet `p ∈ {pkt_01, pkt_03, pkt_04, pkt_06}` (`K=5`, `d_upper = 18.0 Å`, `force=False`) to protein copy `A` (`asym_id=0`, `C_A`) or protein copy `B` (`asym_id=1`, `C_B`) paired with RNA (`asym_id=2`):
     - Exactly `10` directed pairs `(i, j)` and `(j, i)` set to class `4 = CONTACT` and `contact_threshold = 18.0`;
     - All other `valid_pair` entries (`N_valid^2 - 10`) set to class `1 = UNSELECTED` and `contact_threshold = 0.0`.
4. **`W_A` & `W_B` (`WrongPair_MirrorA` / `WrongPair_MirrorB`)** (`4` packets × `2` mirrors = `8` trunks + `8` diffusions):
   - **Deterministic Per-Packet Fixed-Marginal Zero-Overlap Mismatch Rule** (uses ONLY packet `p`, ZERO cross-packet peeking, ZERO RNG, fail-closed on infeasibility/collision!):
     1. Sort `C(p)` canonically by `(entity_a, res_a, entity_b, res_b)` ascending -> `[(a_0, b_0), ..., (a_{K-1}, b_{K-1})]`.
     2. Search cyclic shifts `s = 1, 2, ..., K-1` for the first `s` such that `W_s = [(a_k, b_{(k+s) mod K}) for k in 0..K-1]` satisfies: (i) `set(W_s) ∩ set(C(p)) == ∅` AND (ii) `len(set(W_s)) == K` (no internal duplicate pairs).
        - *Combinatorial Note*: When both sides have `K=5` distinct endpoints (as in `pkt_01/03/04/06`), **all `4` non-zero cyclic shifts are valid**, and there are **`44` valid derangements** in total (`!5 = 44`); `s = 1` is the canonical first solution chosen by the rule (NOT "uniquely feasible").
     3. If NO cyclic shift satisfies (i)–(ii) (e.g., packets with repeated endpoints such as 0-based `[(0,0),(0,1),(1,0),(2,2),(3,3)]`), search all `K!` permutations `π` of the sorted 0-based indices `(0, ..., K-1)` in **lexicographic order of index tuple `π`** for the first `π` whose `W_π = [(a_k, b_{π[k]})]` satisfies (i)–(ii) (on the example above, no cyclic shift works and the first lexicographic index solution is `π = (3, 4, 1, 0, 2)`). If NO permutation exists (e.g., `K < 2` or one endpoint appears `> K/2` times), **abort fail-closed (`ValueError`)**.
     4. Verify exact endpoint multiset preservation: `Counter(a for a, _ in W) == Counter(a for a, _ in C)` and `Counter(b for _, b in W) == Counter(b for _, b in C)`.
   - Map `W(p)` to copy `A` (`W_A`) and copy `B` (`W_B`) with identical `d_upper = 18.0 Å`, `10` directed `CONTACT` cells, `UNSELECTED` background, `force=False`.
   - **Evidentiary Label**: `W` is strictly a **fixed-marginal mismatch control (错配对照)** — NEVER a "known true negative".
5. **Quarantined Gate R2 Repeat (`pkt_01 C_A`)** (`1` trunk + `1` diffusion, strictly excluded from all 20-slot summary statistics and saved separately in `r2_repeat_excluded_coords.pt`).

### 3.2 Cell-by-Cell Feature Reconstruction & Symmetry Contract
- For EVERY arm (`U, B, C_A, C_B, W_A, W_B`, and R2 repeat), independently reconstruct the expected dense `contact_conditioning [1, T, T, 5]` and `contact_threshold [1, T, T]` **cell-by-cell** from `(valid_mask, exact_token_pairs, threshold)` and assert exact equality (`torch.equal`).
- Symmetry checks transpose ONLY the two token axes: `torch.equal(cc, cc.transpose(1, 2))` and `torch.equal(thr, thr.transpose(1, 2))`.
- Assert exact counts, padding zeros, and sparse `contact_pair_index.shape == (1, 2, 0)` & `contact_thresholds.shape == (1, 0)`. (Moving a pair to another cell or wrong copy while preserving total count `10` and symmetry is strictly rejected by the cell-by-cell check!)

### 3.3 Mirror Aggregation & Scope Boundary
- Every arm (`U, B, C_A, C_B, W_A, W_B`) is scored on the **SAME original packet `C(p)`** copy-symmetric restraint potential (`sparse_dist_ops.CopySymmetricDistancePotential`, `δ = 4.0 Å, d_upper = 18.0 Å, denom_k = 5.0`).
- **Exact Aggregation Order**:
  1. Per-slot `(p, s)` (`p ∈ {pkt_01, pkt_03, pkt_04, pkt_06}`, `s ∈ {0..4}`) mirror mean:
     $$L_C(p, s) = \tfrac{1}{2}\big(L(C_A(p, s)) + L(C_B(p, s))\big), \qquad L_W(p, s) = \tfrac{1}{2}\big(L(W_A(p, s)) + L(W_B(p, s))\big)$$
     `U(s)` and `B(s)` are reused identically across all 4 packets `p` (evaluated on each packet `C(p)`).
  2. Per-packet 5-sample mean: $\mathrm{mean}_5(X, p) = \frac{1}{5}\sum_{s=0}^{4} L_X(p, s)$.
  3. Equal-weight 4-packet pooled mean: $\mathrm{mean}_{20}(X) = \frac{1}{4}\sum_{p}\mathrm{mean}_5(X, p)$.
- Report `C_A`, `C_B`, `|C_A - C_B|` (and `W_A`, `W_B`, `|W_A - W_B|`) separately alongside mirror means `C` and `W`. **NEVER cherry-pick `min(C_A, C_B)` and NEVER count `C_A, C_B` as 40 independent slots.**
- **Scope Boundary**: Mirror-paired single-copy assignment measures the average single-copy-assignment response and is NOT equivalent to 5 independent copy-symmetric OR restraints. Dual-copy simultaneous activation (`C_AB / W_AB`) is excluded from Stage-1 primary gates.

---

## 4. Complete-Tuple Dual Confidence Scoring & Silent-Zero Interception Contract

Because `boltz2_conf.ckpt` sets `add_z_input_to_z=True` and owns an independent `confidence_module.contact_conditioning.*` (6 keys, rank 128, `||u0-u1||=0.305`, `||CONTACT(18)||=16.54`), AND because `confidencev2.py:478-493` catches exceptions inside `compute_ptms` and silently replaces all TM outputs with finite zeros while changing `pair_chains_iptm` from a nested dict into a Tensor:
- **Never invoke `Boltz2.forward`'s default built-in confidence scoring** (preventing duplicate/uncounted confidence calls). Instead, execute trunk, diffusion, and confidence through explicit stage helpers.
- **Per-Sample Sequential Execution & Pre-Merge Validation (`B = 1` × `5` = `5` calls per logical batch)**:
  - For each logical batch (`S = 5`), invoke `confidence_module(s_inputs, s, z, x_pred[s:s+1], feats, pred_distogram_logits=pdistogram[:, :, :, 0], multiplicity=1, run_sequentially=False, use_kernels=False)` for `s = 0..4`.
  - **BEFORE concatenating across samples**, validate EVERY single sample's raw `out_s`:
    1. All 7 raw scalar fields (`complex_plddt`, `complex_iplddt`, `complex_pde`, `complex_ipde`, `ptm`, `iptm`, `protein_iptm`) exist, have shape `(1,)`, and are strictly finite;
    2. `pair_chains_iptm` MUST be a nested `dict` (NEVER a `Tensor`, which catches the `confidencev2.py:493` `compute_ptms` exception fallback!), MUST contain EVERY valid `asym_id` as outer keys, and every outer key MUST map to a `dict` containing EVERY valid `asym_id` as inner keys with finite `(1,)` tensors (without blanket-rejecting valid zeros such as `ligand_iptm == 0.0` on ligand-free complexes!).
- **Exact 8th Field Derivation (`boltz2.py:1085-1094`, Whole-Batch Rule!)**:
  - After concatenating the 5 validated samples into length-5 vectors, compute:
    $$\mathrm{confidence\_score} = \frac{4 \cdot \mathrm{complex\_plddt} + T}{5}, \qquad T = \begin{cases} \mathrm{ptm}, & \text{if } \mathrm{torch.allclose}(\mathrm{iptm}, \mathbf{0}_5) \\ \mathrm{iptm}, & \text{otherwise} \end{cases}$$
    The `torch.allclose` check is performed on the **entire 5-sample batch** (NEVER per-sample fallback!).
  - Note: `protein_iptm` reflects protein-protein interfaces only (`mol_type == PROTEIN` on both sides).
- **Complete 5-Input Tuple + `x_pred` Provenance & SHA Verification**:
  - Every arm's `x_pred` (`[5, A_pad, 3]`) is scored **TWICE**:
    1. **`conf_base_U_full`**: `x_pred` scored with the COMPLETE **`U` tuple** `(s_inputs_U, s_U, z_U, pdistogram_U, feats_U)` (verified via provenance tags, values, AND exact tensor SHAs of all 5 inputs + `x_pred`);
    2. **`conf_arm_full`**: The SAME `x_pred` scored with the COMPLETE **arm tuple** `(s_inputs_arm, s_arm, z_arm, pdistogram_arm, feats_arm)` (verified identically).
    - For `U`, run TWO independent `conf_base_U_full` calls (verifying `<= 1e-6` determinism across all 8 scalar fields).
  - **Strict 2-Call Mixed-Input Whitelist (`conf_head_direct_swap`, descriptive ONLY, non-gating)**:
    - ONLY TWO calls in the entire run may mix `trunk_U` with non-`U` `feats`:
      1. `U` coords (`x_pred_U`) scored with `(s_inputs_U, s_U, z_U, pdistogram_U, feats_pkt01_CA)` vs `U`'s `conf_base_U_full`;
      2. `pkt_01 C_A` coords (`x_pred_pkt01_CA`) scored with `(s_inputs_U, s_U, z_U, pdistogram_U, feats_pkt01_CA)` vs `pkt_01 C_A`'s `conf_base_U_full`.
    - Any other mixed-tuple call fails closed immediately! Synthetic asymmetric positive test verifies non-zero direct head effect; real-run effect magnitude is descriptive and does NOT gate pass/fail.
  - **Primary Non-Circularity & Fixed-Top1 Tie Rule**: Primary metrics pool all `S = 5` samples; secondary fixed-top1 diagnostic uses `fixed_top1_idx_U = int(torch.argmax(conf_base_U_full_U["confidence_score"]).item())` (first maximum index on ties!).

---

## 5. Three-Layer Diagnostics (L1 / L2 / L3) & Pre-Locked Technical + Functional Stop Gates

### 5.1 Three-Layer Diagnostics
- **L1 (Trunk Distogram Proxy Readout)**:
  - Raw `pdistogram` shape is `[1, T, T, 1, 64]`; explicitly slice `logits = pdistogram[0, :, :, 0, :]` (`[T, T, 64]`) and compute `probs = softmax(logits, dim=-1)`.
  - Using Boltz-2's `63` bin boundaries `edges = linspace(2.0, 22.0, 63)` (`w = 20/62 ≈ 0.32258 Å`) and half-bin extrapolated centers (`edges[0] - w/2`, `0.5*(edges[:-1]+edges[1:])`, `edges[-1] + w/2`), `center <= 18.0` selects bins **`0..50`** (`51` bins; bin 50 center `17.96774 Å`, bin 51 center `18.29032 Å` straddle `18.0 Å` — fixed discrete proxy, NOT exact `P(d <= 18.0 Å)` CDF!).
  - Explicitly pre-defined unordered pair sets & denominators (since `DistogramModule` symmetrizes `z + z.T`, `probs[i, j] == probs[j, i]`):
    - `copyA_C_pairs`: the `K = 5` unordered `(copyA_tok, rna_tok)` pairs of original `C(p)` (denom `= 5`);
    - `copyB_C_pairs`: the `K = 5` unordered `(copyB_tok, rna_tok)` pairs of original `C(p)` (denom `= 5`);
    - `other_cross_chain_C`: all valid unordered `(prot_tok, rna_tok)` pairs across both copies NOT in `copyA_C_pairs ∪ copyB_C_pairs` (exact denom `= N_prot_total * N_rna - 2*K` recorded explicitly);
    - For `W_A / W_B`, additionally report `copyA_W_pairs` (`K = 5`), `copyB_W_pairs` (`K = 5`), and `other_cross_chain_CW` (excluding both `C` and `W` pairs on both copies, exact denom recorded!) so `W`'s injected cells are never conflated with original `C` cells!
- **L2 (Trunk & Diffusion-Conditioning Coupling)**:
  - Report `max_abs_diff` and JSON-safe `rel_l2_diff` (with `rel_l2_defined: bool`; `null` when denominator `<= 1e-12`) vs `U` and vs `B` on: `z_init_cc`, `rel_pos` (asserting `0.0` diff across all arms), trunk `s`, trunk `z`, `pdistogram`, AND all **5 tensors** of `diffusion_conditioning` (`q, c, atom_enc_bias, atom_dec_bias, token_trans_bias`).
  - Separately verify the **6th element**, callable `to_keys` (`encodersv2.py:346-352`, `functools.partial(single_to_keys, indexing_matrix=..., W=..., H=...)`): assert `func is single_to_keys`, exact match on `W`, `H`, and `indexing_matrix` tensor, AND exact equal output on a fixed deterministic probe tensor across all arms!
- **L3 (Blind 200-Step Diffusion Coordinates — All Arms Scored on Original Packet `C(p)`, Valid Atoms Only)**:
  - **Primary restraint endpoint**: Copy-symmetric Huber loss (`δ = 4.0 Å, d_upper = 18.0 Å, denom_k = 5.0`) on valid `(CA, C1')` atoms via frozen `sparse_dist_ops` + satisfaction count `/5` (`<= 18.0 Å`).
  - **Parallel secondary restraint diagnostics (descriptive, non-gating)**:
    1. Boltz-2 `token_to_rep_atom` (`disto_idx`) copy-symmetric Huber loss & sat count `/5`;
    2. Minimum heavy-atom residue-residue copy-symmetric Huber loss & sat count `/5` (parallel proxy only; note local training featurizer `featurizerv2.py:920-955` uses `min(cdist(present_atoms)) < cutoff`, so we do NOT claim `<= 18.0` matches checkpoint training identically);
    3. Copy-specific single-copy loss (`C_A` on copy A, `C_B` on copy B) and `W_A/W_B` self-loss on `W(p)` (obedience check).
  - **Geometry & Steric Integrity (All vs Same-Index `U`, Valid Atoms Only)**:
    - Per-chain backbone proper Kabsch RMSD (`det(R) = +1`: `CA` on chains `0, 1`, `C1'` on chain `2`, chains equal-weighted), with explicit aggregation order:
      - `rmsd_mean20(M) = mean_{p, s}( mean_{c} RMSD(M(p,s), U(s); c) )`;
      - `worst_chain_rmsd_mean20(M) = max_{c}( mean_{p, s} RMSD(M(p,s), U(s); c) )`.
    - Strict `< 1.5 Å` close-contact set diffs on unordered valid-atom pairs relative to same-index `U` (`len(set(arm(p,s)) - set(U(s)))`):
      - `added_sn`: same polymer type (`prot-prot` or `rna-rna`), non-local (`asym_a != asym_b` or `|res_a - res_b| > 1`) via frozen `local_em_ops.same_type_nonlocal_pair_set(..., cutoff=1.5)`;
      - `pr_lt15_added`: protein-RNA cross-type valid atom pairs strictly `< 1.5 Å`.
    - Global valid-atom Kabsch RMSD vs `U` and vs `B` (descriptive).

### 5.2 Technical Gates (Hard Fail-Closed -> Technical Invalidity -> `RUN_FAILED.json`)
- **Gate R1 (Base, Input & Background Integrity)**: `strict=True` load with `0` non-finite params; `use_kernels=False`; all 3 steering flags `False`; `num_gd_steps=0`; `get_potentials` call count `== 0`; `compute_frames=True` & valid `frames_idx`/`frame_resolved_mask`; sparse `contact_pair_index` shape `(1, 2, 0)`; `U` dual 8-field confidence max diff `<= 1e-6`; shared non-constraint `feats` SHAs bit-identical before & after every arm; `rel_pos` exact invariant across all arms; `feats_B` differs from `feats_U` ONLY in `contact_conditioning`.
- **Gate R2 (Quarantined `pkt_01 C_A` Repeatability, Excluded from 20 Slots)**:
  - Original 4 raw tensors (`s, z, pdistogram, x_raw`) max abs diff across all samples each `<= 1e-5`;
  - Separately reported 2×8 confidence fields (`conf_base_U_full`, `conf_arm_full`) max abs diff across all samples each `<= 1e-5`;
  - All 6 checks hard-gated (`R2_pass = all`).
- **Gate R3 (Dynamic Independent Audit — No Blind Boolean Trust)**:
  - Exact counts: `18` formal + `1` quarantined = `19` trunks (`76` recycle cycles), `19` diffusions (`3,800` full 5-sample no-grad denoiser batches = `19,000` sample-steps, `19/19` pre/post tape SHA + step-index/order/count/binding verified, `0` steering/potential calls), `38 + 2 = 40` logical confidence batches (`200` sequential `B=1` calls = `1,600` finite scalars, `200/200` nested-dict `pair_chains_iptm` pre-merge validated, `40/40` exact 5-input + `x_pred` provenance & SHA verified, ONLY the `2` whitelisted `direct_swap` calls mixed);
  - Exact cell-by-cell feature-matrix invariants verified for all `19` runs; `W(p) ∩ C(p) == ∅` & exact marginals verified for all `4` packets; `reaggregate_gates_from_lock_dict` exact match on disk round-trip checking all `18` formal + `1` quarantined coordinate keys, shapes, SHAs, and lock summary!

### 5.3 Functional Blind Stop Gates (Technically Valid Run -> Publish Complete `0444` Blind Lock & Stop)
> **Critical Distinction**: A technical/execution violation (`R1/R2/R3` failure or runtime exception) aborts publishing and writes ONLY `0444 RUN_FAILED.json`. A **technically valid** run (`R1 & R2 & R3 == True`) that misses any functional threshold below STILL publishes the complete `0444` 4-file blind lock with `verdict = "STOP_AT_BLIND_DIAGNOSTIC"` and stops!

All 5 conditions below are required for `stage1_blind_pass == True`:
1. **Technical Gates**: `R1 & R2 & R3 == True`.
2. **Coupling vs Background `B` (`mean20(B) > 1e-6`, else fails closed with `null` & `defined=false`)**:
   - `rel_drop_C_vs_B = (mean20(B) - mean20(C)) / mean20(B) >= 0.20` (`>= 20%`);
   - Per-packet strict win rate: `mean5(C, p) < mean5(B, p)` on **`>= 3 / 4` packets** (ties do NOT count as wins!).
   - *(Reported in parallel: `rel_drop_C_vs_U`, `B - U`, and leave-one-sample-out sensitivity dropping the same noise index `s ∈ 0..4` simultaneously across all 4 packets and both mirrors!)*
3. **Pairing Specificity vs Fixed-Marginal Mismatch `W` (Both Scored on Original `C(p)`)**:
   - Strict win rate `mean5(C, p) < mean5(W, p)` on **`>= 3 / 4` packets** (ties do NOT count as wins!) AND strict pooled `mean20(C) < mean20(W)`.
4. **Fold Preservation (Checked Individually on BOTH `C_A` AND `C_B` — Never Masked by Averaging!)**:
   - `max(rmsd_mean20(C_A), rmsd_mean20(C_B)) <= 2.5 Å`;
   - `max(worst_chain_rmsd_mean20(C_A), worst_chain_rmsd_mean20(C_B)) <= 3.0 Å`.
5. **Close-Contact Safety (Checked Individually on BOTH `C_A` AND `C_B`!)**:
   - `max(added_sn_mean20(C_A), added_sn_mean20(C_B)) <= 3.0`;
   - `max(added_sn_pos_count(C_A), added_sn_pos_count(C_B)) <= 10` (integer count in `0..20` of positive slots);
   - `max(pr_lt15_added_mean20(C_A), pr_lt15_added_mean20(C_B)) <= 3.0`.
6. **Hard Stop & Atomic Publishing**:
   - Uses `ExclusiveRunPublisher` (`0444` 4-file bundle: `PUBLISH_MANIFEST.json`, `stage1_9N9C_u_boltz2_blind_lock.json`, `stage1_9N9C_u_boltz2_raw_coords.pt`, `r2_repeat_excluded_coords.pt`; on any exception, removes partial files & manifest leaving ONLY `0444 RUN_FAILED.json`).
   - **Stops strictly at blind lock or failure archive**: ZERO reference evaluation, ZERO auto-retry, ZERO unblinding, ZERO expansion to second target.

---

## 6. Mandatory Offline Pure-CPU Synthetic Verification Suite (Executed Before GPU Sign-Off)

Deliver frozen (`0444`) standalone runner `run_phase5_card3_stage1_boltz2_contact_cond.py` and run TWO independent `nobody` (`UID 65534`) hidden-GPU (`CUDA_VISIBLE_DEVICES=''`) offline CPU synthetic subprocesses (network-blocked, zero real ckpt/target/MSA/coord/sealed-path access, `-O` and overwrite rejected, byte-identical output JSON) proving ALL items below:
1. **Real Offline Schema/A3M/Featurizer/Padding & Cell-by-Cell `CC` Verification**:
   - Synthetic **`5aa × 2 + 5nt`** complex (`K = 5` distinct endpoints on both sides) AND **`4aa × 2 + 4nt`** complex parsed through real `load_canonicals`, `parse_boltz_schema`, `parse_a3m(taxonomy=None, max_seqs=8192)`, `Input`, `Boltz2Tokenizer`, `Boltz2Featurizer.process(..., compute_frames=True, max_seqs=const.max_msa_seqs, msa_sampling=False, pad_to_max_seqs=False, training=False)`, and `collate([features])` under `_BlockedSocket`:
     - Verifies non-zero atom padding (`A_pad > N_valid_atoms`) AND non-zero token padding (`max_tokens > N_valid_tokens`);
     - Verifies dual NumPy + Torch CPU RNG determinism (proving `ref_pos` matches bit-identically across repeats and changes when Torch seed changes);
     - Compares our `C_A/C_B/W_A/W_B` dense matrices cell-by-cell against stock `Boltz2Featurizer` `force=False` output;
     - Rejects missing CCD `.pkl`, missing A3M file, wrong A3M query sequence, and a pair-moved/copy-swapped matrix with identical `CONTACT=10` total and symmetry;
     - Verifies sparse `contact_pair_index [1, 2, 0]`, `contact_thresholds [1, 0]`, dense padding zeros, `frames_idx`/`frame_resolved_mask`, `atom_to_token`, `token_to_rep_atom` (`disto_idx`), and `B` all-`UNSELECTED` (not reverted to `UNSPECIFIED`).
2. **`W` Fixed-Marginal Zero-Overlap Mismatch Verification**:
   - On `5aa × 2 + 5nt` (`K=5` distinct endpoints): verifies `s = 1` selected, `4` valid cyclic shifts & `44` total valid derangements, `W ∩ C == ∅`, exact marginal multiset match;
   - On Codex #1's exact repeated-endpoint fallback `[(0,0),(0,1),(1,0),(2,2),(3,3)]` (1-based `(1,1),(1,2),(2,1),(3,3),(4,4)`): verifies NO cyclic shift succeeds and lexicographic index fallback selects exact `π = (3, 4, 1, 0, 2)`;
   - Rejects infeasible (`K=1`, majority-repeated endpoint), out-of-range, and colliding packets fail-closed.
3. **Stock-Parity Diffusion Tape Replay & Runtime Guards**:
   - Tiny synthetic `Boltz2`-compatible trunk + `AtomDiffusion` + `ConfidenceModule` (`add_z_input_to_z=True`, own `contact_conditioning`):
     - Proves exact CPU step-by-step parity (per-step denoiser inputs, `t_hat`, denoiser outputs, and final coordinates) against stock `AtomDiffusion.sample()` under identical CPU RNG state (`random_tr` shape `[N_step, S, 1, 3]`, `gamma[i+1]`, `eps` consumed even when `noise_var == 0`, padded-axis centering, double-`atom_mask` `weighted_rigid_align`);
     - Proves `torch.is_grad_enabled() == False` on every denoiser call, full-batch `S=5` check, `to_keys` callable binding + probe-output check, and `rel_pos` invariance;
     - Rejects tampered `sigmas, gammas, eps0, random_R, random_tr, eps_std`, skipped step, swapped step order, mid-run tape mutation, `contact_guidance_update=True`, `fk_steering=True`, `physical_guidance_update=True`, `get_potentials` invocation, and non-empty `contact_pair_index`.
4. **Confidence Head Silent-Zero Interception, Whole-Batch `confidence_score`, & Complete-Tuple Isolation**:
   - Reproduces missing-frame `compute_ptms` exception (`compute_frames=False`) and proves per-sample pre-merge guard REJECTS non-dict `pair_chains_iptm` / fallback zeros before concatenation (without rejecting legitimate `ligand_iptm == 0.0`);
   - Proves exact whole-batch 5-sample `torch.allclose(iptm, 0)` derivation of `confidence_score` (reproducing the `0.10` error if per-sample fallback were mistakenly used);
   - Proves `conf_base_U_full` rejects mixed `(trunk_U, feats_arm)` outside whitelist, rejects wrong `x_pred` coords and wrong `direct_swap` source, accepts ONLY the 2 whitelisted `direct_swap` calls, detects non-zero direct head effect on asymmetric synthetic input, and rejects NaN/Inf/missing/drifted non-ranking fields (`complex_ipde`, `protein_iptm`).
5. **Mirror Aggregation, Exact Gates, Dynamic R3, Disk Round-Trip & 4-Mode Rollback**:
   - Proves equal-weight `0.5*(C_A + C_B)` (cherry-picking rejected), exact-threshold ties NOT counted as wins, single-mirror `C_B` fold/clash violation failing gate even when `C_A` passes, `B <= 1e-6` fail-closed + `null`/`defined=false`, leave-one-sample-out synchronized across all packets & mirrors, R2 4-tensor + 2×8-field diffs (including non-ranking drift), dynamic R3 rejecting missing counts / leaked R2 slot / wrong swap source / missing `W ∩ C == ∅`, full `18 + 1` disk round-trip verification of keys/shapes/SHAs/re-aggregation, distinction between technically valid functional stop (publishes `0444` blind lock) vs technical failure (`RUN_FAILED.json`), and all 4 `ExclusiveRunPublisher` rollback fault modes (including persistent manifest `chmod` failure) leaving exact `["RUN_FAILED.json"]` (`0444`).
