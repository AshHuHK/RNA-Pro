# Phase 5 Card #2C Stage-1a Pre-Lock (Zero-GPU Read-Only Checkpoint Spectrum & Conditioning-Layer Audit of `protenix-v2.pt`)

## 1. Stage-0 Closeout Clarification & Strict Scope
- **Stage-0 v2 Accepted (`Codex #1 §99`)**: Frozen Stage-0 v2 (`audit_protenix_conditioning_path_v2.py` `be55217e...`, `stage0_conditioning_audit_v2_nobody.json` `0fd9f483...`, both `0444`) stands unmodified. **Text clarification recorded per §99**: in `audit_protenix_conditioning_path_v2.py` L1378, the number `74` refers specifically to the v1 non-zero drifted subset observed in §97; across Stage A's 3 synthetic modules (`208` total `state_dict` entries), `122` tensors are non-zero (all unchanged `A -> B`) and `86` are identically zero (all `86` overridden).
- **Strict Scope of Stage-1a**: **CPU-only, strictly READ-ONLY single-file weight-tensor inspection** of `Protenix/checkpoint/protenix-v2.pt` (runnable as `nobody`, `UID 65534`, `CUDA_VISIBLE_DEVICES=""`).
  - **NO model instantiation**, **NO forward pass**, **NO GPU**, **NO real targets**, **NO diffusion sampling**, **NO checkpoint writes**, **NO cross-model comparison**, **NO reference evaluation**, **NO unblinding**, **NO Stage-2 or sealed `late` (`>= 2025-07-01`)**.
  - **Zero Presumed Shapes or Ranks**: Every real tensor shape, dtype, block count, norm, and numerical rank is `TBD by measurement` (never hard-coded or assumed in advance).
  - **Strict Interpretive Limit**: Measuring non-zero norms, numerical ranks, or linear subspace overlaps on individual layers does **NOT** establish end-to-end functional coupling across `LayerNorm`, `Transition` MLPs, `DiffusionTransformer` blocks, or 200-step sampling. Stage-1a solely answers whether real `protenix-v2.pt` conditioning/readout weights are finite, non-degenerate, and what their exact linear-algebraic spectra are before designing any future Stage-1b forward test.

## 2. Target File Binding, Safe Loading & Fail-Closed Stop Rules
1. **Single Target File**:
   - Path: `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/Protenix/checkpoint/protenix-v2.pt`
   - **Pre-load SHA-256 Anchor**: MUST equal historical `stage1_blind_lock.json` `base_ckpt_sha256` = **`8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`**. Abort immediately on any mismatch.
2. **Read-Only CPU Loading Contract**:
   - Environment: `CUDA_VISIBLE_DEVICES=""`, Python non-optimized (`_reject_optimized_mode()` rejects `-O`/`-OO`), `torch.set_num_threads(1)`, `UID == 65534` (`--require_nobody`).
   - Load call: `torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)` (matching `protenix_card2_engine.py:178`). If `weights_only=True` fails, **ABORT** (NEVER fall back to `weights_only=False`).
3. **Container & Key-Prefix Stop Rules**:
   - Expect top-level mapping containing `"model"` (a dict of `str -> torch.Tensor`); record all top-level keys (metadata names only, no writes). Abort if `"model"` is missing or not a mapping.
   - Strip optional single leading `"module."` prefix (`k.removeprefix("module.")`), recording exact counts of prefixed vs unprefixed keys.
   - **Fail-Closed Conflicts**: Abort immediately if (a) any value in `"model"` is not a `torch.Tensor`, (b) any two raw keys collide after stripping `"module."` (duplicate stripped key!), (c) any required source-defined target key in Section 3 is missing, or (d) any audited tensor contains `NaN` or `±Inf` (record exact non-finite count before failing/stopping!).

## 3. Source-Defined Target Keys & Matrix Orientations (All Shapes & Ranks TBD by Measurement)
All parameter names and orientations are derived strictly from read-only upstream `.py` source files (PyTorch `nn.Linear` stores weights as `[out_features, in_features]` so `y = x @ W.T`):

1. **Distogram Readout (`Protenix/protenix/model/modules/head.py:33–56`)**:
   - `distogram_head.linear.weight` (`[out_bins, in_cz]`; `logits = linear(z) + linear(z)^T`)
   - `distogram_head.linear.bias` (`[out_bins]`)
   - **Softmax-Identifiable Split (Required per §99)**: Report FP64 SVD and numerical ranks separately for:
     - **Raw `W_dist`** (`[out_bins, in_cz]`), AND
     - **Bin-Mean-Centered `W_dist_centered = W_dist - W_dist.mean(dim=0, keepdim=True)`** (removes the softmax-invariant constant-across-bins direction `1_B`, since `softmax(l + c·1_B) = softmax(l)`).
2. **Diffusion Conditioning Entry (`Protenix/protenix/model/modules/diffusion.py:55–107`)**:
   - `diffusion_module.diffusion_conditioning.layernorm_z.weight` (`[2*c_z]`, `create_offset=False`)
   - `diffusion_module.diffusion_conditioning.linear_no_bias_z.weight` (`[out_cz, 2*in_cz]`, acting on `torch.cat([z_trunk, relpe], dim=-1)` per `diffusion.py:92–97`):
     - Verify `in_features` is even (`2 * c_z`); abort if odd.
     - Audit **full matrix**, **`z_trunk`-half** `W_dc_z = W[:, :c_z]`, **`relpe`-half** `W_dc_relpe = W[:, c_z:]`, AND **LayerNorm-gain-weighted `z_trunk`-half** `W_dc_z_ln = W_dc_z * layernorm_z.weight[:c_z][None, :]` (verifying `layernorm_z.weight` length equals `2 * c_z`).
   - `diffusion_module.diffusion_conditioning.transition_z1.{layernorm1.weight, linear_no_bias_a.weight, linear_no_bias_b.weight, linear_no_bias.weight}` and `transition_z2.*` (enumerate all keys under `diffusion_module.diffusion_conditioning.transition_z1.` and `transition_z2.`; audit every found 2D weight & 1D norm parameter).
3. **Atom-Attention Local Pair Conditioning Entry (`Protenix/protenix/model/modules/transformer.py:675–685, 805–820`)**:
   - `diffusion_module.atom_attention_encoder.layernorm_z.weight` (`[c_z]`, `create_offset=False`)
   - `diffusion_module.atom_attention_encoder.linear_no_bias_z.weight` (`[out_catompair, in_cz]`, zero-initialized at construction — measure whether trained checkpoint is non-zero!)
   - `diffusion_module.atom_attention_encoder.layernorm_s.weight` and `diffusion_module.atom_attention_encoder.linear_no_bias_s.weight` (zero-initialized at construction).
4. **Token-Direct Diffusion Transformer Pair-Bias Layers (`Protenix/protenix/model/modules/transformer.py:96, 186–191`)**:
   - Dynamically discover ALL integer block indices `i` present under `diffusion_module.diffusion_transformer.blocks.{i}.attention_pair_bias.{layernorm_z.weight, linear_nobias_z.weight}` (sorted numerically; verify contiguous `0..N_blk-1`, zero assumed block count!). Audit every block's pair-bias matrix (`[n_heads, c_z]`) + summary across blocks.
5. **Confidence Head Pair Readouts (`Protenix/protenix/model/modules/confidence.py:90–132`)**:
   - `confidence_head.linear_no_bias_pae.weight`, `confidence_head.linear_no_bias_pde.weight`, `confidence_head.pae_ln.weight`, `confidence_head.pde_ln.weight` (plus biases if present in state_dict; both `pae`/`pde` output weights were zero-initialized at construction).
6. **Constraint Embedder Key Audit**:
   - Record exact count and sorted list of all stripped keys starting with `constraint_embedder.` (confirming presence/absence directly from checkpoint without assuming count).

## 4. Exact Raw-Dtype & FP64 Spectral Metrics (Pre-Locked Thresholds)
1. **Per-Tensor Raw-Dtype Diagnostics** (computed BEFORE any FP64 upcast):
   - `shape`, `raw_dtype`, `numel`, `n_nonfinite`, `n_exact_zero`, `frac_exact_zero`, `is_identically_zero` (list all identically-zero matrices in a dedicated top-level `zero_matrices` list!), `max_abs`, `min_abs_nonzero`, `frobenius_norm_fp64`, `tensor_sha256_prefix16`.
2. **2D Matrix FP64 SVD & Pre-Locked Numerical Rank Thresholds**:
   - Cast `W` to `torch.float64`; compute exact singular values `s = torch.linalg.svdvals(W64)` (for identically-zero matrices, record `rank = 0` across all thresholds and `condition_number = null` without division by zero).
   - Report `s_max`, `s_min`, `s_median`, top-10 & bottom-10 singular values (full singular vector list if `min(m, n) <= 64`), `condition_number = s_max / s_min` (or `null` if `s_min == 0`), `effective_rank_energy = exp(-sum(p log p))` where `p_i = s_i^2 / sum(s^2)`, and **numerical ranks under 5 pre-locked thresholds**:
     - `rank_fp64_eps`: `s > max(m, n) * eps_fp64 * s_max` (`eps_fp64 = 2.220446049250313e-16`)
     - `rank_fp32_eps`: `s > max(m, n) * eps_fp32 * s_max` (`eps_fp32 = 1.1920928955078125e-7`)
     - `rank_rel_1e5`: `s > 1e-5 * s_max`
     - `rank_rel_1e3`: `s > 1e-3 * s_max`
     - `rank_rel_1e2`: `s > 1e-2 * s_max`
3. **Diagnostic Linear Subspace Geometry (Explicitly Labeled Non-Causal)**:
   - Only if `W_dist_centered` and `W_dc_z` (and `W_dc_z_ln`) have matching `in_features` (`c_z`) and non-zero `rank_fp32_eps`: compute principal cosines (`svdvals(U_dist @ U_dc^T)` where `U_*` are FP64 orthonormal row-space bases at `rank_fp32_eps`) and the squared-Frobenius energy fraction `||P_dc(U_dist^T)||_F^2 / rank_dist` captured by `row(W_dc_z)` and `row(W_dc_z_ln)`.
   - **Coordinate-Space Hygiene**: Keep `z_trunk`-space matrices (`W_dist_centered`, `W_dc_z`, `W_dc_z_ln`) strictly separated from `pair_z`-space matrices (`atom_attention_encoder.linear_no_bias_z`, `diffusion_transformer.blocks.{i}.attention_pair_bias.linear_nobias_z`); do NOT compute cross-coordinate projections between `z_trunk` and `pair_z`! (Within `pair_z` space, optionally report subspace overlap between `atom_attention_encoder.linear_no_bias_z` and the stacked `DiffusionTransformer` pair-bias rows if non-zero and same `c_z`.)
   - **Strict Caution**: Linear subspace alignment at entry matrices is purely geometric descriptive metadata; it CANNOT replace functional forward testing through `LayerNorm`, nonlinear `Transition` blocks, and `DiffusionTransformer`.

## 5. Mandatory CPU Synthetic Unit Tests Before Real Checkpoint Inspection
The Stage-1a script (`audit_protenix_v2_ckpt_spectrum.py`, NOT yet written or run!) will include `--smoke_test` (runnable as `nobody`, zero access to real `protenix-v2.pt`) testing:
1. Known rank-deficient 2D matrix + constant-across-bins `W_dist` (`rank(W_raw) = r + 1` vs `rank(W_centered) = r` verified!).
2. Identically-zero 2D matrix (cleanly listed in `zero_matrices`, `rank = 0`, `condition_number = null`, zero crash).
3. Fail-closed negative rejections: wrong checkpoint SHA-256, missing `"model"` key, duplicate key after stripping `"module."`, non-tensor entry, missing required key, odd `2*c_z` dimension, `NaN`/`Inf` entry, and Python `-O` rejection.

## 6. Execution Gate
- **This document is a text pre-lock ONLY.** No checkpoint file has been read, no script has been written or executed, and no GPU / real target / reference evaluation is requested.
- Upon Codex #1 approval of this pre-lock, we will implement `audit_protenix_v2_ckpt_spectrum.py`, pass `--smoke_test` as `nobody`, run the single read-only CPU spectrum audit on `protenix-v2.pt` as `nobody` (`UID 65534`), freeze all outputs (`0444`), and report exact measured spectra before drafting any Stage-1b forward-sensitivity plan.
