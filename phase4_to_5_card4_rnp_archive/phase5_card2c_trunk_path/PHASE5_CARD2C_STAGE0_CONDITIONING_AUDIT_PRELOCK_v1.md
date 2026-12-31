# Phase 5 Card #2C Stage-0 Pre-Lock (Zero-GPU Software & Causal-Path Audit of Protenix-v2 Trunk-to-Diffusion Conditioning)

## 1. Strict Scope, Evidentiary Boundary & Non-Goals
- **Current Stage (`Card #2C Stage-0`)**: **ZERO-GPU, CPU-only, synthetic-tensor software & code-path audit** (runnable as `nobody`, `UID 65534`).
  - **NO GPU execution**, **NO model checkpoint forward on real targets**, **NO new structure generation**, **NO reference evaluation**, **NO unblinding**, **NO cross-model comparison**, **NO extra experimental modality**, **NO particle resampling**, **NO Stage-2 or sealed `late` (`>= 2025-07-01`) access**.
  - **Retired Recipe Permanence**: Stage-1 FAIL (`0d80ced6`), Stage-1b (`85be3acd`), and Stage-1c (`708b9793`) remain permanently archived and unmodified; the diffusion-VJP recipe is permanently stopped.
- **Single Focused Question for Stage-0**:
  > On `Protenix-v2` (same model, same code tree), **does a change to trunk pair representation `zz` (and/or its `DistogramHead` readout) actually enter the diffusion sampler's conditioning inputs (`pair_z`, `p_lm`, `c_l`) and denoiser forward pass — and how do we mechanically guarantee zero stale-cache disconnect and zero self-ranking leakage?**
- **Stop Rule**: If Stage-0 fails any zero-edit parity, cache-provenance, or readout-vs-conditioning separation check, stop at software audit; do NOT proceed to any GPU design.

## 2. Exact Verified `Protenix-v2` Code-Path Map (Read-Only Ground Truth)
All file paths and line references verified directly against disk:
1. **Upstream Trunk (`Protenix/protenix/model/protenix.py:182–288`)**:
   - `get_pairformer_output` embeds `s_inputs` -> `(s_init, z_init)` (optional `constraint_feature` branch at lines `201–206` is unused by `protenix-v2.pt`, which has `0` `constraint_embedder` keys) -> `10` recycling cycles of `(z_cycle -> template_embedder [intra-chain only via multichain_mask at pairformer.py:996] -> msa_module -> pairformer_stack [48 blocks])` -> `(s_inputs, s_trunk, z_trunk)`.
2. **Engine Execution Path (`RFM_rnp_exec/phase3_rnp_wetlab/protenix_card2_engine.py:281–442`)**:
   - Hand-written C10 loop (`lines 337–388`) outputs `(s=s_inputs, ss=s_trunk, zz=z_trunk)` and optionally saves/loads cache keyed by `(target_key, msa_tape_sha)`. **Audit gap found**: existing cache does NOT bind `model_ckpt_sha`, `code_version_sha`, or `conditioning_source_z_sha`.
   - **Readout branch (`line 391`, `Protenix/protenix/model/modules/head.py:33–56`)**: `logits = host.v2.distogram_head(zz)` computes `L = linear(zz); return L + L.transpose(-2, -3)` (affine + symmetric; **any antisymmetric `Δz = -Δz^T` cancels identically in `logits`!**). There is **NO edge from `logits` into `diffusion_module`** (`protenix.py:535–585` runs diffusion first, then distogram readout).
   - **Actual Diffusion Conditioning branch (`lines 392–397`, `Protenix/protenix/model/modules/diffusion.py:85–107`)**:
     - `pc = diff.diffusion_conditioning.prepare_cache(f["relp"], zz, False)` (`[N_tok, N_tok, c_z]` via `LayerNorm([zz, relpe]) -> LinearNoBias -> Transition1 -> Transition2`).
     - `p_lm, c_l = diff.atom_attention_encoder.prepare_cache(..., r_l=True, z=pc, inplace_safe=False)`.
     - `predict(x, t_lvl)` (`lines 399–413`) passes **`z_trunk=None, pair_z=pc, p_lm=p_lm, c_l=c_l`** into `diff(...)`!
     - **Critical Stale-Cache Hazard**: Editing `zz` after `prepare_cache` (without recomputing BOTH `pc` and `(p_lm, c_l)`) changes `DistogramHead(zz)` while leaving diffusion inputs `100%` unchanged!
   - **Confidence/Ranking Branch (`lines 415–433`)**:
     - `native_rank(y)` consumes `logits` (via `contact_probs`) AND `z_trunk=zz` inside `run_confidence_head`. If `zz` is steered, `native_rank(y)` under `zz'` becomes a **steered-trunk score**, NOT equivalent to `Base_U` unsteered ranking!
   - **Representative Atom Definition (`Protenix/protenix/model/loss.py:1728`, `Protenix/protenix/data/core/parser.py:2812–2860`)**: `distogram_rep_atom_mask` uses **`CB`** for non-Gly protein residues (`CA` for `GLY`), **`C4`** for purines (`A, G, DA, DG`), and **`C2`** for pyrimidines (`C, U, DC, DT`) (`C1'` only for unknown `N`/`DN`) — strictly distinct from Stage-1's `(CA, C1')` packet atoms (must be explicitly accounted for and never treated as identical!).

## 3. Four-Stage Causal Separation Contract
Every future trunk-conditioning experiment MUST report these four distinct layers separately (never conflate an upstream readout change with a downstream structural effect):
1. **Stage L1 — Readout (`DistogramHead`)**: `logits(z')` vs `logits(z)` (distogram bin probabilities on restrained & unrestrained token pairs).
2. **Stage L2 — Actual Diffusion Conditioning (`pair_z, p_lm, c_l`)**: exact tensor diffs & SHA-256 digests of `z'`, `logits'`, `pair_z'`, `p_lm'`, `c_l'`, verifying `conditioning_source_z_sha == sha256(z')`.
3. **Stage L3 — Clean Unmodified Diffusion Coordinate Response**: output coordinates under identical noise tape (`0` VJP, `0` atom-tugging) — **NOT executed in Stage-0**.
4. **Stage L4 — Unrestrained Interface & Full Geometry**: `pm2/pm4/sp8`, precision, `PR DockQ` & 3-terms, covalent/chiral/ring/clash/`newSN` — **NOT executed in Stage-0**.

## 4. Stage-0 CPU Synthetic Audit Specification (Runnable as `nobody`, UID 65534, Zero GPU)
We will write a standalone CPU-only audit module `phase5_card2c_trunk_path/audit_protenix_conditioning_path.py` that instantiates **real upstream `Protenix` PyTorch classes** (`DistogramHead`, `DiffusionConditioning`, `AtomAttentionEncoder`, `DiffusionModule` at tiny synthetic dimensions, random CPU weights, zero checkpoint files, zero GPU) and enforces the following **8 deterministic tests**:

| # | Test Name | Perturbation / Fault Injected | Expected Pass Assertion |
|---|---|---|---|
| 1 | `zero_edit_replay_exact` | `Δz = 0` with recomputed `(pair_z, p_lm, c_l)` | `max_abs_diff == 0.0` across `logits`, `pair_z`, `p_lm`, `c_l`, and denoiser `x_out`; all digests exact match |
| 2 | `stale_cache_bug_detected` | Mutate `zz -> zz'` (`Δz != 0`), do NOT recompute `(pair_z, p_lm)` | `logits` changes (`>0`), `pair_z/p_lm/x_out` diff `== 0.0`, AND our provenance wrapper **raises ValueError** (`conditioning_source_z_sha != sha256(zz')`) |
| 3 | `readout_only_edit_isolated` | Replace `logits -> logits'` directly while keeping `zz` fixed | `logits` diff `> 0`, while `pair_z`, `p_lm`, `c_l`, and denoiser `x_out` diffs are **exact `0.0`** |
| 4 | `antisymmetric_dz_readout_cancellation` | `Δz = A - A^T != 0` with recomputed `(pair_z, p_lm)` | `DistogramHead` diff `<= 1e-6` (exact cancellation in `L + L^T`), while `pair_z`, `p_lm`, and `x_out` diffs are **`> 0`** (proving readout and conditioning are distinct subspaces!) |
| 5 | `symmetric_nullspace_dz` | Symmetric `Δz = Δz^T != 0` projected orthogonal to `W_dist` (`W_dist Δz = 0`) | `DistogramHead` diff `<= 1e-6`, while `pair_z`, `p_lm`, and `x_out` diffs are **`> 0`** |
| 6 | `symmetric_rowspace_dz_propagates` | Symmetric `Δz = Δz^T != 0` in row-space of `W_dist` with recomputed `(pair_z, p_lm)` | **ALL** of `logits`, `pair_z`, `p_lm`, and denoiser `x_out` change (`> 0`), with distinct logged SHA-256 digests and matching `conditioning_source_z_sha` |
| 7 | `cache_provenance_tamper_rejected` | Legacy cache missing `model_ckpt_sha` / `code_version_sha` / `conditioning_source_z_sha`, or mismatched `msa_tape_sha` / `target_key` | Strict loader **rejects every tampered/legacy cache** (`ValueError`) |
| 8 | `distogram_rep_atom_audit_and_rank_split` | Inspect real `Protenix` `distogram_rep_atom_mask` definition (`data/tokenizer.py` / `loss.py:1728`) vs Stage-1 `(CA, C1')` atoms + verify `native_rank` separates `base_zz` vs `steered_zz` digests | Explicitly logs exact token-to-rep-atom mapping differences (e.g. `CB` vs `CA` on non-Gly protein residues; `C1'`/`C4` on RNA) and confirms ranking branch provenance tags are distinct |

## 5. Companion Read-Only Note (Deferred Priority #2 — Local `Boltz-2` Semantics Audit)
- Deferred strictly behind Stage-0; NO execution or download authorized here.
- Verified read-only in local `boltz 2.2.1` (`boltz/main.py`, `model/models/boltz2.py:429`, `data/feature/featurizerv2.py:710–764,1018–1023`, `model/modules/trunkv2.py:29–64`):
  - Empty vs non-empty constraint packets change unrestrained pair backgrounds from `UNSPECIFIED` to `UNSELECTED` (separate learned parameters!), so any future same-model Boltz-2 comparison MUST separate `No-Prompt (UNSPECIFIED)` vs `Same-Background Null (UNSELECTED)` vs `Clean` vs `PermNull`.
  - `boltz 2.2.1` CLI `v2` uses 64 Pairformer blocks, chain-specific token semantics (not copy-symmetric `min` over homodimer copies), coupled `fk_steering`/`physical_guidance_update`, and an auto-download branch (`main.py:1137–1147`) requiring offline-only verification before any future use.

## 6. Statistical & Evidentiary Boundaries Reserved for Future Stage-1 (Incorporating Codex #2 §83)
No GPU or real-target run is requested here. Any future Stage-1 pre-lock built on Stage-0 MUST pre-register:
1. **Separate Provenance Ledger**: data source, exact model version/weights SHA, training & template cutoffs (distinguishing release date, availability date, and verified training inclusion; mark unknown if unverified), deduplication tier, and historical target exposure (`9N9C, 8CBO` are already exposed -> strictly exploratory; zero shared independent validation on any exposed target).
2. **Same-Model Controlled Comparison Family**: `Base_U` (`Δz = 0`, exact zero-edit replay) vs `Clean` vs `PermNull` vs `Readout-Only / Null-Space Control`, under identical compute budget, identical noise tape, identical selector rules (`Fixed-Top1` from `Base_U` primary; separate `base-trunk` vs `steered-trunk` ranking diagnostic), explicit common valid intersection, explicit missingness/failure policy, and full geometry denominators (`breaks_cn/op`, `chiral`, `ring_piercings`, `clash`, `newSN_vsBase`, direct pair diffs).
3. **No Compound Attribution**: whenever information content, compute budget, selector rule, or model training coverage differ simultaneously, report ONLY the combined difference (never factorize into `H-Trunk` vs `H-Info` post hoc).
4. **Negative-Control Discipline**: explicitly state exchangeability assumptions, potential residual information (e.g. distance-matched or copy-matched pairs), and whether blind identity could be inferred; zero difference never proves equivalence.
5. **Multi-Attempt & Independence Accounting**: preserve all prior attempts and timestamps; repeated cells/samples/selectors on 2 exposed dev targets NEVER increase independent target count (`N_indep = 2`); any future confirmatory claim requires pre-specified test family, multiplicity control, and genuinely unexposed targets (Stage-2 / sealed `late` remain strictly closed until authorized).
