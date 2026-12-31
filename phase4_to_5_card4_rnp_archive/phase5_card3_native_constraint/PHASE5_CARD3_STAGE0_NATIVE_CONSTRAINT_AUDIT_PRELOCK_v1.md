# Phase 5 Card #3 Stage-0 Pre-Lock v1: Offline Read-Only Audit of Native Constraint & Zero-VJP Steering Paths (`Protenix` & Local `Boltz-2`)

> **Status**: Independent New Phase Following Clean Closure of Phase 5 Card #2C Stage-1b (`STOP_AT_BLIND_DIAGNOSTIC`, Codex #1 §123 / AGY §124 `CONVERGED`, Closure Report `94dd6324`).
>
> **Strict Stage-0 Scope & Negative Boundaries (Per Codex #1 §123)**:
> - **100% Offline, CPU-Only, Read-Only**: Zero GPU (`CUDA_VISIBLE_DEVICES=''`), zero internet/downloads (`socket` & `urllib` hard-blocked at runtime), zero real target inference, zero reading of real target structures/coordinates/labels or any sealed directory (`late >= 2025-07-01`), zero edits to upstream `Protenix/`, `boltz` site-packages, or any frozen `0444` artifact.
> - **No Execution Authorization**: Stage-0 produces an auditable technical inventory and synthetic unit verification ONLY; no GPU experiment or real-target run is authorized until Stage-0 is audited and a dedicated Stage-1 pre-lock is approved.

---

## 1. Scientific Questions Answered by Stage-0

After retiring diffusion-time sparse distance VJP (`Card #2B`) and closing external sparse 5-pair trunk `Δz` edits on unmodified `protenix-v2.pt` (`Card #2C Stage-1b`, `+0.01175%` M1 / `+0.00005%` M2), Stage-0 rigorously audits two local codebases/weight inventories to establish which native sparse-restraint paths actually exist offline:

### Track 1 — Local `Protenix` Native Constraint Path (4-Axis Separation)
Distinguish explicitly (never inferring from a `#contact:0` runtime log alone):
1. **Featurizer & Module Presence**: AST/source audit of `ConstraintFeatureGenerator`, `ConstraintEmbedder`, and `Protenix.get_pairformer_output` (`z_init` injection site before `N_cycle` recycling).
2. **Local Config Enablement**: Alignment of `configs_base.py` and `configs_model_type.py` across all defined profiles (`protenix-v2`, `protenix_base_20250630_v1.0.0`, `protenix_mini_default_v0.5.0`, vs `protenix_base_constraint_v0.5.0`).
3. **Local Checkpoint Key Mapping**: Read-only `mmap` key scan (`weights_only=True`) of all local `.pt` checkpoints (`protenix-v2.pt`, `protenix_base_20250630_v1.0.0.pt`, `protenix_mini_default_v0.5.0.pt`) plus workspace scan for any `*constraint*` checkpoint.
4. **Local Training Evidence**: Explicit accounting of whether any trained `constraint_embedder.*` parameter exists on disk.

### Track 2 — Local `Boltz-2` (`boltz 2.2.1` + `gx/weights/boltz2/boltz2_conf.ckpt` + `gx/data/boltz-cache/`)
1. **Offline Asset & Hermetic Execution Audit**:
   - SHA-256 & byte sizes of local `boltz2_conf.ckpt` and `boltz2_aff.ckpt`;
   - Local `mols/` count and exact verification of all 30 standard protein/RNA/DNA `.pkl` residue templates;
   - Static audit of `boltz/main.py` (`download_boltz2` vs direct Python `Boltz2.load_from_checkpoint` + `parse_boltz_schema(..., mol_dir=...)` + `use_kernels=False` pure PyTorch path);
   - Explicit checkpoint `hyper_parameters` provenance audit (including honest disclosure of whether a training-date cutoff is or is not stored in `boltz2_conf.ckpt`).
2. **`ContactConditioning` Semantics, Weight Spectrum & Broadcast Audit**:
   - Exact enum mapping (`const.contact_conditioning_info`: `UNSPECIFIED=0`, `UNSELECTED=1`, `POCKET>BINDER=2`, `BINDER>POCKET=3`, `CONTACT=4`) and cutoff range (`conditioning_cutoff_min`, `conditioning_cutoff_max`);
   - Exact `boltz2_conf.ckpt` `contact_conditioning.*` weight audit (shapes, norms, SVD rank of `encoder.weight`, `||encoding_unspecified - encoding_unselected||`, cosine similarity, and exact module output vectors for `CONTACT`, `BINDER>POCKET`, and `POCKET>BINDER` across `d ∈ {4, 6, 8, 12, 18, 20} Å` evaluated via real `ContactConditioning` module on synthetic 6-token toy inputs);
   - Explicit audit of **Semantic Trap #1** (background flip `UNSPECIFIED → UNSELECTED` on all non-constrained pairs in `featurizerv2.py` whenever `>= 1` constraint is present), **Semantic Trap #2** (homomer copy-symmetry break in stock `inference_contact_constraints`), and **Broadcast Range** (`z_init` → all recycles → template/MSA/64-block Pairformer → `s, z, pdistogram` → `diffusion_conditioning` AND `confidence_module`, requiring dual unconditioned-vs-conditioned trunk confidence evaluation in any future experiment).
3. **`ContactPotentital` + Physical Potentials + `FK Steering` Zero-VJP & Gradient-Target Audit**:
   - Static AST scan of `diffusionv2.py` & `potentials.py` for `autograd.grad` / `.backward()` / `requires_grad` / `torch.no_grad()`;
   - Exact schedule & call-condition audit (`BoltzSteeringParams`, `get_potentials`, `ContactPotentital` `guidance_weight`/`guidance_interval`/`resampling_weight`/`union_lambda`, `VDWOverlapPotential`, `SymmetricChainCOMPotential`, and `force=True` gating in `process_contact_feature_constraints`);
   - **Runtime Synthetic Proof (NOT Name Inference)**:
     - Finite-difference verification (`<= 1e-4`) of analytical `ContactPotentital.compute_gradient()` and `VDWOverlapPotential.compute_gradient()` inside `torch.no_grad()` on a synthetic 3-chain (2 homomer protein chains + 1 RNA chain) toy geometry;
     - Explicit synthetic demonstration of **Semantic Trap #3** (stock `process_contact_feature_constraints` assigns separate `union_idx` per `(asym_1, r1)-(asym_2, r2)` forcing BOTH homomer copies vs shared `union_idx` soft-min achieving exact copy-symmetric OR);
     - End-to-end synthetic `AtomDiffusion.sample()` test (tiny dummy `score_model` with differentiable weights, `fk_steering=True`, `contact_guidance_update=True`, `physical_guidance_update=True`) proving `score_model` runs strictly under `torch.is_grad_enabled() == False`, receives ZERO parameter gradients (`grad is None`), and coordinate-space `ContactPotentital` pulls synthetic denoised coordinates toward the threshold cleanly.

---

## 2. Reproducibility & Hygiene Gates
- Runner `audit_native_constraint_paths.py` frozen `0444`, executed as `nobody` (`UID 65534`) under `boltz2` Python with `CUDA_VISIBLE_DEVICES=''`, `-O` rejected, exclusive non-overwrite JSON output, strictly finite JSON (`allow_nan=False`), zero `os.access` / sealed-path references, and runtime `socket` / `urllib` hard-block.
- Verified **byte-identical** across two independent `nobody` hidden-GPU CPU subprocesses before freezing `stage0_native_constraint_audit_nobody.json` (`0444`).
