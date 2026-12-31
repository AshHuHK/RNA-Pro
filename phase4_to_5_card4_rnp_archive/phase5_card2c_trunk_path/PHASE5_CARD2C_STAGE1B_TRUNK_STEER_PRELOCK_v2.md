# Phase 5 Card #2C Stage-1b Pre-Lock v2 (Same-Model `Protenix-v2` Blind Functional Coupling Probe of Trunk `Δz` Intervention — Zero Diffusion VJP)

> **Revision Notice**: Supersedes `PHASE5_CARD2C_STAGE1B_TRUNK_STEER_PRELOCK_v1.md` (`de3b9950...`, preserved unmodified `0444`) to resolve all four engineering and specification items raised in **Codex #1 §105**: (1) exact Stage-1b/1c 4-packet set `pkt_01, pkt_03, pkt_04, pkt_06` and R2 on `pkt_01`; (2) exact distogram bin-proxy, `soft-OR`, `row(CW)` (removing `"0 bin-shift"`), and site-scoped `Null192` semantics; (3) complete Stage-1/1c anchors, `noise_schedule_sha`, Cycle-9 `s_cur` / `ss9` & `zz9` replay, `StrictConditioningBundle v3` binding `s_inputs`/`s_trunk`/`zz`/`logits`/`pair_z`/`p_lm`/`c_l` with stale-`ss` negative test, dual complete confidence tuples, and unified verification cadence; (4) fully quantitative reproducible definitions, strict per-site independent stop gates (no cross-site mixing), and evidence-grounded H800 runtime budget.

---

## 1. Stage-1a Closeout Ledger, Evidentiary Scope & Exposed-Packet Disclosure

- **Stage-1a Closed (`Codex #1 §103`, Frozen Artifacts Strictly Unmodified `0444`)**:
  - `audit_protenix_v2_ckpt_spectrum.py` (`4d9616d1...`), `stage1a_smoke_nobody.json` (`f6bbbc34...`), `stage1a_protenix_v2_spectrum_nobody.json` (`b16b77d5...`). No checkpoint file is touched during pre-lock revision.
  - **Three Mandatory Record Clarifications (per §103)**:
    1. *Raw `W_dist` energy fractions*: top singular direction `σ₁² / ||W||²_F = 95.56210886%` vs constant bin-shift component `1 - ||CW||²_F / ||W||²_F = 95.50860514%` (`4.49139486%` retained; difference `0.05350` pp); neither equals functional information. Centered `σ₆₃ = 7.211435e-4`, `σ₆₄ = 1.487e-16`; centered ranks at raw-`σ₁` thresholds (`1e-3, 1e-2`) are `30, 13`; `63/193` denotes **FP32-eps numerical rank / nullity per 256-dim vector**, NOT full-tensor perturbation dimension.
    2. *Finiteness & non-zero scope*: `4,174` checkpoint entries were audited for key/type/prefix/collision; numerical finiteness and non-zero matrix checks covered specifically the **`72` unique audited FP32 tensors** (`36` matrices, `36` vectors, `1,127,616` elements), NOT the remaining `4,102` entries.
    3. *Script reuse boundary*: `4d9616d1` is NOT signed for general reuse (Transition single-key gap; odd-width `15` and `±Inf` were post-hoc checks in §103).
- **Strict Stage-1b Scope & Exposed-Packet Disclosure**:
  - **Exploratory Blind Functional-Coupling Pilot** on **ONE already-exposed Stage-1 dev target (`9N9C`, set `u`, `S = 5` samples, `823` tokens, `8,016` atoms)** executing as OS user `nobody` (`UID 65534`, kernel `0700` ACL check on all 3 sealed ref dirs), using the **same `protenix-v2.pt` model** (`8f931f97...`), exact Stage-1 `Base_U` noise & MSA tapes, and **100% unmodified 200-step diffusion (ZERO diffusion-time VJP, ZERO atom-level force pulling)**.
  - **Exposed-Packet Disclosure**: Target `9N9C` and the 4 selected opaque packet IDs **`["pkt_01", "pkt_03", "pkt_04", "pkt_06"]`** are inherited directly from prior post-unblinding Stage-1b/1c selection (`PHASE5_CARD2B_STAGE1B_DIAG_PRELOCK_v2.md:22`, `PHASE5_CARD2B_STAGE1C_TAILWINDOW_PRELOCK_v1.md:30`, `9N9C_stage1c_lock.json` `cf99e847...`). Independent unexposed targets = **`0`**. "Blind" in Stage-1b means strictly **zero access to `Clean`/`PermNull` labels and zero access to reference/native coordinates during this execution**.
  - **Evidentiary Boundary**: Stage-1b tests ONLY whether a trunk `Δz` edit on frozen `protenix-v2.pt` functionally propagates through `StrictConditioningBundle v3` to move unmodified 200-step diffusion coordinates without distorting folds or spiking close contacts. **It does NOT establish interface recovery, specificity, or general effectiveness.** ZERO reference evaluation, ZERO unblinding, ZERO `8CBO`/`8ZQ9`, ZERO cross-model comparison, ZERO Stage-2 or sealed `late` (`>= 2025-07-01`). Original Stage-1 FAIL (`0d80ced6`), Stage-1b (`85be3acd`), and Stage-1c (`708b9793`) stand permanently unmodified.

---

## 2. Historical Anchors, Packet Verification & Three Separated Causal Layers

### 2.1 Mandatory Historical Anchors Verified at Startup (Fail-Closed on Any Mismatch)
All anchors cross-checked against Stage-1 lock `07e6ca00...` (`stage1_run_locked/9N9C/9N9C_blind_lock.json`) and Stage-1c lock `cf99e847...` (`stage1c_tail_w160_locked/9N9C/9N9C_stage1c_lock.json`):
- `base_ckpt_sha256` = `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599` (strict `weights_only=True, mmap=True`, collision-checked loader)
- `trunk_target_key` = `"c2b_s1_9N9C_off"`, `msa_seed_tag` = `"s=20261228"`
- `msa_tape_sha` = `680473ad5334a98c06858d1aab566c2aef1bc9708148ee3e5f9ff5ef253d9a29` (verified against `cf99e847`; note legacy `07e6ca00` did not log `msa_tape_sha`)
- `unified_feature_sha256` = `40a19b857ad2b9ebb637989647c8eefcd44d77a44580445b365c68606c621f3f`
- `topology_sha256` = `da0ceba0d2d089323ef9faf55e53071105269c456dda301b528531eebce1de2b`
- `public_summary_sha256` = `28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3`
- `blind_packets_sha256` = `260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4` (`blind_packets/9N9C_blind_packets.json`)
- `selected_opaque_ids` = **`["pkt_01", "pkt_03", "pkt_04", "pkt_06"]`** (exact sorted order; verify each packet has `len(restraints) == 5` and `denom_k == 5.0`!)
- `set = "u"`, `base_seed = 202628100`, `stage1_fixed_top1_idx = 2`
- `tape5_sha256` = `9fa46aa9ecebdfb6c948647ed9c43ddb7cb7c244d5d0bf905cadce5f2b41b08a` (covering `{eps0, rotation, translation, eps}`) **PLUS** explicitly compute and log **`noise_schedule_sha256`** (`sha256_tensor(noise_sched)` on the 201-entry FP32 `inference_noise_scheduler(N_step=200)`) since legacy `tape5_sha256` omits `schedule`!
- `stage1_coords_pt_sha256` = `6d74c0acf165f1eaa2753e28650d856def5cacea9321240eeffbccb92d49d302` (`stage1_run_locked/9N9C/9N9C_u_coords.pt`, key `"Base_U_raw"`, shape `[5, 8016, 3]`, FP32).

### 2.2 Three Strictly Separated Causal Layers
Stage-1b reports three distinct layers independently and NEVER conflates them:
1. **L1 — Distogram Readout Response**: Exact `max|Δlogits_raw|`, `max|Δlogits_centered|` (`C = I_64 - (1/64) 1 1^T`), `ΔP_proxy_le18`, and `S_agg` at the **injection site** (and for Site M2, separately **post-Cycle-9** after the 48 nonlinear `PairformerBlocks`), explicitly separating **token-pair transpose antisymmetry** (`Δz = -Δz^T`, cancels `L + L^T` in `head.py:54–55`) from **bin-shift invariance** (`1_64`, removed from input freedom by `row(CW)`).
2. **L2 — Conditioning & Single-Rep Response**: Exact `max_abs_diff`, `rel_l2_diff`, and SHA-256 digests of `ss_arm`, `zz_arm`, `logits_arm`, `pair_z_arm`, `p_lm_arm`, and `c_l_arm` (`max|Δc_l| == 0.0` exact) under `StrictConditioningBundle v3`.
3. **L3 — Clean 200-Step Diffusion Coordinate Response (`x_raw`, ZERO VJP, ZERO RelV2 in Primary Readout)**: Blind own-packet Huber loss & satisfaction on `(CA, C1')` (primary) and `distogram_rep_atom_mask` (secondary rep-atom offset diagnostic), per-chain Kabsch internal backbone RMSD vs same-index `Base_U_Replay`, `<1.5 Å` close-contact diffs vs `Base_U_Replay`, and dual complete `ConfidenceHead` diagnostics.

---

## 3. Exact Readout Proxy, Subspace Bases, Arms & Optimization Equations

### 3.1 Fixed Distogram Proxy & Copy-Invariant Aggregation Score (Exact Upstream Semantics)
- **Distogram Bin Proxy (`configs_base.py:446–450`, `sample_confidence.py:234–239, 273–293`, `loss.py:570–585`)**:
  - `get_bin_params(cfg.loss.distogram)` returns `{min_bin=2.3125, max_bin=21.6875, no_bins=64}`.
  - `get_bin_centers(2.3125, 21.6875, 64)` produces 64 bin centers (`bin_width = 19.375/64 = 0.302734375 Å`); thresholding `center_b <= 18.0` selects **exact bin indices `b ∈ {0, ..., 51}`** (`52` bins, `center_51 = 17.9033203125 Å`, `center_52 = 18.2060546875 Å`).
  - Meanwhile, training labels (`loss.py:570–585`) use `boundaries = linspace(2.3125, 21.6875, 63)` (step `0.3125 Å`), so training bin `51` spans **`(17.9375, 18.25] Å`**.
  - Accordingly, `P_proxy_le18[i, j] = sum_{b=0}^{51} softmax(logits[i, j], dim=-1)_b` is explicitly defined as a **fixed pre-locked distogram proxy (`bins 0..51`), NOT an exact `18.0 Å` CDF**. Independent L3 coordinate evaluation retains exact `18.0 Å` Euclidean thresholds on both `(CA, C1')` and `distogram_rep_atom_mask` atoms (`CB / GLY CA, purine C4 / pyrimidine C2`, per `parser.py:2812–2874`).
- **Copy-Permutation-Invariant Aggregation Score**:
  - For each restraint `r ∈ {1..5}` with equivalent entity-copy token sets `T_a(r) = {i : entity_id[i] == entity_a and res_1based[i] == res_a}` and `T_b(r)` (asserted non-empty and disjoint), let `C(r) = {(i, j) : i ∈ T_a(r), j ∈ T_b(r)}`.
  - Define the smooth, copy-permutation-invariant aggregation score on `[0, 1]`:
    $$S_{\mathrm{agg}}(r) = 1 - \prod_{(i, j) \in C(r)} \left(1 - P_{\mathrm{proxy\_le18}}[i, j]\right)$$
  - **`S_agg(r)` is labeled strictly as a copy-permutation-invariant aggregation score**, with **zero claim of statistical independence or probabilistic calibration**.

### 3.2 Active Mask, `rms_cross(z)`, Canonical FP64 Bases & Basis-Dependence Disclosure
- **Active Unordered Token-Pair Mask `U_active`**:
  - Let `U(r) = {(min(i, j), max(i, j)) : (i, j) ∈ C(r)}`, and **`U_active = sorted(⋃_{r=1}^5 U(r))`** = `[(i_0, j_0), ..., (i_{P-1}, j_{P-1})]` with `i_p < j_p` (`P = |U_active|`; on `9N9C` homodimer + single RNA with 5 distinct cross-chain restraints, `P <= 10` unordered pairs -> `2P` directed entries `(i_p, j_p)` and `(j_p, i_p)`). All `Δz` entries outside `{(i_p, j_p), (j_p, i_p) : p ∈ U_active}` are identically `0.0`.
- **Cross-Chain Scale `rms_cross(z)` (FP64)**:
  - Let `I_prot = {i : token_is_protein[i] == 1}` and `I_rna = {j : token_is_rna[j] == 1}` (`730` and `93` on `9N9C`; `2 * |I_prot| * |I_rna| = 135,780` directed cross-chain token pairs):
    $$\mathrm{rms\_cross}(z) = \sqrt{\frac{1}{2 |I_{\mathrm{prot}}| |I_{\mathrm{rna}}|} \sum_{i \in I_{\mathrm{prot}}} \sum_{j \in I_{\mathrm{rna}}} \left(\|z[i, j]\|_2^2 + \|z[j, i]\|_2^2\right)}$$
  - Computed in FP64 (abort if `<= 0` or non-finite); evaluated on `zz_cyc9` for Site M1 and on `z_post_cyc9` for Site M2, with both scalars logged.
- **Canonical FP64 Subspace Bases & Precision Conversion**:
  - Extract `W_raw = distogram_head.linear.weight.detach().to("cpu", torch.float64)` (`[64, 256]`).
  - Form constant-column-safe centered `W_c` in FP64 (Stage-1a rule: `W0 = W_raw - W_raw[0:1, :]`; zero columns where `max|W0| == 0`; `W_c = W0 - W0.mean(dim=0, keepdim=True)`).
  - **`V_row63` (`[63, 256]`)**: `_, S_c, Vh_c = torch.linalg.svd(W_c, full_matrices=True)` on CPU FP64. Assert FP32-eps numerical rank `sum(S_c > S_c[0] * 256 * eps_fp32) == 63` (matching Stage-1a `b16b77d5`). Take `V_row63 = Vh_c[:63, :]`, apply **canonical deterministic row-sign fixing** (for each row `k`, let `m_k = argmax_j |V_row63[k, j]|`; multiply row `k` by `-1` if `V_row63[k, m_k] < 0`), then cast `V_row63_f32 = V_row63.to(torch.float32)` (SHA-256 logged).
  - **`row(CW)` Clarification (NO `"0 bin-shift"` Claim!)**: Restricting `v_p ∈ row(W_c)` removes ONLY the 1-dim pure constant-bin-shift input freedom (`ker(W_c) ∩ row(W_raw)`). It does **NOT** imply `mean_b(W_raw @ v_p) == 0` (e.g., for `W = [[1,0],[0,2]]`, `(1,-2) ∈ row(CW)` yields `(1,-4)` with nonzero mean `-1.5`). Both `Δlogits_raw` and `Δlogits_centered = C Δlogits_raw` are reported separately!
  - **Adam Basis-Dependence Disclosure**: Coordinate-wise Adam (`betas=(0.9, 0.999), eps=1e-8`) is NOT invariant under general orthogonal rotations of the 63 coordinates; optimization coordinates `c ∈ R^{P × 63}` are therefore **permanently locked to this exact canonical SVD basis `V_row63_f32`** for reproducibility.
  - **`V_null192` (`[192, 256]`)**: `_, S_raw, Vh_raw = torch.linalg.svd(W_raw, full_matrices=True)` on CPU FP64. Assert full raw rank `64/64` (`S_raw[63] > S_raw[0] * 256 * eps_fp32`). Take `V_null192 = Vh_raw[64:, :]` (exact orthogonal complement of all 64 raw `W_dist` rows, strictly inside `ker(W_c)`), apply the same canonical row-sign fixing, assert FP64 `max|W_raw @ V_null192.T| <= 1e-12` and `max|V_null192 @ V_null192.T - I_192| <= 1e-12`, and log `V_null192_f32` SHA-256.

### 3.3 Exact Optimization, `Null192` Construction, `Antisym` Construction & Pre-Locked Arms
- **Optimization (`M1_Row63` on `z_src = zz_cyc9`, `M2_PreCyc9_Row63` on `z_src = z_post_cyc9`)**:
  - Parameterize `c ∈ R^{P × 63}` initialized at exact `0.0` (FP32), with symmetric active-pair vectors `v_p = c_p @ V_row63_f32` (`Δz[i_p, j_p] = Δz[j_p, i_p] = v_p`).
  - Active-pair logits match `DistogramHead.forward` (`head.py:54–55`) algebraically:
    `logits_act[p] = linear(z_src[i_p, j_p] + v_p) + linear(z_src[j_p, i_p] + v_p)` (post-opt verified against full `distogram_head(z_src + Δz)` at all active pairs within `<= 1e-6`).
  - Minimize (regularization averaged strictly over `P = |U_active|` active unordered pairs, `denom_k = 5.0`):
    $$L_{\mathrm{opt}}(c) = \frac{1}{\mathrm{denom\_k}} \sum_{r=1}^{5} \left(-\log\big(S_{\mathrm{agg}}(r) + 10^{-6}\big)\right) + 10^{-3} \cdot \frac{1}{P} \sum_{p=0}^{P-1} \|v_p\|_2^2$$
  - Optimizer: deterministic FP32 `torch.optim.Adam([c], lr=0.1, betas=(0.9, 0.999), eps=1e-8)`, `200` steps.
  - Per-step hard projection (`no_grad`, after every step `1..200`): `cap = 3.0 * float(rms_cross(z_src))` (`τ = 3.0`); for each `p`, if `||c_p @ V_row63_f32||_2 > cap`, scale `c_p *= cap / ||c_p @ V_row63_f32||_2`. After step 200, assert `max_p ||v_p||_2 <= cap * (1 + 1e-5)`.
- **Deterministic `Null192` Construction (`M1_Null192`, `M2_PreCyc9_Null192`)**:
  - Deterministic seed per `(target_key, packet_id, site_tag)`:
    `seed_null = int(sha256(f"card2c_stage1b_null192|{target_key}|{packet_id}|{site_tag}".encode("ascii")).hexdigest()[:8], 16)` (logged).
  - Using CPU `torch.Generator().manual_seed(seed_null)`, draw `g ∈ R^{P × 192}` (`torch.float64`, standard normal) in sorted `U_active` order.
  - For each `p ∈ 0..P-1`, let `r_p = float(||v_row_p.double()||_2)`:
    - **Zero-norm handling**: if `r_p <= 1e-12`, set `v_null_p = zeros(256, dtype=torch.float32)`;
    - Otherwise ensure `||g_p||_2 > 1e-12` (deterministic resample from same generator if ever `<= 1e-12`), compute FP64 `u_p = (g_p / ||g_p||_2) @ V_null192`, scale `v_null_p = (u_p * r_p).to(torch.float32)`.
  - **FP32 Norm-Match Gate**: Assert for every `p`: `| ||v_null_p||_2 - ||v_row_p||_2 | <= 1e-5 * max(1.0, ||v_row_p||_2)` (in FP32) and `||v_null_p||_2 <= cap * (1 + 1e-5)`. Log realized `max_abs_norm_diff_f32` and `max_rel_norm_diff_f32`.
  - **Site-Scoped Readout Cancellation**: `Null192` guarantees `W_raw @ Δz = 0` **at the injection site ONLY** (`zz_cyc9` for M1; `z_post_cyc9` for M2), empirically gated in FP32 at `max|Δlogits_raw| <= 5e-4` and `max|Δlogits_centered| <= 5e-4` on GPU real weights (`<= 1e-5` on unit-scale CPU smoke). For `M2_PreCyc9_Null192`, **post-Cycle-9** `zz_9'` shift after the 48 nonlinear `PairformerBlocks` is measured and reported separately without claiming post-stack cancellation.
- **Token-Pair Antisymmetric Control (`M1_Antisym`)**:
  - Constructed directly from `M1_Row63`'s final `v_p`: for each `p = (i_p, j_p) ∈ U_active`, orient canonically `(a, b)` with `a ∈ I_prot, b ∈ I_rna` (or `i_p < j_p` if synthetic same-type) and set `Δz_anti[a, b] = +v_p`, `Δz_anti[b, a] = -v_p` (`0` elsewhere). Exact entry-wise norm equality to `M1_Row63`, cancelling `L + L^T` at `zz_cyc9` (empirically gated `<= 5e-4` GPU / `<= 1e-5` CPU smoke).

### 3.4 Complete Arm Matrix (`9N9C` Set `u`, `S = 5`, Identical Stage-1 `u` Noise Tape)
| Arm ID | Intervention Site | Perturbation Subspace & Active Mask | Norm / Cap | Trunk Single-Rep `ss` | Diffusion |
|---|---|---|---|---|---|
| `Base_U_Replay` | None (`Δz = 0`) | Zero (`1` run × `5` samples) | `0.0` | `ss_base` | Clean 200-step (`Base_U` replay gate) |
| `M1_Row63` | Post-trunk `zz_cyc9` | Symmetric `Δz = Δz^T` on `U_active`, canonical `V_row63` | `τ = 3.0 · rms_cross(zz_cyc9)` | `ss_base` (unchanged) | Rebuild bundle -> Clean 200-step |
| `M1_Null192` | Post-trunk `zz_cyc9` | Symmetric `Δz = Δz^T` on `U_active`, `V_null192` (`ker(W_raw)`) | Entry-wise FP32 norm-matched to `M1_Row63` | `ss_base` (unchanged) | Rebuild bundle -> Clean 200-step |
| `M1_Antisym` | Post-trunk `zz_cyc9` | Antisymmetric `Δz = -Δz^T` from `M1_Row63` | Entry-wise exact norm-matched to `M1_Row63` | `ss_base` (unchanged) | Rebuild bundle -> Clean 200-step |
| `M2_PreCyc9_Row63` | Pre-Cycle-9 `z_post_cyc9` | Symmetric `Δz = Δz^T` on `U_active`, canonical `V_row63` -> standard `no_grad()` Cycle-9 48 blocks | `τ = 3.0 · rms_cross(z_post_cyc9)` | **`ss_cyc9'` (updated!)** | Rebuild bundle -> Clean 200-step |
| `M2_PreCyc9_Null192` | Pre-Cycle-9 `z_post_cyc9` | Symmetric `Δz = Δz^T` on `U_active`, `V_null192` -> standard `no_grad()` Cycle-9 48 blocks | Entry-wise FP32 norm-matched to `M2_PreCyc9_Row63` | **`ss_cyc9'` (updated!)** | Rebuild bundle -> Clean 200-step |

- **Strict Attribution Guard (per §103)**: Site M1 and Site M2 differ in injection depth, 48 nonlinear blocks, AND updated single representation `ss_cyc9'`; any `M2 - M1` contrast is reported strictly as a **combined intervention-site difference**, NEVER attributed solely to triangle propagation.

---

## 4. Exact Cycle-9 Replay, `StrictConditioningBundle v3`, Verification Cadence & Dual Confidence Scoring

- **Zero Legacy Trunk Cache Reuse & Exact Cycle-9 Entry (`protenix_card2_engine.py:345–380`)**:
  - Run clean C10 trunk from `protenix-v2.pt` (`chunk_size = 128`, `triangle_* = "torch"`, `inplace_safe = False`, `msa_seed_tag = "s=20261228"`).
  - At Cycle `cyc = 9` (0-indexed last recycle), capture **exact Cycle-9 entry inputs**:
    `s_inputs`, `s_cur_cyc9 = s_init + v2.linear_no_bias_s(v2.layernorm_s(ss_cyc8))` (explicitly NOT `ss_cyc8`!), and `z_post_cyc9` (after `template_embedder` + `msa_module`), alongside final `(ss_cyc9, zz_cyc9)`.
- **`StrictConditioningBundle v3` (`schema = "protenix_strict_conditioning_bundle_v3"`)**:
  - Binds ALL actual inputs consumed by `predict` (`f, s_inputs, ss, pair_z, p_lm, c_l` with `z_trunk=None`) AND `native_rank` (`f, s_inputs, ss, zz, logits`, per `protenix_card2_engine.py:391–434`):
    - Provenance tags: `arm_id`, `intervention_site`, `packet_id`, `target_key`, `msa_tape_sha`, `model_params_sha`, `code_version_sha`, `relp_sha`, `atom_ref_feats_sha`, `noise_schedule_sha`, **`s_inputs_sha`**, **`s_trunk_sha`** (`ss_arm`), **`source_z_sha`** (`zz_arm`), `logits_sha`, `pair_z_sha`, `p_lm_sha`, `c_l_sha`;
    - For `M2_pre_cyc9`: additionally binds `s_cur_cyc9_sha`, `z_post_edited_sha`, `ss_diff_vs_base_max_abs`, and `is_ss_distinct_from_base` (catching any bug where M2 accidentally passes stale `ss_base` with `zz_9'`!);
    - `shapes_dtypes`: exact 7-key map `{"s_inputs", "s_trunk", "zz", "logits", "pair_z", "p_lm", "c_l"}` — all 7 shape/dtype metadata entries validated against live tensors.
- **Unified Two-Tier Verification Cadence (Zero Ambiguity)**:
  1. **Tier A — Full Independent Two-Layer Recompute (`verify_strict_conditioning_bundle_v3`)**: Runs **ONCE per trajectory strictly BEFORE diffusion step 0** (and once before each `native_rank` call). Validates schema, all provenance tags, all 7 `shapes_dtypes`, `s_inputs_sha`, `s_trunk_sha`, `source_z_sha`, all payload hashes, AND independently recomputes `logits`, `pair_z`, `p_lm`, `c_l` from `expected_zz` requiring exact `0.0` parity (`max_abs_diff == 0.0`). Returns an immutable `VerifiedTrajectoryHandle` recording tensor object `id()`s and initial tensor `_version` counters.
  2. **Tier B — Per-Step Consumption Identity Guard (all `200/200` denoiser forwards)**: Before EVERY denoiser call `i = 0..199`, verifies `handle.verified_before_step0 is True`, exact Python object identity (`is`) for `(s_inputs, s_trunk, pair_z, p_lm, c_l)`, and unchanged PyTorch `_version` counters (zero in-place mutation possible). Right after step `199`, re-checks SHA-256 of `(s_inputs, s_trunk, pair_z, p_lm, c_l)` once against the bundle provenance.
- **Dual Complete Confidence-Scoring Input Tuples & Primary Selector Isolation**:
  - For every arm's final raw 3D coordinates `y_arm` (`[5, N_atom, 3]`):
    1. **`conf_base_trunk(y_arm)`**: Full `ConfidenceHead(f, s_inputs, s_trunk=ss_base, z_trunk=zz_base, x_pred=y_arm)` + `contact_probs(logits_base)` -> per-sample `{ranking_score, iptm, ptm, gpde, plddt, has_clash}`.
    2. **`conf_arm_trunk(y_arm)`**: Full `ConfidenceHead(f, s_inputs, s_trunk=ss_arm, z_trunk=zz_arm, x_pred=y_arm)` + `contact_probs(logits_arm)` -> per-sample `{ranking_score, iptm, ptm, gpde, plddt, has_clash}` (identical to `conf_base_trunk` on `Base_U_Replay`, asserted `<= 1e-6`).
  - `select_primary_and_diagnostic_indices` keeps `stage1_fixed_top1_idx = 2` strictly immutable; neither confidence tuple nor Huber loss can overwrite the primary index.

---

## 5. Quantitative Metrics, Mandatory Tests, Per-Site Independent Stop Gates & Realistic Runtime

### 5.1 Quantitative L3 Blind Metrics (Strictly Excluding R2 Repeat Run from All Summaries)
All summary metrics are computed across the `4` packets `P_set = {pkt_01, pkt_03, pkt_04, pkt_06}` × `5` samples `s ∈ {0..4}` = **`20` sample-slots** (`R2` repeat on `pkt_01` is strictly excluded!):
1. **Blind Own-Packet Huber Loss (`sparse_dist_ops.py` `65d28aad...`, `kind="huber", delta_A=4.0, denom_k=5.0`)**:
   - Primary atom set: packet `(CA, C1')` atoms -> `L_raw(arm, pkt, s)` and `sat_count(arm, pkt, s) ∈ {0..5}` (exact `d <= 18.0 Å`).
   - Secondary non-gate diagnostic: same restrained residue pairs on `distogram_rep_atom_mask` atoms (`CB/GLY CA, C4/C2`) -> `L_rep_raw(arm, pkt, s)` & `sat_rep(arm, pkt, s)`.
   - Aggregations (FP64 over FP32 sample losses):
     - Per-packet 5-sample mean: `\bar{L}_5(arm, pkt) = (1/5) sum_{s=0}^4 L_raw(arm, pkt, s)`
     - Pooled 20-slot grand mean (PRIMARY gate quantity): `\bar{L}_{20}(arm) = (1/4) sum_{pkt ∈ P_set} \bar{L}_5(arm, pkt)`
     - Relative drop vs `Base_U_Replay`: `\Delta_rel(arm) = (\bar{L}_{20}(Base_U_Replay) - \bar{L}_{20}(arm)) / \bar{L}_{20}(Base_U_Replay)`
     - **Fail-Closed Zero-Denom / Non-Finite Guard**: If ANY `L_raw` is non-finite OR `\bar{L}_{20}(Base_U_Replay) <= 1e-12`, the gate immediately fails closed (`INVALID_OR_ZERO_DENOM`).
   - **Roles of All-5 vs Fixed-Top1 (`idx = 2`)**: All-5 (`\bar{L}_{20}` and `\bar{L}_5`) governs the blind functional gate; Fixed-Top1 (`idx = 2`, 4 packets) is reported explicitly as a mandatory non-gate secondary diagnostic alongside `Base-Trunk`, `Arm-Trunk`, and `Huber` rerank indices.
   - **Per-Packet Win / Tie Rule**: Arm `A` wins packet `pkt` over control `B` iff **`\bar{L}_5(A, pkt) < \bar{L}_5(B, pkt)`** (strict FP64 `<`; **exact ties `==` count as NOT won**). Always report `(wins, ties, losses)` and all 4 per-packet diffs.
2. **Per-Chain Internal Backbone RMSD (Fold Preservation)**:
   - Chains `c`: all unique `asym_id` chains in `feat` (on `9N9C`: 2 protein chains + 1 RNA chain).
   - Atoms `atoms(c)`: all `CA` atoms for protein chains, all `C1'` atoms for RNA chains (decoded via `decode_atom_names(ref_atom_name_chars)`; abort if empty).
   - Alignment: exact **proper-rotation Kabsch (`det(R) = +1`, FP64 SVD)** aligning `x_arm[pkt, s, atoms(c)]` to same-index `x_Base_U_Replay[s, atoms(c)]` per chain `c` independently -> `RMSD_int(arm, pkt, s, c)`.
   - Aggregation: equal chain average `rmsd_sample(arm, pkt, s) = mean_c RMSD_int(arm, pkt, s, c)`, then 20-slot grand mean `rmsd_mean20(arm) = (1/20) sum_{pkt, s} rmsd_sample(arm, pkt, s)`; also log per-chain 20-slot mean `mean_20(RMSD_int(arm, c))` and overall worst-case `max_{pkt, s, c}`.
3. **Close-Contact Guardrail (`local_em_ops.py` `9d17573b...`, `same_type_nonlocal_pair_set(..., cutoff=1.5)`)**:
   - Exclusions & boundary: strict Euclidean `< 1.5 Å`, same polymer type (`prot-prot` or `rna-rna`), non-local `(asym_i != asym_j) | (|res_i - res_j| > 1)`, exempting ONLY covalent `SG-SG` in `[1.75, 2.25] Å` (hence NO `< 1.5 Å` overlap is exempted).
   - Baseline diff per `(pkt, s)`: `added_sn = |S_arm(pkt, s) \ S_base(s)|`, `removed_sn = |S_base(s) \ S_arm(pkt, s)|`, `total_sn = |S_arm(pkt, s)|`.
   - Separate cross-type protein–RNA `< 1.5 Å` pair-set diff vs `Base_U_Replay[s]`: `pr_lt15_added`, `pr_lt15_total`.

### 5.2 Mandatory CPU Synthetic Smoke (`--smoke_test` as `nobody`, Zero Checkpoint / Zero GPU)
Before ANY real checkpoint load or GPU request, the Stage-1b runner MUST pass a deterministic CPU synthetic `--smoke_test` as `nobody` covering:
1. `-O` refusal & non-overwrite check;
2. Copy-permutation invariance of `S_agg(r)` under exact copy swap;
3. Canonical `V_row63` & `V_null192` FP64 orthogonality (`<= 1e-12`), zero-norm `Null192` branch (`r_p == 0 -> v_null == 0`), FP32 norm-match tolerance (`<= 1e-5`), and `<= 1e-5` raw & centered readout cancellation for both `Null192` and `Antisym` (plus demonstrating `row(CW)` does NOT enforce `mean(WΔ) == 0` on a synthetic asymmetric-row matrix!);
4. Hard `τ`-cap enforcement during Adam + exact parity (`<= 1e-6`) between active-pair logits and full `distogram_head(z + Δz)`;
5. `StrictConditioningBundle v3` positive pass + **stale-`ss` negative test** (M2 `zz_9'` paired with stale `ss_base` MUST fail closed!) + stale `pair_z`/`p_lm`/metadata/version-counter tamper rejection;
6. Opposite-order selector isolation (`fixed_top1_idx` preserved) + per-site gate logic tests (confirming cross-site mixing fails!).

### 5.3 GPU Technical Gates (R1–R3) & Strict Per-Site Independent Functional Stop Gates
- **Technical Gates (Must ALL Pass; Abort or Fail Closed on Any Violation)**:
  - **Gate R1 (Zero-Edit Replay)**: On clean C10 + Cycle-9 replay `(s_cur_cyc9, z_post_cyc9 + 0)`, **`max|ss_cyc9_repro - ss_cyc9| == 0.0` AND `max|zz_cyc9_repro - zz_cyc9| == 0.0`** (exact `torch.equal`), AND `Base_U_Replay` raw 200-step coords match `6d74c0ac["Base_U_raw"]` within **`max_abs_diff <= 1e-5`** (exact `torch.equal` boolean logged).
  - **Gate R2 (Cross-Run Deterministic Repeatability on First Packet `pkt_01`)**: Run `M1_Row63` on **`pkt_01`** twice from scratch inside the lock run; assert **`max_abs_diff <= 1e-5`** across `Δz`, `logits'`, `pair_z'`, `p_lm'`, and final 200-step `x_raw` (repeat run strictly excluded from ALL summary stats!).
  - **Gate R3 (All-Finite, Bundles & Entry-Site Null/Antisym Cancellation)**: `100%` Tier-A/B bundle checks pass (`0` mutations), `0` non-finite coords/tensors, and entry-site `max|Δlogits_raw| <= 5e-4`, `max|Δlogits_centered| <= 5e-4` for `M1_Null192`, `M1_Antisym`, and `M2_PreCyc9_Null192`.
- **Strict Per-Site Independent Blind Functional Gate (NO Mixing M1 & M2 Across Criteria!)**:
  - **Site M1 PASS (`site_M1_pass`)** iff **R1–R3 PASS** AND **`M1_Row63` itself** satisfies ALL four:
    1. `\Delta_rel(M1_Row63) >= 0.20` (`>= 20%` drop in `\bar{L}_{20}` vs `Base_U_Replay`, valid positive denom);
    2. `M1_Row63` strictly beats (`<`) `M1_Null192` on **`>= 3/4`** packets **AND** strictly beats (`<`) `M1_Antisym` on **`>= 3/4`** packets;
    3. Fold preservation: `rmsd_mean20(M1_Row63) <= 2.5 Å` **AND** `max_c mean_20(RMSD_int(M1_Row63, c)) <= 3.0 Å`;
    4. Close-contact guardrail: `mean_20(added_sn) <= 3.0` **AND** `count_20(added_sn > 0) <= 10` (`<= 50%`) **AND** `mean_20(pr_lt15_added) <= 3.0`.
  - **Site M2 PASS (`site_M2_pass`)** iff **R1–R3 PASS** AND **`M2_PreCyc9_Row63` itself** satisfies ALL four:
    1. `\Delta_rel(M2_PreCyc9_Row63) >= 0.20` vs `Base_U_Replay`;
    2. `M2_PreCyc9_Row63` strictly beats (`<`) `M2_PreCyc9_Null192` on **`>= 3/4`** packets;
    3. Fold preservation: `rmsd_mean20(M2_PreCyc9_Row63) <= 2.5 Å` **AND** `max_c mean_20(RMSD_int(M2_PreCyc9_Row63, c)) <= 3.0 Å`;
    4. Close-contact guardrail: `mean_20(added_sn) <= 3.0` **AND** `count_20(added_sn > 0) <= 10` (`<= 50%`) **AND** `mean_20(pr_lt15_added) <= 3.0`.
  - **Stop Rule**: `pilot_blind_pass = site_M1_pass OR site_M2_pass` (never combining partial passes across sites). If `False`, **STOP cleanly at blind diagnostic** (lock `0444`, zero reference eval, zero second target). Even if `True`, lock all outputs `0444` blind and return to Codex #1 (and Codex #2) BEFORE requesting any reference eval or expansion!

### 5.4 Realistic H800 Runtime Budget (Evidence-Grounded from Stage-1 `07e6ca00` & Stage-1c `cf99e847`)
- Clean C10 trunk (`9N9C`, `823` tokens): **`~353–361 s`** (`~6.0 min`, measured);
- `22` clean 200-step 5-sample diffusion runs (`1` Base + `1` R2 on `pkt_01` + `4 × 5` arms) at measured `76.6–78.7 s/run`: **`~1,685–1,731 s` (`~28.1–28.9 min`)**;
- `9` Cycle-9 48-block `no_grad()` passes (`1` R1 zero-edit + `4` `M2_Row63` + `4` `M2_Null192`) at `~30–35 s/pass`: **`~270–315 s` (`~4.5–5.3 min`)**;
- `9` active-pair Adam 200-step optimizations + `22` bundle builds + `22` Tier-A independent two-layer recomputes + `43` 5-sample `ConfidenceHead` scoring calls (`Base-Trunk` + `Arm-Trunk` across 21 steered/R2 runs + `1` Base): **`~400–600 s` (`~6.7–10.0 min`)**;
- **Total expected H800 wallclock**: **`~45–55 min` (`~2,700–3,300 s`, hard planning ceiling `~65 min`)**.

---

## 6. Execution Gate
- **This v2 document is a text pre-lock ONLY.** No Stage-1b runner script has been written, no real checkpoint has been loaded since Stage-1a, and NO GPU, real target execution, unblinding, or reference evaluation is executed until Codex #1 explicitly reviews v2 and signs off on Step 1 (implement runner + run CPU synthetic `--smoke_test` as `nobody` ONLY).
