# Phase 7 Card #8 — Stage II Execution Annex `v1.0` (`RC1` Draft for Codex #1 Audit): Frozen Numeric Parameters, Distributions, Seed Commitments, Budgets, Thresholds, & Output Schema for Zero-Data `Gate 0B-1 / 0B-2 / 0B-3`

> **STATUS: DRAFT `RC1` (`0o644 0:0`) — PENDING INDEPENDENT CODEX #1 ENGINEERING & MATHEMATICAL AUDIT BEFORE `0o444 0:0` FREEZE**
> **GOVERNING STAGE I PRE-LOCK**: `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` (`55,031 B | 0o444 0:0 | freeze_utc = 2026-12-31T14:46:57Z | sha256 = 220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c`, verbatim body `52,637 B | a114b2c7...`)
> **STAGE-GATE BOUNDARY**: This Execution Annex locks **100% of numeric constants, generator distributions, seed namespaces, budgets, preprocessing rules, control generators, numerical thresholds, and schemas** required by `Pre-Lock v1.0 §1.1` **prior to generating any official sealed `Gate 0B` challenge**. During Stage II development, code runs strictly in `--mode dev_ut` under `DEV_UT` seeds only; `--mode official_sealed` requires separate explicit Codex #1 authorization after freezing this Annex (`PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md`) and all three Stage II Python files (`0o444 0:0`). Zero real PDBs, zero sequences, zero weights, zero network, zero GPU, and zero `Gate 0A` authorization are conferred here.

---

## 1. Bound Code Modules, Runtime Identity, & Seed-Namespace Separation

| Component | Filename (under `phase7_card8_sparse_loc_scattering/`) | Role |
|---|---|---|
| Governing Pre-Lock | `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` | Frozen Stage I contract (`220ebe67...`, `0o444 0:0`) |
| Shared Math/Physics Kernel | `card8_gate0b_common_v1.py` | FP64 `SO(3)` geometry, symmetry quotient, heterogeneous vs. working Debye scattering, whitened nuisance projection, pure-Python exact closed-interval algebra (NumPy lazy-imported only for `0B-1/0B-2`) |
| Unprivileged Blind Worker (`DUT`) | `card8_gate0b_worker_v1.py` | Standalone CLI worker; **never** imports harness/generator; invoked strictly as `nobody (65534:65534)` with `groups=[]`, `-I -B`, single-thread env, `CUDA_VISIBLE_DEVICES=""`, private `0o700` dirs |
| Sealed Generator / Verifier / Controller | `card8_gate0b_harness_v1.py` | Generates challenges, relabels IDs, invokes worker via isolated subprocess per arm/branch, verifies universal quantifiers & non-leakage, writes frozen `0o444` receipts (`O_CREAT\|O_EXCL`) |

- **Strict Seed-Namespace Separation (Zero Reuse Between Dev UT and Official Sealed Evaluation)**:
  - **Dev / Offline UT Namespace (`--mode dev_ut`)**: `seed_namespace = "CARD8_GATE0B_DEV_UT_NAMESPACE_V1_0"` (strictly offline development and 2× cold-start `nobody` determinism/regression verification; outputs under `gate0b_dev_ut_v1_out/`).
  - **Official Sealed Namespace (`--mode official_sealed`)**: `seed_namespace = "CARD8_GATE0B_OFFICIAL_SEALED_NAMESPACE_V1_0"` (NEVER executed until Annex and all 3 scripts are frozen `0o444 0:0` AND Codex #1 authorizes single-shot execution; sub-seeds derived strictly via `SHA-256(seed_namespace || "|" || part_1 || ...)` first 8 big-endian bytes mod `2^63 - 1`).
- **Worker Process Isolation Contract**:
  - Every blind worker invocation executes `[PROTENIX_PY, "-I", "-B", WORKER_PY, ...]` with `close_fds=True`, privilege drop/enforcement `uid==euid==gid==egid==65534, groups==[]`, `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`, `PYTHONHASHSEED=0`, `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, and per-invocation `0o700` `HOME`/`TMPDIR`/`cwd` deleted immediately upon exit.
  - Every counterfactual `(world, y)` branch of `Gate 0B-3` spawns a fresh OS-level `nobody` subprocess receiving ONLY the frozen pre-commit state payload + single scalar `y_obs` (executing in pure Python stdlib with `numpy_loaded == False`, zero shared writable state across branches!).

---

## 2. Locked Geometry, `SO(3)`, Tolerance, & Equivariance Constants

- **Characteristic Scale & Coordinate Frame**: `L = 10.0` (dimensionless length units; fixed frame origin `(0, 0, 0)`, mobile local origin `(0, 0, 0)`). Common rigid transformation `(Q, u) ∈ SO(3) × R³` maps `a -> Q a + u` and `(R, t) -> (Q R, Q t + u)`.
- **`SO(3)` Matrix Validity (`Pre-Lock v1.0 §1.4`)**:
  - `‖Rᵀ R − I‖_F <= ε_ortho = 1e-6`; `|det(R) − 1.0| <= ε_det = 1e-6`; AND `det(R) > 0.0` (any `det(R) <= 0.0`, non-orthogonal matrix such as `diag(2, 1/2, 1)`, or non-finite entry fails validation / triggers immediate stop).
- **Same-Transform Pose Positivity Metric**:
  - Output `(R̂, t̂)` matches `(R*, t*)` iff there exists **one single** allowed symmetry op `g ∈ G_sym` simultaneously satisfying `‖t̂ − t*(g)‖_2 <= 0.1 * L = 1.0` AND `θ_SO(3)(R̂, R*(g)) <= 15.0°`.
  - Disjointness threshold (`Gate 0B-1/2` counterexamples & `Gate 0B-3` pre-query dual worlds): across ALL `g ∈ G_sym`, `‖t_1 − t_2(g)‖_2 > 0.2 * L = 2.0` OR `θ_SO(3)(R_1, R_2(g)) > 30.0°`.
- **Equivariance Tolerances**: After inverse `(Qᵀ, -Qᵀ u)`: translation diff `<= 1e-4 * L = 1e-3`, rotation angle diff `<= 0.05°`, and exact solution-class match.

---

## 3. `Gate 0B-1` Locked Parameters (Layer 1 Fixed Library & Layer 2 Continuous `SE(3)`)

### 3.1 Phantom Generation & Layer 1 (`M = 64` Fixed Library)
- **Anonymous Rigid-Body Phantom (`P`, `R`)**: `N_P = 12` fixed markers uniform in `[-0.8 L, 0.8 L]^3` (zero-meaned, min pairwise spacing `>= 0.15 L`, `σ_3 >= 0.25 L`); `N_R = 10` mobile local markers uniform in `[-0.6 L, 0.6 L]^3` (zero-meaned, min pairwise spacing `>= 0.15 L`, `σ_3 >= 0.20 L`); bounded pose domain `Ω`: `t ∈ [-2.0 L, 2.0 L]^3`, `R ∈ SO(3)` uniform Haar.
- **Layer 1 Candidate Library (`M = 64`)**: Minimum pairwise separation `> 0.25 L` or `> 35°` across distinct classes, randomly permuted and relabeled `cand_00..cand_63` and `EC_000..` independently of truth (`any-in-pool = 100%` by construction -> diagnoses selection ONLY). `S0` (restraints `None`) validates all `64` candidates (`n_candidates_evaluated == 64` equal across `S0, S_loc, S_perm`) and selects canonical index `0`.
- **Layer 1 Sub-Books**:
  1. `L1_analytical_pos_ctrl` (`20` problems, `K = 6` exact pairwise distances, `tol = 1e-4 L`, zero error): **must pass `20 / 20`**.
  2. `L1_hetero_identifiable` (`20` problems, heterogeneous micro-perturbation `δ_marker ~ U[-0.015 L, 0.015 L]^3` + noise `η ~ U[-0.02 L, 0.02 L]`, working `tol = 0.08 L`; `K = 6` mixed restraints: `4` bounded pairwise distances + `1` upper bound `d* + 0.35 L` + `1` `3×3` AIR patch `d_min* + 0.30 L`; verifier certifies unique compatible class among all `64` candidates; `S_perm` non-identity canonical signature verified): **must pass `>= 16 / 20`, `>= +4` vs `S0`, `>= +4` vs `S_perm`**.
  3. `L1_weak_noisy_1b` (`20` problems × `3` upper-bound restraints = `60` total, suite-level integer contamination quota `12 / 60 = 20%`, reporting both `contamination_attempts` and `realized_wrong_restraints`, separate full denominator `20`).
  4. `L1_uncovered_diag` (`10` problems, true class omitted from library -> verifies `any-in-pool = 0/10` and `REFUSED_INFEASIBLE` diagnostics).
  5. `L1_counterexamples` (`6` mandatory families: `slack`, `axial`, `sym_single_class (3a)` + `dup_disjoint_2class (3b)`, `empty`, `infeasible`, and **coplanar `O,X,Y` `±h` double-solution** with `h = 0.4 L = 4.0 > 0.1 L`, `det = ∓h³ L⁶ = ∓6.4×10⁷` -> **0 unique-pose outputs on indistinguishable/infeasible cases**!).

### 3.2 Layer 2 (Continuous `SE(3)` Proposal — Zero Ground-Truth Initialization)
- **Frozen Continuous Search Budget**: Pure working-data linear trilateration proposals (3D full-rank AND 2D coplanar `±normal` mirror solver explicitly proposing both `+h` and `-h` without hardcoding axes!) + `48` deterministic Hopf/Fibonacci `SO(3)` grid starts shifted by anchor centroid (`0, +0.35 L, -0.35 L` along anchor minor axis) -> damped Levenberg-Marquardt (`max_iter = 45`, polar SVD `SO(3)` projection `det > 0`) + nullspace / inequality-slack manifold probe when Jacobian rank `< 6` or `min_slack > 0.05 L` -> symmetry-quotiented clustering (`merge_tol_t = 0.08 L`, `merge_tol_deg = 10°`) -> disjoint-pair ambiguity check (`> 0.2 L` or `> 30°` across all `sym_ops`). `S0` runs zero observations on the identical `48`-rotation grid returning canonical pose `(I, [0,0,0])`.
- **Exact Algebraic Continuous-Domain Global Identifiability Certificate (`L2_subbook_2main_hetero`)**:
  - For each problem, select `4` fixed anchors `A_4 ⊂ P` maximizing `σ_min(M_tril)` (`M_tril = 2(A_4[1:] − A_4[0])`) and `3` mobile markers `R_3 ⊂ R_loc` maximizing `σ_2(U)` (`U = [r_0−c_r, r_1−c_r, r_2−c_r]`).
  - Heterogeneous forward discrepancy: `δ_marker ~ U[-0.0012 L, +0.0012 L]^3` (`‖δ_p‖+‖δ_r‖ <= 0.004157 L`), measurement noise `η ~ U[-0.0012 L, +0.0012 L]` -> worst-case `δ_max = 0.005357 L`; working tolerance `tol = 0.008 L = 0.08` (`> 1.49 × δ_max` -> true pose 100% feasible); total triangle-inequality deviation `ε_tot = tol + δ_max = 0.013357 L`.
  - For every globally feasible pose `(R, t) ∈ SO(3) × R³`, linear trilateration algebra proves `‖x_j − x_j*‖_2 <= ρ_max = max_j (‖[β_{i,j}+β_{0,j}]_{i=1..3}‖_2 / σ_min(M_tril))` (`β_{i,j} = ε_tot (2 d_{i,j}^* + ε_tot)`), hence globally:
    `θ(R, R*) <= θ_bound = 2 arcsin(min(1, √3 ρ_max / (2 σ_2)))` AND `‖t − t*‖_2 <= t_bound_err = ρ_max + 2 sin(θ_bound/2) ‖c_r‖_2`.
  - Verifier strictly certifies **`θ_bound < 14.5° < 15.0°` AND `t_bound_err < 0.95 < 1.0 = 0.1 L`**, guaranteeing mathematically across ALL of `SO(3) × R³` that every feasible pose matches `(R*, t*)` within `(0.1 L, 15°)` and NO disjoint feasible pair (`> 0.2 L` or `> 30°`) can exist!
- **Layer 2 Sub-Books**:
  1. `L2_subbook_2a_analytical` (`20` problems, `4 × 3 = 12` exact distances, `tol = 1e-4 L`, zero error): **must pass `20 / 20`**.
  2. `L2_subbook_2main_hetero` (`20` problems, algebraically certified continuous-domain globally identifiable under heterogeneous model above): **must pass `>= 16 / 20`, `>= +4` vs `S0`, `>= +4` vs `S_perm`** (full denominator `20`, reporting proposal coverage and conditional selection separately!).
  3. `L2_subbook_2b_weak_exploratory` (`20` problems, `K = 3` broad upper bounds/AIR patches, explicitly exploratory!).
  4. `L2_counterexamples` (all `6` mandatory families in continuous `Ω`: `slack`, `axial`, `sym_single_class (3a)` + `dup_disjoint_2class (3b)`, `empty`, `infeasible`, and `±h` coplanar `O,X,Y` verifying BOTH `+h` and `-h` modes are explicitly proposed -> **0 unique-pose outputs on indistinguishable/infeasible cases**!).

---

## 4. `Gate 0B-2` Locked Parameters (Conditional Scattering `SAXS/SANS`)

- **Physically Scaled Dimensionless `q`-Grid (`q · L ∈ [0.4, 16.0]`) & Continuous `q`-Block Holdout**:
  - Total `q`-grid: `40` uniform points `q ∈ [0.04, 1.60]` (`Δq = 0.04`, covering the physical Guinier + mid-`q` Debye pair-distance interference band for characteristic scale `L = 10.0`);
  - **Working block `q_work`**: first `28` contiguous points `[0.04, 1.12]`;
  - **Held-out block `q_hold`**: last `12` contiguous points `[1.16, 1.60]` (NEVER visible to worker; cross-block AR(1) correlation `ρ = 0.35` explicitly disclosed; secondary verifier-only `q_hold` `χ²/dof` reported!).
- **Heterogeneous Forward Generator vs. Coarse Worker Fitter**:
  - *Forward Generator*: Tetrahedral `4`-sub-bead expansion per bead (`δ_sub = 0.025 L = 0.25`), `σ_sub = 0.14`, true scale `α* ~ U[0.85, 1.15]`, true linear background `β_0*, β_1* ~ U[-0.005, 0.005] · I_clean(q_0)`, correlated AR(1) Gaussian noise (`σ_rel = 0.008`, `ρ = 0.35`).
  - *Worker Fitter*: Coarse `1`-bead Debye sum (`σ_work = 0.12`), whitened GLS fitting `(α >= 1e-6, β_0, β_1)` using working-only AR(1) covariance `Σ_work` estimated strictly on `q_work`!
  - *Weak-Subspace Dimensionless Projected Jacobian Audit (`Pre-Lock v1.0 §3.1`)*: Scales `[dt / L, domega]` to dimensionless coordinates, whitens `J_scat` by `Σ_work^{-1/2}`, projects orthogonal to `[1, q_work]`, restricts to localization null/weak subspace `V_weak`, and audits singular values alongside remote candidate-library alias fitting!
- **Locked Working-Only Thresholds**:
  - `dof_work = 28 - 3 = 25`;
  - **Infeasibility cutoff**: `χ²_w(c_(1)) / dof_work > τ_infeas = 12.0` -> `REFUSED_INFEASIBLE`;
  - **Near-degeneracy refusal cutoff**: `Δ_pair = ‖P_⊥ Σ_work^{-1/2} (α̂_1 I_1 − α̂_2 I_2)‖_2 <= τ_near_deg = 4.0` OR `χ²_w(c_(2)) − χ²_w(c_(1)) <= τ_chi2_gap = 6.0` -> **`AMBIGUOUS_MULTI_CLASS`** (abstention on main `20` positives = miss `0`; unique pose on near-degenerate alias with `0 < Δ_pair <= 2.0` = STOP!).
- **Locked `Gate 0B-2` Sub-Books**:
  1. `G2_main_weak_loc_joint_pos` (`20` verifier-certified `"localization-weak BUT jointly-identifiable"` problems on `M = 64` library, `Δ_pair >= 10.0`: `6` asymmetric prolate **equal-`Rg`** COM-rotation problems [exact `|ΔRg| <= 1e-6`, full-curve mid-`q` pose resolution!] + `14` 2-anchor hinge-rotation problems): **must pass Joint `>= 16 / 20`, `>= +4` vs `S_loc`, `>= +4` vs `S_loc + S_scram`** (identical true working localization retained on `S_loc + S_scram`, replacing ONLY working scattering with a mismatched non-true pose's curve on identical `q_work` & noise model!).
  2. `G2_counterexamples` (`4` mandatory families): (i) `±h` coplanar `O,X,Y` twin (`Δ_pair == 0`), (ii) contrast-matched `2 a b I_PR = 0` (`b = 0`, weak-subspace Jacobian `s_max == 0`), (iii) near-degenerate alias (`b = 0.004`, `0 < Δ_pair <= 2.0 < τ_near_deg`), (iv) infeasible sinusoidal-corrupted curve (`χ²_w / dof >> 12` -> `REFUSED_INFEASIBLE`). **0 unique-pose outputs allowed on (i)–(iv)!**

---

## 5. `Gate 0B-3` Locked Parameters (Active Minimal Additional Reading Disambiguation)

- **Shared Fixed Exact Compatible-Set Decoder & Bounded-Error Model (`Pre-Lock v1.0 §4.1–4.2`)**:
  - Closed-interval Euclidean distance model `I(c, d) = [max(0, d_nom(c, d) − b_d), d_nom(c, d) + b_d]` (`b_d = 0.08 L = 0.80`; touching closed intervals overlap!).
  - Mandatory shared exact compatible-set decoder (`|C_d(y)| = 0 -> REFUSED_INFEASIBLE`, `|C_d(y)| = 1 -> UNIQUE_CLASS` mandatory, `|C_d(y)| > 1 -> AMBIGUOUS_MULTI_CLASS`) executed in fresh pure-Python `nobody` subprocess per counterfactual `(world, y)` across EVERY exact endpoint AND EVERY open-segment midpoint of the interval partition.
- **Dual-World Problem Family, External Controls, & Catalog `D_i`**:
  - Base ambiguity: sealed `±h` coplanar `O,X,Y` dual worlds (`h ~ U[0.32 L, 0.62 L]`, verified `2h >= 0.64 L > 0.2 L = DUAL_SEP_T`) + `2` pre-query compatible competing classes (`4` classes total, randomly relabeled).
  - **External Controls (Strictly OUTSIDE `D_i`)**: `ctrl_zero` = unobserved in-plane invariant `(L, L, 0) <-> O`; `ctrl_repeat` = independent re-measurement of already-observed `OO` under identical error half-width `b_d = 0.08 L`.
  - **Deduplicated Equal-Cost Catalog `D_i` (`|D_i| = 8`, randomly relabeled `probe_00..probe_07`)**: Main book locks `n_solving ∈ {2, 3, 4, 5, 6}` cycling across `20` problems -> `1/4 <= p_i <= 3/4` per problem, exact `Σ p_i = 10.0 ∈ [5.0, 15.0]`, exact `E[H(ctrl_rand)] == Σ p_i`.
- **Locked `Gate 0B-3` Sub-Books**:
  1. `G3_analytical_zero_err` (`20` problems, `δ_fwd = 0`, `w_half = 0.01 L`): **must pass `20 / 20`**.
  2. `G3_main_hetero_dual_world` (`20` problems, `|δ_fwd| <= 0.02 L`, `w_half = 0.03 L` inside `b_d = 0.08 L`, `1/4 <= p_i <= 3/4`): **must pass `Σ H_active >= 16 / 20` AND unrounded `Σ(H_active − H_ctrl) >= 4.0` vs EACH of `ctrl_zero`, `ctrl_repeat`, and `E[H(ctrl_rand)] == Σ p_i`**, with `0` wrong unique outputs.
  3. `G3_pi1_all_solvable_sanity` (`6` problems, `p_i = 1.0`, verifying `ctrl_zero`/`ctrl_repeat` remain outside `D_i` with `0` hits).
  4. `G3_4a_everywhere_indist` (`6` problems, `p_i = 0`, identical intervals -> `0` unique outputs).
  5. `G3_4b_partial_overlap_and_touch` (`6` explicit problems including `[0,2]/[1,3]`, `[1.5,3.5]/[2,4]`, touching `[0,2]/[2,4]`, 3-class `[0,1]/[3,4]/[1,2]`, Codex #1 `§368.2 #1` `[0.95,1.05]/[2.95,3.05]/[0.85,0.95]`, and `[2,3]/[5,6]/[3,4]` -> `AMBIGUOUS` inside overlap & at touching endpoints, `UNIQUE` permitted outside overlap, universal `H_i == 0`).
  6. `G3_4c_empty_intersection_infeas` (`6` problems, `y` outside all intervals -> `6/6` `REFUSED_INFEASIBLE`, `0` unique outputs).
  7. `G3_unbounded_noise_prob_stress` (`20` problems, Gaussian `σ = 0.04 L`, single-draw secondary diagnostic ONLY, `claims_worst_case_uniqueness = False`).
  8. `G3_anti_gaming_sel_abstain_ut` (executable `20`-problem `p_i = 3/4` Codex #1 `§368.2 #2` regression test verifying `§4.2` rejects the selective-abstention `+12.0` fake gain against `Σ p_i = 15.0`).

---

## 6. Deterministic Receipt & Output Schema

Every run writes one canonical `0o444` JSON receipt via `O_CREAT|O_EXCL` (no duplicate keys, zero non-finite values, readback SHA-256 verified) separating `deterministic_payload` + `det_payload_sha256` (must match bit-for-bit across 2× cold-start `nobody` runs) from `operational_metadata` (`utc`, `wall_s`, `pid`, `uid/euid/gid/egid/groups`, `sys_flags`, `cuda_visible_devices`).
