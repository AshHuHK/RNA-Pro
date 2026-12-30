# Phase 5 Card #6 Pre-Lock Errata `v1.3` (Closing Codex #1 §260 — Engineering, Geometry Verifier & `LocalRel v3 v2` Alignment)

- **Frozen Prior Chain (Untouched)**:
  - `PHASE5_CARD6_PRELOCK_v1.0.md` (`4872913b51c5aac85761c587643a7fc5b5aba18508f0c021446964efb6f09973`)
  - `PHASE5_CARD6_PRELOCK_ERRATA_v1.1.md` (`ac7ed042836f2e23db999767df3e096081b8ae5559ee5eb36b4592fa55f3e05b`)
  - `PHASE5_CARD6_PRELOCK_ERRATA_v1.2.md` (`d6adaa29c5f753389c50a464d7d009329fb49a795a9789f210601ef3c130b5eb`)
- **Evaluation State**: `NOT_YET_EXECUTED`.
- **Scope**: Aligns `v1.0` engineering specifications (`L28`, `L39–42`, `L74–90`) 1-to-1 with `localrel_v3_card6_v2.py` and `test_phase5_card6_gate0_contracts_and_localrel_v2.py` (closing Codex #1 §260), AND clarifies `v1.2` precedence boundaries preserving `v1.1` L33–35 and `A, D, A/D` co-reporting (closing Codex #2 §150).

---

## E8. BA1 Copy-Vector Exactness, Equivalence-Class Permutation Budget & Input Validation (`v1.0` L28, L39–42)
1. **No Prefix Truncation Before Equality Filtering**: `solve_ba1_copy_vector_exact` solves all proven integer equality constraints (`sum_{prot} c_e = n_prot_inst`, `sum_{rna} c_e = n_rna_inst`, `c_e >= 1` iff proven present, and exact `sum c_e L_e = monomer_count` when proven) via complete branch-and-bound DP/backtracking with zero arbitrary per-type cap; it stops early ONLY after finding `2` complete valid solutions (separating `solution_classification ∈ {EXACT_0, EXACT_1, AT_LEAST_2_AMBIGUOUS, RESOURCE_EXHAUSTED_UNKNOWN}` from sample storage cap). Resource exhaustion maps to `UNKNOWN` (never `0` or `1`).
2. **Strict Input Schema & Zero-Copy Forbidden-Type Rule**: Rejects duplicate `entity_id`, `present` IDs not in `entity_ids`, non-integer/bool/non-positive lengths, or negative counts. Any entry containing a non-(`polypeptide(L)`/`polyribonucleotide`) polymer entity (e.g., DNA/hybrid) is **strictly excluded at the entry level** (`EXCLUDED_FORBIDDEN_POLYMER_TYPE`), even if that entity might have 0 copies in BA1.
3. **Cross-Entity Sequence Equivalence Classes for Permutation Budget**: Two distinct `entity_id`s with the exact same `(polymer_type, canonical_seq)` are merged into a single copy-equivalence class `q` with merged copy count `C_q = sum_{e in q} c_e` BEFORE computing `perm_budget = prod_q (C_q!) <= 120` (e.g., two identical-sequence entities of 3 copies each yield `6! = 720 > 120`, NOT `3! * 3! = 36`).

---

## E9. Upgraded External Independent FP64 Geometry Verifier (`verify_full_complex_geometry_v2_fp64`, Shared Identically by `RAW` and `LREL`)
Both `RAW` and `LREL` MUST pass EVERY criterion below evaluated in unrounded IEEE-754 FP64 over identical canonical atom/bond/chiral/ring sets:
1. `all_finite == True`;
2. **Covalent CCD Bond Length Bounds (both upper AND lower)**:
   - `breaks_all_ccd_gt22 == 0` (`d <= 2.20 Å` for all canonical CCD bonds), AND
   - `too_short_ccd_bonds_lt085 == 0` (`d >= 0.85 Å` for all canonical CCD bonds);
3. **1-3 Angle-Neighbor Non-Collapse Guard**:
   - `collapsed_13_pairs_lt15 == 0` (`d >= 1.50 Å` for all bonded 1-3 atom pairs — prevents collapsed atoms such as `OXT` coinciding with `O` at `0.0 Å` from bypassing 1-3 clash exemptions!);
4. **Full Non-Bonded Steric Clash Check (`PR + PP + RR`)**:
   - `clashes_all_lt15 == 0` (`d >= 1.50 Å` for ALL non-1-2, non-1-3 pairs across PR, PP, and RR; zero `SG-SG` exemption below `1.50 Å` — `SG-SG` relaxation in `[1.75, 2.25] Å` applies only to `< 2.0 Å` diagnostic counts and Stage-2 repulsion floor, explicitly noted as atom-name heuristic, not proven disulfide);
5. **Expanded Canonical Chiral Centers & Non-Degenerate Signed Volume Floor (`vol > 0.05 Å³`)**:
   - Protein: all non-GLY `CA(N, C, CB)`, PLUS side-chain chiral centers **`ILE CB(CA, CG1, CG2)`** (`det > 0` for standard `(2S,3S)`-L-isoleucine) and **`THR CB(CA, OG1, CG2)`** (`det > 0` for standard `(2S,3R)`-L-threonine);
   - RNA: **`C1'(O4', C2', N9/N1)`**, **`C2'(C1', O2', C3')`** (`det > 0` for beta-D-ribose — catches `O2'` mirror inversion!), **`C3'(C4', C2', O3')`**, and **`C4'(C3', O4', C5')`**;
   - Every center MUST satisfy signed volume `vol > 0.05 Å³` (rejecting both inverted `vol <= 0` and near-degenerate flat `0 < vol <= 0.05 Å³`!).
6. **Conservative-Radius Ring Piercing Check**:
   - Candidate non-ring covalent bonds screened with exact per-bond conservative radius `ring_radius + 0.5 * max_bond_len_in_complex + 0.5` (never fixed `2.5 Å`, so long broken bonds cannot evade screening!), and Möller–Trumbore checks closed-tolerance `t ∈ [-1e-6, 1+1e-6]` & `u, v >= -1e-6, u + v <= 1 + 1e-6` so near-vertex/boundary piercings (e.g. `z = -1e-7 -> 1.6`) are caught!
7. **Strict Canonical Topology Validation**:
   - Production entry enforces consecutive `1..L_chain` residue indices per chain (rejects silent gaps), single polymer type per chain, mandatory C-term `OXT` & 5'-term `OP3` when `require_terminal_caps=True`, valid integer bond endpoints, allowed bond-type codes `{1, 2, 5, 6}`, and zero duplicate edges after canonical orientation normalization.

---

## E10. Exact `LocalRel v3 v2` Parameter & Numerical-Contract Alignment (`v1.0` L74–88)
- **Terminal Carboxylate Equilibrium Length**: On C-terminal residues carrying `OXT`, BOTH `C-O` and `C-OXT` use **`1.250 Å`** (symmetric carboxylate; internal peptide `C=O` remains `1.231 Å`).
- **Stage 1 Anchor Validity Window**: Protein C-term `d(CA-C) ∈ [1.0, 2.2] Å`, `d(C-O_valid) ∈ [1.0, 1.6] Å`, `sin(theta) >= 0.10`; RNA 5'-term `d(C4'-C5') ∈ [1.0, 2.2] Å`, `d(C5'-O5') ∈ [1.0, 2.2] Å`, `sin(theta) >= 0.10`. Stage 1 logs BOTH `stage1_reseed_max_disp_A` AND whole-complex `stage1_reseed_rms_disp_A`.
- **Stage 2 Exact Algorithm & Trigger (Unrounded FP64 Decision)**:
  - Triggers in unrounded FP64 iff `(not geom_after_s1.feasible) OR (max_bond_dev_A_unrounded > 0.25) OR (clashes_all_lt20 > 0)`.
  - Fixed-budget `max_steps = 320`, `refresh_every = 32` (neighbor search radius `4.2 Å` covering `pr_cut = 2.35 Å`, `same_cut = 2.15 Å`, and step displacements), **CPU FP64 isotropic per-atom RMS-scaled GD** (`step = -(lr_t / sqrt(rms_v + 1.0)) * grad`, `lr = 0.04`, cosine decay to `0.2 * lr`, `max_atom_step = 0.25 Å`), active-zone tether `w_near = 0.05` (`< 8.0 Å`), `w_far = 8.0` (`>= 8.0 Å`), `w_empty = 2.0`, smooth `C¹` two-tier steric wall (`+1800` below `1.80 Å`), 1-3 angle restraints (including explicit minimum-distance protection for collapsed 1-3 pairs `< 1.50 Å`!), chiral volume barrier (including `C2'`, `ILE CB`, `THR CB`), and ring-centroid + ring-planarity penalties.
  - **Explicit Scope of Numerical Equivariance & Telemetry**:
    - Claims numerical `SE(3)` equivariance (`< 1e-8 Å`) strictly on **non-boundary fixtures** away from discrete thresholds (`2.2 Å`, `1.5 Å`, `2.0 Å`, `8.0 Å`), explicitly acknowledging that FP64 rounding at threshold boundaries (e.g., `2.200000000000000` vs `2.200000000000003` after translation) can flip discrete triggers;
    - `iface_dist_drift`: returns `max_abs_drift_A = null, rms_drift_A = null` (NOT `0.0`) whenever `n_iface_pairs_lt12A == 0`;
    - `ok == True` does NOT imply `feasible == True` — delivery always requires BOTH `ok == True` AND external independent `geom_after.feasible == True`!
- **R1–R4 Input Sanitization**: Rejects `NaN`, `Inf`, `bool`, or out-of-range `|delta| > 1.0` with explicit runtime error (zero silent swallowing!), and persists unrounded IEEE-754 FP64 admissible bounds.

---

## E11. Precedence Clarification Preserving `v1.1` Delivery Transition Tables & `A, D, A/D` Co-Reporting (Closing Codex #2 §150)
1. **Narrowed `v1.2` E6 Supersession Scope**: `Errata v1.2` Section E6 supersedes ONLY `Errata v1.1` lines `L31–32` and `L36–45`. **`Errata v1.1` lines `L33–35` remain permanently in force**: every pairwise contrast MUST separately report the complete 5-state delivery indicator `J` transition table (`00`, `01`, `10`, `11`, `at_least_one_unknown`) at BOTH per-set denominator (`2N` sets) and dual-set conjunction denominator (`N` targets), strictly separate from `Y_prim` transitions and `PRIMARY_PASS_LOSS`.
2. **Co-Reporting of `A`, `D`, `A / D` and Exact E5 Range**: Under `Errata v1.2` Section E5 (superseding `v1.1` L53–54), whenever `D > 0` every binary contrast co-reports `A` (complete-pair original-weight net contribution), `D` (observable complete-pair weight), `A / D` (conditional complete-pair mean), AND the exact E5 9-cell full-cohort admissible range `[A - W_1? - W_?0 - W_??, A + W_0? + W_?1 + W_??]`; when `D == 0` (`N > 0`), `A / D` is `UNDEFINED_ZERO_DENOMINATOR` while the exact E5 admissible range is still reported; when `N == 0` (or when leave-one-cluster-out drops the sole cluster leaving `0` targets), report `NO_ESTIMAND`.

