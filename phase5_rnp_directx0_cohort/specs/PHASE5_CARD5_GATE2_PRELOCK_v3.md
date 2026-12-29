# Phase 5 Card #5 Gate 2 Offline Engineering Pre-Lock v3 — Minimal Anonymized Model View, Anchor-Bound 12-Node Graph Freeze, Full 6-Key MSA Audit & Locked Executable Adapter v3

> **Supersedes**: `Gate 2 v2` (`c2d0563f` / `bd25c406` / `bced1dc8`, retained untouched) and `Gate 2 v1` (`d3c5e97b`, retained untouched).
> **Governance**: Aligned with **Codex #1 §226, §228, §230** (`ce61b6f9 → 1ec462a7`) and **Codex #2 §134 `CONVERGED`**.
> **Current Status**: Strictly offline CPU synthetic pre-audit (`evaluation_state = NOT_YET_EXECUTED`; ZERO live sequence fetches, ZERO external database/package downloads, ZERO remote MSA submissions, ZERO GPU runs).

---

## 1. Exact Closure of Codex #1 §230.2 — Truly Minimal Model View, Trusted Anchor Verification & Transactional Publication

1. **Explicit `write_started` Field Alignment**: Both success & failure receipts explicitly record `write_started`, `post_sent`, `post_sent_utc`, `request_delivery_status`, `http_status`, and `bytes_read`.
2. **Zero-Digest Minimal `blind_model_view_v3` vs Trusted Reconciliation Verification**:
   - `blind_model_view_v3` strips ALL linkable digests (`composition_sig_sha256`, `canonical_seq_sha256`, `ba1_protein_instances`, `ba1_rna_instances`, PDB IDs, dates, revisions, RCSB entity IDs), retaining ONLY `{opaque_target_id, ba1_total_instances, total_ba1_len, entities: [{local_entity_idx, norm_poly_type, ba1_copies, seq_len, canonical_seq}]}`.
   - Separates `verify_blind_model_view_structure_only` (recursive whitelist + zero source ID/date check ONLY) from `verify_blind_model_view_against_trusted_anchors` (reconciliation-side binding check recomputing `ba1_copies`, `total_ba1_len`, complex `composition_sig_sha256`, exact ordered `T01..T12` queue, and external disk SHA-256 against trusted Gate 1 anchors BEFORE delivering the minimal model view to downstream inference; identity ledger is NEVER passed to model inference!).
3. **Transactional Two-File Publication & Explicit Role Split**:
   - `publish_two_json_files_atomically` stages & verifies BOTH files in a private temporary directory, verifies neither destination exists, links atomically via `os.link()`, and if ANY link/post-verify fails, rolls back ONLY the files newly linked by this call (leaving any pre-existing file untouched, zero partial publication!).
   - **Role split**: `nobody` (65534:65534) runs inside a fresh empty `0700 65534:65534` directory and atomically publishes the two JSON files; the external root wrapper (`0:0`) freezes files `0444`, freezes parent directory `0555`, and writes the separate `0444 0:0` whole-process external execution ledger.

---

## 2. Exact Closure of Codex #1 §230.3 — Anchor-Bound 12-Node Formal Graph Freeze & Complete `cmscan` Execution Evidence

1. **Dedicated Anchor-Bound Formal Freeze Entrypoint (`freeze_track2_12node_cluster_graph`)**:
   - Strictly separated from generic small-graph helpers (which cannot emit formal frozen weights).
   - Binds directly to trusted 12-node Track-2 anchors: enforces exact 12-node set (rejecting 11-node subsets with `ERR_GRAPH_ENROLLED_SET_MISMATCH`), recomputes & matches every target's `composition_sig_sha256` & `total_ba1_len`, verifies `mmseqs_bundle["entity_to_unique_prot_id"]` AND `mmseqs_bundle["unique_prot_seq_sha256"]` against EVERY live enrolled protein sequence (catching stale mappings after sequence edits!), and asserts exact `66` pairs.
2. **Complete `cmscan` Query-Execution Proof & Strict Numeric/Footer Validation**:
   - `parse_cmscan_rfam_tblout_strict(tbl_text, cmscan_stdout_text, query_ids, cmscan_exit_code)` requires:
     - `cmscan_exit_code == 0`;
     - `# [ok]` as the **FINAL non-empty line** of `tbl_text` (rejects any data lines after `# [ok]`);
     - Valid 18+ column rows with strictly finite `score` and strictly finite non-negative `E-value >= 0.0` (rejects `NaN`, `inf`, negative E-values);
     - Mandatory per-query execution proof in `cmscan_stdout_text` (`Query: <qid> [L=<len>]` for 100% of `query_ids` + terminal `[ok]`), so a bare `"# [ok]\n"` tblout without verified per-query execution evidence is ALWAYS rejected (`ERR_CMSCAN_MISSING_PER_QUERY_EXECUTION_EVIDENCE`)!

---

## 3. Exact Closure of Codex #1 §230.4 — Full 6-Key MSA Audit, Frozen 2D Verification & Hard-Locked Adapter v3

1. **Full 6-Key MSA Raw-Byte Accounting**:
   - Checks ALL 6 MSA keys (`msa`, `deletion_matrix`, `has_deletion`, `deletion_value`, `profile`, `deletion_mean`) on RNA columns/tokens:
     - Under `RAW_ZERO_HITS`, `DEDUP_ZERO_HITS_NONEMPTY_RAW`, or `SEARCH_FAILED_UNKNOWN`, ANY byte change in ANY of the 6 keys fails closed (`ERR_M1_ZERO_OR_FAILED_HAS_TENSOR_PERTURBATION`)!
     - Under `NHMMER_HITS_NONEMPTY`, reports exact per-key change map across all 6 keys and strictly separates `M1_EFFECTIVE_PERTURBATION_VERIFIED` (`msa` changed & `profile` diff > 0), `M1_PARTIAL_TENSOR_CHANGE_BELOW_EFFECTIVE_THRESHOLD` (some key changed without effective profile change — NEVER mislabeled `ZERO_TENSOR_CHANGE`!), and `M1_HITS_PRESENT_ZERO_TENSOR_CHANGE` (all 6 keys unchanged).
2. **Column-Specific 2D Rules & Independent Frozen Source/Shuffle Verification**:
   - Enforces exact column status domain (`Seq2D` cannot be `2D_OFF`; `Shuffled2D` cannot be active when `Seq2D` is `NO_VALID_2D`) AND verifies BOTH `Seq2D` and `Shuffled2D` pair tables directly against the independently generated frozen `expected_2d_bundle` + dual-end `±1` exclusion zone (preventing table reuse or self-rehashed substitution!).
3. **Production-Locked Adapter v3 & Full 200-Step Stepwise Assertions**:
   - Locks `d_low == 9.8` and `d_high == 11.4` strictly in production `DirectX0GuidedDenoiseWrapperV3` (rejecting `d_low=1` with `ERR_NON_LOCKED_D_LOW`), rejects non-floating-point `t_hat` (including `torch.bool` -> `ERR_T_HAT_NOT_FLOATING_POINT`), and validates equal-length disjoint `(pair_i, pair_j, weights)` + exact `constrained_atoms_sorted` set at `__init__`!
   - Solidifies full 200-step stepwise assertions: `200/200` byte-identical `x_noisy`/`t_hat`/`x0` for `OFF == μ=0`, changes strictly on `90..159` for `μ=0.1` (`0` changes outside `90..159`, `0` non-constrained drift), `70/70` active mean energy drop, and per-sample FP64 verification (strict drop whenever `E_before > 0`, exact `0 -> 0` and `0.0` displacement when `E_before == 0`).
