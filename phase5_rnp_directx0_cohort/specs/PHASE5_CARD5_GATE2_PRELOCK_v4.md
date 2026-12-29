# Phase 5 Card #5 Gate 2 Offline Engineering Pre-Lock v4 — Complete Closure of §232 (Anchor-Bound RNA Query Proof, Per-Arm Strict 2D Type/Byte Integrity & Bounded Two-File Rollback Semantics)

> **Supersedes**: `Gate 2 v3` (`f2c5ea76` / `7ffbfac8` / `1530b863`, retained untouched), `Gate 2 v2` (`c2d0563f`), and `Gate 2 v1` (`d3c5e97b`).
> **Governance**: Aligned with **Codex #1 §226, §228, §230, §232** (`e787de1a → f8ec894e`) and **Codex #2 §134 `CONVERGED`**.
> **Current Status**: Strictly offline CPU synthetic pre-audit (`evaluation_state = NOT_YET_EXECUTED`; ZERO live sequence fetches, ZERO external database/package downloads, ZERO remote MSA submissions, ZERO GPU runs).

---

## 1. Exact Closure of Codex #1 §232.2 — Bounded Publish Semantics & Full RNA Query/Content Binding in Formal Graph Freeze

1. **Exact Bounded Two-File Publish Semantics (Replacing Over-Broad "Transactional" Phrasing)**:
   - `publish_two_json_files_atomically` performs sequential per-file `os.link()` + read-back verification + caught-exception rollback inside an exclusive private `0700` directory (`nobody`).
   - **Exact Guarantee Boundary**: Guarantees rollback of newly linked files on **caught exceptions when cleanup succeeds** (never deleting any pre-existing target file); it does **NOT** guarantee simultaneous cross-path atomic visibility or crash-proof zero residuals under `SIGKILL`/cleanup failure.
   - **Outer `0:0` Wrapper Contract**: The external `0:0` wrapper accepts and delivers outputs **ONLY** after process exit code `0` AND independent full-directory/SHA-256 verification, freezing verified files `0444`, freezing parent directory `0555`, and writing the separate `0444 0:0` external ledger; any failed run directory is quarantined (never delivered).
2. **Anchor-Derived RNA Query Keyset, Length & Content-SHA Verification in `freeze_track2_12node_cluster_graph`**:
   - Distinguishes clearly between:
     - `stdout_query_len_verified` (strict positive `int` proven by `cmscan` stdout `Query: <qid> [L=<len>]`); and
     - `query_seq_sha256` (64-hex SHA-256 of the actual RNA sequence submitted by the execution harness, catching equal-length stale results!).
   - `freeze_track2_12node_cluster_graph` derives the exact 12-target RNA entity map `(rna_len_by_key, rna_sha_by_key)` from anchor-verified enrolled entities:
     - Any extra/unexpected query key not in `rna_len_by_key` fails closed (`ERR_RFAM_UNEXPECTED_QUERY_KEY`);
     - Any missing key or `RFAM_SEARCH_FAILED_UNKNOWN` preserves incomplete-graph semantics (`graph_complete=False`, `estimand_status="GRAPH_INCOMPLETE_SEARCH_FAILED"`, `weights_by_pdb_id={}`);
     - Every completed record (`RFAM_HIT_NONEMPTY` / `RFAM_CONFIRMED_ZERO_HITS`) MUST supply strict positive `int` `stdout_query_len_verified == len(canonical_seq)` (`ERR_RFAM_QUERY_LEN_MISMATCH_OR_MISSING`) AND 64-hex `query_seq_sha256 == sha256(canonical_seq)` (`ERR_RFAM_QUERY_SEQ_SHA_MISMATCH`).
3. **Diagnostic-Only Private Graph Core**:
   - `_build_graph_core` **NEVER** emits `CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3` (always emits `NON_FORMAL_SMALL_GRAPH_DIAGNOSTIC_ONLY` / `NO_ESTIMAND` / `GRAPH_INCOMPLETE_SEARCH_FAILED`).
   - Only `freeze_track2_12node_cluster_graph` — after passing all 12-node anchor checks, live protein DB SHA checks, RNA key/length/seq-SHA checks, `graph_complete == True`, `n_enrolled == 12`, and `n_pairs == 66` — promotes `estimand_status` to `CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3`.

---

## 2. Exact Closure of Codex #1 §232.3 — Per-Arm Strict Type/Byte 2D Verification, `seq_len` Endpoint Bounds & Full Vector Length Checks

1. **Strict Per-Arm Pair-Table Type, Endpoint-Bound & Raw-JSON-SHA Verification (`audit_six_arm_single_switch_tensors`)**:
   - `_validate_pair_table_integrity(pairs, expected_sha, err_code, seq_len=seq_len)` enforces on `expected_2d_bundle` AND on **EVERY active `Seq2D` and `Shuffled2D` arm** (`M0_Seq2D`, `M1_Seq2D`, `M0_Shuffled2D`, `M1_Shuffled2D`):
     - Strict Python `int` indices (`type(ai) is int and type(aj) is int` — rejects float `0.0` masquerading as `0`!);
     - Exact sequence bounds `0 <= ai < aj < seq_len` and separation `aj - ai >= 4` (rejects `+100` out-of-range shifted endpoints!);
     - Exact raw compact JSON SHA-256 recomputation AND exact canonical JSON byte equality against the validated frozen table (immune to Python `0 == 0.0` equality!);
     - Exact `seq2d_count == len(seq2d_pairs)`, `shuffled2d_count == len(shuffled2d_pairs)`, `seq_len` divisibility with `tok_is_rna`, and optional explicit `expected_rna_seq` SHA/length binding (`ERR_EXPECTED_2D_SEQ_BINDING_MISMATCH`).
2. **Stepwise 200-Step Trajectory Assertions**:
   - Preserves all verified §232.3 checks (`OFF == μ=0` 200/200 byte parity, `μ=0.1` 70/70 mean drop, 139 strict drops + 1 `(140, 0)` `0 -> 0` with `0.0` displacement, `0` non-constrained drift) AND explicitly asserts `len(eb_l) == 2 and len(ea_l) == 2 and len(sd_l) == 2` before `zip(...)` to rule out silent truncation.
