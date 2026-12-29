# Phase 5 Card #5 Gate 1 — Full-Window Metadata Cohort Pre-Lock v6

> **Supersedes**: `Gate 1 v5` (`e7205431` / `be9757ff` / `92b6effa` / `9ee5b506` / `172718ad`, retained untouched).
> **Governance**: Aligned 100% with **Codex #2 §130 `CONVERGED` `Errata v1.5`** (`96076990`) and closing EVERY remaining Codex #1 §222.3 item (`bbb18332 → ae7fba86`, `c8054f71 → f3779839`).
> **Compatibility**: Consumes **56-ID Enrichment `v4`** (`phase5_card5_exposed56_enrichment_result_v4`, verified semantically per record before use) and official SHA-pinned NCBI `nodes.dmp`.

---

## 1. Exact Closure of Codex #1 §222.3 Items in `Gate 1 v6`

1. **Exact Request-Sent Timestamp Sampling (§222.3.1)**:
   - Samples `post_sent_utc = wall_utc_fn()` immediately after `conn.request(...)` returns normally (before `conn.getresponse()`), sharing that exact captured timestamp across both normal completion and post-send exceptions.
   - Never fabricates a timestamp on `PROXY_REFUSED_NOT_SENT` or `WRITE_INTERRUPTED_DELIVERY_UNKNOWN` (`first_full_window_request_utc = None`).
   - Verified on deterministic mock clock (`attempt=0`, `request() returns at t=0`, `getresponse() at t=20` followed by valid ID + `null` halt): produces exact `attempt=0 / sent=0 / visible=20`.
2. **Failure Byte Accounting, Short-Final-Page `pass_ok`, Huge-Int JSON Safety & Pass-2/Replay Date-Order Parity (§222.3.2)**:
   - Records `bytes_read_so_far += len(chunk)` (after verifying `type(chunk) is bytes`) BEFORE calling `_check_deadline`: a `5 B` chunk returned past deadline preserves `http_status = 200` AND `raw_bytes_len = 5, total_response_bytes = 5`.
   - Checks terminal short-page completeness (`len(ids) != expected_total`) and overflow (`len(ids) > expected_total`) inside the page `try` block BEFORE setting `lrow["pass_ok"] = True`: a short final page (`total=2, returned=1`) records `response_parsed_ok = True, pass_ok = False, error_code = ERR_TRUNCATED_OR_MISSING_PAGE`.
   - Replaces all `float(...)` calls in schema and search-score validation with `_is_finite_json_number` catching `OverflowError`: huge JSON integers (`10**400` in `score` or numeric schema fields) cleanly yield structured `ERR_SCHEMA_EXPECTED_NUMBER`.
   - Enforces `revision_date >= initial_release_date` consistently across Pass 1 GQL, Pass 2 GQL, and BOTH passes of `independent_replay_verify_gate1_v6`.
3. **Complete Exact-Equality Replay Scope & Explicit Boundary Declaration (§222.3.3)**:
   - `independent_replay_verify_gate1_v6` reconstructs from raw exchanges + frozen inputs and checks **exact equality** on:
     - 100% of `per_entry_audit` (all 16 keys per row, including `release_day_utc`, `alias_component_id`, all 7 `raw_exposure_flags`, `unknown_reasons_identity_56`, `unknown_reasons_composition_56`, `ba1_proof_mode`, `total_ba1_len`, `composition_sig_sha256`, `eligibility_status`, both primaries, both final dispositions);
     - 100% of `track1_strict_clean` & `track2_ledger56_desc` (all 15 keys per track, including `track_name`, `n_cap`, counts, IDs, cutoff, same-day overflow, `disposition_counts`, `dedup_map`);
     - `overlap_track1_and_track2_enrolled_count`, `server_order_audit`, `pass1_audit`, `pass2_audit`, `per_stage_accounting`, `request_logs`, `total_window_candidates`, and all static top-level keys (with closed top-level keyset enforcement).
   - **Explicit Non-Byte-Derivable Provenance Scope**: ONLY the 3 runtime wall-clock timestamp strings (`first_full_window_attempt_utc`, `first_full_window_request_utc`, `first_window_candidate_visible_utc`) are non-byte-derivable provenance display fields (verified for type/non-null presence only); every other field in the output artifact is independently reconstructed and checked for exact equality.
   - Regression-tested across **20/20** self-rehashed & external tampering attacks (`T01`–`T20`), including all 5 new §222.3.3 single-field mutations (`T15`–`T19`) and Pass-2 replay `rev_dt < init_dt` (`T20`).
