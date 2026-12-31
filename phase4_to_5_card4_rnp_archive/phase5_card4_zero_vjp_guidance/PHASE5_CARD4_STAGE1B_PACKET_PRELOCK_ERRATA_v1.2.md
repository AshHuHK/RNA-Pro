# Phase 5 Card #4 Sub-Stage 1B Packet Pre-Lock Errata v1.2 (Closing Codex #1 §178)

> **Citation & Precedence Rule**
> - Prior frozen docs (`a7c9d5c0`, `185a5046`, `2d07f517`, `92c86688`, `5ac7a4e6`, `aa7da369`) and superseded `v1`/`v2` scripts/reports (`2c414966 / 1d8535cf / 71067318`, `d88cd7e9 / 50dd4ee6 / c1aeec8f`) remain strictly unmodified.
> - Wherever any clause conflicts or adds precision, **this Errata `v1.2` governs**.
> - **Co-cited Codex #1 §178 verification & counterexample artifacts**:
>   - `p5_c4_replay178_s{1,2}.json`: `50dd4ee6755dbe7461ffd5456fa67dcb4e95c7aec2f381601ad0d53f5ab6c4d9` (`9.620994 / 9.812968 s`)
>   - `p5_c4_extra178.py` (`b81d3f7b840d17a6746e932b8ba43ef004fd491e8712c3ad94397d6c46c7f3c9`) → `.{a,b}.txt` (`9d757757f192f46585f56cdc916280d556e6cd9a9dabef97a3a579fea8bb22f5`)
> - **Authorization Scope**: Zero-data offline `nobody` synthetic & negative verification of `build_phase5_card4_stage1b_packets_v3.py` ONLY. Real `root` execution reading `9ZIF`/`9N9C`, GPU `1C`, `1D`, and `0C` remain **STRICTLY UNAUTHORIZED / BLOCKED**.

---

## 1. Public Safe External Failure Codes & Commit Ordering (Closing §178.2)

1. **Strict Separation of Internal Diagnostic Codes vs External Public Safe Codes**:
   - All internal failure codes (`ALLOWED_INTERNAL_CODES`, 69+ codes) map via a single total function `map_internal_to_public_failure_code(code)` to a small, closed set of **100%-leakage-free external public failure codes (`EXTERNAL_PUBLIC_FAILURE_CODES`)** BEFORE any serialization or logging:
     - `ERR_ELIGIBILITY_FAILED` (eligibility one-vote gate)
     - `ERR_EXHAUSTION` (candidate or negative-pair pool exhaustion)
     - `ERR_INPUT_INTEGRITY` (open/nofollow/regular/nlink/owner/size/SHA/manifest/governing/permission checks)
     - `ERR_PARSE_ERROR` (gzip/CIF/entity/scheme/altloc/model/sequence/coord/copy-count parse failures)
     - `ERR_SCHEMA_OR_GUARD` (blind schema, leakage scan, index guard, cross-packet/uniqueness invariant failures)
     - `ERR_PRECHECK_REFUSED` (non-root real call, unlocked output path, existing output path, bad CLI args)
     - `ERR_INTERNAL` (catch-all for any unmapped or unexpected exception)
   - `RUN_FAILED.json` (`0444`), `stdout`, and `stderr` use **ONLY** the mapped external public safe code; `scan_blind_text_for_leakage` is NOT relaxed and is verified across ALL internal codes + unknown strings in `N14_exhaustive_failure_code_commit_audit`.
2. **Pre-Commit Scan, Outer `0700` Staging, and Post-Read Check BEFORE Publish**:
   - Both `RUN_FAILED.json` text and the exact `stdout`/`stderr` summary strings are verified by `scan_blind_text_for_leakage` **BEFORE** committing the output directory.
   - Outer temp parent directory stays `0700` throughout; candidate output tree is prepared inside `outer_tmp/payload` (with final `0755` / `0700` / `0444` modes verified while still invisible inside `0700` `outer_tmp`), and committed via a single atomic `os.rename(payload, out_root)` followed by `outer_tmp.rmdir()`.
   - In real execution (`run_stage1b_real`), ALL reads, packet builds, AND the post-read `refs_asm1` `0700 root:root` permission recheck execute in an isolated phase **BEFORE** deciding whether to commit the success bundle or the single-file `RUN_FAILED.json` tree. Any post-read check failure commits ONLY `RUN_FAILED.json` with ZERO blind deliverables (`N15` synthetic callback verified without touching `refs_asm1`).

---

## 2. Seed Domain Restoration, Strict Entity/Scheme Parsing & Independent Layout Verification (Closing §178.3)

1. **Exact Pre-Locked Condition Seed Domain Restored (`5ac7a4e6` L63)**:
   - Scientific condition sampling seeds strictly use **`PHASE5_CARD4_STAGE1B_V1|{target}|{pkt_id}|{cond}`** for `Contam20`, `PermNull`, and `Mismatch_W`, decoupled permanently from script revision numbers (`v3`).
   - Cross-packet regression `P5` verifies BOTH `n_contacts_a=10` AND `n_contacts_a=16` on `16×16` `TOY_1` under the exact restored `PHASE5_CARD4_STAGE1B_V1` domain.
2. **Strict `_entity_poly` Uniqueness & `_pdbx_poly_seq_scheme` Unknown-Entity Rejection**:
   - Before entity bijection, enforce `len(ep_eids) == len(input_sequences)`, all `ep_eids` non-empty, and `len(set(ep_eids)) == len(ep_eids)` (rejecting duplicate entity IDs such as `1->0, 1->1, 2->0` with `ENTITY_BINDING_DUPLICATE`).
   - Inside `_pdbx_poly_seq_scheme`, reject ANY row whose `entity_id` is not in `cif_eid_to_inp` (`POLY_SCHEME_UNKNOWN_ENTITY`, closing the `Z/99` extra-chain bypass).
3. **Independent Frozen Layout Verification on Real Publish**:
   - `publish_stage1b_bundle_atomic` validates `blind_payload` against an **independently supplied `expected_target_layouts`** table (in real mode, the frozen `AUTHORIZED_REAL_EXPECTED_LAYOUTS` for `9ZIF` & `9N9C` — never trusting `target_results` to self-certify its own target set or entity layout).
