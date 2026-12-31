# Phase 5 Card #4 Sub-Stage 1B Packet Pre-Lock Errata v1.3 (Closing Codex #1 §180)

> **Citation & Precedence Rule**
> - Prior frozen docs (`a7c9d5c0`, `185a5046`, `2d07f517`, `92c86688`, `5ac7a4e6`, `aa7da369`, `838ee3c6`) and superseded `v1`/`v2`/`v3` artifacts remain strictly unmodified.
> - Wherever any clause conflicts or adds precision, **this Errata `v1.3` governs**.
> - **Co-cited Codex #1 §180 verification & counterexample artifacts**:
>   - `p5_c4_replay180_s{1,2}.json`: `5aa4da4a2e2c2f892af2bf280d4e657729fdc5e73d01c2cbd33388a76ade177d` (`11.000832 / 10.755994 s`)
>   - `p5_c4_extra180.py` (`5045d27cadf0ebc5226df46a50da16b92df519d922ed33fb2c4e8f1f2a03420b`) → `.{a,b}.txt` (`2305424bf020021e79be754ba078e08b48a9f167426fc339399c0bd0b0544dea`)
> - **Authorization Scope**: Zero-data offline `nobody` synthetic & negative verification of `build_phase5_card4_stage1b_packets_v4.py` ONLY. Real `root` execution reading `9ZIF`/`9N9C`, GPU `1C`, `1D`, and `0C` remain **STRICTLY UNAUTHORIZED / BLOCKED**.

---

## 1. Post-Commit Cleanup Isolation (Closing §180.2)

- On **BOTH** the success path (`publish_stage1b_bundle_atomic`) and the failure path (`commit_sanitized_failure_dir`), all serialized payloads, return dicts, and `stdout`/`stderr` summary strings are prepared and leakage-scanned **BEFORE** calling `os.rename(payload_dir, out_root)`.
- The single `os.rename(payload_dir, out_root)` call is the **irrevocable commit point** (`committed = True`).
- Immediately after `os.rename` succeeds, removal of the now-empty `0700` outer temp directory (`outer_tmp.rmdir()`) executes strictly on a best-effort basis inside `try: outer_tmp.rmdir() except OSError: pass`. Any cleanup `OSError` MUST NEVER enter an exception fallback, NEVER trigger a second commit attempt, and NEVER alter the already-committed tree, returned status, streams, or process exit code (`N16` synthetic regression verified on both success & failure paths).

---

## 2. Exact 10-Code External Public Failure Enum, CLI Argparse Sanitization & Stream Parity (Closing §180.3)

1. **Exact Frozen 10-Code External Public Failure Enum (Supersedes `838ee3c6` L16–24)**:
   - `ERR_ELIGIBILITY_FAILED`
   - `ERR_EXHAUSTION`
   - `ERR_INPUT_INTEGRITY`
   - `ERR_PARSE_ERROR`
   - `ERR_SCHEMA_OR_GUARD`
   - `ERR_ROOT_REQUIRED`
   - `ERR_OUT_EXISTS`
   - `ERR_OUT_PATH_UNLOCKED`
   - `ERR_PRECHECK_REFUSED`
   - `ERR_INTERNAL`
   - All 10 codes contain zero substrings from `FORBIDDEN_BLIND_TOKENS`.
2. **CLI Argument Parsing Sanitization**:
   - All CLI parsing uses a custom `_SafeArgumentParser` overriding `error(...)` (with `exit_on_error=False`) to raise `Stage1BError("BAD_ARGS")`, preventing native `argparse` from echoing raw flags/paths or exiting with raw messages; any invalid CLI flag or missing argument value writes **ONLY** `STAGE1B_ERROR:ERR_PRECHECK_REFUSED\n` to `stderr`, empty `stdout`, and exits `rc = 1`.
3. **Committed-Failure Dual-Stream Contract**:
   - On a committed failure (`STAGE1B_ELIGIBILITY_PASS == False` with `RUN_FAILED.json` published), the CLI writes `STAGE1B_DONE pass=False blind_published=False failure_code=<PUB_CODE>\n` to `stdout`, writes `STAGE1B_ERROR:<PUB_CODE>\n` (matching `<PUB_CODE>` identically!) to `stderr`, and exits `rc = 2`.
   - On a pre-commit refusal (`ERR_ROOT_REQUIRED`, `ERR_OUT_EXISTS`, `ERR_OUT_PATH_UNLOCKED`, `ERR_PRECHECK_REFUSED`, no output directory created), the CLI writes empty `stdout`, `STAGE1B_ERROR:<PUB_CODE>\n` to `stderr`, and exits `rc = 1`.
   - On success (`STAGE1B_ELIGIBILITY_PASS == True`), the CLI writes `STAGE1B_DONE pass=True blind_published=True blind_sha=<hex64>\n` to `stdout`, empty `stderr`, and exits `rc = 0`.
4. **Clarification to Errata v1.2 L38 (`_entity_poly` Duplicate Entity IDs)**:
   - A 3-row `_entity_poly` table against 2 input entities (`1->0, 1->1, 2->0`) fails at the row-count check (`ENTITY_COUNT_MISMATCH` → `ERR_PARSE_ERROR`); a 2-row `_entity_poly` table with duplicate entity ID (`1->0, 1->1`) fails at the uniqueness check (`ENTITY_BINDING_DUPLICATE` → `ERR_PARSE_ERROR`).
