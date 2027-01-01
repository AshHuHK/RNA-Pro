# Phase 7 Card #8 — Stage III (`Gate 0A`) Official Closure Report `V1.0` + `ERRATUM_V1` — Bound Clarification Note (`ERRATUM_V1_NOTE`)

> **STATUS**: Frozen, authoritative companion clarification note bound to:
> - `PHASE7_CARD8_STAGE3_GATE0A_OFFICIAL_REPORT_V1_0.md` (`25,059 B`, `0444 0:0`, SHA-256 `6dd850c98d5f20256084da816ed76c652c0a9bedddeb003b87728476be6207a9`), and
> - `PHASE7_CARD8_STAGE3_GATE0A_OFFICIAL_REPORT_V1_0_ERRATUM_V1.md` (`10,160 B`, `0444 0:0`, SHA-256 `61fa58d9a54a193489d5bc7cfa1c0b0a56e731b985b26d9f2a6abd81f59d8517`).
> **PRESERVATION RULE**: Both `V1.0` (`6dd850c9...`) and `ERRATUM_V1` (`61fa58d9...`) are preserved **100% untouched** (`0444 0:0`). This note MUST be read jointly with `V1.0` and `ERRATUM_V1`, and takes precedence **strictly** on the single parenthetical phrase in `ERRATUM_V1` Erratum 4 Item 3 (Line 43) noted independently by `Codex #1 §447` and `Codex #2 §277 CONVERGED`.
> **UNCHANGED VERDICT**: Stage III **Option A** closure (`Stage III Confirmatory Go/No-Go = STOP`, `confirmatory_real_data_promoted = False`, `downstream_status = UNEXECUTED`), preserved `V1.9` machine receipt verdict, offline capacity counterproofs, and all file hashes remain **100% unchanged**. Zero additional execution, zero `V1.10`, zero retries, zero manual adjudication, and zero GPU/model execution.

---

## Clarification 1 (`Codex #1 §447.2` & `Codex #2 §277 #3`) — Exact `operational_metadata` Differences Across the Three `V1.9` Offline UT Receipts (`ERRATUM_V1`, Line 43)

- **Superseded parenthetical phrase (`ERRATUM_V1` L43)**: `differing only in run timestamps/durations`
- **Authoritative replacement**:
  - **All three runs share the same canonical deterministic payload** (`37/37` tests passed; canonical `deterministic_payload` = `7,884 B`, SHA-256 `985e7da14e6ba83311ad855b58abf059b0e7c6160872aae15392c67c4c169418`), and all differences across the three full JSON receipt files are confined to `operational_metadata` (which does NOT record a separate `duration` field):
  - **The two `nobody` runs (`run1` vs. `run2`) differ only in `operational_metadata.utc`.**
  - **The `root` run (`run3`) differs from each `nobody` run in 8 `operational_metadata` fields**: besides `operational_metadata.utc`, it differs in `controller_env` identity, group membership, and role (`uid`, `euid`, `gid`, `egid`: `65534 -> 0`; `groups`: `[] -> [0]`; `role`: `unprivileged_nobody -> root_controller`), and **it alone exercised the full `u19` `root`/`0444` check** (`u19_full_root_0444_checked`: `false -> true`, set by effective UID in frozen `run_card8_gate0a_controller_v1_9.py` `L1832–1834` and passed to `require_root_0444_check` at `L1911, L1994`, with `deterministic_payload` and `operational_metadata` written separately at `L4775–4783`). Note also that sealed file ownership on disk (`0444 0:0`) is distinct from the runtime process UID of the test run.
  - All three full-file sizes (`8,710 / 8,710 / 8,690 B`) and 64-character SHA-256 digests listed in `ERRATUM_V1` Erratum 4 Item 3 remain exact and unchanged.
