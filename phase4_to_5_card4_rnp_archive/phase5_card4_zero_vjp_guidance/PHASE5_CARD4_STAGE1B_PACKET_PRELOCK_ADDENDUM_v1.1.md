# Phase 5 Card #4 Sub-Stage 1B Packet Pre-Lock Addendum v1.1 (Closing Codex #1 §176)

> **Citation & Precedence Rule**
> - Original `PHASE5_CARD4_STAGE1B_PACKET_PRELOCK_v1.md` (`5ac7a4e646183bb3cfebfa1001b8478b9a41a77eb5320ca52b5c7de34240913a`, `15,460 B`, `0444 0:0`) and superseded `v1` artifacts (`build_phase5_card4_stage1b_packets_v1.py` `2c414966...`, `stage1b_synth_audit_v1_nobody.json` `1d8535cf...`, `stage1b_synth_v1_external_timing.json` `71067318...`) remain strictly unmodified.
> - Wherever any clause conflicts or adds precision, **this Addendum `v1.1` governs**.
> - **Co-cited Codex #1 §176 counterexample & verification artifacts**:
>   - `p5_c4_replay176_s{1,2}.json` (`1d8535cfa9b34b3b7a34edc09af1bc4fd622a3223383a67b64a1e5770780bf93`, `10.137555 / 9.318483 s`)
>   - `p5_c4_extra176.py` (`a17117163b6d44f3dec0f5a08b10e7d7c0413ac70ea11e4117e9c8b9662eb418`) → `.{a,b}.txt` (`097d5491e894c8711769b78700d82b19ae74681ae71d23a6d8b4e94fe2778b30`)
>   - `p5_c4_cross176.py` (`8599a17104bc65e83829437e134592301676a623a7a529929bbd29c030403ea8`) → `.{a,b}.txt` (`5952ec5f23241cbe98754561620ac1a73dab8365d90562b6f260d41cb56397d2`)
> - **Authorization Scope**: Zero-data `nobody` synthetic & negative verification of `build_phase5_card4_stage1b_packets_v2.py` ONLY. Real `root` execution reading `9ZIF` (`6340cb0c...`) and `9N9C` (`d9f51416...`), GPU `1C`, `1D`, and `0C` remain **STRICTLY UNAUTHORIZED / BLOCKED**.

---

## 1. Sanitized Failure Artifact, Single Atomic Parent-Dir Commit & Exception Handling (Closing §176.2)

1. **Zero-Leakage Public Failure File (`RUN_FAILED.json`, `0444`)**:
   - Contains **ONLY** five fixed fields: `schema`, `STAGE1B_ELIGIBILITY_PASS: false`, `blind_deliverables_published: false`, `failure_code` (strictly drawn from a closed enum `ALLOWED_FAILURE_CODES`), and `script_sha256`.
   - **NEVER** includes raw exception text, file paths, target IDs, packet IDs, distances, denominators, residue indices, forbidden tokens, or `details` dictionaries.
   - `scan_blind_text_for_leakage` is executed **BEFORE publish** on ALL FOUR: `stage1b_opaque_packets_blind.json`, `BLIND_MANIFEST.json`, `RUN_FAILED.json`, AND the exact sanitized `stdout` summary line (with `stderr` emitting ONLY the fixed generic `failure_code` enum, zero raw exception strings!).
2. **Single Atomic Parent-Directory Commit & Fixed Non-Overwritable Output Path**:
   - Real output root is fixed to one unique non-overwritable directory (`.../phase5_card4_zero_vjp_guidance/stage1b_real_v1`). If `out_root` already exists (or `uid != 0` / `gid != 0`), fail closed immediately **BEFORE** opening any reference file or creating any directory (`OUT_EXISTS` / `REAL_MODE_REQUIRES_ROOT`).
   - All staging occurs inside a sibling private temp dir on the **same filesystem** (`0700`):
     - **On success**: assemble `stage1b_sealed_audit_v1/` (`0700`, files `0444`) and `stage1b_blind_packets_v1/` (`0755`, files `0444`), verify uid/gid, modes, exact file inventory, SHAs, blind allowlist schema, leakage scan, and stdout summary **BEFORE** commit, then perform **ONE single atomic `os.rename(stage_tmp, out_root)`** (setting `out_root` `0755` so `nobody` can traverse to `stage1b_blind_packets_v1/` while `stage1b_sealed_audit_v1/` remains `0700`).
     - **On ANY failure** (eligibility failure, parse/gemmi/numeric/I/O/schema/leakage error, caught by one unified outer `try ... except Exception` block): wipe all staged subdirs, write **ONLY** sanitized `0444 RUN_FAILED.json`, scan it for zero leakage, and commit the single-file directory via **ONE atomic `os.rename(stage_tmp, out_root)`**. Every exit path that touched `refs_asm1` re-verifies `refs_asm1` stays `0700 root:root` in `finally`.
3. **Strict Blind Schema & Explicit Opacity Scope (Clarifies `5ac7a4e6` L98–99)**:
   - `stage1b_opaque_packets_blind.json` exact top-level keys: `{"schema", "governing_documents", "script_sha256", "targets"}` (exact target key set validated, `opaque_packet_id` strictly matches `^<TARGET>_OP_0[1-8]$`, `prot_entity_idx`/`rna_entity_idx` match target entity layout, exact Python `int` non-bool indices within `[1, L]`, `5` distinct protein and `5` distinct RNA indices per packet).
   - `BLIND_MANIFEST.json` exact top-level keys: `{"schema", "script_sha256", "blind_packets_file", "blind_packets_size_bytes", "blind_packets_sha256", "zero_leakage_scan_passed", "n_targets", "n_opaque_packets_per_target"}`.
   - **Independent Opaque Ordering & Structural Inferability Disclosure**: In real mode (`--run_stage1b_real`), opaque ID assignment uses an independent per-run OS entropy shuffle (`os.urandom(32)` → `PCG64`, mapping & entropy digest recorded ONLY inside `0700` sealed audit so public code cannot invert slot order); synthetic tests pass an explicit synthetic shuffle seed for 2× byte-identical determinism. Even with independent opaque ordering, cross-packet endpoint overlap (e.g., `PermNull` sharing exact `{p}` and `{r}` sets with `Clean`, `Contam20` sharing `4/5` pairs with `Clean`) makes condition structure structurally inferable from blind endpoints alone; blind-side opacity is strictly **omission of condition labels, source chains, native distances, coordinates, and denominators**, NOT cryptographic indistinguishability.

---

## 2. Parser Order-Independence, Complete `scheme` / `asym` / Model-1 Gates & Sealed Audit Detail (Closing §176.3)

1. **Order-Independent Altloc Duplicate Rejection**: Track ALL seen `_altloc_rank(alt_raw)` values per `(entity_idx, label_asym_id, label_seq_id, label_atom_id)` across the entire file BEFORE picking the best rank. Any repeated rank on the same atom key (whether `'.', 'B', 'B'` OR `'B', 'B', '.'`) fails closed identically with `DUP_ATOM_CONFLICT`.
2. **Unique `label_asym_id -> entity_idx`, Strict Complete `_pdbx_poly_seq_scheme`, Strict Model 1**:
   - Each `label_asym_id` MUST belong to exactly ONE entity (`ASYM_ENTITY_COLLISION` if shared across entities).
   - If ANY `_pdbx_poly_seq_scheme` column (`asym_id`, `entity_id`, `seq_id`, `mon_id`) is present, ALL 4 MUST be present with equal non-empty lengths (`POLY_SCHEME_INCOMPLETE` otherwise). Every polymer chain present in `_atom_site` AND every expected copy count per entity MUST appear in `_pdbx_poly_seq_scheme` with matching `entity_id` and exact contiguous `seq_id == [1..L]` (`POLY_SCHEME_CHAIN_MISMATCH` if any chain is missing or extra).
   - `_atom_site.pdbx_PDB_model_num` MUST be explicitly present and non-empty (`MISSING_MODEL_COL` if absent; no silent default to `"1"`), and Model `"1"` MUST yield `>= 1` kept polymer heavy atom (`EMPTY_MODEL1` otherwise).
3. **Same-Copy Joint `C_build` Definition & Complete Sealed Root Audit (Supersedes `5ac7a4e6` L45–47)**:
   - Define `C_build` strictly by **same-copy joint satisfaction**: a unique `(p, r)` enters `C_build` iff there exists at least one equivalent copy pair `(pa, ra)` on which **BOTH** `min_heavy_dist(pa:p, ra:r) <= 5.0 Å` **AND** `centroid_dist(pa:p, ra:r) <= 12.0 Å` in FP64. Pairs satisfying `<= 5.0 Å` on one copy and `<= 12.0 Å` ONLY on a different copy (`cross_copy_union_only`) are explicitly counted & logged separately in the sealed audit and excluded from `C_build`.
   - Sealed root audit (`stage1b_sealed_packet_manifest.json`) stores: (a) complete `missing_residues` 1-based index lists per chain, AND (b) for every pair in `C_build` and every selected pair across all 4 conditions (`Clean`, `Contam20`, `PermNull`, `Mismatch_W`), full per-copy `prot_resolved`, `rna_resolved`, `min_heavy_A`, `centroid_A`, `le_5A_heavy`, `le_12A_centroid`, `joint_5A_and_12A`, `ge_30A_both`, plus separate counts `n_copies_heavy_le5`, `n_copies_centroid_le12`, and `n_copies_joint_5A_and_12A`.

---

## 3. Two-Pass Target-Wide Cross-Packet Exclusion (Closing §176.4)

1. **Exact Two-Pass Order Within Each Target** (eliminating `Mismatch_W(pkt_02) ∩ PermNull(pkt_01)`):
   - **Pass 1**:
     1. Construct `Clean(pkt_01)` then `Clean(pkt_02)` (pair-disjoint); let `ALL_CLEAN = set(Clean(pkt_01)) ∪ set(Clean(pkt_02))`.
     2. Construct `PermNull(pkt_01)` and `PermNull(pkt_02)` (canonical derangements, zero distance peeking); let `ALL_PERMNULL = set(PermNull(pkt_01)) ∪ set(PermNull(pkt_02))`.
     3. Construct `Contam20(pkt_01)` then `Contam20(pkt_02)` (fixed slot `4`), choosing each decoy from `D_decoy_30A \ (ALL_CLEAN ∪ ALL_PERMNULL ∪ used_contam_decoys)` with distinct `p/r` vs own `Clean[0..3]`; let `ALL_CONTAM20` be all pairs in `Contam20(pkt_01) ∪ Contam20(pkt_02)`.
   - **Pass 2**:
     4. Fix target-wide exclusion set `FORBID_MW = ALL_CLEAN ∪ ALL_PERMNULL ∪ ALL_CONTAM20`.
     5. Sequentially construct `Mismatch_W(pkt_01)` then `Mismatch_W(pkt_02)` from `D_decoy_30A \ (FORBID_MW ∪ prev_mw)`.
2. **Mandatory Cross-Packet Disjointness & Accidental-Hit Accounting**:
   - Hard-assert: `Mismatch_W(pkt_1) ∩ FORBID_MW == ∅`, `Mismatch_W(pkt_2) ∩ (FORBID_MW ∪ Mismatch_W(pkt_1)) == ∅`, `Contam20_decoy(pkt_1) != Contam20_decoy(pkt_2)`, and neither Contam20 decoy lies in `ALL_CLEAN ∪ ALL_PERMNULL`.
   - Faithfully record accidental `<= 5.0 Å` heavy and `<= 12.0 Å` centroid counts on BOTH `pkt_01` and `pkt_02` for `PermNull` (zero redraw) and assert `0` accidental native contacts on `Contam20` decoy slots and all `Mismatch_W` slots.
