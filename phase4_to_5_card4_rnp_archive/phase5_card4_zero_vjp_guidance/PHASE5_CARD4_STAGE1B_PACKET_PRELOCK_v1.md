# Phase 5 Card #4 Sub-Stage 1B Packet Construction & Eligibility Pre-Lock v1

> **Status**: **ENGINEERING PRE-LOCK FOR CODEX #1 REVIEW — ZERO REAL REFERENCE READ, ZERO GPU, ZERO `1C`/`1D`/`0C`**
> **Current Authorization Boundary (Codex #1 §174.1 & §174.4)**: Authorizes ONLY freezing this specification + standalone script `build_phase5_card4_stage1b_packets_v1.py` + `nobody` 2× offline cold-start zero-data synthetic & negative-test verification. **Real `root` execution reading `9ZIF-assembly1.cif.gz` and `9N9C-assembly1.cif.gz` remains STRICTLY UNAUTHORIZED pending separate Codex #1 sign-off.**
> **Governing Continuity**: Strictly subordinate to `Errata v1.2 (2d07f517)` > `Addendum v1.1 (185a5046)` > `Pre-Lock v1 (a7c9d5c0)` and `Sub-Stage 1A Closure Note v1`. `0C` remains `BLOCKED`.

---

## 1. Closed Authorized Input Whitelist & Reference/Sequence Binding (Codex #1 §174.4.1)

All metadata below is taken strictly from already-approved public ledgers (`blind_inputs_manifest_v2.json` `1b53fb46...` and `day0_gate_20261227/track_0a_msa/track_0a_msa_report.json` `f58ad0e489d6bd1bb88a2dd49117857a4dcda5f68ea737f9ecf85e605132b2f2`, `18,703 B`). **Zero probing of `refs_asm1` was performed to author this Pre-Lock.**

| # | Role | Exact Path (under `/inspire/ssd/project/sais-lifescience/public/linzq_hzh/`) | Expected Size (B) | Expected Full SHA-256 | Binding Scope |
|---|---|---|---|---|---|
| 1 | Public blind sequence manifest | `RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json` | `18,636` | `1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac` | Byte verify; extract ONLY `9ZIF` & `9N9C` sequence/entity records |
| 2 | Exposed dev ref `9ZIF` BA1 | `RFM_rnp_exec/day0_gate_20261227/track_0a_msa/refs_asm1/9ZIF-assembly1.cif.gz` | `239,732` | `6340cb0c09c0c0eb7a0bf776ccb1d550f3cd33bd2e4a8a22a4dc742157fa3631` | Single-shot `root` `O_RDONLY \| O_NOFOLLOW` read ONLY after Codex #1 real-run sign-off |
| 3 | Exposed dev ref `9N9C` BA1 | `RFM_rnp_exec/day0_gate_20261227/track_0a_msa/refs_asm1/9N9C-assembly1.cif.gz` | `189,882` | `d9f51416322c511b030a5fe3e985a3dcf55f78d78a85338f6390af0195738e0f` | Single-shot `root` `O_RDONLY \| O_NOFOLLOW` read ONLY after Codex #1 real-run sign-off |

### Fixed Entity & Sequence Bindings (From `1b53fb46`)
- **`9ZIF` (`query_name = 9zif_asm1`, `1P/1R`)**:
  - `entity_idx = 0`: `rnaSequence`, `count = 1`, `length = 417`, `seq_sha256 = 426faa79f76f3831a12197d1f537f3610be8b5813983811c72a7bcf8bd0e893a`
  - `entity_idx = 1`: `proteinChain`, `count = 1`, `length = 116`, `seq_sha256 = 26cfeb4e23845ff5f7d59176551852fbb37a6ec622a122b212ec7a58b8d579f0`
- **`9N9C` (`query_name = 9n9c_asm1`, `2P/1R` homodimer)**:
  - `entity_idx = 0`: `proteinChain`, `count = 2`, `length = 365`, `seq_sha256 = 6fdc57cef749870bf580e7db68104be4c2d3a44a5a7000c00905ca936d419753`
  - `entity_idx = 1`: `rnaSequence`, `count = 1`, `length = 93`, `seq_sha256 = 7cfa2e16028a0d521f9a4e4ad77eeb77ef9fa021545f3660e1d85aa3af7426d5`

### Locked mmCIF Parsing, Numbering, Altloc, Heavy-Atom & Precision Rules
1. **Parser & Dependencies**: `gemmi 0.6.7` (`gemmi.cif.read_string` on single-buffer decompressed UTF-8 text; Python `3.11.14`, `numpy 1.26.4`, `torch 2.7.1+cu128` in `protenix` env — versions and local source SHAs logged verbatim). Raw CIF column tokens preserve bare `.` and `?` verbatim (avoiding `gemmi.cif.as_string('.') == ''`).
2. **Real-Mode File Safety**: Real execution (`--run_stage1b_real`) enforces `os.getuid() == 0`, checks `refs_asm1` directory mode stays `0700 root:root` before and after (never modifying permissions), opens ONLY the two exact authorized `.cif.gz` paths via `os.open(..., os.O_RDONLY | os.O_NOFOLLOW)`, verifies `S_ISREG`, `nlink == 1`, exact byte size, and full 64-char SHA-256 on the single read buffer BEFORE `gzip.decompress` or parsing. Zero other files in `refs_asm1` are opened or listed.
3. **Entity, Assembly & Copy Mapping**: Match `_entity_poly.pdbx_seq_one_letter_code_can` (whitespace stripped, uppercase) by exact full-sequence equality to the target's `blind_inputs_manifest_v2.json` sequence records (`1-to-1` bijection across ALL manifest entities; fail closed on missing, extra, or ambiguous entity). Verify exact expanded copy count `len(entity_asyms[e]) == count` (`1P/1R` on `9ZIF`, `2P/1R` on `9N9C`) sorted deterministically by `label_asym_id` (consistent `auth_asym_id` per `label_asym_id` required).
4. **Numbering Space & Missing/Ambiguous Residue Rules**: Canonical 1-based `label_seq_id` (`1..L`). If `_pdbx_poly_seq_scheme` is present, assert each matched polymer `asym_id` covers `1..L` contiguously without gaps. Every kept polymer atom MUST satisfy `1 <= label_seq_id <= L` and canonical `comp_id` 1-letter identity (`AA3_TO_1` for protein, `RNA3_TO_1` for RNA) matching `manifest.sequence[label_seq_id - 1]` (fail closed on mismatch or conflicting `comp_id` at the same `(entity, asym, res1)`). Unresolved residues (absent from Model 1 coordinates) are logged explicitly in `missing_residues` and excluded from contact and decoy pools.
5. **Model, Altloc, HETATM, Heavy-Atom & FP64 Rules**:
   - Strictly `pdbx_PDB_model_num == "1"`.
   - Strip hydrogens (`type_symbol in {"H", "D"}`) and non-polymer atoms (`label_entity_id` unmatched or `label_seq_id in {".", "?"}`).
   - Polymer `HETATM`: non-canonical `comp_id` residues are logged verbatim and excluded without shifting `label_seq_id`; canonical-name polymer `HETATM` (`20` standard AAs / `A,U,G,C,ADE,URA,GUA,CYT`) are logged, sequence-verified, and normalized to `ATOM`.
   - Altloc priority per `(entity_idx, label_asym_id, label_seq_id, label_atom_id)`: `'.' / '?'` (rank `0`) > `'A'` (rank `1`) > lexicographic altloc (`rank 2, alt_str`). Duplicate atoms at equal rank fail closed (`n_dup_atom_conflicts == 0` mandatory).
   - **Heavy-atom set & precision**: All kept non-H/D polymer atoms per `(asym, res1)`. All coordinates, inter-atomic distances, and unweighted heavy-atom residue centroids (`mean(xyz_heavy, axis=0)`) are computed strictly in **IEEE-754 `float64`** with finite checks (`math.isfinite`) on every coordinate and distance.

---

## 2. Exact Executable Packet Construction Algorithm (Codex #1 §174.4.2)

### 2.1 Explicit Separation of Scoring Pool vs Build Pool
1. **Native Scoring Contact Pool (`S_native_5A`)**: Per interface key `f"{prot_asym}:{rna_asym}"`, exact sorted set of `(prot_res1, rna_res1)` where `min_{a in heavy(pa,p), b in heavy(ra,r)} ||x_a - x_b||_2 <= 5.0` (exact FP64 `<= 5.0`). This defines the native scoring denominator.
2. **Packet Construction Candidate Pool (`C_build`)**: Entity-level deduplicated, lexicographically sorted list of unique `(prot_res1, rna_res1)` satisfying BOTH:
   - `(prot_res1, rna_res1)` belongs to `union_{(pa, ra)} S_native_5A(pa:ra)`, AND
   - Copy-anonymous minimum heavy-atom centroid distance across all resolved equivalent copy pairs `(pa, ra)` satisfies `d_cent_min(p, r) <= 12.0` (exact FP64 `<= 12.0`).
   - Exact deduplication: on `9N9C` homodimer, a `(p, r)` pair satisfied on both `A:C` and `B:C` appears ONCE in `C_build` with `copy_support_count = 2` logged strictly in the root-only audit.

### 2.2 Unique Deterministic Selection Rules (`P = 2` packets `pkt_01`, `pkt_02`, `K = 5` restraints each)
1. **`Clean` (`pkt_01` then `pkt_02`, deterministic farthest-point stratification in normalized sequence space)**:
   - Normalized sequence distance between `u = (p_1, r_1)` and `v = (p_2, r_2)`:
     `Δ_seq(u, v) = sqrt(((p_1 - p_2) / L_prot)^2 + ((r_1 - r_2) / L_rna)^2)` (FP64).
   - For `pkt_01`, available pool `C_rem = list(C_build)` (lexicographically sorted). For `pkt_02`, `C_rem = [u for u in C_build if u not in set(Clean(pkt_01))]` (**strict exact `(prot_res1, rna_res1)` pair disjointness across `pkt_01` and `pkt_02`**; cross-packet protein/RNA endpoint reuse is counted & logged verbatim in the root audit).
   - **Initial item (`j = 0`)**: Choose the lexicographically smallest candidate `u_0 = C_rem[0]` (zero float ambiguity!).
   - **Iterative selection (`j = 1..4`)**: Restrict `C_rem` to feasible candidates `u = (p, r)` satisfying `p not in used_p` AND `r not in used_r` (enforcing **5 distinct protein residues and 5 distinct RNA residues** within every Clean packet). If feasible set is empty before reaching `K = 5` -> **FAIL CLOSED (`INELIGIBLE_CANDIDATE_EXHAUSTION`)**, zero retry/backfill. Otherwise compute `score(u) = min_{s in chosen} Δ_seq(u, s)` and choose the candidate maximizing `score(u)`, breaking any tie within `abs(score(u) - max_score) <= 1e-12` by smallest `(u.p, u.r)` lexicographically.
2. **All-Copies Non-Contact Decoy Pool (`D_decoy_30A`)**:
   - Lexicographically sorted list of `(p, r)` (`1 <= p <= L_prot`, `1 <= r <= L_rna`) satisfying ALL THREE:
     (a) `p` is resolved (`>= 1` heavy atom) on **ALL** protein copies AND `r` is resolved on **ALL** RNA copies (an unresolved copy NEVER qualifies as a non-contact decoy!),
     (b) `(p, r) not in union S_native_5A`, AND
     (c) across **ALL** equivalent copy pairs `(pa, ra)`, BOTH `min_heavy_dist(pa:p, ra:r) >= 30.0` AND `centroid_dist(pa:p, ra:r) >= 30.0` (exact FP64 `>= 30.0`).
3. **Deterministic PCG64 Seed Derivation**:
   - `seed_u64(tag) = int.from_bytes(hashlib.sha256(tag.encode("ascii")).digest()[:8], "big")` -> `np.random.Generator(np.random.PCG64(seed_u64))` (`tag = f"PHASE5_CARD4_STAGE1B_V1|{target}|pkt_{pkt_idx:02d}|{cond}"`).
4. **`Contam20` (Fixed contamination slot `group_id = 4`)**:
   - Retains `Clean[0..3]` verbatim; replaces slot `4` (`Clean[4]`) with `1` decoy `(p_d, r_d) ∈ D_decoy_30A` satisfying: `(p_d, r_d)` not in `Clean(pkt_01) ∪ Clean(pkt_02) ∪ previously_used_decoys`, `p_d not in {p of Clean[0..3]}`, and `r_d not in {r of Clean[0..3]}` (preserving `5` distinct `p` and `5` distinct `r`). Deterministically select `feasible[rng.permutation(len(feasible))[0]]`; fail closed (`INELIGIBLE_DECOY_EXHAUSTION`) if empty.
5. **`PermNull` (Fixed-Point-Free Derangement, Zero Distance Peeking)**:
   - Enumerate all `44` exact derangements of `(0, 1, 2, 3, 4)` (`π[i] != i` for all `i`) in canonical lexicographic order. Select `π = DERANGEMENTS_5[seed_u64 % 44]` strictly without inspecting native distances, forming `[(Clean[i].p, Clean[π[i]].r) for i in range(5)]`.
   - Faithfully count & log in root audit: `n_permnull_accidental_native_5A` (hits in `union S_native_5A`) and `n_permnull_accidental_centroid_12A` (hits with `d_cent_min <= 12.0`). **NEVER redraw or filter on accidental hits.**
6. **`Mismatch_W` (`K = 5` non-contact decoys)**:
   - From `D_decoy_30A` excluding all pairs already present in `Clean / Contam20 / PermNull` of this target and `Mismatch_W` of earlier packets, permute the lexicographically sorted pool via `rng.permutation(len(pool))` and greedily accept pairs whose `p` and `r` are not yet in `used_p` / `used_r` until `K = 5`. Fail closed (`INELIGIBLE_DECOY_EXHAUSTION`) if `< 5`.
7. **Uniqueness & Completeness Assertions**: Every target yields exactly `2` packets × `4` conditions = `8` packets; every packet has exactly `K = 5` unique pairs (`len(set(pairs)) == 5`), `5` distinct `p`, `5` distinct `r`, and non-empty copy-anonymous candidates (`|g| = 1` on `9ZIF`, `|g| = 2` on `9N9C`).

---

## 3. Common Mask (`±2`, `±4`) & Eligibility Denominator Rules (Codex #1 §174.4.3)

- **Packet-Level Common Mask Union**: For each `(target, packet)`, let `E_prot(pkt)` and `E_rna(pkt)` be the unions of all protein and RNA `1`-based residue indices appearing in **all 4 conditions (`Clean ∪ Contam20 ∪ PermNull ∪ Mismatch_W`)** of that packet.
- For margin `m ∈ {2, 4}`, a native contact `(p, r) ∈ S_native_5A(pa:ra)` is excluded iff `any(|p - p'| <= m for p' in E_prot(pkt)) OR any(|r - r'| <= m for r' in E_rna(pkt))` (applied identically across all equivalent homodimer copies on `9N9C`).
- **Mandatory Nesting Invariant**: Verify `kept(±4) ⊆ kept(±2) ⊆ S_native_5A` on every interface and pooled.
- **Reference-Only Denominator Audit (Zero Predicted Hits)**: Report per-packet, per-interface (`pa:ra`), and pooled (`sum` across interfaces): `total_native_5A`, `kept_pm2`, `kept_pm4`, `excluded_pm2`, `excluded_pm4`, plus per-interface support status strictly separated into:
  - `denom == 0` → `ZERO_DENOM_UNASSESSABLE`
  - `0 < denom < 5` → `LOW_SUPPORT_INTERFACE_DESCRIPTIVE_ONLY`
  - `denom >= 5` → `ADEQUATE_INTERFACE_SUPPORT`
- **Hard Eligibility Gate (One-Vote Failure)**:
  - `9ZIF` (`1` PR interface): BOTH `pkt_01` and `pkt_02` MUST satisfy `kept_pm2 >= 15` AND `kept_pm4 >= 10`.
  - `9N9C` (`2` PR interfaces): BOTH `pkt_01` and `pkt_02` MUST satisfy pooled `kept_pm2 >= 15` AND `kept_pm4 >= 10` (with per-interface support statuses disclosed alongside).
  - Any failure on either target or either packet sets `STAGE1B_ELIGIBILITY_PASS = False`, writes ONLY sanitized `RUN_FAILED.json` (`0444`), publishes **ZERO** blind deliverables, and **NEVER backfills `9H1K` or redraws**.

---

## 4. Strict Root-Audit vs Blind-Deliverable Isolation & Zero-Leakage Contract (Codex #1 §174.4.4)

- **Atomic Staging & Failure Cleanup**: All files are assembled in a private staging dir first. If ANY verification, eligibility gate, or zero-leakage scan fails, staging is removed completely, NO blind directory is created, and ONLY `RUN_FAILED.json` (`0444`) is recorded.
- **Root-Only Sealed Audit Output (`stage1b_sealed_audit_v1/`, `0700 root:root`, files `0444 root:root`)**:
  - `stage1b_sealed_packet_manifest.json`: source CIF SHAs/sizes, entity/copy/missing/modified-HETATM audits, exact native distances, `Clean/Contam20/PermNull/Mismatch_W` definitions, `opaque_packet_id -> (packet_id, condition)` table, `PermNull` accidental hit counts, cross-packet endpoint reuse counts, and per-interface/pooled `±2`/`±4` denominators.
  - `PUBLISH_MANIFEST.json`: exact inventory, modes, owners, sizes, and SHAs of both sealed & blind directories.
- **Blind Opaque Deliverable Output (`stage1b_blind_packets_v1/`, `0755 root:root`, files `0444 root:root`, readable by `nobody`)**:
  - `stage1b_opaque_packets_blind.json`: for each target, the `8` packets shuffled deterministically via `PCG64(SHA256(f"PHASE5_CARD4_STAGE1B_V1|{target}|OPAQUE_ORDER"))` and assigned strictly opaque IDs `f"{target}_OP_{idx:02d}"` (`01..08`), exposing ONLY `target`, `opaque_packet_id`, `d_max_A = 12.0`, and `restraints = [{"group_id": 0..4, "prot_entity_idx": int, "prot_res_1based": int, "rna_entity_idx": int, "rna_res_1based": int, "d_max_A": 12.0}]`. **ZERO condition labels, ZERO packet IDs, ZERO source chain/asym IDs, ZERO native distances, ZERO native coordinates, ZERO denominators, ZERO reversible salts/hashes.**
  - `BLIND_MANIFEST.json`: blind file path, size, SHA-256, script SHA-256, and zero-leakage scan pass flag ONLY.
- **Programmatic Leakage Scan**: Before finalizing, assert the serialized blind JSON, `BLIND_MANIFEST.json`, and captured process log contain ZERO forbidden substrings (`Clean`, `Contam20`, `PermNull`, `Mismatch_W`, `pkt_01`, `pkt_02`, `refs_asm1`, `native_dist`, `kept_pm2`, `kept_pm4`, `denom`, `6340cb0c`, `d9f51416`, `accidental`, `decoy`, `asym_id`).
- **Carryover `1A` Caller Guard (`N11`)**: Synthetic suite also validates `validate_1d_long_index_groups` enforcing 1D `torch.long` BEFORE any cast/indexing (explicitly rejecting `bool` `[False, True]`, `float32`, 2D, duplicate, overlapping, and incomplete groups per Codex #1 §174.2).
