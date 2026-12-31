# Phase 7 Card #8 — Stage III (`Gate 0A` Shared Real-Evidence Metadata-Only Registry, Stratification, & Exact Power Census) Execution Annex `v1.0` (`RC1` Draft for Dual-Codex Audit)

> **STATUS: DRAFT `RC1` (`0o644 0:0`) — PURE WRITTEN SPECIFICATION & OFFLINE SYNTHETIC-FIXTURE CODE REVIEW ONLY**
> **GOVERNING STAGE I PRE-LOCK**: `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` (`55,031 B | 0o444 0:0 | sha256 = 220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c`, body `52,637 B | a114b2c7...`)
> **GOVERNING STAGE II CLOSURE**: `PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md` (`0o444 0:0 | sha256 = 9b953ce896e428815c91a4cfb93429565ee39d13605be469bd3910bf647b0f88`; bilaterally `CONVERGED` `OFFICIAL_SEALED_PASS` by `Codex #1 §387` + `Codex #2 §225`, authorizing Stage III `Gate 0A` written design & offline synthetic-fixture code submission).
> **STRICT AUTHORIZATION BOUNDARY**: During this `RC1 / v1` audit, **ONLY `--mode offline_ut`** (kernel `seccomp-BPF EPERM` network denial, pure synthetic fixtures, zero real PDBs/sequences/maps/databases/GPU) is executed. **ZERO** live network queries, database lookups, real cohort screens, `Track 2B`, or downstream executions are authorized until a future frozen `Gate 0A` package receives explicit dual-Codex `CONVERGED` and live metadata-only execution authorization.

---

## 1. Bound Stage III Modules (Under `phase7_card8_sparse_loc_scattering/gate0a_real_evidence_census/`)

| Component | Filename | Role & Isolation Boundary |
|---|---|---|
| Stage I Pre-Lock | `../PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` | Frozen Stage I contract (`220ebe67...`, `0o444 0:0`) |
| Stage II Closure Report | `../PHASE7_CARD8_STAGE2_GATE0B_OFFICIAL_REPORT_V1_0.md` | Frozen Stage II `OFFICIAL_SEALED_PASS` closure (`9b953ce8...`, `0o444 0:0`) |
| Stage III Execution Annex | `PHASE7_CARD8_GATE0A_EXECUTION_ANNEX_V1_0_RC1.md` (to be frozen verbatim as `..._V1_0.md`) | Written specification locking exact metadata scope, anti-circularity rules, `[G_min, G_max]`, & power routing |
| Exact Rational Power Engine | `card8_gate0a_power_v1.py` | Pure-stdlib exact `int`/`Fraction`/`math.comb` sign-test power (`α=0.05`, `Δ*=+0.15`), exact `O(n²)` Bernstein polynomial + de Casteljau continuous interval certifier on `q ∈ [0.20, 0.50]` under BOTH complete-pair (`k=0`) and `5%` worst-case missingness stress (`k=ceil(0.05*G)`), plus diagnostic `q ∈ {0.15, 0.75, 1.00}` |
| Registry, `[G_min, G_max]`, & Routing Engine | `card8_gate0a_registry_v1.py` | Deterministic `4 × 4` Cartesian registry (`E2 ⊆ E1`, precedence `verified > unresolved > confirmed_ineligible > absent`, per-modality isolation), hard `Track 2B` & single-chain auto-pair rejections, exact component-decomposed `[G_min, G_max]` solver, separate `G_controlled` global-derangement solver, & deterministic `§5.3` routing |
| Metadata Census & Firewall Engine | `card8_gate0a_census_v1.py` | Strict Clash proxy (`http://127.0.0.1:7890`) & 5-host HTTPS metadata allowlist, raw-data extension/host blocker (zero `.cif/.pdb/.map/.mrc/.dat`), biological/taxonomy/exact-BA1-token (`<=1024`) filter, method stratification (`X-ray`, `Cryo-EM`, `NMR`), entity-level `R1–R4` protein de-exposure graph (zero whole-PDB percolation), conservative automated metadata linking (NEVER self-verifies!), & audited adjudication manifest merger |
| Trusted Outer Controller & Offline UT | `run_card8_gate0a_controller_v1.py` | Pure-stdlib bootstrap (`PROTENIX_PY`, `-I -B`, `CUDA=""`, single-thread, `HF_HUB_OFFLINE=1`); kernel `seccomp-BPF EPERM` in `--mode offline_ut`; pre-consumption immutable append-only ledger (`LIVE_GATE0A_START_LOCK / TERMINAL_STATE / FAILURE_RECEIPT`) for future live mode; 16 synthetic-fixture self-tests (`u1..u16`) |

---

## 2. Common Real-Cohort Eligibility Frame & Queried Metadata Scope (`Pre-Lock v1.0 §5.1`)

- **Queried Window & Scope Discipline**: `release_date ∈ [2025-07-01, snapshot_date_iso]` (fixed UTC ISO date committed in live manifest before start). All counts, `N_verified_entries`, `G_verified`, `[G_min, G_max]`, and `G_controlled` apply strictly to the queried window and queried metadata databases (`RCSB_PDB`, `SASBDB`, `BMRB`, `EuropePMC`, plus optional audited adjudication manifest). Missing or unretrieved records **NEVER** count as zero.
- **Metadata-Only Network Firewall (Live Mode ONLY; Blocked by `seccomp-BPF EPERM` in `offline_ut`)**:
  - Mandatory Clash proxy `http://127.0.0.1:7890` across all 6 case variants (`http_proxy`, `HTTP_PROXY`, `https_proxy`, `HTTPS_PROXY`, `no_proxy`, `NO_PROXY`, `NO_PROXY ⊆ {localhost, 127.0.0.1, ::1}`), TLS verified, no HTTP redirects, `HTTP 200` + `application/json`, bounded `<= 64 MiB`, strict transient retry whitelist `{429, 500, 502, 503, 504}` + timeouts (max 3 attempts, Clash TCP verified before every retry).
  - **Exact 5 Allowlisted Metadata Hosts**: `search.rcsb.org`, `data.rcsb.org`, `www.sasbdb.org`, `api.bmrb.io`, `www.ebi.ac.uk`. Any other host (`files.rcsb.org`, `ftp.*`, etc.) or any raw-data file extension (`.cif`, `.pdb`, `.bcif`, `.map`, `.mrc`, `.ccp4`, `.dat`, `.pt`, `.npz`, `.a3m`, `.sto`, `.fasta`) raises immediate `Gate0ATransportError`.
- **Biological, Taxonomy, & Exact Protenix BA1 Token Filter**:
  - Experimental method strictly normalized to **`X-ray`** (`X-RAY DIFFRACTION`), **`Cryo-EM`** (`ELECTRON MICROSCOPY`), or **`NMR`** (`SOLUTION NMR`, `SOLID-STATE NMR`); hybrid/multi-method or unknown methods excluded explicitly;
  - Polymer composition in BA1 (`assembly_id == "1"`): `>= 1` `polypeptide(L)` AND `>= 1` `polyribonucleotide`; **ZERO** `polydeoxyribonucleotide`, **ZERO** `DNA/RNA hybrid`, **ZERO** `polypeptide(D)`, **ZERO** other polymer types;
  - Taxonomy: every polymer entity requires valid positive integer NCBI taxid(s) present in pinned `nodes.dmp` (`8730c688...`) with **ZERO** viral ancestry (`taxid 10239`); missing/unknown taxid -> `EXCLUDED_UNKNOWN_TAXONOMY`;
  - Exact BA1 token count: computes exact BA1 polymer copies using `pdbx_struct_assembly_gen` (`asym_id_list` × parsed `oper_expression`, handling crystallographic symmetry copies such as `1-4` or `(1-2)(3,4)` without undercounting) and sums `ba1_copies × token_len(entity)` across ALL polymer copies (standard 20 AA / 4 RNA = 1 token per residue; non-standard parenthesized CCD monomers split into exact heavy-atom tokens from pinned Protenix CCD dictionary; unresolved modified monomers or unparseable `oper_expression` excluded rather than approximated); requires **`total_ba1_tokens <= 1024`**.
- **Operational Protein De-Exposure (`R1–R4`) & Separate RNA Homology Audit**:
  - Uses entity-level protein homology graph (`mmseqs` `d6d1bf1b...`, `>=30%` seqid, `>=50%` coverage) against pinned historical panel `H` (`80` canonical historical TFG RNP entries from prior cards, with Card #7B `9U47` metadata-only encounter disclosed separately) to avoid whole-PDB percolation (`UFAM_0001`):
    - **`R1`**: 1-hop entity homology to `H_prot`;
    - **`R2`**: `S(H) ∪ S(P(S(H)))` (entity-level 2-hop, matching Card #7B Pre-Lock v2.0);
    - **`R3`**: full entity-level protein connected component touching `H_prot` (without jumping across unrelated co-complex chains);
    - **`R4`**: `R3` union entries sharing any significant `Rfam 14.9` RNA hit (`cmscan` `e66dfff1...`, `Rfam 14.9` ledger `3d288954...`, `E <= 1e-5`) with `H` (`<10 nt` short RNAs explicitly tracked as unscreened).
  - Conflict family graph (`1` conflict family = `1` vote): confirmed conflict edges connect in-frame entries sharing homologous protein entities, shared `Rfam 14.9` RNA families, or same-complex multi-conformer/NMR-ensemble identity; unresolved conflict edges capture unresolved source-cluster or unscreened-short-RNA overlaps (evaluating both merge and split states!).

---

## 3. Nested Evidence Tiers (`E1 / E2 / E3`), `4 × 4` Cartesian Registry, & Anti-Circularity Rules (`§5.1`)

- **Hard Guardrails**:
  - **`Track 2B` Permanently Barred**: Any record with `evidence_origin ∈ {track_2b, reference_derived, simulated, synthetic_projection}` raises immediate `ERR_TRACK_2B_FORBIDDEN_IN_GATE0A`.
  - **Separate Single-Chain Marks Never Auto-Pair**: Any localization record marked `is_separate_single_chain_marks_only = true` claiming pairwise distance or `verified` raises immediate `ERR_SINGLE_CHAIN_AUTO_PAIR_FORBIDDEN` (otherwise classified `E3_confirmed_ineligible`).
  - **Automated Metadata Queries NEVER Self-Verify**: Automated API links (`adjudication_mode == "automated_metadata_only"`) can prove:
    1. **`absent`** (no candidate record found in queried databases),
    2. **`E3_confirmed_ineligible`** (NMR entry directly cross-linked to its own BMRB deposition -> `FORWARD_CIRCULAR_NMR_DEPOSITION`, or explicitly confirmed construct/state/correspondence failure), OR
    3. **`E3_unverified` (`unresolved`)** (all other candidate SASBDB — including same-publication overlaps, flagged via `same_deposition_citation_overlap=True` for audited review rather than falsely excluding valid independent SAXS validation of crystal structures — BMRB, or Europe PMC XL-MS/UV-XL/eCLIP/RBDmap/mutagenesis/NMR-CSP/SAXS/SANS mentions).
  - **`E1_verified` & `E2_scat_verified`** require an explicit schema-validated, SHA-256-pinned **Audited Adjudication Manifest** (`phase7_card8_gate0a_adjudication_manifest_v1`) attesting `forward_circular == false`, `reverse_circular == false`, `same_construct_verified == true`, `same_state_verified == true`, `correspondence_verified == true`, and (for scattering) `auditable_continuous_q_block == true`.
- **Deterministic Precedence & Mutually Exclusive `4 × 4` Matrix**:
  - Per modality independently (`localization` vs. `scattering`), multiple records resolve by strict precedence **`verified > unresolved (retaining E3_unverified tag) > confirmed_ineligible (retaining E3_confirmed_ineligible tag) > absent`**.
  - Every in-frame entry lands in **EXACTLY ONE** cell of `{E1_verified, E1_unresolved, E1_confirmed_ineligible, E1_absent} × {E2_scat_verified, E2_scat_unresolved, E2_scat_confirmed_ineligible, E2_scat_absent}` (sum of all 16 cells `== n_in_frame_entries`, zero double counting).
  - Strict nesting **`E2 ⊆ E1`**: an entry is `E2 = VERIFIED` iff `(E1_verified, E2_scat_verified)`; `E2 = UNRESOLVED` iff both modalities are in `{verified, unresolved}` and not both verified; otherwise `E2 = INELIGIBLE` (preserving `E1-only` qualification whenever `E1` is verified and scattering is not).

---

## 4. Four Separate Denominators, Exact `[G_min, G_max]`, & Exact Integer Power Routing (`§5.2–5.3`)

- **Four Separate Denominators (Reported Independently for `E1 [2A]` and `E2 [#8]`, Overall + Method-Stratified + `R1–R4`-Stratified)**:
  1. **`N_verified_entries`**: exact count of verified paired entries (`== 0` reported directly);
  2. **`G_verified`**: exact count of enrolled conflict families among verified entries under confirmed conflict edges (`== 0` reported directly);
  3. **`[G_min, G_max]`**: exact compatible-scenario enrolled-family extrema computed by decomposing the union graph (`confirmed ∪ unresolved` edges) into independent connected components and enumerating all consistent `(eligibility, unresolved_edge)` assignments per component (exact up to `2^14 = 16,384` states per component; falling back strictly to explicitly labeled `CONSERVATIVE_OUTER_BOUND` only if a single component exceeds the cap — **NEVER** approximating `G_max` as `G_verified + n_unresolved_rows`!). Whenever `N_verified_entries >= 1`, exact `G_min >= 1`.
  4. **`G_controlled` (`G_controlled_verified`, `[G_controlled_min, G_controlled_max]`)**: separate global cross-family derangement feasibility check (complete derangement over `F` legally controllable families exists iff `F >= 2` and `2 · max_cluster_size <= F`; else global derangement is `UNIDENTIFIED` and `G_controlled = 0` **without collapsing enrolled `G_verified` or exact enrolled `G_min` to `0`**).
- **Exact Unrounded Sign-Test Power & Deterministic Routing (`card8_gate0a_power_v1.py`)**:
  - Positive-directional rejection event `m >= 6, w > m − w, 40 · Σ_{j=0..m-w} C(m, j) <= 2^m`, `Δ* = +3/20`, target **`>= 4/5` (`80%`)** across the ENTIRE continuous planning interval `q ∈ [1/5, 1/2]` proved rigorously via exact rational `O(n²)` Bernstein polynomial expansion + de Casteljau subdivision under **BOTH**:
    1. Complete-pair model (`k = 0`: exact threshold `G = 183`, lower bound **`80.0025197645%`**; `G = 182` fails at `79.7596407450%`), AND
    2. `5%` all-unknown-pair (`??`) worst-case missingness stress (`k = ceil(0.05 * G)`: at `G = 183, k = 10` power is **`31.98123%`**; first passing integer is **`G = 480, k = 24`** with exact Bernstein lower bound **`80.0671442563%`**, while **`G = 481, k = 25`** drops back below `80%` — demonstrating non-monotonicity and why **EVERY `G ∈ [G_min, G_max]` is evaluated directly**!).
  - Diagnostic outer points `q ∈ {0.15, 0.75, 1.00}` are reported strictly as diagnostics (never gating).
  - **Deterministic Routing Rules**:
    - `G_max == 0` -> **`EMPTY_REAL_ESTIMAND`**;
    - `G_min < 6` -> **`STOP_CONFIRMATORY_G_LT_6_*`**;
    - Every `G ∈ [G_min, G_max]` passes BOTH complete-pair and `5%` missingness stress (`>= 80%` unrounded on continuous `q ∈ [0.20, 0.50]`) AND all compatible scenarios have legal global controllability (`G_controlled_min >= 6`) -> **`ELIGIBLE_FOR_SEPARATE_CONFIRMATORY_PRELOCK_APPLICATION`** (zero automatic execution permission!);
    - Otherwise -> **`STOP_CONFIRMATORY_*`** (downstream permanently `UNEXECUTED`; finite-cohort descriptive/mechanistic only under separate pre-lock; outputs exact `bounded_unresolved_adjudication_worklist` for any `E3_unverified` entries).
  - **Note on Live Execution Gap (`RC1`)**: In `RC1 / v1`, the pre-consumption validation & immutable append-only ledger engine (`verify_live_preconditions_and_acquire_lock` + `_execute_live_with_terminal_ledger`) is implemented and exhaustively unit-tested in `u14`, while the live CLI entrypoint `--mode live_metadata_only` fails closed **before touching any lock file** (`ERR_LIVE_GATE0A_RC1_LOCKED_PENDING_DUAL_CODEX_LIVE_AUTHORIZATION`) so `RC1` can never consume a live lock directory until dual-Codex approves the schema, statistical logic, and exact live query specification (`snapshot_date_iso`, `mmseqs`/`cmscan` live runners) in the subsequent live-authorization round!
