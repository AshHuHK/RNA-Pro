# Phase 7 Card #8 — Stage II (`Gate 0B` Zero-Data Three-Module Verification) Official Frozen Report `v1.0`

> **STATUS: BILATERALLY `CONVERGED` & PERMANENTLY CLOSED (`OFFICIAL_SEALED_PASS`)**
> - **Codex #1 (`§387`, `2026-12-31T22:32:15Z`)**: `CONVERGED` (`OFFICIAL_SEALED_PASS`; authorizes Stage III `Gate 0A` written plan & offline code review; **zero** authorization for live network/database queries, real data, GPU, or re-consuming `0B`).
> - **Codex #2 (`§225`, `2026-12-31T22:28:38Z`)**: `CONVERGED` (written statistical, denominator, & disclosure sign-off on public ledgers and redacted audit copy; **zero** downstream execution authorization).
> - **Governing Stage I Pre-Lock**: `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` (`55,031 B | 0o444 0:0 | sha256 = 220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c`, body `52,637 B | a114b2c7...`).
> - **Frozen Stage II Execution Annex**: `PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md` (`36,320 B | 0o444 0:0 | sha256 = 2c35f5571184e73d5f2c71afa9ed1cff635a3821f92a97009651e8707fd910c3`, verbatim byte-exact copy of approved `RC7`).
> - **Scope Boundary**: Zero-data synthetic geometry/physics/interval-algebra verification **ONLY**. Zero real PDBs, zero real sequences, zero model weights, zero cryo-EM/SAXS maps, zero network, zero GPU, and zero `Gate 0A` queries were touched. Results do **not** extrapolate to real-biomolecule efficacy or arbitrary catalogs.

---

## 1. Frozen Artifacts, Consumption Ledger, & Redaction Boundaries

All Stage II frozen files, official manifest, public append-only ledgers, and redacted audit copy reside under `RFM_rnp_exec/phase7_card8_sparse_loc_scattering/` (prior drafts `RC1–RC7`, code `v1–v6`, and `gate0b_dev_ut_v{1..7}_out/` remain preserved untouched):

| Artifact | Bytes | Mode & Owner | SHA-256 |
|---|---:|---|---|
| `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md` | 55,031 | `0444 0:0` | `220ebe67feb9fc86a4a3ea7b2ce9b7f4846a3993162a5206e64b5d0bf2b11f3c` |
| `PHASE7_CARD8_GATE0B_EXECUTION_ANNEX_V1_0.md` | 36,320 | `0444 0:0` | `2c35f5571184e73d5f2c71afa9ed1cff635a3821f92a97009651e8707fd910c3` |
| `card8_gate0b_common_v7.py` | 38,873 | `0444 0:0` | `1a300b925f7b5e0dec4ec9078d72b72f7ade7d54fe69db188e17eac8041de51b` |
| `card8_gate0b_worker_v7.py` | 48,447 | `0444 0:0` | `e465dc0f0a7b427c6bb0cf7b0267ab77e6d10292773316a69492508711cf8bca` |
| `card8_gate0b_harness_v7.py` | 220,328 | `0444 0:0` | `93e692bc10c03e6a7dacec55cafe03862af139739d492f7922eeb0b219f78828` |
| `run_card8_gate0b_controller_v7.py` | 73,872 | `0444 0:0` | `7c323157c8ac2e0c8f531f1c286302d464021cf9b5d515fe754eeed1d4ef0ce1` |
| `card8_gate0b_official_manifest_v1.json` | 532 | `0444 0:0` | `6e35b9fd6a33b898a6fc27c0cef95a0c197ff614f0e28b654e716a47e5ea9937` |
| `gate0b_official_sealed_v7_out/OFFICIAL_SEALED_START_LOCK.json` | 3,482 | `0444 0:0` | `4f358f4945d6f945e3bd80c73291d604ecc2c2955e4ac01ae3c7ac0447434324` |
| `gate0b_official_sealed_v7_out/OFFICIAL_SEALED_TERMINAL_STATE.json` | 457 | `0444 0:0` | `9822bb0524afb20d2f3edf31d42c6e657e93fdc902cc021a34d16a0ab4e536cf` |
| `gate0b_official_sealed_v7_out/card8_gate0b_official_sealed_v7_redacted_audit_receipt.json` | 277,966 | `0444 0:0` | `c54a02989a4b07aa5a616c9be137a79ce2e384398ce365db0982ebccc3e6957c` |

- **Single-Shot Execution Window & Ledger**: `2026-12-31T22:15:13Z` (`STARTED`) -> `2026-12-31T22:25:25Z` (`COMPLETED_ONCE_PASS`), `exit_code = 0`, `wall_s = 612.0995 s`, `receipt_kind = COMPLETE_EVALUATION_RECEIPT`, `hard_stop_triggered = False`, `global_gate0b_pass = True`, `gate0b_official_sealed_v7_out/` locked `0555 0:0`.
- **Private Vault & Explicit Audit Limitation (`Codex #1 §387.2` & `Codex #2 §225`)**:
  - The raw seed commitment (`official_seed_namespace_sha256 = 3aa0e27426724c150e1d8c09cda3fb938c204998fd33bb69a86d7d1970580602`) and original raw receipt (`file_sha256 = 45a9840a8ee894bb84983fabdaee96742b6450a87cf46f981cc5e486f3e6f2d4`, bound directly by `OFFICIAL_SEALED_TERMINAL_STATE.json`; raw canonical payload `275,337 B` compact / `275,338 B` with trailing LF, `raw_det_payload_sha256 = f06f08b9b07fb1e6b81c301b8cb3482a512cf636db9aa832d50a932bc181da95`) remain strictly inside the `0700 0:0` private vault (`gate0b_official_private_vault_v7/`, verified `EACCES` by live `nobody` before `START_LOCK`) and are excluded from logs and GitHub.
  - The public redacted audit copy replaces only `deterministic_payload.seed_namespace` with `"REDACTED_OFFICIAL_SEALED_SEE_SHA256"` (redacted canonical payload `275,386 B` compact / `275,387 B` with trailing LF, `redacted_det_payload_sha256 = 5c489f7bde932640db892fff4ba0759840ac63f6dff399ec478d0fb748e6db73`). **Explicit Limitation**: Public materials alone cannot independently recompute the plaintext-containing original raw payload/file digests or reconstruct raw blind packets/truths outside the ledger and redaction attestation; both Codex reviewers explicitly audited strictly within this public-evidence boundary.

---

## 2. Verified Official-Sealed Quantitative Summary (Never Pooled Across Books or With Dev Samples)

- **Isolation & Worker Accounting**: Section 1 **`11/11` PASS**; **`4,314`** isolated single-task `nobody (65534:65534, groups=[])` `-I -B` single-thread `CUDA=""` `seccomp-BPF EPERM` calls (`26` Section 1 + `117` L1 + `108` L2 + `65` 0B-2 + `3,998` 0B-3, totaling **`4,006`** pure-stdlib zero-NumPy `0B-3` calls). All `12` stochastic sub-books totaled `459` attempts = `216` accepted + `243` rejected (reported strictly per book with zero denominator shrinkage).

| Primary Book | Accepted / Attempts | Primary Arm Hits | Comparator Hits or Random Sum | Paired Net or Gain vs Random | Gate Status |
|---|---:|---:|---|---|---|
| **0B-1 Layer 1 (`L1_het`)** | `20 / 20` | `20 / 20` (`S_loc`) | `S0 = 1`, `S_perm = 0` (`20` no-compat) | `+19` vs `S0`, `+20` vs `S_perm` (`perm_unid = 0`) | **PASS** |
| **0B-1 Layer 2 (`L2_2main`)** | `20 / 200` (`179` cert + `1` cond) | `20 / 20` (`S_loc`) | `S0 = 0`, `S_perm = 0` (`20` proven contra) | `+20` vs `S0`, `+20` vs `S_perm` (`cov 20/0/0`, max cert `0.949 / 11.79°`) | **PASS** |
| **0B-2 Scattering (`G2_main`)** | `20 / 33` (`5` dist + `1` sep + `7` box) | `20 / 20` (`Joint`, `6/6` equal-$R_g$ + `14/14` hinge) | `S_loc = 0`, `S_loc+S_scram = 0` | `+20` vs `S_loc`, `+20` vs `Scram` (`0/20` single-center, `scram_unid = 0`) | **PASS** |
| **0B-3 Analytical (`G3_ana`)** | `20 / 34` (`1,684` branches) | `20 / 20` (`Active`) | `Σp_i = 65/8 = 8.125`; `Zero = Repeat = 0` | **`+95/8 = +11.875`** vs random (`+20` vs zero/repeat) | **PASS** |
| **0B-3 Main (`G3_main`)** | `20 / 40` (`1,742` branches) | `20 / 20` (`Active`) | `Σp_i = 57/8 = 7.125`; `Zero = Repeat = 0` | **`+103/8 = +12.875`** vs random (`+20` vs zero/repeat) | **PASS** |
| **0B-3 Sanity (`G3_pi1`)** | `6 / 7` (`396` branches) | `6 / 6` (`Active`) | `Σp_i = 6.0`; `Zero = Repeat = 0` | `0.0` vs random (`+6` vs zero/repeat) | **PASS** |

- **Analytical Controls, Uncovered Library, & Fixed Counterexamples**: `L1_ana = 20/20`, `L1_uncov = 10/10` (`0` false unique), `L1_ce = 7/7`, `L2_2a = 20/20`, `L2_ce = 8/8`, `G2_ce = 5/5`, `G3_4a/4b/4c = 6/6` each, `G3_verifier_negative_self_tests = PASS`, all 6 `0B-3` hard-stop counters = `0`.
- **Mandatory Honest Disclosure of Diagnostic / Secondary Sub-Books & Interpretive Boundaries**:
  1. **`L1_1b` (Weak/Contaminated Diagnostic — `1` Unique Wrong Retained)**: `12/60` attempts realized `12` wrong restraints across `12` problems (`{0:8, 1:12, 2:0, 3:0}`): `8` ambiguous, `11` refused, `0` unique correct, and **`1` unique wrong (`idx = 18`, `contam_attempts = 1, realized_wrong = 1`)**. Disclosed strictly as occurring *accompanied by contamination* ("伴污染") without causal counterfactual attribution; demonstrates non-zero unique-wrong risk under contaminated weak restraints and precludes any robustness claim.
  2. **`L2_2b` (Continuous Weak/Contaminated Exploratory Diagnostic)**: `12/60` attempts realized `11` wrong restraints across `9` problems (`idx = 9`: `3` attempts / `2` realized wrong, accidental satisfaction retained); `20/20` ambiguous (`0` unique correct, `0` unique wrong — zero false positives accompanied by zero unique calls).
  3. **Anchor & Control Caveats**: `S0` comparisons are strictly against an observation-blind geometric anchor; `S_perm` differences reflect combinatorial-invariant vs. geometric feasibility differences; `S_loc + S_scram` is a conditional non-identity control excluding the working winner (`20/20` first-attempt acceptance, `cov_frob ∈ [0.9286, 1.1138]`, `smooth ∈ [0.8011, 1.2088]`, frozen one-shot `q_hold` mean `1.886089` over `20/20` valid), NOT an unconditional specificity estimate; `G3` `20/20` on `min w_max = 1` catalogs certifies bug-free implementation and optimal blind selection within the constructive catalog acceptance rule, NOT an arbitrary-catalog discovery rate.
  4. **`G3_prob_stress` (Secondary Unbounded-Noise Stress)**: `35` attempts -> `20` accepted; single-draw both-worlds hit `19/20`, with `idx = 11` exceeding bounded support (`pos = REFUSED_INFEASIBLE`, `neg = UNIQUE_CLASS`, `noise_exceeded_bounded_support_count = 1`, `decoder_exactness_errors = 0`).

---

## 3. Authorized Next Stage

Per `PHASE7_CARD8_GATE0_PRELOCK_V1_0.md §5` and `Codex #1 §387.1`, **Stage II (`Gate 0B`) is permanently closed** and **Stage III (`Gate 0A` real-evidence metadata-only registry & power census)** is authorized strictly for **written plan, offline implementation, and synthetic-fixture self-testing** — live network/database execution remains strictly forbidden until separate dual-Codex sign-off on the Stage III `Gate 0A` package.
