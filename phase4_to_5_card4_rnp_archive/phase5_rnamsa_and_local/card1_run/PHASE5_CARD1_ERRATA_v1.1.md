# Phase 5 Card #1 — Independent Audit Errata & Supplementary Breakdown (v1.1)

- **Date (UTC)**: `2026-12-28`
- **Original Report Preserved Untouched**: `PHASE5_CARD1_MULTIFAM_REPORT.md` (SHA-256 `8b147273c5ab44b30cb189ce122584d07acbdb20e8d5f3a2722ea032bdd17f0a`)
- **Locked Eval JSON Preserved Untouched**: `phase5_card1_eval_report.json` (SHA-256 `e4fcc96c05045e3ec1b09bc974527b02ac7ea7b8320ee00ae3338cb6b94b5de8`)
- **Audit Provenance**: Incorporates every factual, mechanistic, geometry, and rounding correction identified independently by Codex #1 (§51, `067d1b05...`) and Codex #2 (§49, `158eecb8...`).
- **Pre-Locked Primary Verdicts Unchanged**:
  - Primary #1 (`ON_rfam_nhmmer(raw) − OFF_U(raw)`, Primary 6): **4-family macro `+0.028542`**, **6-target macro `+0.039323`** (`0` missing pairs).
  - Primary #2 (`ON_rfam_nhmmer(rel)` vs `OFF_U(rel)` joint pass on BOTH `u` & `v`, Primary 6): **`0/6` vs `0/6`** (`0` `Fnat=0` passes).

---

## 1. Per-Interface Attribution & Modeled Coverage on `9GBZ` (`RF00548:U11`, `ge99=0`)
- Input RNA lengths are `135 nt` (`R->D`, intervened) and `11 nt` (`G->C`, unintervened), but experimental reference coverage is **`79/135`** for `R->D` (`58.5%`), **`11/11`** for `G->C` (`100%`), **`155/246`** for protein `C->B` (`63.0%`), and **`132/132`** for protein `B->A` (`100%`). Claims apply only to modeled regions, not full-length folding.
- Equal-weighted 3-interface Top-1 raw DockQ (`u/v` mean):

| `9GBZ` Arm (raw, `u/v` mean) | `B:R` (intervened `135 nt`) | `C:R` (intervened `135 nt`) | `C:G` (unintervened `11 nt`) | 3-Interface Mean |
|---|---:|---:|---:|---:|
| `OFF_U` | `0.005109` | `0.005104` | `0.005104` | `0.005106` |
| `ON_rfam_nhmmer` (`206`) | `0.007318` (`Fnat=0`) | `0.007071` (`Fnat=0`) | **`0.070588`** | `0.028326` |
| **`ON_rfam_cmsearch`** (`367`) | **`0.149706`** | **`0.276073`** (`Fnat 0.581/0.552`) | `0.028393` | **`0.151391`** |

- **Critical Correction**: **~94%** of `ON_rfam_nhmmer − OFF_U` (`+0.023220`) came from the unintervened `11 nt` short-chain interface `C:G`, while the two intervened `135 nt` interfaces remained near zero (`0.005107 → 0.007194`, `Fnat = 0`). **Only full-pipeline `ON_rfam_cmsearch`** rescued the two intervened long-chain interfaces (`0.007194 → 0.212890`, `10/10` paired samples improved, `fixed_idx_mean = +0.143058`). Because `cmsearch` changes row count, hit composition, and alignment simultaneously, this is strictly a **full-pipeline** contrast, not isolated CM alignment alone.
- `ON_rfam_cmsearch` **raw** Best-5 is `0.1829 / 0.1859` (`0.1886` is `rel v`); raw `iRMSD` mean is `10.56 Å` (`10.6 Å` to 1 decimal). Neither `u` nor `v` reaches `Q >= 0.23` on any candidate. `ge99=0` denotes ungapped identity `< 99%` within this retrieval set.

---

## 2. Withdrawal of "Pure Wall B Proof" (`9H1K`, `9C3I`, `8CBO`)
- Conservative per-chain `Q_upper_strict` is an **upper bound**, NOT proof that a feasible acceptable pose exists or that docking is the sole bottleneck. We formally withdraw "纯壁垒 B 铁证" and reclassify all three as **mixed pose + fold/assembly/coverage ambiguity**:
  - **`9H1K`**: RNA modeled coverage is only **`36/59`** (`61.0%`), and per-chain protein RMSDs (`0.9 Å`) do not verify homodimer within-group assembly.
  - **`9C3I`**: Protein modeled coverage is only **`231/609`** (`37.9%`) with `OFF` protein RMSD `12.339 / 16.774 Å`; all 4 raw Top-1 predictions contain **`143–243` intra-chain non-adjacent `Cα` overlaps `< 2.5 Å`** (`231, 208, 243, 143`), `ON u` has `2` enumerated piercings, and `fixed_idx` ΔDockQ is negative (`-0.00517 / -0.00295`, only `2/10` samples up).
  - **`8CBO`**: RNA modeled coverage is **`58/78`** (`74.4%`), `5` protein chains' within-group assembly is not proven by per-chain RMSD, and `ON_rfam_nhmmer` has nonzero `Fnat = 0.043956 / 0.003663` (`E:T` interface `12/91` and `1/91` contacts — not `Fnat=0`).

---

## 3. `8VZ6` Multi-Chain RNA & Minor-Interface Attribution
- `8VZ6` has two identical-length (`50 nt`) RNA chains; `eval_phase5_card1_multifam.py` picks the first longest chain as `intervened`, so `8.648 → 7.490 Å` referred only to 1 chain on set `v` (`u` was `8.321 → 8.370 Å`). Across **both RNA chains × both sets**, raw mean RMSD changed **`8.538 → 7.9315 Å`** (`lDDT 0.52450 → 0.54435`), while `cmsearch − OFF` DockQ fell on **`10/10`** paired samples (`-0.072506` Top-1).
- The `+0.020749` gain from `rel` on `8VZ6 cmsearch u` comes almost entirely from gaining **+1 native contact each on two tiny 8-contact minor interfaces** (`2 / (8 × 4 × 3) = +0.020833`), while the two 91-contact main interfaces stayed flat at `20` contacts.

---

## 4. Concentration, `ge99` Sensitivity, `rel` Full-180 & Intra-Group Steric Audit, and Precision Ledger
1. **Single-Target Concentration & `ge99` Stratification**:
   - `8Z1F` accounts for **`63.26%`** of the Primary 6 total `nhmmer` gain (`leave-one-out` 5-target mean = `+0.017337`; 4-family macro without `8Z1F` = `+0.017496`; leave-one-family-out range `+0.017762 .. +0.038029`).
   - `8Z1F`'s single `>=99%` hit has coverage `0.7674`; if `cov >= 0.90` is required for `ge99>0`, `8Z1F` moves to `ge99==0` and the stratum means flip from `+0.014925 / +0.051521` to `+0.059700 / +0.018945`. Therefore the `ge99` split does **not** prove close-homolog leakage drives the gain.
   - Simple 8-target unweighted mean is `+0.023459`; 6-stratum pre-locked mean `+0.010984` (`+0.01098464` unrounded; 5-stratum merging tRNA/mt-tRNA = `+0.010927`).
   - Even with oracle Best-5 selection inside the raw/rel pool, only `8Z1F nhmmer u0` exceeds `0.23` (`raw 0.236421`, `rel 0.236384`, `PR cl15 6→0`, full chiral/piercing not run on non-Top-1), while `v` max is `0.2230` — reranking the existing pool alone cannot achieve a dual-set pass on Primary 6.
2. **Blind Local Clash-Relief (`rel`) — Separate 36 Top-1 vs All 180 Candidates & Intra-Group Caveat**:
   - **36 Top-1 arm-sets**: PR `<1.5 Å` **`242 → 0`** (`34/36 → 0/36`), PR `<2.0 Å` **`762 → 33`**, `ΔQ` per arm-set spans **`-0.004047 .. +0.020749`** (mean `+0.000261`, mean `|ΔQ| = 0.000923`; original report `-0.0020..+0.0095` mixed `u/v`-averaged values). Existing `3` enumerated piercings (`9C3I ON u: 2`, `8Z1F OFF u: 1`) remain unchanged.
   - **All 180 candidate pairs**: PR `<1.5 Å` **`1,236 → 8`** (affected candidates `169 → 2`; residual on non-Top-1 `9C3I nhmmer u2` [`2` pairs] and `8CBO nhmmer u1` [`6` pairs]), PR `<2.0 Å` **`3,781 → 176`**, `ΔQ ∈ [-0.009816, +0.020749]`.
   - **New Non-Local Same-Type Close Contacts**: On **`13/36` Top-1 structures**, `rel` introduced `24` new same-type non-local `<1.5 Å` atom pairs (cross-chain same-type or intra-chain `|Δres| > 1`, excluding direct PR pairs) because `blind_local_clash_relief` only repelled PR pairs `<2.35 Å`. Therefore `rel` is strictly a **PR steric relief step, NOT whole-structure defect-free relaxation**; any next-generation local relief must add a non-local same-type steric floor.
3. **Timing, VRAM & 6 Table Rounding Corrections (Directly From JSON)**:
   - External stage sum `11,284.48 + 317.85 = 11,602.33 s` excludes `~15.41 s` inter-command handoff. Per-segment peak VRAM across all logged runs: **`14.676–36.922 GiB`** (per-target max: `16.744–36.922 GiB`).
   - Exact 1-decimal `iRMSD` / 4-decimal `fixed_idx` fixes vs original report Table 3/4: `9GBZ nhmmer raw u iRMSD = 22.0` (`22.0453`), `9H1K OFF raw u iRMSD = 17.9` (`17.9496`), `9C3I nhmmer v raw/rel iRMSD = 14.6 / 14.6` (`14.6460 / 14.6488`), `8CBO nhmmer rel u iRMSD = 24.4` (`24.4461`), `8Z1F v fixed_idx_mean = +0.1209` (`+0.1209498`).
   - Note on Table 4 decomposition: `fixed_idx_mean` (mean across all 5 indices) and `selector_shift` (`ON[top1_on] − ON[top1_off]`) are NOT additive with Top-1 `ΔQ`; the exact additive decomposition is `Top1_ON − Top1_OFF = (ON[top1_off] − OFF[top1_off]) + (ON[top1_on] − ON[top1_off])`.
