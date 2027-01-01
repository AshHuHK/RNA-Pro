# Campaigns 4, 5 & 6: Autonomous Exploration & `hpolish_rna v0.2.0` (`V4.2`) vs `OpenMM 8.4` Benchmark (`§64–§83`, 2027-01-01)

- **Standalone Installable Package (`v0.2.0`)**: [`../hpolish_rna/`](../hpolish_rna/README.md) (`pip install --no-deps ./hpolish_rna`)
- **Final Grand Report (Campaign 6 + All 6 Campaigns Synthesis)**: [`reports/CAMPAIGN6_HPOLISH_V020_VS_OPENMM_AND_GRAND_SUMMARY_20270101.md`](reports/CAMPAIGN6_HPOLISH_V020_VS_OPENMM_AND_GRAND_SUMMARY_20270101.md)
- **Campaign 4 Report (Direction 1 Analytical `E_iface` P0 KILL)**: [`reports/CAMPAIGN4_DIRECTION1_IFACE_P0_KILL_REPORT_20270101.md`](reports/CAMPAIGN4_DIRECTION1_IFACE_P0_KILL_REPORT_20270101.md)
- **Campaign 5 Report (Direction 2 Pre-2021 Corpus Audit & `2A LigScore-3D` KILL)**: [`reports/CAMPAIGN5_DIRECTION2_DATA_CAPACITY_AND_2A_KILL_REPORT_20270101.md`](reports/CAMPAIGN5_DIRECTION2_DATA_CAPACITY_AND_2A_KILL_REPORT_20270101.md)
- **Final Converged 6-Campaign Board (`§1–§83`)**: [`BOARD.md`](BOARD.md) · **Full Trio Audit Log (`§1–§83`)**: [`CHANNEL_LOG.md`](CHANNEL_LOG.md)
- **Verification**: All **15** Campaign 4–6 experiment & independent-audit archives (`10,768` files across Campaigns 4–6; `337` in C4, `385` in C5, `10,046` in C6) are cryptographically SHA-256 verified (`100% PASS`) under strict `2021-09-30`-cutoff hosts (`protenix-v2.pt` & `protenix_base_default_v1.0.0.pt`), zero upstream edits, and zero touch on sealed data.

---

## Executive Summary

### 1. Campaign 6 Wave 2 — Flagship Release: `hpolish_rna v0.2.0` (`V4.2`) vs `OpenMM 8.4 (Amber ff14SB + RNA.OL3)`
Upgrading Campaign 3's `V4.0-RidingH` with **Clean-Region Soft Anchor + Mid-Polish Dynamic 12-Dir Riding-OH Rescan + Cross-Nucleotide Soft Repulsion + Optional `--rnp-sidechain`** (`V4.2`, single physics recipe locked on W0 Dev only, zero tuning on blind/FoldBench sets):

| Benchmark Cohort | Raw Protenix | `V4.0` (`v0.1.0`) | **`V4.2` (`v0.2.0`)** | **`OpenMM 8.4` (`Amber ff14SB+OL3`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Blind FoldBench Monomer-9 (`27` traj)** | Safe `0/27`, Probe `1,351` | Safe `27/27`, Probe `918` | **Safe `27/27` (`100%`), Probe `475` (`-64.8%` vs raw, `0/27` up, `p=0.0078`, `1.11 s`)** | Safe `20/27` (**`6` ribose chirality inversions** + 1 bond break), Probe `239`, `6.49 s`, `ΔlDDT30 -0.0019` |
| **W0 RNA–Small-Molecule Top-1 (`8` `v2` / `48` Dev)** | `v2` Safe `1/8`, Probe `323` (`48`: `1,020`) | `v2` Safe `8/8`, Probe `189` (`48`: `629`) | **`v2` Safe `8/8` (`15/16` both hosts), `6/16` PB `<2 Å` preserved, Probe `94` (`-70.9%`), `48`: `354` (`0/48` up)** | **`0/8` (`100%` failed at `addHydrogens` — missing ligand force-field templates)** |
| **Blind Confirm-4 / X-Ray-4 / D2 (`66` traj)** | Probe `1094 / 1438 / 249` | Probe `940 / 1094 / 172` | **All safe & `<2 Å` valid preserved (`21/24`, `23/24` [`6/24` `7EDL` valid], `18/18`); Probe `708 / 536 / 116`; historical outliers `11 → 2`** | — |
| **Pristine Blind FoldBench `RNP-Exp` (`6` new families: 3 compact + 3 longer, `36` `.cif`s)** | RNA+Iface Safe `0/36`, Probe `972` | — | **Default (protein frozen `0.0 Å`)**: `27/36`, Probe `493` (`0/36` up, `1.43 s`)<br>**`--rnp-sidechain` (backbone `0.0 Å`)**: **`30/36` (`18/18` compact), Probe `415` (`0/36` up, `1.98 s`, `ΔiLDDT15 -0.0001`, `0` ribose flips)** | RNA+Iface Safe `24/36` (**`6` ribose flips** + `O3'-P` break + **`3.23 Å` protein backbone drift**, `50–73 s`), Probe `261` (`3` up); **beats `hpolish_rna` on full-complex gate incl. pre-existing protein-internal clashes (`23/36` vs `4/36`, `p=0.031`)** |

**Mandatory Honest Release Boundaries (`§82` Red-Team Sign-Off)**:
- Keep **`v42_allh`** (protein `100%` frozen, `0.0 Å` drift) as default; keep **`--rnp-sidechain`** (`v42_rnp`) opt-in (`p=0.25` vs default on `RNP-Exp`, not statistically significant).
- **Do NOT claim full-complex superiority over OpenMM**: `hpolish_rna` intentionally does not repair pre-existing protein-internal clashes (`full-complex` gate `4/36` vs `OpenMM 23/36`). Its verified advantage is **zero-template RNA/ligand/interface safety, zero ribose chirality inversion, `0.0 Å` protein backbone preservation, and `5–35×` CPU speed** (`1.1–2.0 s` vs `6.5–73 s`).
- Always ship `.cif` alongside `receipt.json`; keep dedicated legacy **`HpolishV2`** (`oldV2`, `18/36` vs `V4.2 16/36`) for G-quadruplexes.

### 2. Decisively Falsified / Closed Exploratory Directions (Zero Wasted GPU Training)
- **Campaign 4 (Direction 1 — Analytical `E_iface` Interface-TFG / Local Docking, `§64–§70`) → `Gate P0a/P0b KILL`**: On predicted RNA, near-native ranking passed only `1/8` (`7E9I` anti-correlated `0.346`, real misdocked `0/5`); full `E_iface` added only `+0.0228 pp` over `RepulsionOnly` (attractive displacement median `0.000198 Å`) and worsened `5/5` real Top-1 poses.
- **Campaign 5 (Direction 2 — Pre-`2021-09-30` Corpus Capacity & `2A LigScore-3D`, `§71–§77`) → `2A KILL` / `2B–2C HOLD`**: Strict pre-2021 family-isolated pure RNA has only **`27` Train PDBs / `5` families** (`SAM 20/27`, effective family count `1.76`; joint chemical-isolated only `6/3` Train, `2/2` Dev); `D2-P0-v1` predicted-RNA coverage failed (`5/8`, `11,228/11,228` near poses hard-clashed static predicted RNA on `7EOI/8D28/8KHH`); experimental-RNA `2A` lost `0W-7L-1T` vs handcrafted `E_iface`.
- **Campaign 6 Wave 1 (Direction B Test-Time Scaling `S1/S2` & Direction C FoldBench `RFM-PurePre21`, `§77–§79`) → `S2 KILL`, `S1 HALT`, `C KILL`**: `S1 (eta=1.0)` unlocked `7E9I (1.929 Å)` at rank `#3` (`Best-of-5 3→4/8`) but gave `0` blind Top-1 gain and hurt `PLI (-0.0255)` / `Probe (+53)` vs `S0`; `S2` lost `8Q6N`; on FoldBench clean monomers, `RFM-PurePre21` cWW F1 (`0.543`) lagged native `protenix-v2` (`0.730`, `0/6` targets with `+0.10` headroom).

## Directory Layout
- `reports/`: Final reports for Campaigns 4, 5, and 6 (including the 6-campaign synthesis).
- `BOARD.md`, `CHANNEL_LOG.md`: Complete `§1–§83` decision ledger and 3-agent audit transcript.
- `exp/if4_*`, `audits/if4_*`: Campaign 4 analytical `E_iface` P0a/P0b scripts, tables, and audit SHA256SUMS.
- `exp/d2_*`, `audits/d2_*`: Campaign 5 pre-2021 corpus audit & `2A LigScore-3D` scripts, tables, and audit SHA256SUMS.
- `exp/c6_*`, `audits/c6_*`: Campaign 6 Wave 1 (`TTS S1/S2`, `FoldBench RFM`) & Wave 2 (`V4.2`, `OpenMM 8.4` benchmark harness, pristine `FoldBench RNP-Exp`, and 4,260-file audit summaries & SHA256SUMS).
