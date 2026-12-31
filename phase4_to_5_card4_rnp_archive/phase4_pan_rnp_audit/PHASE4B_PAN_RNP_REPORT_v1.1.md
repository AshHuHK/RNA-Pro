# Phase 4B v1.1 — Zero-GPU Pan-RNP Diagnostic & Mathematically Proven Conservative Rigid-Body Upper-Bound Audit

- **Date (UTC)**: `2026-12-28`
- **Artifacts**:
  - v1.1 JSON report: `RFM_rnp_exec/phase4_pan_rnp_audit/phase4b_pan_rnp_report_v1.1.json`
    - SHA-256: `bf1156664becc214f2454f19793828b4130d520e83abcda0d5285dab6d9a57de`
  - Prior v1.0 JSON report (archived untouched): `phase4b_pan_rnp_report.json` (`a141e29826191c0e1a14a27e3fc825122e9f156af151eb3e959d15d75df2281a`)
  - Bound worker (multi-char chain-ID safe): `phase4b_bound_worker.py`
  - Compliance: `gpu_used_s = 0` (`wall = 187.4 s`), `h2_opened = false`, `late_touched = false`, ZERO pooling across versions/strata, **ZERO** mathematical bound violations (`obs_dockq <= Q_upper_strict + 1e-4` enforced).

## Corrections Applied vs v1.0 (Per Codex #1 §41 & Codex #2 §39)
1. **Dev30 V22 Top-1 index fix**: v1.0 defaulted 26/30 targets to `sample 0` due to missing CSV path; v1.1 reads exact `argmax(ranking_score)` from `p8_omniv22_step400_rnp30_197/rnp_samples.csv` (`arm == "V22_400_RNP_Full"`, `0/30` mismatch vs Nat). Macro 19-cluster `V22` updates from `0.8118` (`min 0.4000`, `rL 0.9181`) → **`0.8188` (`min 0.4304`, `rL 0.9254`)**, matching Codex #2 §39's independent value (`0.818806 / 0.430426`).
2. **Multi-character chain-ID parsing fix (`7ZLQ`)**: `phase4b_bound_worker.py` no longer slices `iface_key[0]/iface_key[1]` for multi-char chains (e.g., `C` and `C-2` in `7ZLQ`). `7ZLQ` `Top1(s6)` `Q_upper_strict` updates from `0.888160` → **`0.882725`** (`I_min = 1.0564`, `L_min = 1.2267`, `pool10 max = 0.89045`).
3. **Explicit disclosures**:
   - `Stage S2` `8VZ6`: `best10` shifted from historical scoring `.156478` → `.249004` under unified DockQ 2.1.3 explicit BA1 re-scoring (crossing `0.23`); disclosed side-by-side.
   - `8Y9L` and `8ZQB` remain strictly isolated under `S2_NonOverlap_UnverifiedSource`.
   - `9N9C` `ref2` (`0.0377 / 0.0246`) differs from earlier Card #2 note (`0.0100 / 0.0083`) due to full-BA1 equivalent chain mapping & fitting difference.
   - `Dev30` has 1 selected observation per target/version (positive calibration ONLY; never pooled into 10-sample pool conclusions).

## Summary Tables (3 Strictly Non-Pooled Panels)

### Panel 1 — Card #2 (`Raw protenix-v2.pt`, 4 targets × 20 models)
- `0/4` targets have `pool10_all_proven_lt023 = True` (`U_pool10 max Q_upper_strict`: `8VZ6 0.5148`, `9N9C 0.3136`, `9ZIF 0.6074`, `8ZQ9 0.2634`).
- `9ZIF`: `pL=0.923 / rL=0.476`, `ref2=0.3258 / 0.3273` with **`fnat=0.000`** (`score_contact_mismatch_fnat0`).
- `8VZ6 U_u_2/v_4`: `0.3112 / 0.2756` > own `ref2` (`0.2642 / 0.2723`), safely `< Q_upper_strict` (`0.5124 / 0.4955`).

### Panel 2 — Dev30 Positive Calibration (`Raw v2` vs `V22`, 30 targets / 19 clusters, explicit BA1)
- `Raw v2`: **`0.8332`** (`min 0.4283`, `rna_lDDT = 0.9469`), `proven_lt023` FP = **`0/30`**.
- `V22`: **`0.8188`** (`min 0.4304`, `rna_lDDT = 0.9254`), `proven_lt023` FP = **`0/30`**.

### Panel 3 — Stage S2 Historical (`Protenix v0.5.0`, 9 non-viral DNA-free targets; viral `8ZMI` & 8 DNA targets excluded)

| Target | Stratum | Stoich | Top-1 Q | Best-10 Q | `Q_up` (Top-1) | `max Q_up` | `ref2` (fnat, cl) | `refc` | `pL` / `rL` |
|---|---|---|---:|---:|---:|---:|---|---:|---|
| `7ZLQ` | `S2_NonOverlap_CellDerived` | `2P/4R` | `0.0379` | `0.0475` | `0.8827` | `0.8905` | `0.0670` (`0.079`, `557`) | **`0.7636`** | `0.9305` / `0.9656` |
| `8VUO` | `S2_NonOverlap_CellDerived` | `4P/2R` | `0.1091` | **`0.4960`** | `0.8787` | `0.9042` | `0.2531` (`0.188`, `483`) | **`0.5982`** | `0.9518` / `0.2917` |
| `9CY7` | `S2_NonOverlap_CellDerived` | `1P/1R` | `0.5422` | `0.6065` | `0.6838` | `0.7012` | `0.5969` (`0.757`, `76`) | `0.5969` | `0.9290` / `0.7476` |
| `8Y9L` | `S2_NonOverlap_UnverifiedSource` | `1P/1R` | `0.0184` | `0.0360` | `0.4401` | `0.4578` | `0.2153` (`0.192`, `707`) | `0.2153` | `0.8149` / `0.6384` |
| `8ZQB` | `S2_NonOverlap_UnverifiedSource` | `1P/1R` | `0.0160` | `0.0646` | `0.4304` | `0.4561` | `0.2131` (`0.021`, `435`) | `0.2131` | `0.4131` / `0.7623` |
| `8VZ6` | `S2_Card2Overlap` | `2P/2R` | `0.0673` | **`0.2490`** | `0.4658` | `0.4658` | `0.2541` (`0.336`, `535`) | `0.2066` | `0.9212` / `0.4661` |
| `9N9C` | `S2_Card2Overlap` | `2P/1R` | `0.0313` | `0.0554` | `0.3087` | `0.3328` | `0.0383` (`0.017`, `619`) | `0.0431` | `0.8473` / `0.4590` |
| `9ZIF` | `S2_Card2Overlap` | `1P/1R` | `0.0121` | `0.0339` | `0.5392` | `0.6239` | `0.3240` (`0.000`, `461`) | `0.3240` | `0.9054` / `0.5638` |
| `8ZQ9` | `S2_Card2Overlap` | `1P/1R` | `0.0221` | `0.0290` | `0.2552` | `0.2581` | `0.1015` (`0.101`, `1570`) | `0.1015` | `0.6920` / `0.5579` |

- `0/9` targets have `pool_all_proven_lt023 = True`.
