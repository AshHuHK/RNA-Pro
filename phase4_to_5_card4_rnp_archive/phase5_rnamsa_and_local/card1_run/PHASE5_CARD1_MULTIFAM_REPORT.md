# Phase 5 Card #1 — Cross-Family Multi-RNP Single-Switch RNA MSA (`OFF` vs `nhmmer` vs `cmsearch`) + Blind Local Clash-Relief Report

- **Date (UTC)**: `2026-12-28`
- **Scope**: Strictly `mid` (`2024-06..2025-04`) non-viral, non-ribosome, DNA-free cellular RNPs (**ZERO overlap** with sealed `late >= 2025-07-01`). `9ZIF` kept strictly separate as development reference.
- **Blind Isolation & Single-Switch Integrity**:
  - Blind GPU inference ran strictly as OS user **`nobody` (`UID 65534`)** with kernel-enforced `chmod 0700` on `eval_sealed_refs/` (`R_OK=False, X_OK=False`).
  - Unmodified `Raw protenix-v2.pt` (`2021-09-30` cutoff, SHA `8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`), FP32 deterministic (`TF32 OFF`, math SDP only), `C10` (`N_cycle=10`), `chunk_size=128` for `N>700`, `use_template=False`, `msa_pair_as_unpair=True`.
  - Exact single switch verified per target/arm: `OFF` non-MSA tensors (including `ref_pos`) cloned bit-identically, protein MSA columns & profiles bit-identical (`max_abs_diff = 0.0`), exact frozen `OFF` 10-cycle `MSADrawTape` forced across all arms, and fresh `ON` trunk recomputed from scratch (`zz_diff > 1e-4`, `ss_diff > 1e-4`).
  - **Single Locked Root Evaluation**: executed **ONCE** after all 8 targets × 18 arms locked (`0` peeks prior to lock).

## 1. Locked SHA-256 Ledger & External Wall Clock
- `phase5_blind_manifest.json`: `4d4cad1d885c6f3dfd6530afcab8dd37f75c7bcf65fe3d0fc657c5cb437b5c69`
- `run_phase5_card1_multifam.py`: `2a027df0873f0a45232bcc515db0c5061e587cb01d243b4ce844e35bf234c373`
- `eval_phase5_card1_multifam.py`: `08d13da381356e692940b09c851670bff4141e96e808e63dfdc908e2154c721d`
- `phase5_card1_blind_lock.json`: `5d92b35f63048c0d9699a9f78217684090190a2cc9586eacae8e6bb138f30c73`
- `phase5_card1_eval_report.json`: `e4fcc96c05045e3ec1b09bc974527b02ac7ea7b8320ee00ae3338cb6b94b5de8`
- **External Wall Clock (`card1_run/external_wallclock.log`)**:
  - `nobody` GPU blind run (8 targets, 18 arms, `u/v` S=5 + blind local clash-relief): **`11,284.48 s` (`3.135 GPU-h`)**, peak VRAM `15.98–36.92 GiB`, `0` OOM, `RC=0`.
  - Root locked evaluation (`DockQ 2.1.3` + rigid bounds + geometry): **`317.85 s` (`0.088 h`)**, `RC=0`.
  - **Phase 5 Card #1 Total External Wall**: **`11,602.33 s` (`3.223 h`)**.

---

## 2. Pre-Locked Primary & Sensitivity Verdicts (Zero Spin)

| Pre-Locked Metric | Value | Notes |
|---|---:|---|
| **Primary #1 (`ON_rfam_nhmmer(raw) − OFF_U(raw)`, 4-family macro on Primary 6)** | **`+0.028542`** | `RF00548:U11 +0.0232`, `RF00026:U6 +0.0300`, `RF02541:LSU_rRNA +0.0001`, `RF00005:tRNA +0.0609`; `0` missing pairs |
| **Primary #1 (6-target equal-weighted macro on Primary 6)** | **`+0.039323`** | All 6/6 primary targets `>= 0` (`8Z1F +0.1493`, `9J8P +0.0300`, `8UAU +0.0268`, `9GBZ +0.0232`, `9C3I +0.0066`, `9H1K +0.0001`) |
| **Primary #1 Stratified (`ge99==0` vs `ge99>0` on Primary 6, `nhmmer`)** | **`+0.014925` vs `+0.051521`** | `ge99==0` (`9GBZ, 9C3I`, `n=2/2`); `ge99>0` (`9J8P, 9H1K, 8UAU, 8Z1F`, `n=4/4`) |
| **Primary #2 (Joint Pass `Q>=0.23` + clash/geom gate on BOTH `u & v`, Primary 6)** | **`0/6` (`nhmmer rel`) vs `0/6` (`OFF rel`)** | `0` `Fnat=0` passes (`8Z1F nhmmer rel` reaches `0.1946/0.2230`, `Best-5=0.2364`; separate ctrl `8VZ6 OFF_U` jumps `False/False -> True/True` under `rel`!) |
| **8-target / 6-stratum sensitivity (pooling separate ctrls `8VZ6`, `8CBO`)** | **`+0.010984`** | Separate ctrls: `8VZ6` `-0.042994` (`nhmmer`) / `-0.072506` (`cmsearch`); `8CBO` `-0.005267` |
| **Blind Local Clash-Relief (`rel`) Sweep across ALL 36 Top-1 Arm-Sets** | **`36/36` `cl15 == 0`** | `raw`: `34/36` had `<1.5 Å` severe PR clashes (`sum=242`) → `rel`: **`0/36` (`sum=0`)**, `cl2` `762→33` (`max=10`), **`0/36` breaks**, **`0/36` CA/C1' chiral flips**, **`0/36` new piercings**, mean `|ΔDockQ|` `~0.000–0.002`! |

---

## 3. Complete Per-Target Results Table (All 8 Targets × 18 Arms, Top-1 `u / v`)

| Target (Family / Role) | Arm | Var | Top-1 DockQ (`u / v`, mean) | Fnat (`u / v`) | iRMSD (`u / v` Å) | `Q_upper_strict` (`u / v`) | Prot lDDT (RMSD) | Intervened RNA lDDT (RMSD) | Clashes `<2 / <1.5` (`u/v`) | Brk / Ch / Pierc | Best-5 Q (`u / v`) |
|---|---|---|---:|---:|---:|---:|---|---|---:|---|---:|
| **`9GBZ`** (`RF00548:U11`, `ge99=0`, `524 tok`) | `OFF_U` | `raw` | `0.0051 / 0.0051` (`0.0051`) | `0.000 / 0.000` | `30.7 / 31.0` | `0.391 / 0.402` | `0.851/0.862` (`2.8/2.5Å`) | `0.550/0.540` (`19.9/17.8Å`) | `8,6 / 2,1` | `0/0/0` | `0.0060 / 0.0072` |
| | `OFF_U` | `rel` | `0.0051 / 0.0051` (`0.0051`) | `0.000 / 0.000` | `30.7 / 31.0` | — | `0.852/0.862` (`2.8/2.5Å`) | `0.550/0.540` (`19.9/17.8Å`) | `0,0 / 0,0` | `0/0/0` | `0.0060 / 0.0072` |
| | `ON_nhmmer` (`206`) | `raw` | `0.0313 / 0.0253` (`0.0283`) | `0.022 / 0.000` | `22.1 / 22.2` | `0.487 / 0.498` | `0.859/0.865` (`2.7/2.7Å`) | `0.709/0.720` (`9.5/9.4Å`) | `12,14 / 4,5` | `0/0/0` | `0.0313 / 0.0259` |
| | `ON_nhmmer` | `rel` | `0.0313 / 0.0253` (`0.0283`) | `0.022 / 0.000` | `22.0 / 22.2` | — | `0.859/0.864` (`2.7/2.7Å`) | `0.709/0.719` (`9.5/9.4Å`) | `0,1 / 0,0` | `0/0/0` | `0.0313 / 0.0259` |
| | **`ON_cmsearch`** (`367`) | `raw` | **`0.1399 / 0.1629` (`0.1514`)** | **`0.249 / 0.256`** | **`10.9 / 10.3`** | **`0.508 / 0.521`** | `0.855/0.858` (`3.0/2.7Å`) | **`0.725/0.740` (`8.4/8.8Å`)** | `15,13 / 7,4` | `0/0/0` | **`0.1829 / 0.1859`** |
| | **`ON_cmsearch`** | `rel` | **`0.1398 / 0.1617` (`0.1507`)** | **`0.249 / 0.252`** | **`10.9 / 10.3`** | — | `0.853/0.856` (`3.0/2.7Å`) | **`0.725/0.740` (`8.4/8.8Å`)** | `1,1 / 0,0` | `0/0/0` | **`0.1832 / 0.1886`** |
| **`9J8P`** (`RF00026:U6`, `ge99=23`, `988 tok`) | `OFF_U` | `raw` | `0.0943 / 0.1088` (`0.1015`) | `0.200 / 0.273` | `18.7 / 23.5` | `0.294 / 0.301` | `0.842/0.840` (`14.1/14.3Å`) | `0.618/0.629` (`20.4/20.6Å`) | `28,22 / 8,4` | `0/0/0` | `0.1001 / 0.1149` |
| | `OFF_U` | `rel` | `0.0943 / 0.1087` (`0.1015`) | `0.200 / 0.273` | `18.6 / 23.5` | — | `0.842/0.840` (`14.1/14.3Å`) | `0.618/0.628` (`20.4/20.6Å`) | `1,1 / 0,0` | `0/0/0` | `0.1001 / 0.1149` |
| | `ON_nhmmer` (`5298`) | `raw` | `0.1326 / 0.1304` (`0.1315`) | `0.352 / 0.297` | `22.6 / 16.9` | `0.321 / 0.325` | `0.809/0.839` (`20.9/14.0Å`) | `0.614/0.593` (`15.7/16.8Å`) | `84,18 / 30,4` | `0/0/0` | `0.1483 / 0.1590` |
| | `ON_nhmmer` | `rel` | `0.1286 / 0.1303` (`0.1295`) | `0.339 / 0.297` | `22.6 / 16.9` | — | `0.808/0.839` (`20.9/14.0Å`) | `0.612/0.597` (`15.7/16.8Å`) | `6,1 / 0,0` | `0/0/0` | `0.1524 / 0.1590` |
| **`9H1K`** (`RF02541:LSU`, `619 tok`) | `OFF_U` | `raw` | `0.0203 / 0.0194` (`0.0198`) | `0.000 / 0.000` | `18.0 / 18.1` | **`0.669 / 0.675`** | **`0.954/0.952` (`0.9/0.9Å`)** | **`0.808/0.806` (`4.3/4.0Å`)** | `27,27 / 9,11` | `0/0/0` | `0.0203 / 0.0196` |
| | `OFF_U` | `rel` | `0.0202 / 0.0193` (`0.0198`) | `0.000 / 0.000` | `18.0 / 18.1` | — | `0.951/0.950` (`0.9/0.9Å`) | `0.806/0.802` (`4.3/4.0Å`) | `2,2 / 0,0` | `0/0/0` | `0.0202 / 0.0196` |
| | `ON_nhmmer` (`1077`) | `raw` | `0.0199 / 0.0199` (`0.0199`) | `0.000 / 0.000` | `17.4 / 17.5` | **`0.671 / 0.681`** | `0.950/0.953` (`1.0/0.9Å`) | `0.755/0.748` (`4.7/4.5Å`) | `35,15 / 13,3` | `0/0/0` | `0.0223 / 0.0396` |
| | `ON_nhmmer` | `rel` | `0.0198 / 0.0199` (`0.0199`) | `0.000 / 0.000` | `17.5 / 17.6` | — | `0.950/0.953` (`1.0/0.9Å`) | `0.756/0.750` (`4.7/4.5Å`) | `1,1 / 0,0` | `0/0/0` | `0.0223 / 0.0396` |
| **`9C3I`** (`RF00005:tRNA`, `ge99=0`, `695 tok`) | `OFF_U` | `raw` | `0.0080 / 0.0073` (`0.0077`) | `0.000 / 0.000` | `23.0 / 21.8` | **`0.649 / 0.676`** | `0.879/0.859` (`12.3/16.8Å`) | **`0.831/0.823` (`4.4/3.3Å`)** | `12,6 / 6,0` | `0/0/0` | `0.0224 / 0.0161` |
| | `OFF_U` | `rel` | `0.0080 / 0.0073` (`0.0077`) | `0.000 / 0.000` | `23.0 / 21.8` | — | `0.878/0.859` (`12.3/16.8Å`) | `0.830/0.820` (`4.4/3.3Å`) | `0,0 / 0,0` | `0/0/0` | `0.0224 / 0.0161` |
| | `ON_nhmmer` (`802`) | `raw` | `0.0122 / 0.0164` (`0.0143`) | `0.000 / 0.000` | `21.1 / 14.7` | **`0.678 / 0.658`** | `0.852/0.874` (`13.8/12.1Å`) | `0.840/0.827` (`3.8/4.2Å`) | `10,7 / 3,2` | `0/0/2,0` | `0.0122 / 0.0164` |
| | `ON_nhmmer` | `rel` | `0.0122 / 0.0163` (`0.0143`) | `0.000 / 0.000` | `21.1 / 14.7` | — | `0.849/0.873` (`13.8/12.1Å`) | `0.840/0.827` (`3.8/4.2Å`) | `1,0 / 0,0` | `0/0/2,0` | `0.0122 / 0.0163` |
| **`8UAU`** (`RF00005:tRNA`, `607 tok`) | `OFF_U` | `raw` | `0.1414 / 0.1287` (`0.1351`) | `0.123 / 0.109` | `8.2 / 8.4` | `0.639 / 0.644` | `0.656/0.675` (`5.6/5.5Å`) | `0.540/0.540` (`5.8/5.6Å`) | `10,3 / 1,0` | `0/0/0` | `0.1436 / 0.1542` |
| | `OFF_U` | `rel` | `0.1390 / 0.1287` (`0.1339`) | `0.116 / 0.109` | `8.3 / 8.4` | — | `0.656/0.675` (`5.6/5.5Å`) | `0.540/0.539` (`5.8/5.6Å`) | `0,0 / 0,0` | `0/0/0` | `0.1422 / 0.1542` |
| | `ON_nhmmer` (`545`) | `raw` | `0.1654 / 0.1582` (`0.1618`) | `0.152 / 0.123` | `8.5 / 8.1` | `0.613 / 0.625` | `0.637/0.647` (`6.4/5.8Å`) | `0.545/0.544` (`5.5/5.3Å`) | `14,27 / 6,13` | `0/0/0` | `0.1756 / 0.1706` |
| | `ON_nhmmer` | `rel` | `0.1656 / 0.1562` (`0.1609`) | `0.152 / 0.116` | `8.5 / 8.1` | — | `0.636/0.645` (`6.5/5.8Å`) | `0.545/0.542` (`5.5/5.3Å`) | `0,0 / 0,0` | `0/0/0` | `0.1731 / 0.1706` |
| **`8Z1F`** (`RF00005:tRNA`, `912 tok`) | `OFF_U` | `raw` | `0.0278 / 0.0913` (`0.0596`) | `0.029 / 0.206` | `18.5 / 17.6` | `0.280 / 0.220` | `0.643/0.793` (`3.7/1.9Å`) | `0.322/0.323` (`19.6/26.7Å`) | `62,18 / 21,4` | `0/0/1,0` | `0.0904 / 0.1025` |
| | `OFF_U` | `rel` | `0.0278 / 0.0913` (`0.0596`) | `0.029 / 0.206` | `18.6 / 17.6` | — | `0.642/0.793` (`3.7/1.9Å`) | `0.319/0.323` (`19.6/26.7Å`) | `10,0 / 0,0` | `0/0/1,0` | `0.0846 / 0.1024` |
| | **`ON_nhmmer`** (`50`) | `raw` | **`0.1946 / 0.2230` (`0.2088`)** | **`0.265 / 0.324`** | **`6.2 / 4.9`** | **`0.495 / 0.569`** | `0.794/0.792` (`2.1/2.1Å`) | **`0.582/0.581` (`6.6/5.3Å`)** | `26,17 / 6,4` | `0/0/0` | **`0.2364 / 0.2230`** |
| | **`ON_nhmmer`** | `rel` | **`0.1946 / 0.2230` (`0.2088`)** | **`0.265 / 0.324`** | **`6.2 / 4.9`** | — | `0.793/0.792` (`2.1/2.1Å`) | **`0.582/0.580` (`6.6/5.3Å`)** | `0,0 / 0,0` | `0/0/0` | **`0.2364 / 0.2230`** |
| *Ctrl* **`8VZ6`** (`RF03085:abiF`, `700 tok`) | `OFF_U` | `raw` | `0.3015 / 0.2911` (`0.2963`) | `0.507 / 0.504` | `5.8 / 5.9` | `0.496 / 0.479` | `0.922/0.920` (`1.5/1.6Å`) | `0.542/0.513` (`8.3/8.6Å`) | `15,38 / 5,8` | `0/0/0` | `0.3015 / 0.3284` |
| | **`OFF_U`** | **`rel`** | **`0.3015 / 0.2910` (`0.2963`)** | `0.507 / 0.504` | `5.8 / 5.9` | — | `0.923/0.918` (`1.5/1.6Å`) | `0.535/0.514` (`8.3/8.7Å`) | `2,0 / 0,0` (**PASS/PASS**) | `0/0/0` | `0.3015 / 0.3283` |
| | `ON_nhmmer` (`1`) | `raw` | `0.2100 / 0.2966` (`0.2533`) | `0.354 / 0.474` | `7.5 / 6.5` | `0.435 / 0.466` | `0.919/0.928` (`1.7/1.5Å`) | `0.533/0.505` (`9.7/9.2Å`) | `16,31 / 7,13` | `0/0/0` | `0.2947 / 0.2966` |
| | `ON_nhmmer` | `rel` | `0.2100 / 0.2970` (`0.2535`) | `0.354 / 0.474` | `7.5 / 6.5` | — | `0.917/0.927` (`1.7/1.5Å`) | `0.533/0.504` (`9.7/9.2Å`) | `0,0 / 0,0` (`F/T`) | `0/0/0` | `0.2964 / 0.2970` |
| | `ON_cmsearch` (`105`) | `raw` | `0.2175 / 0.2301` (`0.2238`) | `0.391 / 0.382` | `7.6 / 7.0` | `0.479 / 0.506` | `0.918/0.915` (`1.6/1.7Å`) | `0.537/0.547` (`8.4/7.5Å`) | `30,21 / 9,5` | `0/0/0` | `0.2756 / 0.2576` |
| | `ON_cmsearch` | `rel` | `0.2382 / 0.2284` (`0.2333`) | `0.454 / 0.376` | `7.6 / 7.0` | — | `0.918/0.915` (`1.6/1.7Å`) | `0.541/0.547` (`8.4/7.5Å`) | `0,0 / 0,0` (`T/F`) | `0/0/0` | `0.2743 / 0.2576` |
| *Ctrl* **`8CBO`** (`mt-tRNA`, `ge99=0`, `1309 tok`) | `OFF_U` | `raw` | `0.0293 / 0.0307` (`0.0300`) | `0.051 / 0.055` | `27.7 / 27.1` | `0.422 / 0.425` | **`0.976/0.972` (`0.6/0.7Å`)** | `0.444/0.464` (`18.6/17.8Å`) | `15,30 / 2,9` | `0/0/0` | `0.0337 / 0.0307` |
| | `OFF_U` | `rel` | `0.0293 / 0.0307` (`0.0300`) | `0.051 / 0.055` | `27.7 / 27.1` | — | `0.976/0.972` (`0.6/0.7Å`) | `0.443/0.464` (`18.6/17.8Å`) | `1,1 / 0,0` | `0/0/0` | `0.0337 / 0.0307` |
| | `ON_nhmmer` (`19`) | `raw` | `0.0324 / 0.0170` (`0.0247`) | `0.044 / 0.004` | `24.4 / 26.6` | **`0.499 / 0.567`** | `0.973/0.971` (`0.7/0.7Å`) | **`0.548/0.545` (`11.5/8.1Å`)** | `20,10 / 9,4` | `0/0/0` | `0.0324 / 0.0243` |
| | `ON_nhmmer` | `rel` | `0.0324 / 0.0170` (`0.0247`) | `0.044 / 0.004` | `24.5 / 26.6` | — | `0.973/0.971` (`0.7/0.7Å`) | `0.548/0.545` (`11.5/8.1Å`) | `0,0 / 0,0` | `0/0/0` | `0.0324 / 0.0231` |

> **9GBZ per-RNA-chain breakdown** (intervened `135 nt` `R->D` vs unintervened `11 nt` `G->C` short RNA):
> - `OFF_U`: `135 nt` `lDDT=0.550/0.540` (`19.9/17.8 Å`), `11 nt` `lDDT=0.737/0.752` (`5.2/4.6 Å`).
> - `ON_nhmmer`: `135 nt` `lDDT=0.709/0.720` (`9.5/9.4 Å`), `11 nt` `lDDT=0.747/0.728` (`7.0/4.6 Å`).
> - `ON_cmsearch`: `135 nt` `lDDT=0.725/0.740` (`8.4/8.8 Å`), `11 nt` `lDDT=0.850/0.728` (`4.8/5.6 Å`).

---

## 4. Full Contrast Decomposition (`fixed_idx` & `selector_shift`)

| Target | Contrast | Mean `ΔQ (u,v)` | `u`: Top1 / `fixed_idx` / `sel_shift` | `v`: Top1 / `fixed_idx` / `sel_shift` | Mean `ΔRNA_int lDDT` | `rel×MSA` Interaction |
|---|---|---:|---|---|---:|---:|
| **`9GBZ`** | `nhmmer − OFF (raw)` | `+0.0232` | `+0.0263 / +0.0202 / +0.0101` | `+0.0202 / +0.0186 / +0.0019` | `+0.1697` | `-0.000011` |
| **`9GBZ`** | **`cmsearch − nhmmer (raw)`** | **`+0.1231`** | **`+0.1086 / +0.1404 / -0.0412`** | **`+0.1376 / +0.1457 / +0.0000`** | `+0.0176` | — |
| **`9GBZ`** | **`cmsearch − OFF (raw)`** | **`+0.1463`** | **`+0.1348 / +0.1606 / -0.0235`** | **`+0.1577 / +0.1643 / -0.0123`** | **`+0.1873`** | — |
| `9J8P` | `nhmmer − OFF (raw)` | `+0.0300` | `+0.0384 / +0.0421 / -0.0010` | `+0.0216 / +0.0381 / +0.0159` | `-0.0203` | `-0.002035` |
| `9H1K` | `nhmmer − OFF (raw)` | `+0.0001` | `-0.0004 / +0.0014 / -0.0018` | `+0.0005 / +0.0055 / -0.0197` | `-0.0558` | `+0.000011` |
| `9C3I` | `nhmmer − OFF (raw)` | `+0.0066` | `+0.0042 / -0.0052 / +0.0000` | `+0.0091 / -0.0029 / +0.0000` | `+0.0069` | `-0.000029` |
| `8UAU` | `nhmmer − OFF (raw)` | `+0.0268` | `+0.0241 / +0.0225 / +0.0000` | `+0.0295 / +0.0268 / -0.0018` | `+0.0042` | `+0.000250` |
| **`8Z1F`** | **`nhmmer − OFF (raw)`** | **`+0.1493`** | **`+0.1668 / +0.1445 / -0.0080`** | **`+0.1317 / +0.1210 / +0.0155`** | **`+0.2588`** | `-0.000028` |
| *Ctrl* `8VZ6` | `nhmmer − OFF (raw)` | **`-0.0430`** | `-0.0915 / -0.0287 / -0.0847` | `+0.0055 / -0.0216 / +0.0461` | `-0.0084` | `+0.000206` |
| *Ctrl* `8VZ6` | `cmsearch − nhmmer (raw)` | **`-0.0295`** | `+0.0075 / -0.0352 / +0.0000` | `-0.0665 / -0.0364 / -0.0275` | `+0.0232` | — |
| *Ctrl* `8VZ6` | `cmsearch − OFF (raw)` | **`-0.0725`** | `-0.0840 / -0.0639 / -0.0582` | `-0.0610 / -0.0580 / +0.0000` | `+0.0147` | — |
| *Ctrl* `8CBO` | `nhmmer − OFF (raw)` | `-0.0053` | `+0.0031 / -0.0089 / +0.0045` | `-0.0137 / -0.0067 / +0.0000` | **`+0.0924`** | `+0.000005` |

---

## 5. Four Key Mechanistic Discoveries (Separating Wall A vs Wall B)

1. **Regime 1 — Broken RNA Fold (`18–27 Å`) Rescued by RNA MSA (`8Z1F`, `9GBZ` [`ge99=0`!])**:
   - When `OFF_U` misfolds the RNA (`8Z1F`: `lDDT 0.322, RMSD 23.1 Å`; `9GBZ`: `lDDT 0.545, RMSD 18.8 Å`), enabling RNA MSA slashes RNA RMSD to `5.9–8.6 Å` (`+0.19` to `+0.26` lDDT) and lifts DockQ by **`+0.146 to +0.149`** (`10/10` paired samples up on both targets!).
   - **Structure-Aware Covariance-Model (`Infernal cmsearch + cmalign`) Breakthrough on `ge99==0` Target `9GBZ`**: On `9GBZ` (strictly ZERO `>=99%` close homologs!), full-pipeline `cmsearch` (`367` hits) beats `nhmmer` (`206` hits) by **`+0.1231` DockQ** (`0.0283 → 0.1514`, `Best-5 0.1886`, `Fnat 0.01 → 0.25`, `iRMSD 22.1 → 10.5 Å`, `10/10` paired samples up with `fixed_idx = +0.140 / +0.146`)! (Explicit caveat: full-pipeline difference combining deeper retrieval + covariance-model alignment.)
2. **Regime 2 — Pure Wall B (`9H1K`, `9C3I`, `8CBO ON`): Monomers Already Folded (`Q_upper_strict = 0.50–0.68`), Yet `DockQ = 0.01–0.03` (`Fnat = 0.000`)!**
   - `9H1K` has near-atomic protein (`0.9 Å`, `lDDT 0.953`) AND already-folded RNA (`4.2 Å`, `lDDT 0.808`, `Q_upper_strict = 0.675`), yet `DockQ = 0.020` (`Fnat = 0.000`).
   - `9C3I` has folded tRNA (`3.8 Å`, `lDDT 0.83`, `Q_upper_strict = 0.676`), yet `DockQ = 0.008–0.014` (`Fnat = 0.000`).
   - `8CBO` has `0.7 Å` protein (`lDDT 0.973`) AND RNA MSA rescues the mt-tRNA (`18.2 → 9.8 Å`, `+0.092 lDDT`, raising `Q_upper_strict` to `0.567`), yet `DockQ` stays `0.025`!
   - **Implication**: Unpaired RNA MSA fixes **Wall A** (RNA monomer fold), but **CANNOT fix pure Wall B** (when protein and RNA are already folded yet docked on the wrong binding face, `LRMSD = 36–64 Å`)!
3. **Regime 3 — Honest Negative Control Finding (`8VZ6`): Unpaired RNA MSA Is NOT Monotonically Safe on Already-Hit Interfaces!**
   - On `8VZ6` (already a hit at `OFF_U = 0.296`, `P=1.5 Å`), adding Rfam RNA MSA degrades DockQ (`nhmmer -0.043`, `cmsearch -0.073`, `fixed_idx -0.061`) even while `cmsearch` improves RNA fold (`lDDT +0.015`, `RMSD 8.65 → 7.49 Å`). Unpaired RNA MSA perturbs the delicate C2 homodimer interface when RNA fold is already adequate.
4. **Universal Blind Local Clash-Relief (`rel`) Sweep (`36/36` Top-1 Arm-Sets)**:
   - Eliminated **100% (`242 → 0`)** of `<1.5 Å` severe PR clashes across all `36/36` Top-1 structures, cut `<2.0 Å` clashes by **95.7% (`762 → 33`)**, with **`0` backbone breaks**, **`0` CA/C1' chirality flips**, **`0` new ring piercings**, near-zero DockQ drift (`-0.0020` to `+0.0095`, `+0.0207` on `8VZ6 cmsearch u`), and upgraded `8VZ6 OFF_U` from `False/False` → `True/True` joint pass!
