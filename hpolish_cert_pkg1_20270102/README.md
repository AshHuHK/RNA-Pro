# `hpolish_cert` — Exact Rational Unfixability Certificates + Fold-Preserving RNA & Conflict-Block RNP Geometry Polishing (Node E Package 1, 2027-01-02)

> **Status**: `NON_PRODUCTION_RESEARCH · Stage 2 HOLD` · Independent Blind Audit **`PKG1 FINAL AUDIT PASS`** (`codex_E2 §76`, `23/23` sealed core artifacts verified).

## Highlights

- **Standalone Zero-`assert` Pure-CPU Package (`hpolish_cert/`)**: pure Python + NumPy/SciPy, `138/138` exact rational analytic certificate tests PASS under `python -O -B`, Landlock-verified `1,250/1,250` real CLI coordinate outputs bit-identical.
- **Stage 3B Independent Blind Validation (`98` Non-Discovery RNA + `21` Non-Discovery RNP Components, `1,190` Fresh Dual-H800 `V1-0630` Single-Row-Query Zero-Template Predictions, `0.495 H800 GPU-h` Total)**:
  - **Primary Pre-Registered RNA Hypothesis (`98` independent components, fixed original Top-1)**: `RAW 37/98 (37.8%)` → **`B (Proj) 91/98 (92.9%)`** (`+54/98`, `+55.10 pp`, `54` wins / `0` losses / `44` ties, exact two-sided binomial $p = 1.11 \times 10^{-16} \ll 0.05/3$, beating the pre-registered `≥ +20/98` gate by `2.7×`; all `980` slots `374 → 920/980`, `4,900/4,900` within `ΔRNA lDDT ≥ −0.005`, `0` new hard violations).
  - **Long-Range Fold Preservation & `Fixed_C1` Discovery**: `B` internal long-range C1' dRMS `5.37×10⁻⁸ Å` vs `Unproj 0.002947 Å` (`51` lower / `47` tied / `0` higher components). Real non-zero nullspace occurred on `159` short-chain slots (`38` slots moved C1' tangentially), yet explicit `Fixed_C1` matched `B` on all `980/980` Joint `J` outcomes (`920/980`, `91/98` Top-1) with `0.0 Å` exact drift (`Fixed/Local StrongTail` 5-round locked-core median `0.1244`, `~8.04×`; `B/Local StrongTail` `0.1286`, `~7.77×` on the 16-target dev panel).
  - **Independent RNP Stress Panel (`21` components, `210` slots/arm)**: `RAW 7/7 (0/21 Top-1)` → Frozen `A 28/27 (2/21)` → `A42 29/29 (2/21)` → `C 20/19 (1/21)` → **`B = D = 44 G / 43 J (5/21 Top-1)`**; matched active `149` slots `B vs C` Joint `J = 25:12` (`+13/0` across `5` components); `1,050/1,050` protein backbone & CB atoms `0.0 Å` byte-identical; 3-layer exact rational certificates prove `164/166` remaining `B` failures unfixable (`Top-1 5/21` hits exact upper bound; all-slots `G 44/210` vs upper bound `46/210`).
- **Stage 2.5 Dev Panel (`a41c68d5`) & Stage 3A Six Rigid-Pressure Sentinels (`d3448a80`)**: All gates PASS (`P2-A v3` `42/44/51` hitting all 3 tightened bounds, locked-core `B/D = 0.8236`; Stage 3A `143/144` across 3 hosts with `0.0000 Å` max `ΔC1' RMSD`).
- **Clean Discipline on P1**: `P1-A` (`X1` recombination, `2,400` arm-slots, `0/30` Oracle-10 breakthroughs) formally `STOP`; `P1-B` formally `HOLD` (`0` GPU wasted).

## Quick Verification (CPU Only)

```bash
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=''
cd hpolish_cert_pkg1_20270102
python -O -B -m hpolish_cert --mode selftest
python -O -B -m hpolish_cert.test_cli
```

See [REPORT_PKG1_BOOST_P1_P2.md](REPORT_PKG1_BOOST_P1_P2.md) for the complete audited report, exact scope/caveats, and [SHA256SUMS_PKG1_FINAL.txt](SHA256SUMS_PKG1_FINAL.txt) for full provenance hashes.
