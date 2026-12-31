# Phase 4C — Post-Hoc Mechanistic Single-Switch Case (`9ZIF`, Standard Rfam RNA MSA)

> **Scope Notice**: Strictly a **post-hoc mechanistic case** on already-exposed `9ZIF` (`Raw protenix-v2.pt`, standard local Rfam `nhmmer` retrieval including `M19021.1` at `id=0.9976`). **NOT** prospective blind validation, **NOT** remote-homology generalization, and **does NOT alter Card #2's `NO_CONFIRMED_WINNER` verdict.** `H2` and unexposed `late` were **never opened**.

## 1. Locked Provenance & External Timing
- **Scripts (unmodified since unanimous sign-off §43 / §41)**:
  - `run_cond4c_9zif_rnamsa.py`: `c9bcdd1b5e5ba8e41901329691bdc7d7298b642992d57722341e8ce3328dd191`
  - `eval_cond4c_9zif.py`: `7866e9e952c2ab19c2340ef4a343f6ea8c6de5633eb8125dca2e604b41068982`
  - `9zif_rna_rfam_unpaired.a3m`: `7c7fd2f5dc2356e1eb231883cef1626021e6c50e4bfbf31f3b32192c6cd25a3f` (`depth=509`, `508` non-query, `exact_self=0`, `1` hit `>=0.99` [`M19021.1`, `id=0.9976`, `cov=0.998`], `cov_median=0.821`, `id_median=0.717`)
- **Output Artifacts**:
  - `cond4c_blind_lock.json`: `46271d0a4f3318590fb2899a8dbb17bdd348e1520d91be50011a6bece527969b`
  - `cond4c_blind_coords.pt`: `bfff403fd784c63a898f731eb4f9abdaae294e7239259a287f17c51be1e5c11f`
  - `cond4c_eval_report.json`: `0381f2314c2014561c5851f017b96c8fb336e3842a069226c65b65e52605140d`
- **Single-Switch & Fresh-Trunk Verification**:
  - `uid = 65534` (`nobody`) during blind GPU execution; `u` & `v` share the same C10 trunk (`2026122901 / 2026122902`).
  - `off_unified_feature_sha256 = dc2186581fe3930818d70713d90f2d40392b87e53fd4f9f689d1c1b3635214aa` (exact match to historical `U_cache.pt`), `34/34` non-MSA tensors (incl. `ref_pos`) bit-identical, `prot_profile_max_abs_diff = 0.0`, `rna_profile_max_abs_diff = 0.998035`.
  - Fixed OFF `MSADrawTape` SHA = `02575f67e77d910436ba81def3bd6fa38b8551bb129751882484d0e3c2cd8057`, active changed RNA rows per cycle = `[234, 241, 284, 161, 194, 435, 171, 389, 158, 373]`.
  - Recomputed ON trunk verified non-identical to OFF trunk: **`zz_max_abs_diff = 693.095093`**, **`ss_max_abs_diff = 643.809937`**.
- **External Wall-Clock & Honest GPU Ledger**:
  - `nobody` GPU external wall: `1,616.61 s` (internal `1,611.48 s`: `off_hard_rsplit 644.92 s`, `on_trunk 129.11 s`, `on_U_u 47.27 s`, `on_U_v 47.31 s`, `on_hard_rsplit 641.08 s`).
  - Root eval external wall: `58.91 s`.
  - **Conditional 4C Total External Wall**: **`1,675.52 s` (`0.465 GPU-h`, strictly `< 2,700 s` cap)**.
  - **Combined Week-1 GPU Total**: `28,609.75 + 1,675.52 = 30,285.27 s` (**`8.413 GPU-h`**; `1,394.73 s` remaining inside `8.80 GPU-h` schedule; **`4,320 s` anomaly reserve = `0 s` used**).

---

## 2. Main 2×2 Results Table (`9ZIF`, Top-1 & Best-5 on `u` / `v`)

| Arm | Set | Top-1 idx (status) | PR-DockQ | Fnat | iRMSD (Å) | LRMSD (Å) | Prot lDDT (RMSD) | RNA lDDT (RMSD) | `Q_upper_strict` | PR Clashes `<2Å / <1.5Å` | Brk / Chiral (CA,C1') / Pierc | Best-5 Q (idx, Fnat) |
|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|
| `OFF_U` | `u` | `2` (`OK`) | `0.017006` | `0.0328` | `23.59` | `70.81` | `0.9234` (`1.25Å`) | `0.4759` (`49.54Å`) | `0.5672` | `15 / 9` | `0/0` · `0/0` · `1` | `0.0220` (`s4`, `0.016`) |
| `OFF_U` | `v` | `2` (`OK`) | `0.005297` | `0.0000` | `32.02` | `72.12` | `0.9155` (`1.23Å`) | `0.4821` (`51.40Å`) | `0.5629` | `4 / 1` | `0/0` · `0/0` · `0` | `0.0087` (`s0`, `0.000`) |
| `OFF_Rsplit_hard` | `u` | `0` (`OK`) | `0.010129` | `0.0000` | `31.22` | `50.01` | `0.9173` (`1.26Å`) | `0.4745` (`51.82Å`) | `0.5449` | `17 / 5` | `0/0` · `0/0` · `0` | `0.0169` (`s3`, `0.000`) |
| `OFF_Rsplit_hard` | `v` | `1` (`OK`) | `0.012466` | `0.0000` | `28.55` | `44.87` | `0.9129` (`1.37Å`) | `0.4753` (`52.06Å`) | `0.5280` | `12 / 4` | `0/0` · `0/0` · `0` | `0.0374` (`s3`, `0.000`) |
| **`ON_U`** | `u` | `0` (`OK`) | **`0.226229`** | **`0.3279`** | **`6.19`** | **`13.13`** | `0.9078` (`1.40Å`) | **`0.7125` (`12.36Å`)** | **`0.7172`** | `29 / 14` | `0/0` · `0/0` · `0` | **`0.2262`** (`s0`, `0.328`) |
| **`ON_U`** | `v` | `3` (`OK`) | **`0.208257`** | **`0.2459`** | **`6.66`** | **`12.09`** | `0.9043` (`1.33Å`) | **`0.7235` (`11.89Å`)** | **`0.6956`** | `51 / 23` | `0/0` · `0/0` · `0` | **`0.2400`** (`s1`, `0.230`) |
| `ON_Rsplit_hard` | `u` | `4` (`OK`) | `0.005289` | `0.0000` | `28.29` | `73.88` | `0.9076` (`1.35Å`) | `0.7303` (`12.06Å`) | `0.7310` | `6 / 0` (`gate=True`) | `0/0` · `0/0` · `0` | `0.0060` (`s2`, `0.000`) |
| `ON_Rsplit_hard` | `v` | `2` (`OK`) | `0.003535` | `0.0000` | `35.84` | `89.92` | `0.9043` (`1.33Å`) | `0.7353` (`11.88Å`) | `0.7217` | `3 / 1` (`gate=False`) | `0/0` · `0/0` · `0` | `0.0384` (`s0`, `0.000`) |

> Note: Selector enforces `oob <= 0.15` and `PR clashes < 2.0 Å <= 50` (`clash_cap_lt2 = 50`). Zero severe clashes (`PR < 1.5 Å == 0`) is enforced at the final interface-recovery decision gate. Geometry scope covers backbone breaks (`C-N / O3'-P`), protein `CA` + RNA `C1'` chirality, and enumerated-bond ring piercing (does not claim all-atom / all-chiral-center perfection). `Best-5` is diagnostic only (includes samples regardless of feasibility).

---

## 3. Full Contrast Decomposition & Pre-Registered Verdicts

| Contrast | Set `u` | Set `v` | Interpretation |
|---|---:|---:|---|
| **`ON_U − OFF_U` (Top-1, no map)** | **`+0.209223`** | **`+0.202960`** | Large no-map interface jump solely from RNA MSA |
| `fixed_idx ON_U − OFF_U` (mean across 5 paired samples) | `+0.155533` (`+0.102..+0.214`) | `+0.178109` (`+0.115..+0.235`) | All `10/10` paired samples improve strongly |
| `fixed_idx ΔRNA_lDDT` (5 paired samples) | `+0.2107 .. +0.2637` | `+0.2291 .. +0.2661` | All `10/10` paired samples rescue RNA fold |
| `selector_shift_on_U` (ON Top-1 vs OFF Top-1 idx on ON) | `+0.035586` (`2→0`) | `+0.072497` (`2→3`) | Native confidence ranker also picks better samples on ON |
| `R_minus_U_OFF` (`OFF_Rsplit − OFF_U`) | `-0.006877` | `+0.007169` | Near zero on misfolded OFF complex |
| **`R_minus_U_ON` (`ON_Rsplit − ON_U`)** | **`-0.220940`** | **`-0.204722`** | **Split 12-DOF H1 rigid docking destroys ON_U interface!** |
| `R_on − R_off` | `-0.004840` | `-0.008931` | Split rigid docking fails equally even with folded RNA |
| **`interaction (ON_R − ON_U) − (OFF_R − OFF_U)`** | **`-0.214063`** | **`-0.211891`** | Strongly negative interaction (`H1` split harms folded RNP) |
| `joint_change_only (ON_R − OFF_U)` | `-0.011717` | `-0.001762` | Joint change does not recover interface |

### Pre-Registered Criteria Check
1. **`rna_fold_improved_both_sets` = `TRUE`**:
   - `u`: `ΔRNA lDDT = +0.2366` (`>= +0.05`), `RNA RMSD 49.54 → 12.36 Å`, `ΔProt lDDT = -0.0156` (`>= -0.02`), `no_new_defects = true`.
   - `v`: `ΔRNA lDDT = +0.2414` (`>= +0.05`), `RNA RMSD 51.40 → 11.89 Å`, `ΔProt lDDT = -0.0112` (`>= -0.02`), `no_new_defects = true`.
2. **`interface_recovery_on_U_both` = `FALSE`**:
   - Despite huge gains (`Q 0.017/0.005 → 0.2262/0.2083`, `Fnat 0.033/0.000 → 0.328/0.246`, `iRMSD 23.6/32.0 → 6.19/6.66 Å`), `ON_U` misses `Q >= 0.23` by `0.0038 / 0.0217` on Top-1 (`v` `Best-5` hits `0.2400`) AND fails the zero severe clash gate (`cl15 = 14 / 23`, `cl2 = 29 / 51`).
3. **`interface_recovery_on_Rsplit_hard_both` = `FALSE`**:
   - Blind 12-DOF split rigid docking on 8 Å `H1` collapses `ON_U` back to `Q = 0.0053 / 0.0035` (`Fnat = 0.000 / 0.000`) because the `116 aa` protein (`~13 kDa`) is misplaced into false high-CC cavities of the `417 nt` RNA (`~135 kDa`).

## 4. Mechanistic Takeaway & Phase 5 Direction
1. **Evolutionary RNA folding (`RNA MSA`) was the primary upstream bottleneck on `9ZIF`**: enabling standard Rfam RNA MSA on the exact same `Raw protenix-v2.pt` host + exact same C10 subsampling tape rescues RNA topology (`50 Å → 12 Å`) and brings the complex to the threshold of acceptable docking (`0.226 / 0.208`, `iRMSD 6.2–6.7 Å`) with **zero map**.
2. **Global split rigid docking on asymmetric low-res Cryo-EM (`H1`) is actively harmful once a fold is near-native**: future EM/wet-lab refinement on folded RNPs must **preserve Protenix's joint complex pose** (local refinement / `T2b` steric clash-relief for the `14–23` severe `<1.5 Å` clashes, or residue-level sparse restraints like CLIP/XL-MS) rather than tearing components apart for global blind 12-DOF search.
