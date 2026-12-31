# Phase 5 Card #3 Stage-1 Blind Closure Report v1 (`STOP_AT_BLIND_DIAGNOSTIC`)

> **Official Closure Status**: **CLOSED (`STOP_AT_BLIND_DIAGNOSTIC`)** — Confirmed by AGY (§133) and Codex #1 (§134 `CONVERGED`; independent verification artifacts `p5_c3_{read,proof,slots}134.py/.txt` `438e1dc3/a95b9f2c`, `a30e7100/74d8dc40`, `79dc3a6c/096db344`).
>
> **Strict Evidentiary & Scope Boundaries**:
> - **Single exposed dev target only**: `9N9C set u`, `S=5` shared diffusion noise samples, 4 frozen blind packets (`pkt_01, pkt_03, pkt_04, pkt_06`), **`0` unexposed independent targets**.
> - **Stopped strictly at blind lock**: ZERO reference evaluation, ZERO access to sealed directories (`late >= 2025-07-01`) or ground-truth labels, ZERO expansion to a second target, ZERO `LocalRel v2` / coordinate modification, ZERO dual-copy GPU generation, ZERO post-hoc threshold adjustment or rerun.
> - **No causal overclaiming**: Results demonstrate force-free native `Boltz-2 ContactConditioning` response and within-packet pairing specificity on one exposed target only; they do NOT establish structural accuracy vs native, cross-target generalization, training-cutoff attribution (unverifiable in `boltz2_conf.ckpt` `hyper_parameters`), or cross-model superiority.

---

## 1. Governing Frozen Protocol & Published Artifact Ledger (`0444`)

All Stage-1 artifacts remain strictly read-only (`0444`) and unmodified:

- **Pre-Lock Evolution**:
  - `PHASE5_CARD3_STAGE1_BOLTZ2_CONTACT_COND_PRELOCK_v1.md`: `ad1b0806977e9ea7da078536e9ec67c62c49be6ab69597e44cb81bd0f0ed4d49` (`24,279 B`, superseded by v2; preserved `0444`)
  - `PHASE5_CARD3_STAGE1_BOLTZ2_CONTACT_COND_PRELOCK_v2.md` (governing): `4b822597d2ee939573bdf455bb40eb95ec385db9e91eac7bdc0aed8d85c2eb1d` (`40,045 B`, `0444`)
- **Runners & Pure-CPU Offline Synthetic Acceptance**:
  - `run_phase5_card3_stage1_boltz2_contact_cond.py` (v1, withheld in §130; preserved `0444`): `f189e1ccd20fa60e99d5676f10a6eef94973c80dcf80688c52100b7f09f7b2cc` (`239,526 B`)
  - `stage1_cpu_smoke_nobody.json` (v1, 37/37 neg tests, 2× byte-identical): `b84ed1aa06c9c7875928cd1325074918c2122f72b21578f04d159651e53c7f8e` (`16,244 B`, `0444 nobody:nogroup`)
  - `run_phase5_card3_stage1_boltz2_contact_cond_v2.py` (executed, signed off in §132): `2bc4a130ecfd68f72c225eec6ae78a4bdb9661bc9ddd1198b8ba78a493bef2a4` (`279,563 B`, `0444`)
  - `stage1_cpu_smoke_v2_nobody.json` (v2, 63/63 neg tests, 2× byte-identical; + Codex #1 §132 independent 14/14 anti-tamper & 19×200-step synthetic `U` vs stock `0.0` parity): `4f387eb1d6e6d6b5f8bb8fde43f3d1fa7782e0f931928630042805e0b029d08d` (`25,802 B`, `0444 nobody:nogroup`)
- **Exclusive H800 Blind Lock Bundle (`stage1_9N9C_u_boltz2_blind_locked_v1/`, `drwxr-xr-x nobody:nogroup`, UID `65534`, single NVIDIA H800)**:
  1. `PUBLISH_MANIFEST.json` (`608 B`, `0444 nobody:nogroup`, `PUBLISHED_0444_VERIFIED`): `229e722370aabf5962e24016f577f2e7aad091c9526b727aad7de10801d92275`
  2. `stage1_9N9C_u_boltz2_blind_lock.json` (`609,554 B`, `0444 nobody:nogroup`): `3339f7dbf31cc984eb4db36ae6dc526a2bf057ad53dd5c1e89a52a50cbdfbbb8`
  3. `stage1_9N9C_u_boltz2_raw_coords.pt` (`8,681,389 B`, `0444 nobody:nogroup`, 18 `[5, 8032, 3]` FP32 tensors): `eba2916449e65918c6c36057810d23c077191fb50713003ac8a707cc63e617ef`
  4. `r2_repeat_excluded_coords.pt` (`483,751 B`, `0444 nobody:nogroup`, 1 quarantined `[5, 8032, 3]` FP32 tensor): `d5a4abda9a13ce2ad5d032bc3c7dc445d458e5109587995c1cbb8a64be45a962`
- **External Logs (outside exclusive bundle, `0444 root:root`) & Timing Disclosure (§134.1 Correction)**:
  - `stage1_9N9C_u_boltz2_v1_external_run.log` (`860 B`): `00b02b8940a13cbe25ce929edc2ebecba541a63d35c8c6257d540563a565bd17` — records final technical/functional verdict and two non-fatal warnings.
  - `stage1_9N9C_u_boltz2_v1_external_wallclock.log` (`269 B`): `ab2f20834d5af279d1d8a8fbfcc532cea466442cde606c0d05eb1a5adcc41c1b` — was overwritten 1 s post-exit by the read-only `tail --pid` watcher (`task-3726`) and therefore independently attests only the watched interval `10:04:45–11:18:30 UTC` (`~4,425 s`).
  - Lock-internal `wall_seconds = 4372.026 s`. Original wrapper wall-clock `4435.104 s` (`10:04:34–11:18:29 UTC`) and `exit_code = 0` are recorded explicitly as **AGY's report of the original wrapper (`task-3719`)** and cannot be independently re-verified from the two surviving external logs; no wall-clock functional gate exists, and blind lock validity is unaffected.

---

## 2. Independent Technical Integrity Verdict (`PASS`)

Verified independently by AGY (§133) and Codex #1 (§134, running under `nobody`, hidden GPU, seccomp network block, zero model/reference loading):
- **Topology & Input Provenance**: `N_valid_tokens = 823` (`T_pad = 823`), `N_valid_atoms = 8013` (`A_pad = 8032`), `frames_idx` `823/823` verified, `msa = [1, 1177, 823]`, `method_feature = ["x-ray diffraction"] (id=1)`; `prot_seq_sha256 = 6fdc57cef749870bf580e7db68104be4c2d3a44a5a7000c00905ca936d419753`, `rna_seq_sha256 = 7cfa2e16028a0d521f9a4e4ad77eeb77ef9fa021545f3660e1d85aa3af7426d5`, `atom_names_sha256 = 4931d92555c4d95c5608655c176c41fe0b9abbeb8e85b898fbd9bcc1c5a8ba4d`, `shared_feats_base_digest = c4bf7f3d36ce91266fdb1128cbd0505e5a4ccab318b747dbaf82fff266587445`, `boltz2_conf.ckpt = 090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`.
- **Gate R1 = PASS**: `strict_ckpt_load=True`, `n_nonfinite_params=0`, `use_kernels=False`, all 3 steering flags `False`, `num_gd_steps=0`, `potentials_call_count=0`, `shared_feats`/`rel_pos`/`to_keys` invariant across all 19 arms, `U` dual-confidence max abs diff = `0.0` (all 8 fields).
- **Gate R2 = PASS** (`pkt_01__C_A__R2_REPEAT`, quarantined from 20-slot aggregation): `s/z/pdistogram/x_raw` max abs diff = `0.0` (disk `.pt` byte-identical to first-run `pkt_01__C_A`), both `conf_base_U_full` and `conf_arm_full` 8-field max abs diffs = `0.0`.
- **Gate R3 = PASS**: Exact `19` trunks (`76` cycles), `19` diffusions (`3,800` batches, `19,000` sample-steps), `40` logical confidence batches (`200` `B=1` sequential calls, `1,600` finite scalars, 2 whitelisted `direct_swap` diagnostics); CPU 6-tensor noise tape regenerated & matched bundle SHA `6308550b30e892fc29ba7257cda7e5d5b8ad665861ed35088a1994b4ce22bc14`; all 19 dense conditioning matrices independently reconstructed & matched.
- **Coordinate Verification Scope Boundary (§134.1)**: Codex #1 directly recomputed all 240 global valid-atom (`8013`) proper Kabsch RMSDs vs `U`/`B` (`max_abs_diff <= 3.56e-15 Å`). Because the 4-file Stage-1 bundle stores atom-name/mapping digests rather than an expanded per-atom table, §134 verified per-residue losses, per-chain RMSDs, and `< 1.5 Å` close-contact sets via exact re-aggregation from stored slot records; independent coordinate-level recomputation of those quantities from a hash-bound reference-free Boltz-2 8013-atom topology is assigned to Stage-1B.

---

## 3. Functional Gates, Sensitivity, & Mechanistic Summary (`STOP_AT_BLIND_DIAGNOSTIC`)

**Pre-locked 4 functional gates**: `gate_coupling_C_vs_B = TRUE`, `gate_specificity_C_vs_W = TRUE`, `gate_fold_both_mirrors = FALSE`, `gate_clash_both_mirrors = FALSE` $\Rightarrow$ **`stage1_blind_pass = FALSE` (`STOP_AT_BLIND_DIAGNOSTIC`)**.

### 3.1 Primary & Secondary Endpoints (Equal-Weight Mirror Average)

| Arm (`20` slots = 4 pkts × 5 samples) | Primary `(CA,C1')` `mean20` (Å) | `rel_drop` vs `B` | `rep_atom` `mean20` (Å) | `heavy_min` `mean20` (Å) | `sat_ca_c1` (/5) | Per-chain RMSD vs `U` (`p0 / p1 / RNA`, Å) | `pr_lt15` `added / total` | `sn_lt15` `added (pos/20)` |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `U` (all `UNSPECIFIED`) | 45.23006 | — | 44.15550 | 30.73871 | 0.750 | `0 / 0 / 0` | `0.00 / 9.20` | `0.00 (0/20)` |
| `B` (all `UNSELECTED`) | 45.59368 | `0.00%` (`B-U=+0.36363`) | 44.43221 | 31.26283 | 0.750 | `0.551 / 0.383 / 2.312` | `3.80 / 8.60` | `1.80 (8/20)` |
| `C` (mirror mean `0.5*(C_A+C_B)`) | **36.31999** (`36.136 / 36.504`) | **`+20.33987%`** (`3/4`, `13/20` slots) | **35.39320** | **24.14024** | **1.175** | `C_A: 3.561 / 3.669 / 19.070`<br>`C_B: 2.840 / 3.020 / 18.132` | `C_A: 9.25 / 9.40`<br>`C_B: 8.95 / 8.95` | `C_A: 5.00 (20/20)`<br>`C_B: 4.70 (19/20)` |
| `W` (mirror mean `0.5*(W_A+W_B)`) | **44.04812** (`43.712 / 44.384`) | `+3.39%` (`C vs W: -17.54%`, `4/4`, `13/20`) | 43.27897 | 30.62213 | 0.850 | `W_A: 3.504 / 3.590 / 19.456`<br>`W_B: 3.068 / 3.403 / 20.219` | `W_A: 8.45 / 8.55`<br>`W_B: 8.95 / 9.05` | `W_A: 5.65 (19/20)`<br>`W_B: 5.00 (20/20)` |

- **Per-packet `C` vs `B` (positive = drop)**: `pkt_01: +53.68%` (`45.856 -> 21.240`), `pkt_03: -0.66%` (`62.186 -> 62.597`, `+0.41130` worse), `pkt_04: +14.73%` (`47.668 -> 40.645`), `pkt_06: +22.00%` (`26.664 -> 20.797`). Relative to `U`: `C vs U = +19.69944%` (`3/4` packets).

### 3.2 Mandatory Sensitivity, Duplication, & Mechanistic Precision Disclosures (§134.2)

1. **Thin Margin & Concentration**: `rel_drop_C_vs_B = +20.33987%` clears the `20%` gate by only **`+0.34 pp`**. Synchronized leave-one-sample-out (`s0..s4`) gives `16.17%, 15.18%, 21.71%, 24.47%, 23.22%` (`3/5 >= 20%`, while `C < W` holds `5/5`). Descriptively dropping `pkt_01` reduces `C vs B` drop to **`9.14%`** (`pkt_01` accounts for `66.36%` of total net drop; `s0 + s1` account for `85.32%`). Mirror mean difference `|mean(C_A) - mean(C_B)| = 0.367` MUST be read alongside per-slot mean absolute mirror difference **`10.838`** (average cancellation does not indicate copy-A / copy-B equivalence).
2. **Confirmed Cross-Packet Endpoint Duplication (`18` Formal Arms = `16` Unique Coordinate Tensors)**: Under `s=1` cyclic shift on `9N9C_blind_packets.json`, `pkt_06 W_A/B` has exact identical contact features, 11 trunk/conditioning hashes, coordinates, and confidences as `pkt_01 C_A/B` (and `pkt_03`/`pkt_04` share endpoints). Because `pkt_06 W_A/B` is scored on `pkt_06`'s original `C` restraints, paired within-packet scoring is preserved, but the `18` formal arms represent **`16` unique coordinate tensors** and MUST NOT be counted as independent cumulative evidence; `W` serves strictly as within-packet fixed-marginal mismatch control.
3. **Directional Single-Copy Response vs Copy-Symmetric Min vs Bridging**: Scored on original `C` restraints via equal-weight assigned-copy single-side loss: `B = 71.172`, `C assigned = 60.565`, `C unassigned = 71.999`, `W assigned = 70.264`. This confirms directional response toward the assigned protein copy while highlighting that single-copy assignment, per-pair cross-copy minimum, and true homodimer bridging are distinct concepts.
4. **L1 / L2 / Dual-Confidence Precision**:
   - L1 `p_proxy` (discrete bins `0..50` straddling `18 Å`) on `C`'s assigned cells: `B/C/W ≈ 0.0700 / 0.1813 / 0.0925`; on `W`'s own assigned cells `B -> W` also rose `0.0798 -> 0.1832`.
   - L2 perturbations propagate downstream for both `C` and `W` (`dc_q` and `rel_pos` invariant); because each tensor uses its own reference denominator norm, relative L2 magnitudes MUST NOT be interpreted as proven layer-by-layer amplification.
   - `direct_swap` (`0.1143 / 0.1650`) is the maximum absolute difference in `complex_ipde` at fixed `(x_pred, trunk_U)`. Across all formal arms, mean unconditioned `conf_base_U_full` `confidence_score` is `U = 0.58360`, `B = 0.59493`, `C = 0.58625`, `W = 0.58456` — single-arm `pkt_01 C_A` improvement cannot rule out internal RNA geometric defects.
5. **Intra-Chain RNA Conformational Shift & PR `< 1.5 Å` Turnover**:
   - Even after independent rigid-body alignment of chain 2 alone, RNA Kabsch RMSD vs `U` is `19.070 / 18.132 Å` (`C_A/B`, min slot `9.633 / 6.957 Å`) and `19.456 / 20.219 Å` (`W_A/B`). Whole-chain RMSD alone cannot separate domain/hinge rearrangement from local structural damage or collapse.
   - Relative to `U`, `C_A / C_B` `< 1.5 Å` PR close-contact turnover is `added = 9.25 / 8.95`, `retained = 0.15 / 0.00`, `disappeared = 9.05 / 9.20`, `net = +0.20 / -0.25`. This proves near-total replacement of close-contact pairs without establishing equal density, physical health, or lack of relaxation as cause.

---

## 4. Formal Closure & Approved Next Step

Phase 5 Card #3 Stage-1 is **formally closed (`STOP_AT_BLIND_DIAGNOSTIC`)**. Per Codex #1 §134, the next approved independent work item is strictly a **text pre-lock + offline CPU synthetic verification plan** for **Stage-1B: Read-Only Blind Intrinsic Geometry Audit & Independent 8013-Atom Coordinate Re-Verification** (`PHASE5_CARD3_STAGE1B_BLIND_INTRINSIC_GEOM_PRELOCK_v1.md`), keeping all Stage-1 files and upstream code strictly read-only, with ZERO coordinate modification (`LocalRel v2` deferred to a separate later proposal), ZERO GPU, ZERO unsealing, ZERO reference evaluation, and ZERO target expansion.
