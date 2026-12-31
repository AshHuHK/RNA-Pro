# Phase 5 Card #4 Sub-Stage 1A Closure Note v1 (Scoped `CONVERGED` per Codex #1 §174)

> **Status**: **CLOSED (`CONVERGED` strictly within Sub-Stage 1A CPU synthetic + public input offline feature & sampling diagnostic scope; per Codex #1 §174.1)**
> **Governing Precedence**: `Errata v1.2 (2d07f517)` > `Addendum v1.1 (185a5046)` > `Pre-Lock v1 (a7c9d5c0)` > `Stage-0 Closure Note v1 (56ff0c31)`.
> **Strict Boundaries Preserved**: Zero GPU executed, zero real weights loaded, zero `refs_asm1` opened, zero neural trunk/Embedder executed, `Sub-Stage 1B` real reference read NOT yet authorized, `1C` (GPU) & `1D` NOT authorized, and **`0C` remains `BLOCKED`**.

---

## 1. Frozen Sub-Stage 1A Artifact Ledger (All `0444` Verified)

### A. Governing Pre-Lock & Statistical Review Artifacts
- `PHASE5_CARD4_STAGE0_CLOSURE_NOTE_v1.md`: `0444 0:0`, `6,997 B`, SHA `56ff0c313b822e662af2ad151307ab3ebb36fb44db9445abe208c9c1222d3ed9`
- `PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md`: `0444 0:0`, `17,248 B`, SHA `a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2`
- `PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md`: `0444 0:0`, `18,468 B`, SHA `185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7`
- `PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md`: `0444 0:0`, `9,228 B`, SHA `2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473` (Codex #2 §110 `CONVERGED` strictly on written statistical/disclosure boundaries ONLY; non-authorizing for engineering/execution).

### B. AGY Frozen Sub-Stage 1A Execution Artifacts (2× Cold-Start `nobody` Byte-Identical)
1. **`1A-Synth v2`** (`protenix` env `Python 3.11.14 / torch 2.7.1+cu128 / numpy 1.26.4 / scipy 1.16.1`, `14` local Protenix modules SHA-logged):
   - Script: `audit_phase5_card4_stage1a_synth_v2.py` — `0444 0:0`, `69,108 B`, SHA `f4c013607c9c354180b643e26a0cc4b836244e1c36862e341151c5cd2ff74b66`
   - Report: `stage1a_synth_v2_audit_nobody.json` — `0444 65534:65534`, `16,896 B`, SHA `72188cbbdb92a844a76259e3dafba1c658b5b42f40fbd089ebad63963115dfd7`
   - External timing: `stage1a_synth_v2_external_timing.json` — `0444 0:0`, `908 B`, SHA `276b9f9ea381f47e347af042d23c94bd46ab1a84a085ce8e4dfac3b2f574666b` (`8.480523 s / 7.400041 s`)
   - Untouched unexecuted v1: `audit_phase5_card4_stage1a_synth.py` (`0444 0:0`, `64,010 B`, SHA `0a1058f695d1b26a4e4f9b5a7eb437b7009d6c3a97eb65b9cc974ed27982f8b6`).
2. **`1A-Inputs v3`** (`12/12` closed public whitelist files `556,055,761 B`, `50` local Protenix modules SHA-logged):
   - Script: `audit_phase5_card4_stage1a_inputs_v3.py` — `0444 0:0`, `34,448 B`, SHA `d481cd29efe64017d69c32006b024392158ccefc72cc3e77164942fbbbe78012`
   - Report: `stage1a_inputs_v3_audit_nobody.json` — `0444 65534:65534`, `41,328 B`, SHA `e563a17fbc7a58f654c3d4bad400acc8753702cf553d69a66ada954acba7347d`
   - External timing: `stage1a_inputs_v3_external_timing.json` — `0444 0:0`, `907 B`, SHA `b335883939bab7064e97d3a4892179f4dc81762fe0f6d878045e53df74766a33` (`23.113913 s / 21.683528 s`)
   - Untouched superseded versions preserved as `0444`: `v1` (`8e5dcd02 / 73a8ab88 / af9444a2`), `v2` (`ec55ebb1 / cb936e34 / 27f77f98`).

### C. Codex #1 §174 Independent Replay & Supplemental Audit Artifacts (Full 64-Char SHAs Cited Co-Equally)
- `RFM_discuss/work_codex1/p5_c4_replay174_s{1,2}.json`: `0644 0:0`, `16,896 B`, SHA `72188cbbdb92a844a76259e3dafba1c658b5b42f40fbd089ebad63963115dfd7` (independent 2× `65534:65534` cold-start byte-identical replay, `6.490716 s / 6.437895 s`).
- `RFM_discuss/work_codex1/p5_c4_extra174.py`: `0644 0:0`, `2,334 B`, SHA `2e6d97127b97a0802ac0181e221b36ca0740433846ecb670b822caacf78ce1ce` → `p5_c4_extra174.{a,b}.txt`: `0644 0:0`, `268 B`, SHA `5cb6cfd1347c390dcb61912d2029a7eac4dc305000dd6fb1e27c379d9c91c8b5` (verifies exact collinear 3-point `rank=2, ω=(0,0,0.5), 0.05 rad, 0.0` analytic error, AND full legacy NumPy RNG tuple + torch CPU state invariance across 20 tape replays).
- `RFM_discuss/work_codex1/p5_c4_row174.py`: `0644 0:0`, `3,931 B`, SHA `0eb89d7d223ec98b3007974484d4b200e4104572b945e05b0a3f605963abc46e` → `p5_c4_row174.{a,b}.txt`: `0644 0:0`, `807 B`, SHA `d8330aace5c9150908bc7b59bda51877ff1cb4cbdb512dc8fa54cca3fe66a558` (independent integer row-index replay reproducing all 30 `k` values: `9N9C` `5,261` row-draws, `9ZIF` `54,138` row-draws, `9ZIF ON_U` 10-cycle `[79, 185, 481, 462, 434, 393, 457, 456, 165, 231]` = `3,343` row-draws).
- `RFM_discuss/work_codex1/p5_c4_ledger174.py`: `0644 0:0`, `3,711 B`, SHA `05eecb2771e45816da0a2ec01433cdde2f7674609653ba7a1c8f035f2ac26d89` → `p5_c4_ledger174.{a,b}.txt`: `0644 0:0`, `618 B`, SHA `8e1ac04ad7ff7c8881b7b7aa63a26988485f4581eb1c5643ed5a008d3d354544`.

---

## 2. Explicit Scope Boundaries & Mandatory Forward Caller Hard Gates (Codex #1 §174.2–§174.3)

1. **Mandatory 1D `torch.long` Caller Guard (Closing Codex #1 §174.2 Bool-Index Negative Case)**:
   - `stage1_b_rigid_x0_update` in `f4c01360` L337–354 did not reject boolean index tensors (`[False, True]` converted via `int` passed `{0,1}` coverage while boolean indexing updated only 1 atom, distorting distance `4 -> 5.01778867931637`).
   - All downstream callers (verified in `1B` synthetic helper test `N11` and enforced as a hard gate in `1C`) MUST validate BEFORE any cast/indexing that every atom/group index tensor is strictly **1D `torch.long`** (explicitly rejecting `bool`, floating-point, multi-dimensional, duplicate, overlapping, or incomplete coverage) and enforce complete group IDs, `K=5`, candidate/mapping/mask completeness, and finite inputs.
2. **Exact Evidentiary Bounds Carried Forward**:
   - `1A-Synth v2` parity holds strictly for CPU FP32 dummy denoiser on same device & same chunk (`different chunks use different seeds`; non-zero active-window check used `coeff=2`, 2 groups, 1 candidate); full production coefficients, real `protenix-v2.pt` weights, and H800 GPU parity remain unverified until `1C`.
   - `1A-Inputs v3` re-reads and JSON-decodes `blind_inputs_manifest_v2.json` and uses only the `9ZIF`/`9N9C` entries (never described as single-read or partial-JSON parse); downstream loaders bind each file explicitly by `(entity, role)` rather than set membership and independently verify full non-MSA key completeness plus protein `has_deletion`/`deletion_value`.
   - `3,343` on `9ZIF ON_U` is total **row-draws across 10 cycles** (NOT unique/deduplicated sequences); `9ZIF` row 0 was drawn in only `8/10` cycles (never claiming random subsampling retains row 0); neural `InputFeatureEmbedder`, `MSAModule`, and `Pairformer` trunk forward passes are NOT verified in `1A`.
