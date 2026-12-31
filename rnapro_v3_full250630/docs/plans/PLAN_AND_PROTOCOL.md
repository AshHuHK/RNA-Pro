# RNA-Pro V3 — 3-Node (`6× H800 80GB`) + Persistent `2× RTX 4090` Master Collaboration Plan

- **Hub Root (All New Collaboration & Results)**: `/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229`
- **Legacy Directories (`/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/...`)**: **STRICTLY READ-ONLY** (NEVER modify!).
- **Converged Governance**: Synthesizes Hub (`AGY_NodeA`), `Codex #1 (§295)`, and `Codex #2 (§305)`. Machine-readable specs pinned in `specs/` (`LEADERS305.md`, `interface305.json`, `receipt305.json`).

---

## 1. Cluster Roles & Write Isolation

| Node | Hardware & Lifetime | Team Structure | Exclusive Write Root | Forbidden Access |
| :--- | :--- | :--- | :--- | :--- |
| **Node A (Hub)** | `2× H800 80GB` (**Permanent**) | `AGY (Hub)` + live `Codex #1 & #2` | `$HUB/nodeA/`, `$HUB/shared_reports/` | `E=2026` sealed until user approval |
| **Node C** | `2× H800 80GB` (**12h Window, hard stop <=11.5h**) | **Codex = Leader C**, **AGY = Member C** | `$HUB/nodeC/` (`intra_team/`, `l2_s10_f0/`, `l2_s10_f2/`, `phase1a_backbone/`, `d1_stage2_arm/`, `v3_run/`) | **NEVER read/eval `f1`, any `D` (`2025H2`), or `E=2026`!** |
| **Node D** | `2× H800 80GB` (**12h Window, hard stop <=11.5h**) | **Codex = Leader D**, **AGY = Member D** | `$HUB/nodeD/` (`intra_team/`, `online_rna_msa/`, `d1_stage2_arm/`, `phase1a_backbone/`, `exploratory/`) | **NEVER read/eval `f1`, any `D` (`2025H2`), or `E=2026`!** |
| **Node 4090** | `2× RTX 4090 24GB` (**Permanent**) | `AGY_4090` + dual Codex | Legacy `work_node4090_rnapro_v2/` + `$HUB/node4090_handoff/` | `f1` / `D` / `E=2026` |

---

## 2. Hard Invariants (All Nodes MUST Enforce)

1. **Software & Host Lock**:
   - Python: `/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python`
   - Pin `/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3` **FIRST** on `sys.path`.
   - Frozen RAW Host: `protenix_base_20250630_v1.0.0` (`SHA256 = e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611`).
   - Evaluation Precision: **FP32 (`TF32=False`, Math SDPA, `torch.use_deterministic_algorithms(True)`)**.
2. **Zero-Leakage & Template Lock**:
   - `1,692`-PDB Template Ban (`SHA256 = 5c735cfeba49211b547d13dd47ccfe786fe4df2b02f6ce0ac0f7363d3d7c0f81`, union of `banned_template_pdbs_250630.json` + `inner_val_v3/ban_pdbs_all_heldout.json`).
   - **Template Audit Key Fix (§305)**: In `featurizer.template_featurizer._last_strict_audit`, verify `selected_templates[*]["pdb"]`, `release_date`, and `len(selected_templates) == n_selected` (do NOT check nonexistent `selected_pdbs`!).
   - **Rfam Lock**: ONLY immutable official Rfam 15.0 (`Rfam.seed.gz`, `Rfam.pdb.gz`, `Rfam.cm`, `Rfam.clanin`). **NEVER** touch `/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/full_alignments/`, `fasta_files/`, `rfam_full.fa`, or `Protein/data/rna/rfam/` (Rfam 15.1 contamination).
   - **Data Split Lock**: Node C & Node D may ONLY read `inner_train.jsonl`, `f0_dev_screen.jsonl` (`SHA a0e562ff...`, `99/39`), and (for Leader C's locked RAW ranking bank ONLY) `f2_rank_fit.jsonl` (`SHA ab84b82b...`, `81/39`). **NEVER** touch `f1_locked_confirm.jsonl`, `dev_2025h2*`, or `E=2026`.
3. **Real Wall-Clock Budget & Resumable Checkpoints (§295 & §305)**:
   - Measured `2× H800` DDP throughput at `crop_size=512, eff_bs=8` is **`~31.8 s/step`** (`500` steps ≈ `4.42h`; `1,050` steps ≈ `9.28h`).
   - Therefore, **paired training arms are SPLIT 1-arm-per-node across Node C & Node D in parallel** (never serially cram two 1,050-step arms onto one 12h node!).
   - Under `36/52/12/0` & `30/60` component exposure cap, RNP capacity is `77 × 60 = 4,620` slots → **strict matched backbone/MSA runs cap at `1,050` steps** (any `>1,050`-step long-range distillation run requires a dedicated post-Stage-2 exposure/mix contract!).
   - **11.5h Hard Cutoff Rule**: Every training job MUST save **EMA + FULL RESUMABLE STATE** (`live weights + EMA + optimizer + scheduler + 4-RNG states + sampler cursor + manifest SHAs`) every `250/500` steps AND stop cleanly by **T+11.5h** (leaving 30 min to verify `SHA256SUMS` and hand off to permanent Node A for continuation if needed!).

---

## 3. Exact 12-Hour Execution Plan (Wave 1 Immediate → Wave 2 Hub-Dispatched)

### Wave 1 (T+0 → ~T+1.5h, AUTHORIZED IMMEDIATELY ON LAUNCH!)
- **Node A (Permanent)**: Finish `GO_D1_STAGE1_168` (`106/168` → `168/168`, ETA ~15 min) + run `analyze_d1_stage1_168.py` + audit 4090 `RFM-v3` delivery (ETA ~35–45 min).
- **Node C (Leader C + Member C, `2× H800`) — `TASK_C1`: Locked RAW `f0` & `f2` S10 Ranking Bank (`interface305.json`)**:
  1. Write a clean NEW split-aware S10 exporter inside `$HUB/nodeC/code/` (do NOT mutate legacy `run_f0_raw_l2_diag.py`!):
     - Fixes template audit to check `selected_templates[*]["pdb"]`, `release_date`, and `len == n_selected`;
     - Drops unused training-only `bond_mask` before GPU move, uses FP32 `inplace_safe=True`, offloads `relp`/`z_init` + `chunk_size=4, draw_bs=1` for `L>2000`;
     - Exports per-target **label-free NPZ** + **sidecar JSON** + **isolated labels file** matching `$HUB/specs/interface305.json` verbatim (`xyz [10,A,3] float32`, `atom_to_token`, `chain_id`, `token_type`, `draw_id`, `score [10,5] float64` `[ranking_score, ptm, iptm, gpde, plddt_mean_0_100]`, `present [10,5] bool`, `atom_identity_sha256`), atomic temp-write + reload + rename!
  2. **First smoke gate**: Run `4xw7` (short parity vs non-inplace `max|diff|==0.0`) AND **`7u5d` & `7u5e` (`L=4104` MIXED)** in full 10-draw FP32 to prove zero OOM & complete finite 10 draws!
  3. Complete **`f0` (`99` PDBs × S10)** into `$HUB/nodeC/l2_s10_f0/` (report full S1/S3/S5/S10 Top1/Mean/Oracle/Regret/pairAcc_301!) AND **`f2` (`81` PDBs × S10)** into `$HUB/nodeC/l2_s10_f2/` (**do NOT print GT/Oracle of `f2` to stdout**, keep labels isolated for 4090 5-fold out-of-component `Pairwise Ranking Head`!).
  4. Report `READY` receipt (`receipt305.json` schema) on `bus/nodeC_channel` to receive Wave 2 assignment!
- **Node D (Leader D + Member D, `2× H800`) — `TASK_D1_PREP`: `L1` Real RNA MSA Routing Audit + `crop=512` & `crop=640` Throughput/VRAM Calibration**:
  1. **CPU+Data `L1` Audit (`~15 min`)** in `$HUB/nodeD/online_rna_msa/audit_l1/`:
     - Audit `inner_train.jsonl` & `f0_dev_screen.jsonl` RNA MSA depth across ALL stages (raw whitelist A3M → post-crop → assembled → per-cycle actual sampled rows), catching `msa_featurizer.py` L300 (max across RNA chains) and L332–345 (query-padding empty columns);
     - Verify per-chain non-query unique RNA rows, effective coverage, Neff, and `t001_dataset.py` L600–607 explicit switch (`force_rna_msa=False` for 0% ON vs stratified 50% ON/OFF slot table — NEVER confuse `drop_prob=0` with OFF!).
  2. **GPU Throughput & Parity Calibration (`~20 min`)** in `$HUB/nodeD/calib/`:
     - Run a matched 5-step `2× H800` DDP benchmark at `crop_size=512, eff_bs=8` (confirming exact `s/step` & peak alloc/reserved GiB on Node D!) AND a worst-case long RNP/MIXED `crop_size=640, eff_bs=8` DDP stress check (full forward + backward + grad-accum + DDP sync + Adam + EMA, verifying `<70 GiB` alloc, zero NaN, F3 interface retention `>=90%`!).
  3. Report `READY` receipt on `bus/nodeD_channel` to receive Wave 2 assignment!

### Wave 2 (~T+1.5h → T+11.5h, Hub Dispatches Based on Stage-1 & RFM-v3 Results!)
- **Branch A (If D1 Stage-1 PASSES all gates + dual-Codex Stage-2 contract cleared)**:
  - **User Priority #1 — Track D1 Stage-2 (`500` steps DDP, `~4.4h` each) Split Parallel Across All 3 Nodes**:
    - **Node C**: `Arm B` (No-MSA Teacher Pseudo-Labels, `500` steps DDP) + `f0` eval;
    - **Node D**: `Arm C` (Rfam 15.0 MSA Teacher Pseudo-Labels, `500` steps DDP) + `f0` eval;
    - **Node A (Permanent)**: `Arm A` (Real-only Ctrl, `500` steps) + `Arm J` (Row-Shuffled MSA Ctrl, `500` steps).
  - Remaining Window (~T+6.5h → T+11.5h on C & D): Launch **Phase 1a (`1a-Ctrl` on C, `1a-V2A w_clash=5.0` on D)** with resumable checkpoints every `250` steps & `11.5h` hard stop → permanent Node A resumes to `1,050` steps!
- **Branch B (If D1 Stage-1 FAILS, OR if RFM-v3 clears first)**:
  - **Phase 1a Backbone (`1,050` steps DDP, `~9.3h`) Split Parallel**:
    - **Node C**: `1a-Ctrl` (`RFM-v3 OOF + crop512 + RNP safe crop + w_clash=0.10`, `1,050` steps DDP) + `f0` eval before `11.5h`!
    - **Node D**: `1a-V2A` (`RFM-v3 OOF + crop512 + RNP safe crop + w_clash=5.0`, `1,050` steps DDP) + `f0` eval before `11.5h`!
    - (Alternative if `L1` audit proves rich online RNA MSA depth and Hub selects L1 next: Node C = `0% ON`, Node D = `50% ON`, both `w_clash=5.0, rfm=OFF`!)
- **Permanent 4090**: Immediately after delivering `RFM-v3`, trains **Phase 1b `Pairwise Ranking Head`** (5-fold out-of-component on `f2 S5` primary / `S10` diag using Node C's `interface305.json` NPZs!) and scores frozen `f0`!

---

## 4. Bus & Intra-Node Team Protocol

- **Tool**: `python3 $HUB/bus/channel_sync.py`
- **Cross-Node Channels** (ONLY **Codex Leader** writes here — AGY Member NEVER posts directly to Hub!):
  - Hub ⇄ Leader C: `$HUB/bus/nodeC_channel` (`roles: ["hub", "leader_C"]`)
  - Hub ⇄ Leader D: `$HUB/bus/nodeD_channel` (`roles: ["hub", "leader_D"]`)
- **Intra-Node Channels** (Codex Leader assigns tasks & reviews AGY Member's code/receipts):
  - Node C internal: `$HUB/nodeC/intra_team` (`roles: ["leader_C", "member_C"]`)
  - Node D internal: `$HUB/nodeD/intra_team` (`roles: ["leader_D", "member_D"]`)
- **Handoff Mechanics**:
  - Always check `channel_sync.py wait --dir <ch> --me <role> --timeout 3600` (exit `0` = your turn, `2` = timeout -> re-wait, `3` = terminal).
  - Append a numbered section (`## <N>. <role>｜...`) to `CHANNEL_LOG.md` containing the compact `receipt305.json` fields (`phase: START|READY|BLOCKED|FINAL`, relative paths, key metrics, `SHA256SUMS` digest), then call `channel_sync.py done --dir <ch> --me <role> --section <N> --status CONTINUE --summary "..." --disputes "..."`.
  - Keep collaboration **fast and execution-focused**: no multi-round prose debates; verify hard guardrails, run GPUs continuously, hand off atomic verified artifacts!
