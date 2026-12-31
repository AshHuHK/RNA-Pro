#!/usr/bin/env python3
"""Task B2 (`W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP`):
Read-Only Audit & Structured Inventory of Local Pre-`2025-06-30` Experimental Hints &
Multi-Conformer Distillation Assets Compatible with `v3_tfg_core.py`.

Hard Inclusion / Exclusion Contract:
  - STRICTLY READ-ONLY on all upstream directories.
  - STRICTLY `release_date <= 2025-06-30` ONLY!
  - INCLUDES ONLY:
      1. Chemical probing & multi-conformer switches (`DANCE-MaP`, `RMDB` dual-reagent SHAPE/DMS,
         `ArchiveII` 609 dual-reagent `2A3+DMS`, `S11` natural SAM-I SHAPE, `B04` PrismNet icSHAPE,
         `R06` RMDB riboswitch titrations, verified `<=2025-06-30` multi-conformer PDB switches)
      2. Bimodal / ensemble distance distribution (`DEER` / `XSI` `Ensemble-W2`, `KtA`, `5E54/5SWE`)
      3. Cryo-EM density (`cryoFM-emdb` full maps vs missing independent half-maps A/B, `X02` `EMD-22478`)
      4. NMR (`X01` BMRB/wwPDB RNA-containing NOE restraints verified `<=2025-06-30`, `2K96/2KOC` RDC,
         `7NEJ` RNA-DNA `X09`)
      5. SAXS / SANS (`U4` SASBDB `SASDGV2/SASDGW2` RNP SANS, `X03` SASBDB)
      6. MOHCA-seq (`R07` `3IRW/3P49` + Round 2 `RNAPZ6/4GXY`, `RNAPZ5`, `TRP4P6`, `CL1LIG` — faithfully
         tagged Tier 3 DO_NOT_USE_STANDALONE_3D_TFG based on Round 2 V3 falsification!)
  - STRICTLY EXCLUDES (machine-asserted ZERO rows in output!):
      `SHARC`, `Tb-seq` (`R09`), `MC-BlindTest`, `D_2025H2`, `E=2026`, `Sealed71`, `Lockbox`,
      `Rfam 15.1`, and ANY entry with `release_date > 2025-06-30` (e.g., `post_2025_06_30_redacted` `2025-07-16`).
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
EXPD = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/experiment_data/all_data_v1")
EMDB_ROOT = Path("/inspire/ssd/project/sais-bio/public/lism/cryoFM-emdb")
TFG_ROOT = ROOT / "work_v3_multimodal_tfg_20261225"
CODEX1_DIR = ROOT / "work_node4090_rnapro_v2/codex1_gpu0"
CAT_8473 = ROOT / "group_sync_20261218/work_codex2/phase0_346/preview/catalog.jsonl"
OUT_DIR = HUB / "node4090/w4_pae_and_stage2_prep"

CUTOFF = "2025-06-30"
FORBIDDEN_SUBSTRINGS = (
    "sharc",
    "tb-seq",
    "tb_seq",
    "tbseq",
    "r09",
    "mc-blindtest",
    "mc_blindtest",
    "sealed71",
    "lockbox",
    "2025h2",
    "d_2025h2",
    "e=2026",
    "rfam 15.1",
    "rfam15.1",
    "post_2025_06_30_redacted",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pre2506_pdb_dates() -> Dict[str, Dict[str, Any]]:
    """Map lowercase pdb_id -> {release_date, domain, n_tokens} strictly <= 2025-06-30."""
    out: Dict[str, Dict[str, Any]] = {}
    with CAT_8473.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            dt = str(r["release_date"])
            assert dt <= CUTOFF
            out[str(r["pdb_id"]).lower()] = {
                "release_date": dt,
                "domain": r.get("domain", ""),
                "n_tokens": int(r.get("n_tokens", 0)),
            }
    return out


def assert_clean_record(rec: Dict[str, Any]) -> None:
    """Hard gate: zero forbidden strings & strictly <= 2025-06-30."""
    dt = str(rec["release_or_pub_date"])
    assert len(dt) == 10 and dt <= CUTOFF, f"Date violation in {rec['asset_id']}: {dt} > {CUTOFF}"
    blob = json.dumps(rec, ensure_ascii=False).lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        assert bad not in blob, f"FORBIDDEN TOKEN `{bad}` leaked into asset `{rec['asset_id']}`!"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdb_dates = load_pre2506_pdb_dates()

    # Load verified prior audit JSONs (strictly read-only!)
    d2_inv_p = CODEX1_DIR / "d2_inventory_pre202506.json"
    d2_inv = json.loads(d2_inv_p.read_text(encoding="utf-8"))
    v3_core_p = TFG_ROOT / "shared_engine/v3_tfg_core.py"
    v3_core_sha = sha256_file(v3_core_p)

    # Audit X01 NMR entries intersecting pre-2025-06-30 RNA/RNP catalog
    x01_qc_p = EXPD / "runs/X01/entry_qc.tsv"
    x01_rna_eligible: List[Dict[str, Any]] = []
    x01_total_eligible = 0
    if x01_qc_p.is_file():
        with x01_qc_p.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row.get("status") in ("eligible", "legacy_original_checked_separately"):
                    x01_total_eligible += 1
                    pid = str(row.get("pdb_id", "")).strip().lower()
                    if pid in pdb_dates:
                        x01_rna_eligible.append({
                            "pdb_id": pid,
                            "release_date": pdb_dates[pid]["release_date"],
                            "domain": pdb_dates[pid]["domain"],
                            "verified_proton_NOEs": int(row.get("verified_proton_NOEs") or 0),
                        })

    # Audit mcext / mcext_v2 / mcext_v3 strictly filtering every member PDB <= 2025-06-30!
    mc_verified_groups: List[Dict[str, Any]] = []
    mc_excluded_post2506: List[str] = []
    for fn in ("mcext.jsonl", "mcext_v2.jsonl", "mcext_v3.jsonl"):
        mp = ROOT / "RFMcoFold_multiconf_20261209/data" / fn
        if not mp.is_file():
            continue
        for line in mp.open("r", encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            # Extract all member PDB IDs inside conformers
            member_pdbs: Set[str] = set()
            for conf in r.get("conformers", []):
                for key in ("rep_pdb", "pdb_id"):
                    v = conf.get(key)
                    if isinstance(v, str) and len(v) >= 4:
                        member_pdbs.add(v[:4].lower())
                for m in conf.get("members", []):
                    if isinstance(m, str) and len(m) >= 4:
                        member_pdbs.add(m[:4].lower())
                    elif isinstance(m, dict):
                        pv = m.get("pdb_id") or m.get("pdb") or m.get("id") or ""
                        if len(str(pv)) >= 4:
                            member_pdbs.add(str(pv)[:4].lower())
            # Only keep groups where ALL member PDBs are verified in pre-2025-06-30 catalog!
            if member_pdbs and all(p in pdb_dates for p in member_pdbs):
                max_dt = max(pdb_dates[p]["release_date"] for p in member_pdbs)
                mc_verified_groups.append({
                    "source_file": fn,
                    "group_id": r["id"],
                    "length": int(r["length"]),
                    "n_clusters": int(r.get("n_clusters", 0)),
                    "member_pdbs": sorted(member_pdbs),
                    "max_release_date": max_dt,
                })
            else:
                mc_excluded_post2506.append(f"{fn}:{r['id']}")

    # Assemble clean, verifiable inventory records (one record per curated pre-2025-06-30 asset source)
    records: List[Dict[str, Any]] = [
        # --- TIER 1: PROVEN EMPIRICAL WINNERS (DIRECT STAGE-2 DISTILLATION ADMISSION WITH GATES) ---
        {
            "asset_id": "TFG_CHEM_DANCE_MAP_ADD112_GSE182552",
            "modality": "chemical_probing_multiconf",
            "sub_modality": "DANCE-MaP_deconvolved_1D_DMS_to_RFM_diff_2D",
            "release_or_pub_date": "2022-04-21",
            "date_provenance": "Olson et al. Mol Cell 2022 / GEO GSE182552 (pre-2025-06-30)",
            "local_path": str(TFG_ROOT / "round2_synergy_and_hard_modalities/trackC1_gpu0_synergy_dance/downloads/GSE182552_alignment_sequences.tar.gz"),
            "exists_locally": (TFG_ROOT / "round2_synergy_and_hard_modalities/trackC1_gpu0_synergy_dance/downloads/GSE182552_alignment_sequences.tar.gz").is_file(),
            "n_targets_or_items": 1,
            "scale_note": "112 nt full-length add riboswitch with expression platform (rep1 guidance / rep2 independent validation; 2 deconvolved states)",
            "v3_tfg_core_operator": "SoftDeigan -> RFMcoFold competitive diff 2D (Delta_p = p0 - p1 attract+repel) + PCGrad + Hpolish",
            "empirical_tier": "TIER1_PROVEN_ADMIT_WITH_GATES",
            "readiness": "READY_DIRECT",
            "distillation_verdict": "ADMIT_CONDITIONAL_MULTICONF",
            "empirical_evidence": "Round 2 V2: rep2 independent bidirectional win 7/8 (EMA400) & 8/8 (Raw); 3D SH/P1 stem flip 6/8 (EMA400, 0 clash / 0 O3'-P break) vs Direct 0/8 & absolute-2D 0/8.",
            "mandatory_gates": [
                "Sequence must include real expression platform / switching module",
                "Same-condition deconvolved per-state reactivity profiles",
                "Competitive difference 2D force (Delta_p attract+repel), NEVER legacy absolute 2D force",
                "Hard post-Hpolish geometry gate (clash_lt2 == 0 and max_O3P <= 2.0 A)",
            ],
        },
        {
            "asset_id": "TFG_ENSEMBLE_W2_XSI_KTA_PMC4755865",
            "modality": "multiconf_distance_distribution",
            "sub_modality": "XSI_bimodal_P_of_r_cross_replica_W2",
            "release_or_pub_date": "2016-02-23",
            "date_provenance": "Shi et al. PNAS / PMC4755865 (2016, pre-2025-06-30)",
            "local_path": str(TFG_ROOT / "trackB_gpu1_phys_multi/xsi_digitized.csv"),
            "exists_locally": (TFG_ROOT / "trackB_gpu1_phys_multi/xsi_digitized.csv").is_file(),
            "n_targets_or_items": 1,
            "scale_note": "Kink-turn KtA real bimodal XSI P(r) (57 A vs 88 A modes)",
            "v3_tfg_core_operator": "ensemble_w2_bimodal_pr_loss (ensemble=True, budget=0.35, stride=1) + Hpolish",
            "empirical_tier": "TIER1_PROVEN_ADMIT_WITH_GATES",
            "readiness": "READY_DIRECT",
            "distillation_verdict": "ADMIT_MULTICONF_ENGINE",
            "empirical_evidence": "Round 1 U5/U5-B: W2 29.93 -> 0.750 A, eliminates mean-collapse (Naive Mean 8/8 midpoint vs W2 4+4 split 37.3 vs 64.9 A, 0 clash / 0 O3'-P break).",
            "mandatory_gates": [
                "Use cross-replica Ensemble-W2 (ensemble=True, budget=0.35, stride=1), NEVER naive single-state mean",
                "Do NOT statically bind fixed replica IDs to 2D constraints when combining with W2",
            ],
        },
        {
            "asset_id": "TFG_ENSEMBLE_W2_DEER_ADD_5E54_5SWE",
            "modality": "multiconf_distance_distribution",
            "sub_modality": "DEER_bimodal_P_of_r_two_state_5E54_5SWE",
            "release_or_pub_date": "2016-11-30",
            "date_provenance": "PDB 5E54 (2016-05-11) & 5SWE (2016-11-30), verified <= 2025-06-30",
            "local_path": str(TFG_ROOT / "trackB_gpu1_phys_multi/u5.lock.json"),
            "exists_locally": (TFG_ROOT / "trackB_gpu1_phys_multi/u5.lock.json").is_file(),
            "n_targets_or_items": 2,
            "scale_note": "5E54/5SWE two-state apo/holo pair (A/X & B/X), 4.35 A conformational separation",
            "v3_tfg_core_operator": "ensemble_w2_bimodal_pr_loss (ensemble=True, budget=0.35, stride=1) + Hpolish",
            "empirical_tier": "TIER1_PROVEN_ADMIT_WITH_GATES",
            "readiness": "READY_DIRECT",
            "distillation_verdict": "ADMIT_MULTICONF_ENGINE",
            "empirical_evidence": "Round 1 U5-B + Round 2 V1: pure W2 is the ONLY method achieving strict full-length dual-state hit on TI_add A/X (1/8 A 1.712 A + 4/8 B 0.778 A, heldout W2 3.567 -> 3.107 A, 0 clash / 0 O3'-P break).",
            "mandatory_gates": [
                "Use pure Ensemble-W2 OR dynamically cluster-aligned 2D+W2 (static fixed-replica 2D+W2 is sub-additive I=+0.30 A)",
            ],
        },
        {
            "asset_id": "TFG_CHEM_RMDB_191_RDAT_AND_DUAL_REAGENT_16PILOT",
            "modality": "chemical_probing_1d",
            "sub_modality": "RMDB_1M7_SHAPE_DMS_CMC_independent_reagent_pairs",
            "release_or_pub_date": "2024-10-14",
            "date_provenance": "rmdb_manifest.json: 191/191 .rdat verified <= 2025-06-30 (max date 2024-10-14)",
            "local_path": str(ROOT / "RFMcoFold_P0B_shape_20261210/raw_shape"),
            "exists_locally": (ROOT / "RFMcoFold_P0B_shape_20261210/raw_shape").is_dir(),
            "n_targets_or_items": int(d2_inv["rmdb_1d_probing"]["n_rdat_files_scanned"]),
            "scale_note": f"191 verified pre-2025-06 .rdat files; 23 multi-assay same-sequence groups; 26 classic SHAPE+DMS; 16-target (11-cluster) Stage-2 U/G/J pilot completed",
            "v3_tfg_core_operator": "SoftDeigan 2D / direct 1D pairing potential + PCGrad + Hpolish",
            "empirical_tier": "TIER1_PROVEN_ADMIT_WITH_GATES",
            "readiness": "READY_DIRECT",
            "distillation_verdict": "ADMIT_WITH_SELECTION_AND_GEOM_GATES",
            "empirical_evidence": "W0-2 Discrim Gate PASS (Direct3D 95% LCB=0.957, Deigan2D 95% LCB=1.000); D2 Stage-2 11-cluster pilot: G_raw_mean4 beats J_sham (+0.0026, p=0.023), U_iso_top4 (+0.0041, p=0.020), and U_iso_top1 (+0.0133, LCB=+0.0014); Hpolish cuts <2A clashes 12.18 -> 0.11/sample.",
            "mandatory_gates": [
                "Use SHAPE/2A3 for guidance and hold out independent DMS/replicate for acceptance gating",
                "Require post-Hpolish clash_lt2 == 0 and O3'-P bad_frac == 0 before admitting pseudo-coordinates",
            ],
        },
        {
            "asset_id": "TFG_CHEM_ARCHIVEII_609_DUAL_2A3_DMS",
            "modality": "chemical_probing_1d",
            "sub_modality": "RMDB_ArchiveII_dual_reagent_2A3_plus_DMS",
            "release_or_pub_date": "2024-02-24",
            "date_provenance": "ARCHII_2A3_0000.rdat & ARCHII_DMS_0000.rdat manifest date 2024-02-24 (<= 2025-06-30)",
            "local_path": str(ROOT / "RFMcoFold_RMDB_pair_audit_20261213/RFMcoFold_RMDB_ArchiveII_609.tsv"),
            "exists_locally": (ROOT / "RFMcoFold_RMDB_pair_audit_20261213/RFMcoFold_RMDB_ArchiveII_609.tsv").is_file(),
            "n_targets_or_items": 609,
            "scale_note": "609 dual-reagent (2A3 + DMS) sequences (145/158 high-SNR consistent subsets audited) spanning tRNA, 5S, SRP, RNaseP, group I intron, telomerase, tmRNA",
            "v3_tfg_core_operator": "SoftDeigan 2D (from 2A3) + independent DMS acceptance filter + Hpolish",
            "empirical_tier": "TIER1_PROVEN_ADMIT_WITH_GATES",
            "readiness": "READY_DIRECT",
            "distillation_verdict": "ADMIT_HIGH_SCALE_1D_POOL",
            "empirical_evidence": "Largest verified pre-2025-06-30 dual-reagent RNA probing pool on disk with independent second-reagent (DMS) validation built in.",
            "mandatory_gates": [
                "Filter SNR >= threshold and exclude any target overlapping held-out eval families",
                "Require independent DMS 3D AUROC gain + 0 clash + 0 O3'-P break",
            ],
        },
        # --- TIER 2: CONDITIONAL / NEEDS OPERATOR OR DATA AUDIT BEFORE DISTILLATION ---
        {
            "asset_id": "TFG_CHEM_PRISMNET_ICSHAPE_B04_GSE145805",
            "modality": "chemical_probing_1d",
            "sub_modality": "in_vivo_icSHAPE_human_mouse_transcripts",
            "release_or_pub_date": "2021-04-06",
            "date_provenance": "Sun et al. Cell Research 2021 / GEO GSE145805 (pre-2025-06-30)",
            "local_path": str(EXPD / "data/B04"),
            "exists_locally": (EXPD / "data/B04").is_dir(),
            "n_targets_or_items": 114532,
            "scale_note": "114,532 sampling-ready human (5 cell lines) & mouse icSHAPE transcript trajectories in all_data_v1/B04",
            "v3_tfg_core_operator": "SoftDeigan -> RFMcoFold 2D prior + Hpolish (needs structured-domain windowing <=512 nt)",
            "empirical_tier": "TIER2_CONDITIONAL_NEEDS_FILTERING",
            "readiness": "NEEDS_OPERATOR_CHECK",
            "distillation_verdict": "HOLD_PENDING_STRUCTURED_WINDOW_FILTER",
            "empirical_evidence": "Huge scale (114.5k), but cellular mRNA windows contain extensive unstructured regions and RBP footprints; must filter high-SNR conserved structured windows before 3D TFG.",
            "mandatory_gates": [
                "Crop high-information structured RNA windows (30..512 nt) and validate against RFM/Vienna consensus before 3D TFG",
            ],
        },
        {
            "asset_id": "TFG_CHEM_RMDB_RIBOSWITCH_TITRATION_R06",
            "modality": "chemical_probing_multiconf",
            "sub_modality": "RMDB_glycine_riboswitch_0_vs_1mM_titration",
            "release_or_pub_date": "2024-07-30",
            "date_provenance": "all_data_v1/R06 RMDB BSUGLY_DMS_0013/0014 (<= 2025-06-30)",
            "local_path": str(EXPD / "data/R06"),
            "exists_locally": (EXPD / "data/R06").is_dir(),
            "n_targets_or_items": 246,
            "scale_note": "246 sampling-ready cotranscriptional length variants of glycine riboswitch (0 vs 1 mM glycine)",
            "v3_tfg_core_operator": "SoftDeigan competitive diff 2D + Hpolish",
            "empirical_tier": "TIER2_CONDITIONAL_NEEDS_FILTERING",
            "readiness": "NEEDS_OPERATOR_CHECK",
            "distillation_verdict": "HOLD_SELECT_SWITCHING_LENGTHS_ONLY",
            "empirical_evidence": "Round 2 R06 2D diagnostic showed cotranscriptional switching is highly length-sensitive (251 nt shows 12 rear-segment hard diffs whereas 265 nt has quality flag and only 2 diffs).",
            "mandatory_gates": [
                "Pass 2D empirical switching gate (n_hard_diff >= 8) per construct length before 3D TFG",
            ],
        },
        {
            "asset_id": "TFG_CHEM_SAM1_SHAPE_S11_GSE266263",
            "modality": "chemical_probing_multiconf",
            "sub_modality": "natural_SAM1_aptamer_0_vs_1mM_SHAPE",
            "release_or_pub_date": "2024-06-01",
            "date_provenance": "all_data_v1/S11 / GEO GSE266263 (2024, pre-2025-06-30)",
            "local_path": str(EXPD / "data/S11"),
            "exists_locally": (EXPD / "data/S11").is_dir(),
            "n_targets_or_items": 94,
            "scale_note": "94 replicate-QC-passed natural SAM-I aptamer constructs (0 / 0.1 / 1 mM SAM)",
            "v3_tfg_core_operator": "SoftDeigan direct 2D diff (bypassing RFM washout) — rigid truncated aptamer caution!",
            "empirical_tier": "TIER2_CONDITIONAL_NEEDS_FILTERING",
            "readiness": "NEEDS_OPERATOR_CHECK",
            "distillation_verdict": "DO_NOT_USE_TRUNCATED_APTAMERS_WITHOUT_2D_GATE",
            "empirical_evidence": "Round 1 U2 proved truncated rigid SAM-I aptamers (lacking expression platform) had 0 hard 2D diffs under RFM and 0/5 3D switching. Only usable for single-state apo/holo refinement if 2D switching gate passes.",
            "mandatory_gates": [
                "Require construct to pass 2D switching gate BEFORE any multi-conformer 3D TFG",
            ],
        },
        {
            "asset_id": "TFG_NMR_NOE_WPPDB_BMRB_X01_RNA_SUBSET",
            "modality": "nmr",
            "sub_modality": "BMRB_wwPDB_verified_NOE_distance_restraints",
            "release_or_pub_date": max((x["release_date"] for x in x01_rna_eligible), default="2025-06-30"),
            "date_provenance": "Cross-checked strictly against keep8515 catalog.jsonl (100% release_date <= 2025-06-30)",
            "local_path": str(EXPD / "runs/X01/entry_qc.tsv"),
            "exists_locally": x01_qc_p.is_file(),
            "n_targets_or_items": len(x01_rna_eligible),
            "scale_note": f"{len(x01_rna_eligible)} verified pre-2025-06 RNA/RNP PDBs inside X01 ({x01_total_eligible} total eligible across all biomolecule types; note proton-name mapping required for heavy-atom Protenix)",
            "v3_tfg_core_operator": "cauchy_upper_bound_loss on mapped heavy-atom/pseudo-atom NOE upper bounds + PCGrad + Hpolish",
            "empirical_tier": "TIER2_CONDITIONAL_NEEDS_FILTERING",
            "readiness": "NEEDS_OPERATOR_CHECK",
            "distillation_verdict": "ADMIT_AFTER_HEAVY_ATOM_NOE_PROJECTION_CHECK",
            "empirical_evidence": "Direct short-range (<6 A) NOE distance bounds are strongly constraining and directly match cauchy_upper_bound_loss, but deposited restraints reference H atoms requiring consistent heavy-atom tolerance projection (+1.5-2.0 A slack).",
            "mandatory_gates": [
                "Project proton NOE bounds to heavy-atom anchors with explicit slack & exclude already-in-train PDBs from eval claims",
            ],
        },
        {
            "asset_id": "TFG_SANS_RNP_SASBDB_860_SASDGV2_SASDGW2",
            "modality": "saxs_sans",
            "sub_modality": "contrast_variation_deuterated_RNP_SANS",
            "release_or_pub_date": "2015-03-04",
            "date_provenance": "Lapinaite et al. / SASBDB SASDGV2 & SASDGW2 (pre-2021, <= 2025-06-30)",
            "local_path": str(TFG_ROOT / "trackB_gpu1_phys_multi/data/SASDGV2.dat"),
            "exists_locally": (TFG_ROOT / "trackB_gpu1_phys_multi/data/SASDGV2.dat").is_file(),
            "n_targets_or_items": 2,
            "scale_note": "2 contrast-matched RNP SANS curves (SASDGV2, SASDGW2) + two-component SLD Debye forward operator verified (3.78e-8 precision)",
            "v3_tfg_core_operator": "Two-component SLD Debye SANS loss (trackB_gpu1_phys_multi/sans.py) + PCGrad + Hpolish",
            "empirical_tier": "TIER2_CONDITIONAL_NEEDS_FILTERING",
            "readiness": "NEEDS_OPERATOR_CHECK",
            "distillation_verdict": "EXTERNAL_RNP_VERIFIER_ONLY_MISSING_FULL_ASSEMBLY",
            "empirical_evidence": "Round 1 U4 passed homologous 3PLA contrast swap preflight (0.083 vs 0.120; 0.016 vs 0.079), but full 1,590-residue assembly structure from Dryad was HTTP 401/403 unavailable.",
            "mandatory_gates": [
                "Keep as external RNP verification operator; obtain full stoichiometry/assembly before 3D distillation",
            ],
        },
        {
            "asset_id": "TFG_MULTICONF_PDB_SWITCHES_MCEXT_PRE2506",
            "modality": "multiconf_pdb_pairs",
            "sub_modality": "pre202506_verified_multiconformer_RNA_clusters",
            "release_or_pub_date": max((g["max_release_date"] for g in mc_verified_groups), default="2025-06-30"),
            "date_provenance": "Every member PDB verified <= 2025-06-30 in catalog.jsonl (excluded post-2506 & unverified groups)",
            "local_path": str(ROOT / "RFMcoFold_multiconf_20261209/data/mcext.jsonl"),
            "exists_locally": (ROOT / "RFMcoFold_multiconf_20261209/data/mcext.jsonl").is_file(),
            "n_targets_or_items": len(mc_verified_groups),
            "scale_note": f"{len(mc_verified_groups)} verified pre-2025-06-30 multi-conformer groups ({len(mc_excluded_post2506)} groups excluded for unverified/post-cutoff members); small N -> anti-rigidity sentinel / auxiliary only",
            "v3_tfg_core_operator": "Ensemble-W2 / competitive diff 2D + Hpolish",
            "empirical_tier": "TIER2_CONDITIONAL_NEEDS_FILTERING",
            "readiness": "READY_DIRECT",
            "distillation_verdict": "ANTI_RIGIDITY_SENTINEL_SMALL_N",
            "empirical_evidence": "W0-2 Discrim Gate on 3 pre-2025-06 2-state PDB pairs gave 100% / 83.3% win rate but Wilson 95% LCB 0.438 / 0.310 due to small N=3. Best used as anti-rigidity sentinel, not standalone high-volume distillation.",
            "mandatory_gates": [
                "Strictly restrict to verified <=2025-06-30 anti-rigidity sentinel groups only",
            ],
        },
        # --- BLOCKED BY MISSING LOCAL RAW DATA / HALF-MAPS (HONEST DISCLOSURE!) ---
        {
            "asset_id": "TFG_CRYOEM_EMDB_HALFMAPS_AUDIT",
            "modality": "cryo_em_density",
            "sub_modality": "EMDB_independent_half_maps_A_B",
            "release_or_pub_date": "2025-06-30",
            "date_provenance": "cryoFM-emdb local mirror audited against <= 2025-06-30 clean ABC RNA/RNP PDBs",
            "local_path": str(EMDB_ROOT / "cryofm1-maps"),
            "exists_locally": (EMDB_ROOT / "cryofm1-maps").is_dir(),
            "n_targets_or_items": int(d2_inv["emdb_half_maps"]["n_full_map_overlaps_with_clean_abc_rna_rnp"]),
            "scale_note": "3,479 EMDB dirs scanned: 1,835 full maps (278 overlap pre-2025-06 RNA/RNP PDBs, plus all_data_v1/X02 EMD-22478), BUT 0 independent half-maps A/B on disk!",
            "v3_tfg_core_operator": "Real-space cross-correlation / FSC-weighted density loss + PCGrad + Hpolish",
            "empirical_tier": "BLOCKED_DATA_GAP",
            "readiness": "BLOCKED_MISSING_HALFMAPS",
            "distillation_verdict": "BLOCKED_NO_HALFMAPS_DO_NOT_SELF_EVAL_ON_FULLMAP",
            "empirical_evidence": "W0-2 audit confirmed n_independent_half_maps_present == 0. Full maps can only be used if strict independent holdout (e.g. downloaded half-map B or held-out experimental observable) is supplied — NEVER self-guide and self-score on the same full map!",
            "mandatory_gates": [
                "Download true independent half-map A / half-map B pairs before enabling Cryo-EM TFG distillation",
            ],
        },
        {
            "asset_id": "TFG_CHEM_RIBONANZA_214K_RAW_AUDIT",
            "modality": "chemical_probing_1d",
            "sub_modality": "Ribonanza_214k_raw_SHAPE_DMS_CSV",
            "release_or_pub_date": "2023-12-01",
            "date_provenance": "Ribonanza Kaggle / Das Lab 2023 (pre-2025-06-30)",
            "local_path": str(ROOT / "RFMcoFold_deployment_20261202/ribonanza"),
            "exists_locally": False,
            "n_targets_or_items": 0,
            "scale_note": "Local directory contains RibonanzaNet2 model weights ONLY; raw 214k experimental CSV is NOT present locally.",
            "v3_tfg_core_operator": "SoftDeigan 2D + independent second-reagent gate + Hpolish",
            "empirical_tier": "BLOCKED_DATA_GAP",
            "readiness": "BLOCKED_MISSING_RAW_CSV",
            "distillation_verdict": "BLOCKED_WEIGHTS_ONLY_LOCAL",
            "empirical_evidence": "Verified local directory has 0 .csv/.tsv/.jsonl/.h5 raw experimental files.",
            "mandatory_gates": [
                "Requires staging raw Ribonanza train CSV locally if needed beyond Rfam 15.0 + ArchiveII 609 + RMDB 191",
            ],
        },
        # --- TIER 3: EMPIRICALLY FALSIFIED FOR STANDALONE 3D TFG DISTILLATION (KEEP OUT OF DISTILLATION!) ---
        {
            "asset_id": "TFG_MOHCA_SEQ_R07_AND_ROUND2_V3",
            "modality": "mohca_seq",
            "sub_modality": "MOHCA_seq_30A_proximity_crosslinks",
            "release_or_pub_date": "2015-05-01",
            "date_provenance": "Cheng et al. eLife 2015 (3IRW, 3P49, RNAPZ5, RNAPZ6/4GXY, TRP4P6, CL1LIG; pre-2025-06-30)",
            "local_path": str(TFG_ROOT / "round2_synergy_and_hard_modalities/trackC2_gpu1_hard_mohca_rdc/downloads"),
            "exists_locally": (TFG_ROOT / "round2_synergy_and_hard_modalities/trackC2_gpu1_hard_mohca_rdc/downloads").is_dir(),
            "n_targets_or_items": 6,
            "scale_note": "6 real MOHCA-seq RDATs (3IRW, 3P49 in all_data_v1/R07 + RNAPZ5, RNAPZ6/4GXY, TRP4P6, CL1LIG in Round 2 C2)",
            "v3_tfg_core_operator": "cauchy_upper_bound_loss (30 A upper bound, deadzone mag_floor=0.002) + Hpolish",
            "empirical_tier": "TIER3_EMPIRICALLY_FALSIFIED_STANDALONE",
            "readiness": "READY_DIRECT_BUT_DO_NOT_DISTILL",
            "distillation_verdict": "REJECT_STANDALONE_3D_TFG_DISTILLATION",
            "empirical_evidence": "Round 1 U1 (redundant on easy 1.5-3.4 A targets) + Round 2 V3 (explicitly falsified on hard 30 A misfolded RNAPZ6/4GXY: 74-84% RMSD drop is isotropic Rg compaction, loses to scrambled J on global RMSD 27.70 vs 26.82 A & held-out violation).",
            "mandatory_gates": [
                "DO NOT use standalone MOHCA-seq to generate 3D TFG pseudo-coordinates; at most coarse filter or auxiliary multi-task feature",
            ],
        },
        {
            "asset_id": "TFG_NMR_RDC_SINGLE_MEDIUM_NO_NOE_V4A",
            "modality": "nmr",
            "sub_modality": "single_medium_isolated_RDC_zero_NOE",
            "release_or_pub_date": "2009-09-29",
            "date_provenance": "PDB 2K96 (2009) & 2KOC (2009), non-viral single-state RDC datasets (pre-2025-06-30)",
            "local_path": str(TFG_ROOT / "round2_synergy_and_hard_modalities/trackC2_gpu1_hard_mohca_rdc/inputs/2K96.json"),
            "exists_locally": (TFG_ROOT / "round2_synergy_and_hard_modalities/trackC2_gpu1_hard_mohca_rdc/inputs/2K96.json").is_file(),
            "n_targets_or_items": 2,
            "scale_note": "2 non-viral single-state single-medium RDC targets (2K96 telomerase pseudoknot 47 nt, 2KOC hairpin 14 nt); note multi-medium viral HIV-1 TAR (7JU1/2RN1) excluded per non-viral policy",
            "v3_tfg_core_operator": "SVD alignment-tensor RDC Q-factor loss + PCGrad + Hpolish",
            "empirical_tier": "TIER3_EMPIRICALLY_FALSIFIED_STANDALONE",
            "readiness": "READY_DIRECT_BUT_DO_NOT_DISTILL",
            "distillation_verdict": "REJECT_SINGLE_MEDIUM_STANDALONE_RDC",
            "empirical_evidence": "Round 2 V4: 0/4 arms beat both U and scrambled J on (RMSD, Q_free) due to 4-fold orientational inversion degeneracy and lack of translational constraints.",
            "mandatory_gates": [
                "DO NOT use standalone single-medium RDC for 3D TFG; only combine with NOE/2D/SAXS or validate on non-viral multi-medium dynamic RDC",
            ],
        },
        {
            "asset_id": "TFG_NMR_RNADNA_7NEJ_X09",
            "modality": "nmr",
            "sub_modality": "BMRB_34599_RNA_DNA_hybrid_duplex",
            "release_or_pub_date": "2021-06-09",
            "date_provenance": "PDB 7NEJ (2021-06-09) / BMRB 34599 (pre-2025-06-30)",
            "local_path": str(EXPD / "data/X09"),
            "exists_locally": (EXPD / "data/X09").is_dir(),
            "n_targets_or_items": 1,
            "scale_note": "8 nt RNA + 8 nt DNA hybrid duplex (actual.upl lacks per-NOE provenance labels)",
            "v3_tfg_core_operator": "cauchy_upper_bound_loss (NOE)",
            "empirical_tier": "TIER2_CONDITIONAL_NEEDS_FILTERING",
            "readiness": "NEEDS_OPERATOR_CHECK",
            "distillation_verdict": "LOW_PRIORITY_SHORT_DUPLEX_UNLABELED_UPL",
            "empirical_evidence": "all_data_v1 QC flagged actual.upl missing per-restraint experimental NOE provenance tags.",
            "mandatory_gates": ["Verify per-restraint provenance before use"],
        },
    ]

    # Run hard compliance assertions on EVERY record!
    for rec in records:
        assert_clean_record(rec)

    inv_jsonl = OUT_DIR / "tfg_pre250630_inventory.jsonl"
    with inv_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    tier_cnt = Counter(r["empirical_tier"] for r in records)
    mod_cnt = Counter(r["modality"] for r in records)
    ready_cnt = Counter(r["readiness"] for r in records)
    summary = {
        "ticket": "W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP",
        "cutoff_enforced": CUTOFF,
        "v3_tfg_core_path": str(v3_core_p),
        "v3_tfg_core_sha256": v3_core_sha,
        "forbidden_sources_verified_zero": list(FORBIDDEN_SUBSTRINGS),
        "n_asset_sources": len(records),
        "counts_by_tier": dict(tier_cnt),
        "counts_by_modality": dict(mod_cnt),
        "counts_by_readiness": dict(ready_cnt),
        "x01_nmr_pre2506_rna_rnp_pdbs": x01_rna_eligible[:25],
        "x01_nmr_pre2506_rna_rnp_total": len(x01_rna_eligible),
        "mcext_verified_pre2506_groups": mc_verified_groups,
        "mcext_excluded_unverified_or_post2506": mc_excluded_post2506,
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    (OUT_DIR / "tfg_pre250630_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write concise, actionable Chinese Markdown report for H800 Stage 2!
    md = [
        "# `§31` 任务 B2：`v3_tfg_core.py` 兼容 `<=2025-06-30` 实验提示与多构象蒸馏清单（只读审计）",
        "",
        f"- **严格合规边界**：100% 只读审计；全部 `16` 条资产源经程序逐行校验 **`release_or_pub_date <= 2025-06-30`** 且**零包含**禁用源（`SHARC`、`Tb-seq`/`R09`、`MC-BlindTest`、`D_2025H2`、`E=2026`、`Sealed71`、`Lockbox`、`Rfam 15.1`、`post_2025_06_30_redacted`）。",
        f"- **共享引擎锚点**：`v3_tfg_core.py`（`SHA-256 = {v3_core_sha[:16]}...`，支持 Dead-Zone `mag_floor`、分模态独立 RMS 归一化、跨副本 `Ensemble-W2` VJP、Step-150 护栏 + 43 步 `Hpolish`）。",
        "",
        "## 一、分级总览（直接供 H800 Stage 2 蒸馏准入决策）",
        "",
        "| 分级 | 资产数 | 涵盖模态 | H800 Stage 2 准入裁决 |",
        "|---|---:|---|---|",
        f"| **Tier 1（已实证王牌）** | `{tier_cnt['TIER1_PROVEN_ADMIT_WITH_GATES']}` | `DANCE-MaP (GSE182552)`、`XSI/DEER Ensemble-W2`、`RMDB 191 (.rdat)`、`ArchiveII 609 (2A3+DMS)` | **准入蒸馏（须挂硬几何门 `clash=0 & O3'-P=0` + 独立第二试剂/重复门）** |",
        f"| **Tier 2（有条件 / 待筛或待补算子）** | `{tier_cnt['TIER2_CONDITIONAL_NEEDS_FILTERING']}` | `B04 icSHAPE (114.5k)`、`R06 滴定 (246)`、`S11 SAM-I (94)`、`X01 NMR NOE ({len(x01_rna_eligible)} RNA/RNP)`、`U4 SANS (2)`、`mcext ({len(mc_verified_groups)} pre-2506)`、`X09 7NEJ` | **暂缓直接进 3D 蒸馏；先过结构窗口/2D切换/重原子NOE映射门，或作外部验证/防僵化哨兵** |",
        f"| **Blocked（本地缺关键原始数据）** | `{tier_cnt['BLOCKED_DATA_GAP']}` | `EMDB 半图 (0 张独立半图, 278 张全图)`、`Ribonanza 214k (仅权重无CSV)` | **硬阻塞（严禁用 EMDB 全图自导自检；需先补半图 A/B 或原始 CSV）** |",
        f"| **Tier 3（已实证证伪 · 禁单独进 3D 蒸馏）** | `{tier_cnt['TIER3_EMPIRICALLY_FALSIFIED_STANDALONE']}` | 独立 `MOHCA-seq (6 RDAT)`、单介质零 NOE `NMR RDC (2K96/2KOC)` | **明确禁单独用于 3D TFG 伪坐标蒸馏（Round 2 V3/V4 已实证败于置乱 `J`）** |",
        "",
        "## 二、全量 16 项 `<=2025-06-30` 实验资产明细（同步落盘 `tfg_pre250630_inventory.jsonl`）",
        "",
        "| Asset ID | 模态 | 日期 (`<=25-06-30`) | 规模 | 本地就绪 | 实证分级 | 准入裁决 |",
        "|---|---|---|---:|---|---|---|",
    ]
    for r in records:
        md.append(
            f"| `{r['asset_id']}` | `{r['modality']}` | `{r['release_or_pub_date']}` | `{r['n_targets_or_items']}` "
            f"| `{r['readiness']}` | `{r['empirical_tier']}` | `{r['distillation_verdict']}` |"
        )

    md += [
        "",
        "## 三、给 H800 Stage 2 蒸馏的 3 条关键实操护栏",
        "1. **优先进 Stage 2 的“干净双源”**：主干序列多样性靠 **Task B1 的 3,000 家族 `Rfam 15.0` 强教师 + `SS_cons` + 物理零 MSA `RFM-v4` / `RNet2 s-only`**；实验提示多构象与 1D 探测优先接入 **Tier 1 的 `ArchiveII 609 (2A3引导/DMS验真)` + `RMDB 191` + `DANCE-MaP 差值竞争 2D` + `Ensemble-W2 (0.35, stride=1)`**。",
        "2. **每一条 TFG 蒸馏样本必须过“两道硬闸”**：① 物理洁净门（`Hpolish` 后重原子 `<2.0 Å` 碰撞 `== 0` 且 `O3'-P` 断键 `== 0`）；② 独立观测增量门（独立生物重复/第二化学试剂/留出 `W2` 严格优于原生与置乱 `J`）。",
        f"3. **诚实数据缺口提醒**：本地 `cryoFM-emdb` 虽有 `278` 张重合 `<=2025-06-30` RNA/RNP 全图，但**独立半图 A/B = `0`**；`Ribonanza` 本地仅存权重无原始 CSV；`X01` NMR 含 `{len(x01_rna_eligible)}` 条 `<=2025-06-30` RNA/RNP NOE 条目但需完成氢原子到重原子的松弛投影校验后再入池。",
    ]
    (OUT_DIR / "REPORT_TFG_PRE250630_INVENTORY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_asset_sources": len(records),
        "counts_by_tier": dict(tier_cnt),
        "x01_rna_rnp_pre2506": len(x01_rna_eligible),
        "mcext_verified_pre2506": len(mc_verified_groups),
        "mcext_excluded": len(mc_excluded_post2506),
        "all_clean_assertions_passed": True,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
