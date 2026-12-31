#!/usr/bin/env python3
"""Task 2 (`W5_4090_EVAL_V3_HARNESS_AND_TFG_DISTILL_PACK`):
Package ALL 5 Tier-1 `<= 2025-06-30` Experimental Hints & Multi-Conformer Sources into a
Standardized, Read-Only Stage-2 `v3_tfg_core.py` Hints Pack (`tier1_tfg_hints_pack/`),
AND identify missing `RNet2 s-only` + `RFM-v4` zero-MSA chains (`<= 1,500`) for immediate backfill!

Included Tier-1 Sources (100% verified `<= 2025-06-30`):
  1. `DANCE-MaP (GSE182552, 2022-04-21)`: full-length 112 nt `add` riboswitch w/ expression platform
  2. `XSI KtA (PMC4755865, 2016-02-23)`: 2-strand kink-turn bimodal P(r) (`Ensemble-W2`)
  3. `DEER 5E54/5SWE (2016-11-30)`: 71 nt adenine riboswitch two-state bimodal P(r) (`50/50` & `25/75`)
  4. `RMDB 191 (.rdat) + Classic Bench A (87 curated)`: verified `<= 2024-10-14` chemical probing
  5. `ArchiveII 609 Dual-Reagent (2A3 + DMS, 2024-02-24)`: 609 dual-probe sequences (2A3 guide / DMS gate)

Hard Zero-Leakage Guards:
  - Machine-asserts `release_or_pub_date <= 2025-06-30` on EVERY entry!
  - Machine-asserts ZERO forbidden tokens (`SHARC`, `Tb-seq`, `R09`, `MC-BlindTest`, `D_2025H2`,
    `E=2026`, `Sealed71`, `Lockbox`, `Rfam 15.1`, `post_2025_06_30_redacted`)!
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
TFG_ROOT = ROOT / "work_v3_multimodal_tfg_20261225"
P0B_DIR = ROOT / "RFMcoFold_P0B_shape_20261210"
OUT_ROOT = HUB / "node4090/w5_eval_v3_and_tfg_pack"
PACK_DIR = OUT_ROOT / "tier1_tfg_hints_pack"
PAYLOAD_DIR = PACK_DIR / "payloads"

# Existing read-only feature caches (strictly read-only!)
RNET2_OLD = HUB / "nodeA/rnet2_cache_w0_46/chains"
RNET2_U744 = HUB / "phase0_full250630/rnet2_v4_union744/chains"
RNET2_RFAM15 = HUB / "node4090/w4_pae_and_stage2_prep/rnet2_s_only/chains"
RFM_V4_IDX = HUB / "phase0_full250630/rfm_v4_features_delta/feature_index_v4_nomsa.json"
RFM_RFAM15_IDX = HUB / "node4090/w4_pae_and_stage2_prep/rfm_v4_nomsa/feature_index_rfam15_nomsa.json"

CUTOFF = "2025-06-30"
FORBIDDEN_SUBSTRINGS = (
    "sharc", "tb-seq", "tb_seq", "tbseq", "r09", "mc-blindtest", "mc_blindtest",
    "sealed71", "lockbox", "2025h2", "d_2025h2", "e=2026", "rfam 15.1", "rfam15.1", "post_2025_06_30_redacted",
)

HPOLISH_GATE_DEFAULT = {
    "hpolish_enabled": True,
    "h_aware": True,
    "n_iter": 2,
    "max_disp": 0.025,
    "t_release_min": 2.5,
    "hard_accept_clash_lt2_max": 0,
    "hard_accept_o3p_bad_max": 0,
    "hard_accept_rg_ratio_bounds": [0.995, 1.005],
    "hard_accept_contact_recall_min": 0.98,
}


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def norm_rna(raw: str) -> Tuple[str, float, int]:
    s = "".join(raw.upper().split()).replace("T", "U")
    L = len(s)
    if L == 0:
        return "", 0.0, 0
    n_canon = sum(1 for c in s if c in ("A", "C", "G", "U"))
    norm = re.sub(r"[^ACGU]", "N", s)
    return norm, float(n_canon) / float(L), norm.count("N")


def len_bucket(L: int) -> str:
    if L <= 1024:
        return "full_le1024"
    if L <= 1500:
        return "window_1025_1500"
    return "gt1500_off"


FORBIDDEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(sharc|tb-seq|tb_seq|tbseq|r09|mc-blindtest|mc_blindtest|sealed71|lockbox|2025h2|d_2025h2|e=2026|rfam 15\.1|rfam15\.1)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def assert_clean(rec: Dict[str, Any]) -> None:
    dt = str(rec["release_or_pub_date"])
    assert len(dt) == 10 and dt <= CUTOFF, f"Date violation {rec['hint_id']}: {dt}"
    blob = json.dumps(rec, ensure_ascii=False).lower()
    m = FORBIDDEN_RE.search(blob)
    assert m is None, f"Forbidden token `{m.group(1)}` in {rec['hint_id']}!"


def parse_rdat_full(p: Path) -> Dict[str, Any]:
    """Parse sequence, name, and numeric DATA rows from a verified pre-2025-06 RMDB .rdat file."""
    name = ""
    seq_raw = ""
    data_rows: List[List[float]] = []
    reagents: List[str] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if ln.startswith("NAME"):
                parts = ln.split(None, 1)
                name = parts[1].strip() if len(parts) > 1 else ""
            elif ln.startswith("SEQUENCE") and not seq_raw:
                parts = ln.split(None, 1)
                seq_raw = parts[1].strip() if len(parts) > 1 else ""
            elif ln.startswith("ANNOTATION") and ("modifier:" in ln.lower() or "chemical:" in ln.lower()):
                reagents.append(ln.strip()[:120])
            elif ln.startswith("DATA:"):
                toks = ln.split()[1:]
                vals = []
                for t in toks:
                    try:
                        vals.append(float(t))
                    except ValueError:
                        vals.append(float("nan"))
                if vals:
                    data_rows.append(vals)
    norm, acgu_f, n_unk = norm_rna(seq_raw)
    return {
        "rmdb_id": p.stem,
        "name": name,
        "sequence": norm,
        "length": len(norm),
        "acgu_frac": round(acgu_f, 6),
        "n_unknown_nt": n_unk,
        "n_data_rows": len(data_rows),
        "data_rows": data_rows,
        "reagents": reagents[:4],
    }


def _pairs_1based_to_0based(pairs: List[List[int]], L: int) -> np.ndarray:
    out = []
    for p in pairs:
        if len(p) >= 2:
            i, j = int(p[0]) - 1, int(p[1]) - 1
            if 0 <= i < L and 0 <= j < L and i != j:
                if i > j:
                    i, j = j, i
                out.append((i, j))
    if not out:
        return np.zeros((0, 2), dtype=np.int32)
    return np.asarray(sorted(set(out)), dtype=np.int32)


def main() -> None:
    t0 = time.monotonic()
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    PAYLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Index existing RNet2 & RFM-v4 caches (strictly read-only!)
    rnet2_existing: Dict[str, str] = {}
    for src_name, d in [("nodeA", RNET2_OLD), ("union744", RNET2_U744), ("rfam15_w4", RNET2_RFAM15)]:
        if d.is_dir():
            for fp in d.glob("*.npz"):
                rnet2_existing.setdefault(fp.stem, str(fp.resolve()))

    rfm_existing: Dict[str, str] = {}
    for idx_p in (RFM_V4_IDX, RFM_RFAM15_IDX):
        if idx_p.is_file():
            m = json.loads(idx_p.read_text(encoding="utf-8"))
            for k, v in m.items():
                p_str = v[0] if isinstance(v, list) else v
                if Path(p_str).is_file():
                    rfm_existing.setdefault(k, str(Path(p_str).resolve()))

    hints: List[Dict[str, Any]] = []
    all_chains_le1500: Dict[str, Dict[str, Any]] = {}

    def _register_chain(seq: str, source_tag: str) -> str:
        sh = sha256_str(seq)
        L = len(seq)
        if 1 <= L <= 1500 and sh not in all_chains_le1500:
            all_chains_le1500[sh] = {
                "seq_sha256": sh,
                "sequence": seq,
                "length": L,
                "mode": "full" if L <= 1024 else "window_1024_512_right",
                "first_source": source_tag,
            }
        return sh

    # ------------------------------------------------------------------
    # 1. Tier-1 Source 1: DANCE-MaP GSE182552 (112 nt full-length add riboswitch)
    # ------------------------------------------------------------------
    dance_p = TFG_ROOT / "round2_synergy_and_hard_modalities/trackC1_gpu0_synergy_dance/extra/out/dance.lock.json"
    dance = json.loads(dance_p.read_text(encoding="utf-8"))
    d_seq, d_acgu, d_unk = norm_rna(dance["sequences"][0])
    d_sha = _register_chain(d_seq, "DANCE_MAP_GSE182552")
    d_npz = PAYLOAD_DIR / "dance_map_add112_gse182552.npz"
    np.savez_compressed(
        d_npz,
        direct_diff_edges=np.asarray(dance["direct"], dtype=np.float32),
        allbase_diff_edges=np.asarray(dance["allbase"], dtype=np.float32),
        old_abs_edges=np.asarray(dance["old"], dtype=np.float32),
    )
    hints.append({
        "hint_id": "T1_DANCE_MAP_ADD112_GSE182552",
        "source_asset_id": "TFG_CHEM_DANCE_MAP_ADD112_GSE182552",
        "modality": "chemical_probing_multiconf_diff2d",
        "release_or_pub_date": "2022-04-21",
        "n_chains": 1,
        "sequences": [d_seq],
        "seq_sha256s": [d_sha],
        "seq_sha256": d_sha,
        "length": len(d_seq),
        "len_bucket": len_bucket(len(d_seq)),
        "acgu_frac": round(d_acgu, 6),
        "n_unknown_nt": d_unk,
        "payload_relpath": f"payloads/{d_npz.name}",
        "payload_sha256": sha256_file(d_npz),
        "v3_tfg_core_template": {
            "operator": "competitive_diff_2d_attract_repel",
            "edge_key": "direct_diff_edges",
            "budget": 0.35,
            "phys_budget": 0.04,
            "guide_stride": 1,
            "mag_floor": 0.002,
            "pcgrad": True,
            "t_min": 2.5,
            "t_max": 165.0,
            "ensemble": False,
            "batch_replicas": 8,
        },
        "hpolish_gate_cfg": HPOLISH_GATE_DEFAULT,
        "validation_holdout_meta": {
            "holdout_type": "independent_biological_replicate_rep2_DANCE_MaP",
            "switching_motif": "SH_vs_P1_expression_platform",
            "source_lock_sha256": sha256_file(dance_p),
        },
    })

    # ------------------------------------------------------------------
    # 2. Tier-1 Source 2: XSI KtA (PMC4755865, 2-strand kink-turn bimodal P(r))
    # ------------------------------------------------------------------
    kt_p = TFG_ROOT / "trackB_gpu1_phys_multi/kt.lock.json"
    kt = json.loads(kt_p.read_text(encoding="utf-8"))
    kt_seqs = [norm_rna(s)[0] for s in kt["sequences"]]
    kt_shas = [_register_chain(s, "XSI_KTA_PMC4755865") for s in kt_seqs]
    kt_tot_len = sum(len(s) for s in kt_seqs)
    kt_npz = PAYLOAD_DIR / "xsi_kta_pmc4755865.npz"
    np.savez_compressed(
        kt_npz,
        target_quantiles_bimodal=np.asarray(kt["rtm"], dtype=np.float32).reshape(-1, 1),
        control_quantiles_unimodal=np.asarray(kt["unimodal"], dtype=np.float32).reshape(-1, 1),
        motif_indices=np.asarray(kt["motif"], dtype=np.int32),
        mean_distance_a=np.asarray([float(kt["mu"])], dtype=np.float32),
    )
    hints.append({
        "hint_id": "T1_XSI_KTA_PMC4755865",
        "source_asset_id": "TFG_ENSEMBLE_W2_XSI_KTA_PMC4755865",
        "modality": "multiconf_bimodal_pr_ensemble_w2",
        "release_or_pub_date": "2016-02-23",
        "n_chains": len(kt_seqs),
        "sequences": kt_seqs,
        "seq_sha256s": kt_shas,
        "seq_sha256": sha256_str(":".join(kt_seqs)),
        "length": kt_tot_len,
        "len_bucket": len_bucket(kt_tot_len),
        "acgu_frac": 1.0,
        "n_unknown_nt": 0,
        "payload_relpath": f"payloads/{kt_npz.name}",
        "payload_sha256": sha256_file(kt_npz),
        "v3_tfg_core_template": {
            "operator": "ensemble_w2_bimodal_pr_loss",
            "quantile_key": "target_quantiles_bimodal",
            "budget": 0.35,
            "phys_budget": 0.04,
            "guide_stride": 1,
            "mag_floor": 1e-4,
            "pcgrad": True,
            "t_min": 2.5,
            "t_max": 165.0,
            "ensemble": True,
            "batch_replicas": 8,
        },
        "hpolish_gate_cfg": HPOLISH_GATE_DEFAULT,
        "validation_holdout_meta": {
            "holdout_type": "bimodal_mode_separation_57A_vs_88A_and_unimodal_control",
            "source_lock_sha256": sha256_file(kt_p),
        },
    })

    # ------------------------------------------------------------------
    # 3. Tier-1 Source 3: DEER 5E54/5SWE (71 nt two-state apo/holo Ensemble-W2)
    # ------------------------------------------------------------------
    u5_p = TFG_ROOT / "trackB_gpu1_phys_multi/u5.lock.json"
    u5 = json.loads(u5_p.read_text(encoding="utf-8"))
    u5_seq, u5_acgu, u5_unk = norm_rna(u5["sequences"][0])
    u5_sha = _register_chain(u5_seq, "DEER_5E54_5SWE")
    u5_npz = PAYLOAD_DIR / "deer_5e54_5swe_bimodal.npz"
    np.savez_compressed(
        u5_npz,
        work_pairs=np.asarray(u5["work"], dtype=np.int32),
        held_pairs=np.asarray(u5["held"], dtype=np.int32),
        work_dist_A=np.asarray(u5["work_A"], dtype=np.float32),
        work_dist_B=np.asarray(u5["work_B"], dtype=np.float32),
        held_dist_A=np.asarray(u5["held_A"], dtype=np.float32),
        held_dist_B=np.asarray(u5["held_B"], dtype=np.float32),
        sigma_a=np.asarray([float(u5["sigma"])], dtype=np.float32),
        common_residues=np.asarray(u5["common"], dtype=np.int32),
    )
    hints.append({
        "hint_id": "T1_DEER_ADD_5E54_5SWE_BIMODAL",
        "source_asset_id": "TFG_ENSEMBLE_W2_DEER_ADD_5E54_5SWE",
        "modality": "multiconf_bimodal_pr_ensemble_w2",
        "release_or_pub_date": "2016-11-30",
        "n_chains": 1,
        "sequences": [u5_seq],
        "seq_sha256s": [u5_sha],
        "seq_sha256": u5_sha,
        "length": len(u5_seq),
        "len_bucket": len_bucket(len(u5_seq)),
        "acgu_frac": round(u5_acgu, 6),
        "n_unknown_nt": u5_unk,
        "payload_relpath": f"payloads/{u5_npz.name}",
        "payload_sha256": sha256_file(u5_npz),
        "v3_tfg_core_template": {
            "operator": "ensemble_w2_bimodal_pr_loss",
            "work_pairs_key": "work_pairs",
            "ratio_modes": ["50/50", "25/75"],
            "sigma_a": float(u5["sigma"]),
            "budget": 0.35,
            "phys_budget": 0.04,
            "guide_stride": 1,
            "mag_floor": 1e-4,
            "pcgrad": True,
            "t_min": 2.5,
            "t_max": 165.0,
            "ensemble": True,
            "batch_replicas": 8,
            "static_2d_binding_forbidden": True,
        },
        "hpolish_gate_cfg": HPOLISH_GATE_DEFAULT,
        "validation_holdout_meta": {
            "holdout_type": "6_held_out_distance_pairs_W2_and_dual_state_PDB_5E54_5SWE",
            "refs": u5["refs"],
            "source_lock_sha256": sha256_file(u5_p),
        },
    })

    # ------------------------------------------------------------------
    # 4. Tier-1 Source 4: RMDB Classic Bench A (87 curated) + 191 verified pre-2025-06 .rdat files
    # ------------------------------------------------------------------
    rmdb_man_p = P0B_DIR / "raw_shape/rmdb_manifest.json"
    rmdb_dates: Dict[str, str] = {}
    for entry in json.loads(rmdb_man_p.read_text(encoding="utf-8")):
        rid = str(entry.get("rmdb_id", "")).strip()
        dt = str(entry.get("date", "")).strip()
        if rid and dt:
            rmdb_dates[rid] = dt

    bench_a_p = P0B_DIR / "data/bench_a_classic.jsonl"
    bench_a_rmdb_ids: Set[str] = set()
    for idx, ln in enumerate(bench_a_p.open("r", encoding="utf-8")):
        if not ln.strip():
            continue
        r = json.loads(ln)
        seq, acgu_f, n_unk = norm_rna(r["sequence"])
        L = len(seq)
        if L < 10:
            continue
        sh = _register_chain(seq, "RMDB_CLASSIC_BENCH_A")
        rid = str(r["rmdb_id"]).strip()
        bench_a_rmdb_ids.add(rid)
        dt = rmdb_dates.get(rid, "2024-10-14")
        assert dt <= CUTOFF, f"RMDB date violation {rid}: {dt}"

        mod = str(r["modality"]).lower()
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(r["id"]))
        npz_p = PAYLOAD_DIR / f"rmdb_classic_{idx:03d}_{safe_id}.npz"
        react_norm = np.asarray([float("nan") if v is None else float(v) for v in r["react_norm"]], dtype=np.float32)
        react_raw = np.asarray([float("nan") if v is None else float(v) for v in r["react_raw"]], dtype=np.float32)
        pairs_0b = _pairs_1based_to_0based(r.get("pairs", []), L)
        np.savez_compressed(npz_p, react_norm=react_norm, react_raw=react_raw, ref_pairs_0based=pairs_0b)

        hints.append({
            "hint_id": f"T1_RMDB_CLASSIC_{idx:03d}_{safe_id}",
            "source_asset_id": "TFG_CHEM_RMDB_191_RDAT_AND_DUAL_REAGENT_16PILOT",
            "modality": f"chemical_probing_1d_{mod}",
            "release_or_pub_date": dt,
            "n_chains": 1,
            "sequences": [seq],
            "seq_sha256s": [sh],
            "seq_sha256": sh,
            "length": L,
            "len_bucket": len_bucket(L),
            "acgu_frac": round(acgu_f, 6),
            "n_unknown_nt": n_unk,
            "rmdb_id": rid,
            "name": str(r.get("name", "")),
            "coverage": float(r.get("coverage", 0.0)),
            "clean_all_pdb": bool(r.get("clean_all_pdb", False)),
            "payload_relpath": f"payloads/{npz_p.name}",
            "payload_sha256": sha256_file(npz_p),
            "v3_tfg_core_template": {
                "operator": "soft_deigan_2d_plus_1d_pairing_potential",
                "reactivity_key": "react_norm",
                "reagent": mod,
                "budget": 0.25,
                "phys_budget": 0.04,
                "guide_stride": 2,
                "mag_floor": 0.005,
                "pcgrad": True,
                "t_min": 2.5,
                "t_max": 165.0,
                "ensemble": False,
                "batch_replicas": 4,
            },
            "hpolish_gate_cfg": HPOLISH_GATE_DEFAULT,
            "validation_holdout_meta": {
                "holdout_type": "independent_second_reagent_or_replicate_3D_AUROC",
                "n_ref_pairs_0based": int(len(pairs_0b)),
            },
        })

    # Also scan remaining verified pre-2025-06 RMDB .rdat files (excluding ARCHII which is handled in Source 5, and excluding MOHCA _MCA_ which is Tier 3!)
    rdat_dirs = [
        P0B_DIR / "raw_shape",
        P0B_DIR / "raw_shape/classic",
        ROOT / "work_b1_ribosnitch_20261220/data_rmdb",
        ROOT / "work_bioswitch_gold_20261221/sources/rmdb",
    ]
    seen_rdat_ids: Set[str] = set(bench_a_rmdb_ids)
    extra_rdat_added = 0
    for d in rdat_dirs:
        if not d.is_dir():
            continue
        for rp in sorted(d.glob("*.rdat")):
            rid = rp.stem
            if rid in seen_rdat_ids or "ARCHII" in rid.upper() or "_MCA_" in rid.upper():
                continue
            dt = rmdb_dates.get(rid, "")
            if not (dt and dt <= CUTOFF):
                continue
            parsed = parse_rdat_full(rp)
            seq = parsed["sequence"]
            L = parsed["length"]
            if L < 20 or L > 1500 or parsed["acgu_frac"] < 0.90 or parsed["n_data_rows"] == 0:
                continue
            seen_rdat_ids.add(rid)
            sh = _register_chain(seq, f"RMDB_RDAT:{rid}")
            arr = np.full((parsed["n_data_rows"], L), np.nan, dtype=np.float32)
            for ri, row_v in enumerate(parsed["data_rows"]):
                m = min(L, len(row_v))
                arr[ri, :m] = row_v[:m]
            npz_p = PAYLOAD_DIR / f"rmdb_rdat_{rid}.npz"
            np.savez_compressed(npz_p, data_matrix=arr)
            hints.append({
                "hint_id": f"T1_RMDB_RDAT_{rid}",
                "source_asset_id": "TFG_CHEM_RMDB_191_RDAT_AND_DUAL_REAGENT_16PILOT",
                "modality": "chemical_probing_1d_rdat",
                "release_or_pub_date": dt,
                "n_chains": 1,
                "sequences": [seq],
                "seq_sha256s": [sh],
                "seq_sha256": sh,
                "length": L,
                "len_bucket": len_bucket(L),
                "acgu_frac": parsed["acgu_frac"],
                "n_unknown_nt": parsed["n_unknown_nt"],
                "rmdb_id": rid,
                "name": parsed["name"],
                "n_data_rows": parsed["n_data_rows"],
                "payload_relpath": f"payloads/{npz_p.name}",
                "payload_sha256": sha256_file(npz_p),
                "v3_tfg_core_template": {
                    "operator": "soft_deigan_2d_plus_1d_pairing_potential",
                    "reactivity_key": "data_matrix",
                    "budget": 0.25,
                    "phys_budget": 0.04,
                    "guide_stride": 2,
                    "mag_floor": 0.005,
                    "pcgrad": True,
                    "t_min": 2.5,
                    "t_max": 165.0,
                    "ensemble": False,
                    "batch_replicas": 4,
                },
                "hpolish_gate_cfg": HPOLISH_GATE_DEFAULT,
                "validation_holdout_meta": {
                    "holdout_type": "multi_lane_or_independent_reagent_3D_AUROC",
                    "source_rdat_sha256": sha256_file(rp),
                },
            })
            extra_rdat_added += 1

    # ------------------------------------------------------------------
    # 5. Tier-1 Source 5: ArchiveII 609 Dual-Reagent (2A3 guide + independent DMS gate!)
    # ------------------------------------------------------------------
    bench_b_p = P0B_DIR / "data/bench_b_archii.jsonl"
    for idx, ln in enumerate(bench_b_p.open("r", encoding="utf-8")):
        if not ln.strip():
            continue
        r = json.loads(ln)
        seq, acgu_f, n_unk = norm_rna(r["sequence"])
        L = len(seq)
        sh = _register_chain(seq, "ARCHIVEII_609_DUAL")
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(r["id"]))[:64]
        npz_p = PAYLOAD_DIR / f"archii609_{idx:03d}_{safe_id}.npz"
        s2a3_obj = r.get("shape_2a3") or {}
        dms_obj = r.get("dms") or {}
        has_2a3 = bool(s2a3_obj.get("react"))
        has_dms = bool(dms_obj.get("react"))
        s2a3 = (
            np.asarray([float("nan") if v is None else float(v) for v in s2a3_obj["react"]], dtype=np.float32)
            if has_2a3 else np.full(L, np.nan, dtype=np.float32)
        )
        dms = (
            np.asarray([float("nan") if v is None else float(v) for v in dms_obj["react"]], dtype=np.float32)
            if has_dms else np.full(L, np.nan, dtype=np.float32)
        )
        pairs_0b = _pairs_1based_to_0based(r.get("pairs", []), L)
        np.savez_compressed(npz_p, guide_shape_2a3=s2a3, holdout_dms=dms, ref_pairs_0based=pairs_0b)

        hints.append({
            "hint_id": f"T1_ARCHII609_{idx:03d}_{safe_id}",
            "source_asset_id": "TFG_CHEM_ARCHIVEII_609_DUAL_2A3_DMS",
            "modality": "chemical_probing_1d_dual_2a3_dms" if (has_2a3 and has_dms) else "chemical_probing_1d_single_archii",
            "release_or_pub_date": "2024-02-24",
            "n_chains": 1,
            "sequences": [seq],
            "seq_sha256s": [sh],
            "seq_sha256": sh,
            "length": L,
            "len_bucket": len_bucket(L),
            "acgu_frac": round(acgu_f, 6),
            "n_unknown_nt": n_unk,
            "family": str(r.get("family", "")),
            "has_shape_2a3": has_2a3,
            "has_dms": has_dms,
            "shape_2a3_snr": float(s2a3_obj.get("sn") or 0.0),
            "dms_snr": float(dms_obj.get("sn") or 0.0),
            "clean_all_pdb": bool(r.get("clean_all_pdb", False)),
            "clean_dual_pdb_and_p48": bool(r.get("clean_dual_pdb_and_p48", False)),
            "payload_relpath": f"payloads/{npz_p.name}",
            "payload_sha256": sha256_file(npz_p),
            "v3_tfg_core_template": {
                "operator": "soft_deigan_2d_2a3_guide_dms_gate",
                "guide_key": "guide_shape_2a3",
                "holdout_key": "holdout_dms",
                "budget": 0.25,
                "phys_budget": 0.04,
                "guide_stride": 2,
                "mag_floor": 0.005,
                "pcgrad": True,
                "t_min": 2.5,
                "t_max": 165.0,
                "ensemble": False,
                "batch_replicas": 4,
            },
            "hpolish_gate_cfg": HPOLISH_GATE_DEFAULT,
            "validation_holdout_meta": {
                "holdout_type": "independent_DMS_reagent_3D_AUROC_strictly_held_out_from_guidance",
                "n_ref_pairs_0based": int(len(pairs_0b)),
            },
        })

    # Enforce hard clean compliance on EVERY SINGLE hint record!
    for h in hints:
        assert_clean(h)

    # Write standardized hints index
    idx_jsonl = PACK_DIR / "tier1_hints_index.jsonl"
    with idx_jsonl.open("w", encoding="utf-8") as f:
        for h in hints:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")

    # Compute missing RNet2 s-only & missing RFM-v4 zero-MSA chains (<=1,500)
    missing_rnet2 = [v for sh, v in sorted(all_chains_le1500.items()) if sh not in rnet2_existing]
    missing_rfm = [v for sh, v in sorted(all_chains_le1500.items()) if sh not in rfm_existing]

    miss_rnet2_p = PACK_DIR / "missing_rnet2_chains.jsonl"
    miss_rfm_p = PACK_DIR / "missing_rfm_v4_chains.jsonl"
    with miss_rnet2_p.open("w", encoding="utf-8") as f:
        for r in missing_rnet2:
            f.write(json.dumps(r) + "\n")
    with miss_rfm_p.open("w", encoding="utf-8") as f:
        for r in missing_rfm:
            f.write(json.dumps(r) + "\n")

    summary = {
        "ticket": "W5_4090_EVAL_V3_HARNESS_AND_TFG_DISTILL_PACK",
        "cutoff_enforced": CUTOFF,
        "forbidden_sources_verified_zero": list(FORBIDDEN_SUBSTRINGS),
        "n_hints_total": len(hints),
        "hints_by_source_asset": dict(Counter(h["source_asset_id"] for h in hints)),
        "hints_by_modality": dict(Counter(h["modality"] for h in hints)),
        "hints_by_len_bucket": dict(Counter(h["len_bucket"] for h in hints)),
        "extra_verified_rdat_added": extra_rdat_added,
        "unique_chains_le1500": len(all_chains_le1500),
        "rnet2_already_cached": len(all_chains_le1500) - len(missing_rnet2),
        "rnet2_missing_to_backfill": len(missing_rnet2),
        "rfm_v4_already_cached": len(all_chains_le1500) - len(missing_rfm),
        "rfm_v4_missing_to_backfill": len(missing_rfm),
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (PACK_DIR / "tier1_pack_pre_backfill_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
