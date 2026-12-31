#!/usr/bin/env python3
"""Task 1 (`W7_4090_STAGE2_TRAINER_MIXED_SCHED_AND_RFM_EXPORT_PREP`):
Deterministic Stage-2 Mixed Distillation Schedule Builder (`build_stage2_mixed_schedule.py`).

Merges 3 strictly `<=2025-06-30` legal sources into a Stage-2 DDP-consumable schedule
(`stage2_schedule.json` + `stage2_steps.jsonl` + `source.json`) with full SHA-256 provenance:
  1. Real `<=2025-06-30` PDB Replay (`freeze01` 8,516 RNA/RNP/MIXED + 1,873 `1-Hop RBP`,
     default `50%` main + `5%` `1-Hop`, preventing RNP interface forgetting).
  2. QC-Passed `Rfam 15.0` Strong-Teacher Pseudo-Labels (default `35%`, strict filter
     `rna_mean_plddt >= 70 & pairwise_c1_lddt >= 0.65` + geometry gate, preserving confidence weight).
  3. QC-Passed `Tier-1` 5-Modality Wet-Lab TFG Multi-Conformer Pseudo-Labels (default `10%`,
     `hpolish_direct_pass` / hard gate `clash20=0 & o3p[1.45,1.78]=0 & chiral=0`, balanced 50/50
     between single-conformer `RMDB/ArchiveII` and multi-conformer `DANCE-MaP/XSI/DEER`).

Hard Scientific Red Lines (Hard-Asserted on Every Single Entry):
  - Zero overlap with `banned_template_pdbs_250630.json` (1,399 future PDBs).
  - Zero `> 2025-06-30`, zero `Rfam 15.1`, `MC-BlindTest`, `SHARC`, `Tb-seq` (`R09`), `Sealed71`, `Lockbox`, `2025H2`, `E=2026`.
  - Strict `30 <= L <= 1,500` on every distilled Rfam & Tier-1 TFG bioassembly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
P348_FREEZE01 = ROOT_LEGACY / "group_sync_20261218/work_codex2/phase0_348/freeze01"
BAN_PATH = ROOT_LEGACY / "work_protenix_v1_0630_20261226/manifests/banned_template_pdbs_250630.json"

GLOBAL_CUTOFF_DATE = "2025-06-30"
FORBIDDEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(r09|sharc|tb[_-]?seq|mc[_-]?blindtest|sealed71|lockbox|d[_-]?2025h2|2025h2|e[_-]?2026|rfam[\s_-]*15\.?1)(?:$|[^a-z0-9])",
    re.IGNORECASE,
)

MULTICONF_MODALITIES = {
    "chemical_probing_multiconf_diff2d",
    "multiconf_bimodal_pr_ensemble_w2",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def atomic_write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return sha256_file(path)


def atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return sha256_file(path)


def assert_clean_id_and_date(text: str, release_date: str, banned_pdbs: set, *, ctx: str) -> None:
    m = FORBIDDEN_RE.search(str(text))
    if m:
        raise ValueError(f"FORBIDDEN_SOURCE_GUARD ({ctx}): matched '{m.group(0)}' in '{text}'")
    if release_date and str(release_date) > GLOBAL_CUTOFF_DATE:
        raise ValueError(f"CUTOFF_VIOLATION ({ctx}): {release_date} > {GLOBAL_CUTOFF_DATE}")
    tok0 = str(text).strip().lower().split()[0]
    if tok0 in banned_pdbs:
        raise ValueError(f"BANNED_FUTURE_PDB_OVERLAP ({ctx}): {tok0}")


def load_banned_pdbs() -> Tuple[set, str]:
    items = sorted({x.strip().lower() for x in json.loads(BAN_PATH.read_text(encoding="utf-8"))})
    assert len(items) == 1399, f"Unexpected ban list length: {len(items)}"
    sha = hashlib.sha256(("\n".join(items) + "\n").encode("utf-8")).hexdigest()
    return set(items), sha


def load_real_pdb_pools(
    freeze_dir: Path,
    banned_pdbs: set,
    *,
    max_real_tokens: int = 0,
    max_real_main_pool: int = 0,
    max_real_onehop_pool: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load real `<=2025-06-30` main RNA/RNP/MIXED and `1-Hop RBP` pools from frozen `freeze01/schedule.json`."""
    sched_p = freeze_dir / "schedule.json"
    sched = json.loads(sched_p.read_text(encoding="utf-8"))
    sched_sha = sha256_file(sched_p)

    # Deduplicate main slots by pdb_id while preserving deterministic order & metadata
    seen_main = set()
    main_pool: List[Dict[str, Any]] = []
    for sl in sched["slots"]:
        pid = str(sl["pdb_id"]).lower()
        if pid in seen_main:
            continue
        rd = str(sl.get("release_date", ""))
        assert_clean_id_and_date(pid, rd, banned_pdbs, ctx="real_pdb_main")
        if max_real_tokens > 0 and int(sl.get("n_tokens", 0)) > max_real_tokens:
            continue
        if not Path(sl["bioassembly_pkl"]).exists():
            continue
        seen_main.add(pid)
        main_pool.append({
            "pdb_id": pid,
            "domain": str(sl["domain"]).upper(),
            "release_date": rd,
            "bioassembly_pkl": str(sl["bioassembly_pkl"]),
            "pkl_sha256": str(sl.get("pkl_sha256", "")),
            "n_tokens": int(sl["n_tokens"]),
            "n_rna_chains": int(sl.get("n_rna_chains", 1)),
            "comp_id": str(sl.get("comp_id", pid)),
            "rfm_route": str(sl.get("rfm_route", "OFF")),
            "rfm_view": str(sl.get("rfm_view", "OFF")),
            "source_kind": "real_pdb",
            "conf_weight": 1.0,
        })

    if max_real_main_pool > 0 and len(main_pool) > max_real_main_pool:
        # Balanced pick across RNA / RNP / MIXED for micro smoke!
        picked: List[Dict[str, Any]] = []
        by_dom = {d: [x for x in main_pool if x["domain"] == d] for d in ("RNA", "RNP", "MIXED")}
        idx_dom = {d: 0 for d in ("RNA", "RNP", "MIXED")}
        while len(picked) < max_real_main_pool:
            progressed = False
            for d in ("RNA", "RNP", "MIXED"):
                if idx_dom[d] < len(by_dom[d]) and len(picked) < max_real_main_pool:
                    picked.append(by_dom[d][idx_dom[d]])
                    idx_dom[d] += 1
                    progressed = True
            if not progressed:
                break
        main_pool = picked

    seen_oh = set()
    onehop_pool: List[Dict[str, Any]] = []
    for sl in sched["onehop_slots"]:
        pid = str(sl["pdb_id"]).lower()
        if pid in seen_oh:
            continue
        rd = str(sl.get("release_date", ""))
        assert_clean_id_and_date(pid, rd, banned_pdbs, ctx="real_pdb_onehop")
        if max_real_tokens > 0 and int(sl.get("n_tokens", 0)) > max_real_tokens:
            continue
        if not Path(sl["bioassembly_pkl"]).exists():
            continue
        seen_oh.add(pid)
        onehop_pool.append({
            "pdb_id": pid,
            "domain": "ONEHOP_RBP",
            "release_date": rd,
            "bioassembly_pkl": str(sl["bioassembly_pkl"]),
            "pkl_sha256": str(sl.get("pkl_sha256", "")),
            "n_tokens": int(sl["n_tokens"]),
            "n_rna_chains": 0,
            "comp_id": str(sl.get("comp_id", pid)),
            "target_entities": list(sl.get("target_entities", ["1"])),
            "rfm_route": "OFF",
            "rfm_view": "OFF",
            "source_kind": "onehop",
            "conf_weight": 1.0,
        })
    if max_real_onehop_pool > 0:
        onehop_pool = onehop_pool[:max_real_onehop_pool]

    prov = {
        "freeze_dir": str(freeze_dir),
        "freeze_schedule_sha256": sched_sha,
        "n_real_main_unique": len(main_pool),
        "n_real_onehop_unique": len(onehop_pool),
    }
    return main_pool, onehop_pool, prov


def load_rfam_teacher_pool(
    manifest_paths: Sequence[Path],
    banned_pdbs: set,
    *,
    min_plddt: float = 70.0,
    min_pw_lddt: float = 0.65,
    require_geom_gate: bool = True,
    allow_repaired_geom_gate: bool = True,
    smoke_relax_gate: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load QC-gated Rfam 15.0 strong-teacher pseudo-labels."""
    pool: List[Dict[str, Any]] = []
    manifest_shas: Dict[str, str] = {}
    qc_counts = Counter()
    for mp in manifest_paths:
        assert mp.is_file(), f"Missing Rfam teacher manifest: {mp}"
        manifest_shas[str(mp)] = sha256_file(mp)
        for ln in mp.open("r", encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            qc_counts["total_read"] += 1
            pid = str(r["pdb_id"]).lower()
            ac = str(r.get("rfam_ac", ""))
            rd = str(r.get("release_date", GLOBAL_CUTOFF_DATE))
            L = int(r["length"])
            assert_clean_id_and_date(f"{pid} {ac} {r.get('rfam_id', '')}", rd, banned_pdbs, ctx="rfam15_teacher")
            assert 30 <= L <= 1500, f"Rfam length out of [30, 1500]: {pid} L={L}"

            nat = r.get("top1_native_audit", {})
            cs = r.get("cross_seed_consistency", {})
            plddt = float(nat.get("rna_mean_plddt", 0.0))
            pw_lddt = float(cs.get("pairwise_c1_lddt_mean") or 0.0)
            nat_geom_ok = bool(nat.get("passes_hard_gate", False))
            rep_geom_ok = bool(
                (r.get("pure_repair_secondary") or {}).get("top1_post_repair", {}).get("passes_hard_gate", False)
            )
            geom_ok = nat_geom_ok or (allow_repaired_geom_gate and rep_geom_ok)

            passed = (plddt >= min_plddt) and (pw_lddt >= min_pw_lddt) and ((not require_geom_gate) or geom_ok)
            if not passed:
                qc_counts["rejected_by_strict_qc"] += 1
                if not smoke_relax_gate:
                    continue
                qc_counts["admitted_via_smoke_relax"] += 1
            else:
                qc_counts["passed_strict_qc"] += 1

            # Confidence weight normalized to [0.5, 1.0] from pLDDT & cross-seed lDDT
            conf_w = float(np.clip(0.5 * (plddt / 100.0) + 0.5 * pw_lddt, 0.50, 1.00))
            pkl_p = Path(r["bioassembly_pkl"])
            assert pkl_p.is_file(), f"Missing Rfam .pkl.gz: {pkl_p}"
            pool.append({
                "pdb_id": pid,
                "domain": "RNA",
                "release_date": rd,
                "bioassembly_pkl": str(pkl_p),
                "pkl_sha256": str(r.get("bioassembly_pkl_sha256", sha256_file(pkl_p))),
                "n_tokens": L,
                "n_rna_chains": 1,
                "comp_id": str(r.get("clan") or ac),
                "rfam_ac": ac,
                "rfm_route": "full",
                "rfm_view": "full" if L <= 1024 else "window_1024_512_right",
                "source_kind": "rfam15",
                "conf_weight": round(conf_w, 5),
                "qc_metrics": {
                    "rna_mean_plddt": round(plddt, 4),
                    "pairwise_c1_lddt": round(pw_lddt, 5),
                    "native_geom_ok": nat_geom_ok,
                    "repaired_geom_ok": rep_geom_ok,
                    "passed_strict_qc": passed,
                },
            })
    return pool, {"manifest_sha256s": manifest_shas, "qc_counts": dict(qc_counts)}


def load_tfg_teacher_pool(
    manifest_paths: Sequence[Path],
    banned_pdbs: set,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Load hard-gate-passing Tier-1 5-modality TFG conformers, split into single-conf vs multi-conf tiers."""
    single_pool: List[Dict[str, Any]] = []
    multi_pool: List[Dict[str, Any]] = []
    manifest_shas: Dict[str, str] = {}
    qc_counts = Counter()

    for mp in manifest_paths:
        assert mp.is_file(), f"Missing TFG teacher manifest: {mp}"
        manifest_shas[str(mp)] = sha256_file(mp)
        for ln in mp.open("r", encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            qc_counts["total_read"] += 1
            pid = str(r["pdb_id"]).lower()
            hid = str(r.get("hint_id", ""))
            mod = str(r.get("modality", ""))
            rd = str(r.get("release_date", GLOBAL_CUTOFF_DATE))
            L = int(r["length"])
            assert_clean_id_and_date(f"{pid} {hid} {mod}", rd, banned_pdbs, ctx="tier1_tfg_teacher")
            assert 30 <= L <= 1500, f"TFG length out of [30, 1500]: {pid} L={L}"

            aud = r.get("final_export_audit", {})
            hard_ok = bool(
                aud.get("passes_hard_gate", False)
                and int(aud.get("nb_clash_20", 99)) == 0
                and int(aud.get("o3p_bad_145_178", 99)) == 0
                and int(aud.get("chiral_flips", 99)) == 0
            )
            if not hard_ok:
                qc_counts["rejected_by_hard_geom_gate"] += 1
                continue
            qc_counts["passed_hard_geom_gate"] += 1
            if str(r.get("gate_status")) == "hpolish_direct_pass":
                qc_counts["hpolish_direct_pass"] += 1

            pkl_p = Path(r["bioassembly_pkl"])
            assert pkl_p.is_file(), f"Missing TFG .pkl.gz: {pkl_p}"
            is_multi = mod in MULTICONF_MODALITIES
            entry = {
                "pdb_id": pid,
                "domain": "RNA",
                "release_date": rd,
                "bioassembly_pkl": str(pkl_p),
                "pkl_sha256": str(r.get("bioassembly_pkl_sha256", sha256_file(pkl_p))),
                "n_tokens": L,
                "n_rna_chains": int(r.get("n_chains", 1)),
                "comp_id": hid,
                "hint_id": hid,
                "modality": mod,
                "conformer_tag": str(r.get("conformer_tag", "")),
                "tfg_tier": "multiconf" if is_multi else "singleconf",
                "rfm_route": "full",
                "rfm_view": "full" if L <= 1024 else "window_1024_512_right",
                "source_kind": "tier1_tfg",
                "conf_weight": 1.0,
                "gate_status": str(r.get("gate_status", "")),
            }
            if is_multi:
                multi_pool.append(entry)
            else:
                single_pool.append(entry)

    return single_pool, multi_pool, {
        "manifest_sha256s": manifest_shas,
        "qc_counts": dict(qc_counts),
        "n_singleconf": len(single_pool),
        "n_multiconf": len(multi_pool),
    }


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little")


def _cycle_picker(pool: Sequence[Dict[str, Any]], rng: np.random.Generator):
    assert len(pool) > 0, "Cannot sample from empty pool!"
    order: List[int] = []
    pos = 0
    while True:
        if pos >= len(order):
            order = list(range(len(pool)))
            rng.shuffle(order)
            pos = 0
        yield pool[order[pos]]
        pos += 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Deterministic Stage-2 Mixed Distillation Schedule")
    ap.add_argument("--freeze_dir", type=Path, default=P348_FREEZE01)
    ap.add_argument("--rfam_manifests", type=str, required=True, help="Comma-separated Rfam teacher manifest JSONLs")
    ap.add_argument("--tfg_manifests", type=str, required=True, help="Comma-separated Tier-1 TFG teacher manifest JSONLs")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--stage_tag", type=str, default="STAGE2_MIXED_DISTILL", choices=["STAGE2_MIXED_DISTILL", "STAGE2_MOCK_SMOKE"])
    ap.add_argument("--total_steps", type=int, default=1000)
    ap.add_argument("--world_size", type=int, default=2)
    ap.add_argument("--main_per_rank", type=int, default=4)
    ap.add_argument("--ratio_real", type=float, default=0.50)
    ap.add_argument("--ratio_onehop", type=float, default=0.05)
    ap.add_argument("--ratio_rfam", type=float, default=0.35)
    ap.add_argument("--ratio_tfg", type=float, default=0.10)
    ap.add_argument("--w_real", type=float, default=1.0)
    ap.add_argument("--w_onehop", type=float, default=0.5)
    ap.add_argument("--w_rfam", type=float, default=0.7)
    ap.add_argument("--w_tfg", type=float, default=0.8)
    ap.add_argument("--rfam_min_plddt", type=float, default=70.0)
    ap.add_argument("--rfam_min_pw_lddt", type=float, default=0.65)
    ap.add_argument("--rfam_require_geom_gate", type=int, default=1, choices=[0, 1])
    ap.add_argument("--rfam_allow_repaired_geom_gate", type=int, default=1, choices=[0, 1])
    ap.add_argument("--smoke_relax_rfam_gate", type=int, default=0, choices=[0, 1])
    ap.add_argument("--max_real_tokens", type=int, default=0, help="Optional token cap on real PDBs (e.g. 220 for 4090 mock smoke)")
    ap.add_argument("--max_real_main_pool", type=int, default=0)
    ap.add_argument("--max_real_onehop_pool", type=int, default=0)
    ap.add_argument("--force_onehop_on_last_step", type=int, default=0, choices=[0, 1])
    ap.add_argument("--n_cycle_choices", type=str, default="2,3,4")
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    ratio_sum = args.ratio_real + args.ratio_onehop + args.ratio_rfam + args.ratio_tfg
    assert abs(ratio_sum - 1.0) < 1e-6, f"Source ratios must sum to 1.0, got {ratio_sum}"

    banned_pdbs, ban_sha = load_banned_pdbs()
    real_main_pool, onehop_pool, real_prov = load_real_pdb_pools(
        args.freeze_dir,
        banned_pdbs,
        max_real_tokens=int(args.max_real_tokens),
        max_real_main_pool=int(args.max_real_main_pool),
        max_real_onehop_pool=int(args.max_real_onehop_pool),
    )
    rfam_paths = [Path(x.strip()) for x in args.rfam_manifests.split(",") if x.strip()]
    tfg_paths = [Path(x.strip()) for x in args.tfg_manifests.split(",") if x.strip()]
    rfam_pool, rfam_prov = load_rfam_teacher_pool(
        rfam_paths,
        banned_pdbs,
        min_plddt=float(args.rfam_min_plddt),
        min_pw_lddt=float(args.rfam_min_pw_lddt),
        require_geom_gate=bool(args.rfam_require_geom_gate),
        allow_repaired_geom_gate=bool(args.rfam_allow_repaired_geom_gate),
        smoke_relax_gate=bool(args.smoke_relax_rfam_gate),
    )
    tfg_single, tfg_multi, tfg_prov = load_tfg_teacher_pool(tfg_paths, banned_pdbs)

    assert len(real_main_pool) > 0, "Empty real PDB main pool!"
    assert len(rfam_pool) > 0, "Empty QC-passed Rfam 15.0 pool!"
    assert (len(tfg_single) + len(tfg_multi)) > 0, "Empty QC-passed Tier-1 TFG pool!"

    rng = np.random.default_rng(int(args.seed))
    pick_real = _cycle_picker(real_main_pool, rng)
    pick_oh = _cycle_picker(onehop_pool, rng) if onehop_pool else None
    pick_rfam = _cycle_picker(rfam_pool, rng)
    pick_tfg_s = _cycle_picker(tfg_single, rng) if tfg_single else None
    pick_tfg_m = _cycle_picker(tfg_multi, rng) if tfg_multi else None

    # Exact integer main-slot quota allocation across total_steps * world_size * main_per_rank
    n_main_slots = int(args.total_steps) * int(args.world_size) * int(args.main_per_rank)
    main_ratio_total = args.ratio_real + args.ratio_rfam + args.ratio_tfg
    q_real = int(round(n_main_slots * (args.ratio_real / main_ratio_total)))
    q_rfam = int(round(n_main_slots * (args.ratio_rfam / main_ratio_total)))
    q_tfg = n_main_slots - q_real - q_rfam
    assert q_real >= 0 and q_rfam >= 0 and q_tfg >= 0

    # Deterministic interleaved main source sequence (avoids long streaks of one source!)
    source_seq: List[str] = []
    c_r, c_f, c_t = 0, 0, 0
    for k in range(n_main_slots):
        frac = (k + 0.5) / float(n_main_slots)
        d_r = q_real * frac - c_r
        d_f = q_rfam * frac - c_f
        d_t = q_tfg * frac - c_t
        best = max([("real_pdb", d_r), ("rfam15", d_f), ("tier1_tfg", d_t)], key=lambda x: x[1])[0]
        source_seq.append(best)
        if best == "real_pdb":
            c_r += 1
        elif best == "rfam15":
            c_f += 1
        else:
            c_t += 1

    # Decide which steps get 1 auxiliary `1-Hop RBP` slot per rank to hit `ratio_onehop` of total slots
    # total_slots = n_main_slots + n_oh_steps * world_size -> n_oh_steps * world_size / total_slots ≈ ratio_onehop
    target_oh_steps = int(round((args.ratio_onehop / max(1e-6, 1.0 - args.ratio_onehop)) * args.total_steps * args.main_per_rank))
    target_oh_steps = max(0, min(int(args.total_steps), target_oh_steps))
    if args.force_onehop_on_last_step and target_oh_steps == 0 and pick_oh is not None:
        target_oh_steps = 1
    oh_steps = set()
    if pick_oh is not None and target_oh_steps > 0:
        if args.force_onehop_on_last_step:
            oh_steps.add(int(args.total_steps))
            rem = target_oh_steps - 1
            if rem > 0 and args.total_steps > 1:
                stride = (args.total_steps - 1) / float(rem)
                for i in range(rem):
                    oh_steps.add(max(1, min(args.total_steps - 1, int(round((i + 0.5) * stride)))))
        else:
            stride = args.total_steps / float(target_oh_steps)
            for i in range(target_oh_steps):
                oh_steps.add(max(1, min(args.total_steps, int(round((i + 0.5) * stride)))))

    nc_choices = [int(x.strip()) for x in args.n_cycle_choices.split(",") if x.strip()]
    source_w_map = {
        "real_pdb": float(args.w_real),
        "onehop": float(args.w_onehop),
        "rfam15": float(args.w_rfam),
        "tier1_tfg": float(args.w_tfg),
    }

    slots: List[Dict[str, Any]] = []
    onehop_slots: List[Dict[str, Any]] = []
    steps_rows: List[Dict[str, Any]] = []
    tfg_alt = 0
    src_counts = Counter()
    tfg_tier_counts = Counter()
    slot_cursor = 0
    oh_slot_idx = n_main_slots

    for step in range(1, int(args.total_steps) + 1):
        nc = nc_choices[int(rng.integers(0, len(nc_choices)))]
        aux_per_rank = 1 if (step in oh_steps) else 0
        step_src_counts = Counter()

        for rnk in range(int(args.world_size)):
            for lmi in range(int(args.main_per_rank)):
                sk = source_seq[slot_cursor]
                if sk == "real_pdb":
                    item = next(pick_real)
                elif sk == "rfam15":
                    item = next(pick_rfam)
                else:
                    # Strict 50/50 balance between single-conformer (RMDB/ArchiveII) and multi-conformer (DANCE/XSI/DEER)
                    if pick_tfg_s is not None and pick_tfg_m is not None:
                        item = next(pick_tfg_m if (tfg_alt % 2 == 0) else pick_tfg_s)
                    elif pick_tfg_m is not None:
                        item = next(pick_tfg_m)
                    else:
                        item = next(pick_tfg_s)
                    tfg_alt += 1
                    tfg_tier_counts[item["tfg_tier"]] += 1

                stag = f"rnapro_v3_stage2|{args.stage_tag}|slot{slot_cursor}|{item['pdb_id']}"
                sl = {
                    "slot_idx": slot_cursor,
                    "step": step,
                    "rank_owner": rnk,
                    "local_mi": lmi,
                    "mi": rnk * int(args.main_per_rank) + lmi,
                    "stream": "main",
                    "source_kind": sk,
                    "source_weight": source_w_map[sk],
                    "conf_weight": float(item["conf_weight"]),
                    "pdb_id": item["pdb_id"],
                    "domain": item["domain"],
                    "release_date": item["release_date"],
                    "bioassembly_pkl": item["bioassembly_pkl"],
                    "pkl_sha256": item["pkl_sha256"],
                    "n_tokens": int(item["n_tokens"]),
                    "n_rna_chains": int(item["n_rna_chains"]),
                    "comp_id": item["comp_id"],
                    "rfm_route": item["rfm_route"],
                    "rfm_view": item["rfm_view"],
                    "n_cycle": nc,
                    "slot_seed_tag": stag,
                    "trunk_seed": _det_seed(f"{stag}|trunk"),
                    "diff_seed": _det_seed(f"{stag}|diff"),
                }
                if "tfg_tier" in item:
                    sl["tfg_tier"] = item["tfg_tier"]
                    sl["modality"] = item["modality"]
                sl["slot_sha256"] = sha256_obj(sl)
                slots.append(sl)
                src_counts[sk] += 1
                step_src_counts[sk] += 1
                slot_cursor += 1

            if aux_per_rank == 1 and pick_oh is not None:
                oh_item = next(pick_oh)
                stag = f"rnapro_v3_stage2|{args.stage_tag}|aux{oh_slot_idx}|{oh_item['pdb_id']}"
                osl = {
                    "slot_idx": oh_slot_idx,
                    "step": step,
                    "rank_owner": rnk,
                    "local_mi": int(args.main_per_rank),
                    "mi": int(args.world_size) * int(args.main_per_rank) + rnk,
                    "stream": "onehop",
                    "source_kind": "onehop",
                    "source_weight": source_w_map["onehop"],
                    "conf_weight": 1.0,
                    "pdb_id": oh_item["pdb_id"],
                    "domain": "ONEHOP_RBP",
                    "release_date": oh_item["release_date"],
                    "bioassembly_pkl": oh_item["bioassembly_pkl"],
                    "pkl_sha256": oh_item["pkl_sha256"],
                    "n_tokens": int(oh_item["n_tokens"]),
                    "n_rna_chains": 0,
                    "comp_id": oh_item["comp_id"],
                    "target_entities": oh_item["target_entities"],
                    "rfm_route": "OFF",
                    "rfm_view": "OFF",
                    "n_cycle": nc,
                    "slot_seed_tag": stag,
                    "trunk_seed": _det_seed(f"{stag}|trunk"),
                    "diff_seed": _det_seed(f"{stag}|diff"),
                }
                osl["slot_sha256"] = sha256_obj(osl)
                onehop_slots.append(osl)
                src_counts["onehop"] += 1
                step_src_counts["onehop"] += 1
                oh_slot_idx += 1

        # Compute base step loss multipliers preserving per-step total weight = 1.0 per rank (matching freeze01!)
        # Actual effective micro-loss multiplier in trainer combines `base * source_weight * conf_weight` normalized per step.
        if aux_per_rank == 0:
            main_mult = 1.0 / float(args.main_per_rank)
            aux_mult = 0.0
        else:
            # 1-Hop takes aux share proportional to w_onehop / (main_per_rank * 1.0 + w_onehop)
            denom = float(args.main_per_rank) + float(args.w_onehop)
            main_mult = 1.0 / denom
            aux_mult = float(args.w_onehop) / denom

        steps_rows.append({
            "step": step,
            "n_cycle": nc,
            "main_per_rank": int(args.main_per_rank),
            "aux_per_rank": aux_per_rank,
            "main_micro_loss_multiplier": round(main_mult, 8),
            "aux_micro_loss_multiplier": round(aux_mult, 8),
            "source_counts": dict(step_src_counts),
        })

    tot_all_slots = len(slots) + len(onehop_slots)
    actual_ratios = {k: round(v / float(tot_all_slots), 5) for k, v in sorted(src_counts.items())}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_meta = {
        "stage": str(args.stage_tag),
        "global_cutoff_date": GLOBAL_CUTOFF_DATE,
        "ban_future_250630_sha256": ban_sha,
        "seed": int(args.seed),
        "real_pdb_provenance": real_prov,
        "rfam15_provenance": rfam_prov,
        "tier1_tfg_provenance": tfg_prov,
    }
    source_sha = atomic_write_json(out_dir / "source.json", source_meta)

    sched_obj = {
        "schedule_version": "rnapro_v3_stage2_mixed_v1",
        "stats": {
            "source": source_meta,
            "source_json_sha256": source_sha,
            "total_steps": int(args.total_steps),
            "world_size": int(args.world_size),
            "main_per_rank": int(args.main_per_rank),
            "n_main_slots": len(slots),
            "n_onehop_slots": len(onehop_slots),
            "n_total_slots": tot_all_slots,
            "target_ratios": {
                "real_pdb": args.ratio_real,
                "onehop": args.ratio_onehop,
                "rfam15": args.ratio_rfam,
                "tier1_tfg": args.ratio_tfg,
            },
            "actual_ratios": actual_ratios,
            "source_counts": dict(src_counts),
            "source_weights": source_w_map,
            "tfg_tier_counts": dict(tfg_tier_counts),
            "rfam_gate": {
                "min_plddt": args.rfam_min_plddt,
                "min_pw_lddt": args.rfam_min_pw_lddt,
                "require_geom_gate": bool(args.rfam_require_geom_gate),
                "allow_repaired_geom_gate": bool(args.rfam_allow_repaired_geom_gate),
                "smoke_relax_rfam_gate": bool(args.smoke_relax_rfam_gate),
            },
        },
        "slots": slots,
        "onehop_slots": onehop_slots,
    }
    sched_sha = atomic_write_json(out_dir / "stage2_schedule.json", sched_obj)
    steps_sha = atomic_write_jsonl(out_dir / "stage2_steps.jsonl", steps_rows)
    print(
        f"[STAGE2-SCHED DONE] {args.stage_tag} -> {out_dir}\n"
        f"  steps={args.total_steps} main_slots={len(slots)} onehop_slots={len(onehop_slots)} "
        f"ratios={actual_ratios} tfg_tiers={dict(tfg_tier_counts)}\n"
        f"  stage2_schedule.json={sched_sha[:16]} stage2_steps.jsonl={steps_sha[:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
