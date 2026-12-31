#!/usr/bin/env python3
"""W14c isolated schedule builder. Production is on HOLD.

Freeze02 must be loaded with independent pins. Both teacher rosters are bound
before QC, with a per-mode feature replay. Students regenerate the full ordered
schedule from the approved recipes and compare every slot and step.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

W14B_DIR = Path(__file__).resolve().parent
SUITE_DIR = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/node4090/wave2_eval_v3/suite")
for _p in (str(W14B_DIR), str(SUITE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage2_s2fix369_core as core  # noqa: E402
import geometry_metrics as _geometry
import pool381
from types import SimpleNamespace

for _module, _root in ((core,W14B_DIR),(pool381,W14B_DIR),(_geometry,SUITE_DIR)):
    if Path(_module.__file__).resolve() != _root/(_module.__name__+".py"):
        raise ImportError("Unexpected schedule dependency " + _module.__name__)
compute_rna_tm_score = _geometry.compute_rna_tm_score

REAL_SLOT_IDENTITY_KEYS: Tuple[str, ...] = (
    "pdb_id",
    "release_date",
    "pkl_sha256",
    "domain",
    "bioassembly_pkl",
    "n_rna_chains",
    "n_tokens",
    "target_entities",
    "rfm_route",
    "rfm_view",
    "comp_id",
)


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little")


def _cycle_picker(pool: Sequence[Dict[str, Any]], rng: np.random.Generator):
    core.check(len(pool) > 0, "Cannot sample from empty pool!")
    order: List[int] = []
    pos = 0
    while True:
        if pos >= len(order):
            order = list(range(len(pool)))
            rng.shuffle(order)
            pos = 0
        yield pool[order[pos]]
        pos += 1


def _slot_identity_tuple(sl: Mapping[str, Any]) -> Tuple[Any, ...]:
    vals = []
    for k in REAL_SLOT_IDENTITY_KEYS:
        v = sl.get(k)
        if isinstance(v, list):
            vals.append(tuple(v))
        else:
            vals.append(v)
    return tuple(vals)


def _verify_pkl_sha_batch(items: Sequence[Tuple[str, Path, str]], max_workers: int = 16) -> None:
    """Verify real on-disk `.pkl.gz` content SHA-256 across all unique entries (fail-closed)."""
    def _one(it: Tuple[str, Path, str]) -> Optional[str]:
        pid, p, exp = it
        if not p.is_file():
            return f"Missing bioassembly .pkl.gz on {pid}: {p}"
        got = core.sha256_file(p)
        if got != exp:
            return f"SHA-256 mismatch on {pid} ({p}): actual={got} != expected={exp}"
        return None

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(items)))) as ex:
        for err in ex.map(_one, items):
            if err is not None:
                raise ValueError(f"HARD BLOCK (§二.1 real_pdb pkl verify): {err}")


def load_real_pdb_pools_strict(
    freeze_dir: Path = core.FREEZE02_DIR,
    *,
    expected_freeze_sha256sums: Optional[str] = core.FREEZE02_SHA256SUMS_SHA,
    expected_freeze_schedule_sha: Optional[str] = core.FREEZE02_SCHEDULE_SHA,
    expected_freeze_source_sha: Optional[str] = core.FREEZE02_SOURCE_SHA,
    expected_freeze_order_sha: Optional[str] = core.FREEZE02_ORDER_SHA,
    expected_freeze_sorted_sha: Optional[str] = core.FREEZE02_SORTED_SHA,
    allow_legacy_freeze01_replay: bool = False,
    verify_pkl_bytes: bool = True,
    max_real_tokens: int = 0,
    max_real_main_pool: int = 0,
    max_real_onehop_pool: int = 0,
    unsafe_debug_only: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Production real-PDB loader uniquely locked to `freeze02_3500` (`VERDICT377 §二.1`)."""
    fdir = Path(freeze_dir).resolve()
    core.check(fdir.is_dir(), f"Missing freeze_dir: {fdir}", FileNotFoundError)

    # Forbid empty external anchors (NO fallback to on-the-fly digest!)
    exp_sums = core.require_hex64(expected_freeze_sha256sums, name="expected_freeze_sha256sums")
    exp_sched = core.require_hex64(expected_freeze_schedule_sha, name="expected_freeze_schedule_sha")
    exp_src = core.require_hex64(expected_freeze_source_sha, name="expected_freeze_source_sha")
    exp_order = core.require_hex64(expected_freeze_order_sha, name="expected_freeze_order_sha")
    exp_sorted = core.require_hex64(expected_freeze_sorted_sha, name="expected_freeze_sorted_sha")

    if not allow_legacy_freeze01_replay:
        core.check(
            fdir == core.FREEZE02_DIR.resolve(),
            f"HARD BLOCK (§二.1): Production freeze_dir MUST be freeze02_3500 ({core.FREEZE02_DIR}), got {fdir}",
        )
        core.check(exp_sums == core.FREEZE02_SHA256SUMS_SHA, "HARD BLOCK (§二.1): Must pin freeze02_3500 SHA256SUMS")
        core.check(exp_sched == core.FREEZE02_SCHEDULE_SHA, "HARD BLOCK (§二.1): Must pin freeze02_3500 schedule.json")
        core.check(exp_src == core.FREEZE02_SOURCE_SHA, "HARD BLOCK (§二.1): Must pin freeze02_3500 source.json")
        core.check(exp_order == core.FREEZE02_ORDER_SHA, "HARD BLOCK (§二.1): Must pin freeze02_3500 replay order SHA")
        core.check(exp_sorted == core.FREEZE02_SORTED_SHA, "HARD BLOCK (§二.1): Must pin freeze02_3500 sorted SHA")

    # Block unapproved subset filters in production!
    if (max_real_tokens > 0 or max_real_main_pool > 0 or max_real_onehop_pool > 0) and not unsafe_debug_only:
        raise RuntimeError(
            "HARD BLOCK (§二.1): Unsigned subset filtering (max_real_tokens / max_real_main_pool / max_real_onehop_pool) "
            "is FORBIDDEN outside unsafe_debug_only=True!"
        )

    # Verify SHA256SUMS, schedule.json, source.json, and cross-link inside SHA256SUMS!
    raw_sums = core.read_verified_bytes(fdir / "SHA256SUMS", exp_sums, label="freeze/SHA256SUMS")
    sums_map = core.parse_sha256sums_bytes(raw_sums)
    raw_sched = core.read_verified_bytes(fdir / "schedule.json", exp_sched, label="freeze/schedule.json")
    raw_src = core.read_verified_bytes(fdir / "source.json", exp_src, label="freeze/source.json")
    core.check(sums_map.get("schedule.json") == exp_sched, "freeze/SHA256SUMS disagrees with schedule.json SHA")
    core.check(sums_map.get("source.json") == exp_src, "freeze/SHA256SUMS disagrees with source.json SHA")

    # Load optional fold mapping (from verified folds.jsonl)
    fold_by_pdb: Dict[str, int] = {}
    folds_p = fdir / "folds.jsonl"
    if folds_p.is_file() and "folds.jsonl" in sums_map:
        raw_f = core.read_verified_bytes(folds_p, sums_map["folds.jsonl"], label="freeze/folds.jsonl")
        for ln in raw_f.decode("utf-8").splitlines():
            if not ln.strip():
                continue
            fr = core.strict_json_loads(ln)
            if "pdb_id" in fr and "fold" in fr:
                fold_by_pdb[str(fr["pdb_id"]).lower()] = int(fr["fold"])

    sched = core.strict_json_loads(raw_sched)
    _src_obj = core.strict_json_loads(raw_src)

    # Build main_pool + check duplicate-ID metadata consistency across EVERY slot!
    seen_main_id: Dict[str, Tuple[Any, ...]] = {}
    main_pool: List[Dict[str, Any]] = []
    pkl_verify_queue: List[Tuple[str, Path, str]] = []
    seen_pkl_check: Set[Tuple[str, str]] = set()

    for sl in sched["slots"]:
        pid = str(sl["pdb_id"]).lower()
        ident = _slot_identity_tuple(sl)
        if pid in seen_main_id:
            core.check(
                seen_main_id[pid] == ident,
                f"HARD BLOCK (§二.1): Duplicate real_pdb '{pid}' has conflicting metadata across slots!",
            )
            continue
        rd = core.require_valid_cutoff_date(str(sl.get("release_date", "")), ctx=f"real_main:{pid}")
        core.assert_no_forbidden_source(pid, context="real_pdb_main")
        pkl_p = Path(sl["bioassembly_pkl"])
        if not pkl_p.is_file():
            raise FileNotFoundError(f"HARD BLOCK (§4.3.3): Missing real PDB bioassembly: {pkl_p}")
        pkl_sha = core.require_hex64(str(sl.get("pkl_sha256", "")).strip(), name=f"real_main_pkl_sha({pid})")
        seen_main_id[pid] = ident
        if (str(pkl_p), pkl_sha) not in seen_pkl_check:
            seen_pkl_check.add((str(pkl_p), pkl_sha))
            pkl_verify_queue.append((pid, pkl_p, pkl_sha))
        main_pool.append({
            "pdb_id": pid,
            "domain": str(sl["domain"]).upper(),
            "release_date": rd,
            "bioassembly_pkl": str(pkl_p),
            "pkl_sha256": pkl_sha,
            "n_tokens": int(sl["n_tokens"]),
            "n_rna_chains": int(sl.get("n_rna_chains", 1)),
            "comp_id": str(sl.get("comp_id", pid)),
            "rfm_route": str(sl.get("rfm_route", "OFF")),
            "rfm_view": str(sl.get("rfm_view", "OFF")),
            "source_kind": "real_pdb",
            "conf_weight": 1.0,
        })

    seen_oh_id: Dict[str, Tuple[Any, ...]] = {}
    onehop_pool: List[Dict[str, Any]] = []
    for sl in sched["onehop_slots"]:
        pid = str(sl["pdb_id"]).lower()
        ident = _slot_identity_tuple(sl)
        if pid in seen_oh_id:
            core.check(
                seen_oh_id[pid] == ident,
                f"HARD BLOCK (§二.1): Duplicate 1-Hop '{pid}' has conflicting metadata across slots!",
            )
            continue
        rd = core.require_valid_cutoff_date(str(sl.get("release_date", "")), ctx=f"real_onehop:{pid}")
        core.assert_no_forbidden_source(pid, context="real_pdb_onehop")
        pkl_p = Path(sl["bioassembly_pkl"])
        if not pkl_p.is_file():
            raise FileNotFoundError(f"HARD BLOCK (§4.3.3): Missing 1-Hop bioassembly: {pkl_p}")
        pkl_sha = core.require_hex64(str(sl.get("pkl_sha256", "")).strip(), name=f"real_onehop_pkl_sha({pid})")
        seen_oh_id[pid] = ident
        if (str(pkl_p), pkl_sha) not in seen_pkl_check:
            seen_pkl_check.add((str(pkl_p), pkl_sha))
            pkl_verify_queue.append((pid, pkl_p, pkl_sha))
        onehop_pool.append({
            "pdb_id": pid,
            "domain": "ONEHOP_RBP",
            "release_date": rd,
            "bioassembly_pkl": str(pkl_p),
            "pkl_sha256": pkl_sha,
            "n_tokens": int(sl["n_tokens"]),
            "n_rna_chains": 0,
            "comp_id": str(sl.get("comp_id", pid)),
            "target_entities": list(sl.get("target_entities", ["1"])),
            "rfm_route": "OFF",
            "rfm_view": "OFF",
            "source_kind": "onehop",
            "conf_weight": 1.0,
        })

    # Verify exact full-pool counts + raw replay order digest (`8e9b008a...`) + sorted digest (`62e8d753...`)!
    core.check(len(main_pool) == 8516 and len(onehop_pool) == 1873, f"Unexpected real pool sizes: {len(main_pool)} / {len(onehop_pool)}")
    actual_order_sha = core.canonical_json_sha256([main_pool, onehop_pool])
    actual_sorted_sha = core.canonical_json_sha256([
        sorted(main_pool, key=lambda row: row["pdb_id"]),
        sorted(onehop_pool, key=lambda row: row["pdb_id"]),
    ])
    core.check(
        actual_order_sha == exp_order,
        f"HARD BLOCK (§二.1): Real pool raw replay order SHA mismatch: actual={actual_order_sha} != expected={exp_order}",
    )
    core.check(
        actual_sorted_sha == exp_sorted,
        f"HARD BLOCK (§二.1): Real pool sorted SHA mismatch: actual={actual_sorted_sha} != expected={exp_sorted}",
    )

    # True `.pkl.gz` content SHA-256 verification on disk!
    if verify_pkl_bytes:
        _verify_pkl_sha_batch(pkl_verify_queue)

    # Optional debug-only subset filters (only reachable when unsafe_debug_only=True!)
    if max_real_tokens > 0:
        main_pool = [x for x in main_pool if int(x["n_tokens"]) <= max_real_tokens]
        onehop_pool = [x for x in onehop_pool if int(x["n_tokens"]) <= max_real_tokens]
    if max_real_main_pool > 0 and len(main_pool) > max_real_main_pool:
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
    if max_real_onehop_pool > 0:
        onehop_pool = onehop_pool[:max_real_onehop_pool]

    # Attach fold metadata AFTER verifying canonical pools377 order hash!
    for x in main_pool:
        if x["pdb_id"] in fold_by_pdb:
            x["fold"] = fold_by_pdb[x["pdb_id"]]

    return main_pool, onehop_pool, {
        "freeze_dir": str(fdir),
        "freeze_edition": "freeze01_legacy" if allow_legacy_freeze01_replay else "freeze02_3500",
        "freeze_sha256sums_sha256": exp_sums,
        "freeze_schedule_sha256": exp_sched,
        "freeze_source_sha256": exp_src,
        "freeze_order_sha256": actual_order_sha,
        "freeze_sorted_sha256": actual_sorted_sha,
        "verified_pkl_bytes": bool(verify_pkl_bytes),
        "n_real_main_unique": len(main_pool),
        "n_real_onehop_unique": len(onehop_pool),
    }


def _verify_pins_and_signature_strict(
    r: Mapping[str, Any],
    *,
    ctx: str,
    batch_pins_ref: Optional[Dict[str, Any]],
    expected_confidence_head_sha256: Optional[str],
    expected_teacher_signature: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Validate all 14 mandatory_pins + batch consistency + `core.require_teacher_signature`!"""
    pins = r.get("pins")
    core.check(isinstance(pins, Mapping), f"HARD BLOCK (§三): Missing pins mapping on {ctx}")
    for k in core.MANDATORY_PINS:
        core.check(k in pins and isinstance(pins[k], str) and bool(pins[k].strip()), f"HARD BLOCK (§三): Missing mandatory pin '{k}' on {ctx}")
    # Strictly require 64-hex head/host/contract/bindings SHAs (reject monotone placeholders like '0'*64!)
    core.require_hex64(pins["confidence_head_sha256"], name=f"pins.confidence_head_sha256({ctx})", reject_monotone=True)
    core.require_hex64(pins["host_sha256"], name=f"pins.host_sha256({ctx})", reject_monotone=True)
    core.require_hex64(pins["contract_sha256"], name=f"pins.contract_sha256({ctx})", reject_monotone=True)
    core.check(pins["contract_sha256"] == core.CONTRACT369_SHA256, f"contract_sha256 pin mismatch on {ctx}")
    core.check(pins["tbm_policy"] == "OFF", f"Unapproved tbm_policy pin on {ctx}: {pins['tbm_policy']!r}")

    if expected_confidence_head_sha256 is not None:
        exp_h = core.require_hex64(expected_confidence_head_sha256, name="expected_confidence_head_sha256")
        core.check(
            pins["confidence_head_sha256"] == exp_h,
            f"HARD BLOCK (§三): confidence_head_sha256 mismatch on {ctx}: got={pins['confidence_head_sha256']} != expected={exp_h}",
        )
    if batch_pins_ref is not None:
        core.check(dict(pins) == batch_pins_ref, f"HARD BLOCK (§三): Cross-run pin splice detected on {ctx}!")

    core.check(isinstance(expected_teacher_signature, Mapping), "external expected_teacher_signature required")
    actual_sig = r.get("teacher_signature")
    core.check(isinstance(actual_sig, Mapping), f"Missing teacher_signature on {ctx}")
    pool381.equal(pins, expected_teacher_signature["pins"], "external pins")
    core.require_teacher_signature(actual=actual_sig, expected=expected_teacher_signature)
    return dict(pins)


def _load_rfam_reference_index() -> Dict[str, Dict[str, Any]]:
    idx_p = core.W4_DIR / "rfam15_distill_3000.jsonl"
    raw = core.read_verified_bytes(idx_p, core.EXPECTED_RFAM15_INDEX_SHA256, label="rfam15_distill_3000.jsonl")
    out: Dict[str, Dict[str, Any]] = {}
    for ln in raw.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        row = core.strict_json_loads(ln)
        core.check(str(row["rfam_ac"]).upper() not in out, "duplicate Rfam reference")
        out[str(row["rfam_ac"]).upper()] = row
    return out


def _load_tier1_reference_index() -> Dict[str, Dict[str, Any]]:
    idx_p = core.W5_DIR / "tier1_tfg_hints_pack/tier1_hints_index.jsonl"
    raw = core.read_verified_bytes(idx_p, core.EXPECTED_TIER1_INDEX_SHA256, label="tier1_hints_index.jsonl")
    out: Dict[str, Dict[str, Any]] = {}
    for ln in raw.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        row = core.strict_json_loads(ln)
        core.check(str(row["hint_id"]) not in out, "duplicate TFG reference")
        out[str(row["hint_id"])] = row
    return out


def _verify_rfam_record_full_closure(
    r: Mapping[str, Any],
    *,
    rfam_ref_by_ac: Mapping[str, Mapping[str, Any]],
    policy: Mapping[str, Any],
    unsafe_debug_only: bool,
    smoke_relax_gate: bool,
    batch_pins_ref: Optional[Dict[str, Any]],
    expected_confidence_head_sha256: Optional[str],
    expected_teacher_signature: Optional[Mapping[str, Any]],
) -> Tuple[str, Optional[Dict[str, Any]], List[str], Dict[str, Any]]:
    """Strict Rfam full closure (`VERDICT377 §三`): ALL evidence/format/non-winning errors -> RAISE (`ERROR`)!"""
    pid = str(r.get("pdb_id", "")).lower()
    ac = str(r.get("rfam_ac", "")).upper()
    core.check(bool(pid) and bool(ac) and pid == f"rfam15_{ac.lower()}", f"Invalid Rfam pdb_id/rfam_ac: {pid!r} / {ac!r}")
    core.check(ac in rfam_ref_by_ac, f"Unknown Rfam AC not in signed rfam15_distill_3000.jsonl: {ac}")
    ref_row = rfam_ref_by_ac[ac]
    ref_seq = str(ref_row["sequence"]).strip().upper().replace("T", "U")

    outcome = r.get("outcome")
    core.check(
        isinstance(outcome, str) and outcome in core.VALID_OUTCOMES,
        f"HARD BLOCK (§三): Unknown/invalid Rfam outcome on {pid}: {outcome!r}",
    )
    if outcome == core.OUTCOME_ERROR:
        raise RuntimeError(f"HARD BLOCK (§0/§三): Upstream Rfam ERROR record blocks batch seal on {pid}")

    if bool(r.get(core.DEBUG_MARKER, False)) and not unsafe_debug_only:
        raise RuntimeError(f"HARD BLOCK (§1.1): NON_PRODUCTION_DEBUG record '{pid}' refused in production!")

    pins = _verify_pins_and_signature_strict(
        r,
        ctx=pid,
        batch_pins_ref=batch_pins_ref,
        expected_confidence_head_sha256=expected_confidence_head_sha256,
        expected_teacher_signature=expected_teacher_signature,
    )

    # Validate INELIGIBLE against signed Rfam reference sequence!
    elig_ref, inelig_ref_reason = core.check_canonical_rna_eligibility([ref_seq], min_len=30, max_len=1500)
    if outcome == core.OUTCOME_INELIGIBLE:
        core.check(not elig_ref, f"HARD BLOCK (§三): Canonical ACGU target {pid} falsely marked INELIGIBLE!")
        return core.OUTCOME_INELIGIBLE, None, [f"ineligible:{r.get('ineligible_reason', inelig_ref_reason)}"], pins
    core.check(elig_ref, f"HARD BLOCK (§三): Ineligible target {pid} ({inelig_ref_reason}) had outcome={outcome}!")

    core.assert_no_forbidden_source(f"{pid} {ac}", context=pid)
    rd = core.require_valid_cutoff_date(str(r.get("release_date", "")), ctx=pid)
    core.check(str(r.get("coord_source")) == core.RFAM_NATIVE_TAG, f"Wrong coord_source on {pid}: {r.get('coord_source')!r}")

    seqs = r.get("sequences")
    core.check(isinstance(seqs, list) and len(seqs) == 1 and str(seqs[0]) == ref_seq, f"Rfam sequence mismatch vs signed index on {pid}")
    core.check(str(r.get("seq_sha256")) == str(ref_row["seq_sha256"]), f"Rfam seq_sha256 mismatch on {pid}")

    # Verify per_draw_records table exists & covers all 4 draws (fixes checks377 `rfam_draw_table_missing`!)
    pdr = r.get("per_draw_records")
    core.check(isinstance(pdr, list) and len(pdr) == 4, f"HARD BLOCK (§三): Missing/incomplete per_draw_records on {pid}")
    core.check([d.get("draw_id") for d in pdr] == [0, 1, 2, 3], f"HARD BLOCK (§三): Bad draw_ids in per_draw_records on {pid}")

    # Verify gates mapping has ALL 5 strict Python bools (fixes `rfam_gate_changed` & string-bool bug!)
    gates_rec = r.get("gates")
    core.check(isinstance(gates_rec, Mapping), f"HARD BLOCK (§三): Missing gates dict on {pid}")
    for gk in ("g1_plddt_ge_70", "g2_sym_pairwise_ge_065", "g3_top1_support_ge_065", "g4_native_abs_geom_ok", "full_teacher_accept"):
        core.check(gk in gates_rec, f"HARD BLOCK (§三): Missing required sub-gate '{gk}' on {pid}")
        core.require_bool(gates_rec[gk], name=f"gates.{gk}({pid})")

    # Verify MSA depth & binary64 hex consistency!
    req_msa = core.require_bool(r.get("req_rna_msa"), name=f"req_rna_msa({pid})")
    raw_aln = core.require_int(r.get("rna_unpair_num_alignments"), lo=int(req_msa), name=f"rna_unpair_num_alignments({pid})")
    rec_nonq = core.require_int(r.get("rna_nonq_depth"), lo=0, name=f"rna_nonq_depth({pid})")
    exp_nonq, exp_df = core.depth_features(req_rna_msa=req_msa, msa_raw={"rna_unpair_num_alignments": raw_aln} if req_msa else {})
    core.check(rec_nonq == exp_nonq, f"HARD BLOCK (§三): rna_nonq_depth mismatch on {pid}")
    rec_df = core.require_real(r.get("depth_feat_raw"), 0.0, 1.0, name=f"depth_feat_raw({pid})")
    core.check(rec_df == exp_df and str(r.get("depth_feat_hex")) == exp_df.hex(), f"HARD BLOCK (§三): depth_feat raw/hex mismatch on {pid}")

    # Verify A3M receipt exists & has valid 64-hex SHA!
    a3m_info = r.get("a3m_info")
    core.check(isinstance(a3m_info, Mapping) and bool(str(a3m_info.get("a3m_path", "")).strip()), f"Missing a3m_info on {pid}")
    a3m_sha = core.require_hex64(a3m_info.get("a3m_sha256"), name=f"a3m_sha256({pid})")

    # 1. Verify native NPZ full bytes BEFORE loading, and audit ALL 4 DRAWS (incl. non-winning!)
    npz_p = Path(str(r.get("native_npz", "")))
    npz_sha = core.require_hex64(r.get("native_npz_sha256"), name=f"native_npz_sha256({pid})")
    npz_raw = core.read_verified_bytes(npz_p, npz_sha, label=f"native_npz:{pid}")
    with np.load(io.BytesIO(npz_raw), allow_pickle=False) as z:
        for rk in ("pred_coords", "per_atom_plddt_01_fp32", "ranking_scores", "rna_mean_plddt_raw", "ptm", "c1_indices", "draw_ids"):
            core.check(rk in z.files, f"native_npz missing '{rk}' on {pid}")
        pred_coords = z["pred_coords"]
        per_atom_plddt = z["per_atom_plddt_01_fp32"]
        ranking_scores = z["ranking_scores"]
        npz_plddt_arr = z["rna_mean_plddt_raw"]
        ptm_arr = z["ptm"]
        c1_indices = z["c1_indices"]
        draw_ids = [int(d) for d in z["draw_ids"].tolist()]
        has_npz_topo = "topo_atom_name" in z.files
        npz_topo = core.unpack_atom_topology_from_npz(z) if has_npz_topo else None

    core.check(draw_ids == [0, 1, 2, 3], f"Bad native_npz draw_ids on {pid}: {draw_ids}")
    core.check(pred_coords.ndim == 3 and pred_coords.shape[0] == 4 and pred_coords.shape[2] == 3, f"Bad pred_coords shape on {pid}")
    core.check(bool(np.isfinite(pred_coords).all()), f"HARD BLOCK (§三): Non-finite pred_coords in native_npz (incl. non-winning draw!) on {pid}")
    core.check(per_atom_plddt.shape == (4, pred_coords.shape[1]), f"Bad per_atom_plddt shape on {pid}")
    core.check(bool(np.isfinite(per_atom_plddt).all()), f"HARD BLOCK (§三): Non-finite per_atom_plddt_01_fp32 (incl. non-winning draw!) on {pid}")
    core.check(bool(np.isfinite(ranking_scores).all()) and len(ranking_scores) == 4, f"Non-finite ranking_scores on {pid}")
    core.check(bool(np.isfinite(ptm_arr).all()) and len(ptm_arr) == 4, f"Non-finite ptm on {pid}")

    # Recompute binary64 per-atom pLDDT for ALL 4 DRAWS & verify every draw record!
    all_atoms_mask = np.ones((per_atom_plddt.shape[1],), dtype=bool)
    recomp_plddts: List[Tuple[float, str]] = []
    for d_i in range(4):
        pl_raw, pl_hex, _ = core.compute_rna_mean_plddt_raw_from_atom_probs(
            per_atom_plddt[d_i], all_atoms_mask, require_all_atoms=True
        )
        recomp_plddts.append((pl_raw, pl_hex))
        dr = pdr[d_i]
        rec_dr_pl = core.require_real(dr.get("rna_mean_plddt_raw"), 0.0, 100.0, name=f"per_draw[{d_i}].rna_mean_plddt_raw")
        core.check(
            rec_dr_pl == pl_raw and str(dr.get("rna_mean_plddt_hex")) == pl_hex and float(npz_plddt_arr[d_i]) == pl_raw,
            f"HARD BLOCK (§三): Draw {d_i} pLDDT raw/hex mismatch on {pid}",
        )
        rec_dr_rk = core.require_real(dr.get("ranking_score_raw"), name=f"per_draw[{d_i}].ranking_score_raw")
        core.check(rec_dr_rk == float(ranking_scores[d_i]) and str(dr.get("ranking_score_hex")) == float(ranking_scores[d_i]).hex(), f"Draw {d_i} ranking_score mismatch on {pid}")
        if npz_topo is not None:
            ak_z, b_z, el_z = npz_topo
            ga_z = core.native_abs_geom_audit(pred_coords[d_i], [ref_seq], ak_z, b_z, elements=el_z)
            rec_ga = dr.get("native_abs_geom_audit")
            core.check(isinstance(rec_ga, Mapping), f"Missing native_abs_geom_audit on draw {d_i} of {pid}")
            for gk_i in ("passes_hard_gate", "chiral_bad", "non_o3p_bad", "o3p_bad_145_178", "nb_clash_20"):
                core.check(rec_ga.get(gk_i) == ga_z[gk_i], f"HARD BLOCK (§三): Draw {d_i} RCCD369 '{gk_i}' mismatch on {pid}")

    # Recompute consensus & Top-1 selection from verified native NPZ!
    c1_points = [pred_coords[i, c1_indices, :].astype(np.float64) for i in range(4)]
    recomp_cons = core.consensus(
        c1_points,
        ranking_scores.tolist(),
        draw_ids,
        lambda pa, pb: float(compute_rna_tm_score(pa, pb)),
    )
    top1_draw_id = int(recomp_cons["top1_draw_id"])
    top1_idx = int(recomp_cons["top1_storage_idx"])
    core.check(
        core.require_int(r.get("top1_draw_id"), lo=0, hi=3, name="top1_draw_id") == top1_draw_id
        and core.require_int(r.get("top1_storage_idx"), lo=0, hi=3, name="top1_storage_idx") == top1_idx,
        f"HARD BLOCK (§三): Top-1 draw mismatch on {pid}",
    )

    top1_pl_raw, top1_pl_hex = recomp_plddts[top1_idx]
    rec_top1_pl = core.require_real(r.get("top1_rna_mean_plddt_raw"), 0.0, 100.0, name="top1_rna_mean_plddt_raw")
    core.check(
        rec_top1_pl == top1_pl_raw and str(r.get("top1_rna_mean_plddt_hex")) == top1_pl_hex,
        f"HARD BLOCK (§三): top1_rna_mean_plddt raw/hex drift on {pid}!",
    )

    man_cons = r.get("consensus")
    core.check(isinstance(man_cons, Mapping), f"Missing consensus dict on {pid}")
    core.check(
        core.require_real(man_cons.get("sym_pairwise_c1_lddt_mean_raw"), 0.0, 1.0) == recomp_cons["sym_pairwise_c1_lddt_mean_raw"]
        and str(man_cons.get("sym_pairwise_c1_lddt_mean_hex")) == recomp_cons["sym_pairwise_c1_lddt_mean_hex"]
        and core.require_real(man_cons.get("top1_support_sym_lddt_mean_raw"), 0.0, 1.0) == recomp_cons["top1_support_sym_lddt_mean_raw"]
        and str(man_cons.get("top1_support_sym_lddt_mean_hex")) == recomp_cons["top1_support_sym_lddt_mean_hex"],
        f"HARD BLOCK (§三): Consensus raw/hex mismatch on {pid}",
    )

    # Verify top1 coord digest!
    npz_top1_bytes = core.canonical_f32_le_bytes(pred_coords[top1_idx])
    core.check(
        core.sha256_bytes(npz_top1_bytes) == str(r.get("top1_coord_le_f32_sha256")),
        f"HARD BLOCK (§三): top1_coord_le_f32_sha256 mismatch on {pid}",
    )

    # Verify .pkl.gz if present (and MANDATORY when outcome == ACCEPT!)
    pkl_str = r.get("bioassembly_pkl")
    pkl_sha = r.get("bioassembly_pkl_sha256")
    recomp_geom: Optional[Dict[str, Any]] = None
    if pkl_str or pkl_sha:
        core.check(bool(pkl_str) and bool(pkl_sha), f"Partial bioassembly_pkl/sha on {pid}")
        pkl_raw = core.read_verified_bytes(Path(str(pkl_str)), str(pkl_sha), label=f"rfam_pkl:{pid}")
        bio = pickle.loads(gzip.decompress(pkl_raw))
        core.check(str(bio.get("pdb_id", "")).lower() == pid, f"PKL pdb_id mismatch on {pid}")
        core.check(list(bio.get("sequences", {}).values()) == [ref_seq], f"PKL sequence mismatch on {pid}")
        aa = bio["atom_array"]
        ta = bio["token_array"]
        core.check(np.array_equal(core.extract_strict_c1_indices(aa, ta), c1_indices), f"PKL C1' mapping mismatch on {pid}")
        pkl_coord_bytes = core.canonical_f32_le_bytes(aa.coord)
        core.check(pkl_coord_bytes == npz_top1_bytes, f"HARD BLOCK (§1.5): PKL coords != native NPZ top1 byte-for-byte on {pid}!")
        # Audit ALL 4 draws using verified PKL AtomArray topology (catches bad non-winning coords/elements/dup bonds even on legacy NPZ!)
        ak_p, b_p, el_p = core.extract_atom_topology_with_elements(aa)
        for d_i in range(4):
            ga_d = core.native_abs_geom_audit(pred_coords[d_i], [ref_seq], ak_p, b_p, elements=el_p)
            if d_i == top1_idx:
                recomp_geom = ga_d
            rec_ga = pdr[d_i].get("native_abs_geom_audit")
            core.check(isinstance(rec_ga, Mapping), f"Missing native_abs_geom_audit on draw {d_i} of {pid}")
            for gk_i in ("passes_hard_gate", "chiral_bad", "non_o3p_bad", "o3p_bad_145_178", "nb_clash_20"):
                core.check(rec_ga.get(gk_i) == ga_d[gk_i], f"HARD BLOCK (§三): Draw {d_i} RCCD369 '{gk_i}' mismatch vs PKL topology on {pid}")
        # Check PKL distill_meta consistency!
        dm = bio.get("distill_meta")
        core.check(isinstance(dm, Mapping), f"PKL missing distill_meta on {pid}")
        core.check(dm.get("top1_coord_le_f32_sha256") == str(r["top1_coord_le_f32_sha256"]), f"PKL distill_meta coord SHA mismatch on {pid}")
        core.check(dm.get("native_npz_sha256") == npz_sha, f"PKL distill_meta native_npz_sha256 mismatch on {pid}")
        core.check(dm.get("pins") == pins, f"PKL distill_meta pins mismatch on {pid}")
        pool381.fields(dm,{k:r[k] for k in ("teacher_signature","contract_version","package_edition",
                                 "NON_PRODUCTION_DEBUG","rfam_ac","seq_sha256","coord_source",
                                 "top1_draw_id","top1_storage_idx","gates")},"PKL Rfam identity")
        pool381.equal(dm.get("authority_sha256"),r.get("authority_sha256"),"PKL Rfam authority")
    else:
        core.check(outcome == core.OUTCOME_REJECT, f"HARD BLOCK (§三): ACCEPT record {pid} missing bioassembly_pkl!")
        core.check(npz_topo is not None, f"HARD BLOCK (§三): REJECT record {pid} without PKL must carry NPZ topology for independent audit!")
        ak_z, b_z, el_z = npz_topo
        recomp_geom = core.native_abs_geom_audit(pred_coords[top1_idx], [ref_seq], ak_z, b_z, elements=el_z)

    core.check(recomp_geom is not None, f"Failed to recompute RCCD369 on {pid}")
    rec_top1_geom = r.get("top1_native_abs_geom_audit")
    core.check(isinstance(rec_top1_geom, Mapping), f"Missing top1_native_abs_geom_audit on {pid}")
    core.check(
        core.require_bool(rec_top1_geom.get("passes_hard_gate"), name="top1_geom.passes_hard_gate") is bool(recomp_geom["passes_hard_gate"]),
        f"HARD BLOCK (§三): top1 geometry gate mismatch on {pid}",
    )

    recomp_gates = core.evaluate_rfam_gates_exact(
        plddt_raw=top1_pl_raw,
        sym_pairwise_c1_lddt_mean_raw=recomp_cons["sym_pairwise_c1_lddt_mean_raw"],
        top1_support_sym_lddt_mean_raw=recomp_cons["top1_support_sym_lddt_mean_raw"],
        native_geom_hard_ok=bool(recomp_geom["passes_hard_gate"]),
    )
    for gk in ("g1_plddt_ge_70", "g2_sym_pairwise_ge_065", "g3_top1_support_ge_065", "g4_native_abs_geom_ok", "full_teacher_accept"):
        core.check(
            gates_rec[gk] is recomp_gates[gk],
            f"HARD BLOCK (§三): Rfam sub-gate '{gk}' contradiction on {pid}: manifest={gates_rec[gk]} != recomputed={recomp_gates[gk]}!",
        )
    expected_outcome = core.OUTCOME_ACCEPT if recomp_gates["full_teacher_accept"] else core.OUTCOME_REJECT
    core.check(
        outcome == expected_outcome,
        f"HARD BLOCK (§三): Rfam outcome '{outcome}' contradicts recomputed gates '{expected_outcome}' on {pid}!",
    )

    conf_w = core.compute_conf_weight_raw(top1_pl_raw, recomp_cons["sym_pairwise_c1_lddt_mean_raw"])
    core.check(
        core.require_real(r.get("conf_weight_raw"), 0.5, 1.0) == conf_w and str(r.get("conf_weight_hex")) == conf_w.hex(),
        f"HARD BLOCK (§三): conf_weight raw/hex mismatch on {pid}",
    )

    admitted_prod = core.teacher_accept(
        plddt=top1_pl_raw,
        pw=recomp_cons["sym_pairwise_c1_lddt_mean_raw"],
        top1_pw=recomp_cons["top1_support_sym_lddt_mean_raw"],
        nat_geom_ok=bool(recomp_geom["passes_hard_gate"]),
        rep_geom_ok=False,
        declared_accept=gates_rec["full_teacher_accept"],
        native_top1=(str(r.get("coord_source")) == core.RFAM_NATIVE_TAG),
        package_matches=True,
        policy=policy,
    )
    # Under explicit isolated `unsafe_debug_only=True` (already hard-blocked from production tags & filenames),
    # allow admitting genuine 4-gate-passing Rfam debug targets when ALL quality-gate knobs equal RFAM_POLICY
    # (only debug wrapper flags `unsafe_debug_only`/`allow_step0_debug` differ from production RFAM_POLICY).
    debug_strict_quality_ok = False
    if unsafe_debug_only and not admitted_prod:
        eff_policy = dict(policy)
        eff_policy["unsafe_debug_only"] = 0
        eff_policy["allow_step0_debug"] = 0
        debug_strict_quality_ok = core.teacher_accept(
            plddt=top1_pl_raw,
            pw=recomp_cons["sym_pairwise_c1_lddt_mean_raw"],
            top1_pw=recomp_cons["top1_support_sym_lddt_mean_raw"],
            nat_geom_ok=bool(recomp_geom["passes_hard_gate"]),
            rep_geom_ok=False,
            declared_accept=gates_rec["full_teacher_accept"],
            native_top1=(str(r.get("coord_source")) == core.RFAM_NATIVE_TAG),
            package_matches=True,
            policy=eff_policy,
        )
    admitted_strict = bool(admitted_prod or debug_strict_quality_ok)
    core.check(not smoke_relax_gate, "Rfam relaxation forbidden")
    pool381.equal(r.get("rejection_reasons"),recomp_gates["rejection_reasons"],"Rfam QC evidence")
    if not admitted_strict:
        return core.OUTCOME_REJECT, None, list(recomp_gates["rejection_reasons"]), pins

    core.check(bool(pkl_str) and bool(pkl_sha), f"Cannot admit Rfam target {pid} without verified bioassembly_pkl!")
    route, view, layout_len = core.classify_rfm_route_and_view([len(ref_seq)])
    entry = {
        "pdb_id": pid,
        "rfm_key": f"rfam15_{ac.lower()}",
        "domain": "RNA",
        "release_date": rd,
        "bioassembly_pkl": str(pkl_str),
        "pkl_sha256": str(pkl_sha),
        "n_tokens": len(ref_seq),
        "n_rna_chains": 1,
        "layout_len": layout_len,
        "comp_id": str(r.get("clan") or ac),
        "rfam_ac": ac,
        "rfm_route": route,
        "rfm_view": view,
        "source_kind": "rfam15",
        "conf_weight": conf_w,
        "conf_weight_hex": conf_w.hex(),
        "coord_source": core.RFAM_NATIVE_TAG,
        "passed_strict_qc": admitted_strict,
        "msa_off_approved": False,
        "rna_msa_chains": [{
            "chain_idx": 0,
            "seq_sha256": str(ref_row["seq_sha256"]),
            "a3m_path": str(a3m_info["a3m_path"]),
            "a3m_sha256": a3m_sha,
        }],
    }
    return core.OUTCOME_ACCEPT, entry, [], pins


def load_rfam_teacher_pool_v3(
    manifest_paths: Sequence[Path],
    *,
    expected_manifest_shas: Optional[Mapping[str, str]] = None,
    summary_paths: Optional[Sequence[Path]] = None,
    expected_summary_shas: Optional[Mapping[str, str]] = None,
    authority_profile: str = "step2",
    policy: Mapping[str, Any] = core.RFAM_POLICY,
    unsafe_debug_only: bool = False,
    smoke_relax_gate: bool = False,
    expected_confidence_head_sha256: Optional[str] = None,
    expected_teacher_signature: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    pool381.require(not smoke_relax_gate and dict(policy) in (core.RFAM_POLICY,dict(core.RFAM_POLICY,unsafe_debug_only=1)),
                    "Rfam unauthorized policy")
    rfam_ref_by_ac = _load_rfam_reference_index()
    norm_shas, _, provenance = pool381.validate(
        "rfam",manifest_paths,expected_manifest_shas,summary_paths,expected_summary_shas,
        authority_profile,expected_teacher_signature,expected_confidence_head_sha256,
        unsafe_debug_only,rfam_ref_by_ac)

    pool: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    manifest_shas: Dict[str, str] = {}
    qc_counts: Counter = Counter()
    saw_debug = False
    batch_pins_ref: Optional[Dict[str, Any]] = None

    for mp in manifest_paths:
        rp = str(Path(mp).resolve())
        exp_sha = norm_shas[rp]
        raw = core.read_verified_bytes(Path(rp), exp_sha, label=Path(mp).name)
        manifest_shas[rp] = exp_sha

        for ln in raw.decode("utf-8").splitlines():
            if not ln.strip():
                continue
            r = core.strict_json_loads(ln)
            qc_counts["total_read"] += 1
            pid = str(r.get("pdb_id", "")).lower()
            core.check(bool(pid) and pid not in seen_ids, f"Duplicate or empty Rfam pdb_id in manifests: {pid!r}")
            seen_ids.add(pid)
            if bool(r.get(core.DEBUG_MARKER, False)):
                saw_debug = True
            st, entry, _reasons, rec_pins = _verify_rfam_record_full_closure(
                r,
                rfam_ref_by_ac=rfam_ref_by_ac,
                policy=policy,
                unsafe_debug_only=unsafe_debug_only,
                smoke_relax_gate=smoke_relax_gate,
                batch_pins_ref=batch_pins_ref,
                expected_confidence_head_sha256=expected_confidence_head_sha256,
                expected_teacher_signature=expected_teacher_signature,
            )
            pool381.equal(st,r["outcome"],"Rfam admission vs manifest")
            if batch_pins_ref is None:
                batch_pins_ref = rec_pins
            if st == core.OUTCOME_ACCEPT and entry is not None:
                qc_counts["admitted"] += 1
                pool.append(entry)
            elif st == core.OUTCOME_INELIGIBLE:
                qc_counts["ineligible"] += 1
                qc_counts["rejected_or_ineligible"] += 1
            else:
                qc_counts["rejected"] += 1
                qc_counts["rejected_or_ineligible"] += 1

    return pool, {**provenance, "manifest_sha256s": manifest_shas, "qc_counts": dict(qc_counts), "saw_debug": saw_debug}


def _replay_tfg_selection_from_meta(
    *,
    r: Mapping[str, Any],
    pred_coords: np.ndarray,
    c1_indices: Optional[np.ndarray],
    expected_sel_draw: int,
    conf_tag: str,
    ctx: str,
) -> None:
    """Independently replay TFG selector when candidate metadata is present (`VERDICT377 §三`)."""
    sm = r.get("selection_meta")
    core.check(isinstance(sm, Mapping) and len(sm) > 0, f"HARD BLOCK (§三): Missing/empty selection_meta on {ctx}")
    kind = str(sm.get("selector_kind", ""))
    B = int(pred_coords.shape[0])
    core.check(0 <= expected_sel_draw < B, f"selected_draw_id {expected_sel_draw} out of range [0, {B}) on {ctx}")

    expected_kind = {"low_mode":"xsi_bimodal_f64", "high_mode":"xsi_bimodal_f64",
                     "state0":"dance_diff2d", "state1":"dance_diff2d", "guided_top1":"probing_1d_f64"}
    pool381.equal(kind,expected_kind[conf_tag],"TFG selector identity")
    pool381.equal(sm.get("draw_ids"),list(range(B)),"TFG draw roster")
    if kind == "xsi_bimodal_f64":
        pool381.require(all(k in sm for k in ("au_dists_raw","target_q_sorted_f64","draw_ids")),
                        "TFG XSI selector evidence")
        # Verify full XSI selection invariants!
        lo_c = sm.get("low_cluster")
        hi_c = sm.get("high_cluster")
        core.check(isinstance(lo_c, list) and isinstance(hi_c, list) and len(lo_c) + len(hi_c) == B, f"Corrupt XSI clusters on {ctx}")
        core.check(len(set(lo_c) | set(hi_c)) == B, f"Overlapping XSI clusters on {ctx}")
        if conf_tag == "low_mode":
            core.check(expected_sel_draw in lo_c, f"XSI low_mode draw {expected_sel_draw} not in low_cluster on {ctx}")
        elif conf_tag == "high_mode":
            core.check(expected_sel_draw in hi_c, f"XSI high_mode draw {expected_sel_draw} not in high_cluster on {ctx}")
        if "au_dists_raw" in sm and "target_q_sorted_f64" in sm and "draw_ids" in sm:
            idx_lo, idx_hi, _ = core.select_xsi_bimodal_indices(
                sm["au_dists_raw"], np.asarray(sm["target_q_sorted_f64"], dtype=np.float64), sm["draw_ids"]
            )
            want = idx_lo if conf_tag == "low_mode" else idx_hi
            core.check(want == expected_sel_draw, f"XSI selector replay mismatch on {ctx}: want={want} != got={expected_sel_draw}")
    elif kind == "deer_strict_partition_f64" or "deer_partition" in sm:
        dp = sm.get("deer_partition")
        core.check(isinstance(dp, Mapping), f"Missing deer_partition on {ctx}")
        if "work_pairs" in sm and "work_dist_A" in sm and "work_dist_B" in sm and c1_indices is not None:
            wp = np.asarray(sm["work_pairs"], dtype=np.int64)
            ci, cj = c1_indices[wp[:, 0]], c1_indices[wp[:, 1]]
            dw = np.linalg.norm(pred_coords[:, ci, :].astype(np.float64) - pred_coords[:, cj, :].astype(np.float64), axis=-1)
            dids = dp.get("draw_ids", list(range(B)))
            ia, ib, _ = core.select_deer_bimodal_indices(dw, np.asarray(sm["work_dist_A"]), np.asarray(sm["work_dist_B"]), dids)
            want = ia if conf_tag == "modeA_5e54" else ib
            core.check(want == expected_sel_draw, f"DEER selector replay mismatch on {ctx}: want={want} != got={expected_sel_draw}")
    elif kind in ("dance_diff2d", "probing_1d_f64") or "all_scores_raw" in sm:
        scores = sm.get("all_scores_raw")
        dids = sm.get("draw_ids", list(range(B)))
        core.check(isinstance(scores, list) and len(scores) == B, f"Corrupt all_scores_raw on {ctx}")
        pool381.require(c1_indices is not None,"missing TFG guide mapping")
        if kind=="probing_1d_f64":
            raw = core.eval_2d_edge_satisfaction_raw_f64(pred_coords,c1_indices,sm["guide_edges"])
            pool381.fields(sm, dict(guide_edge_sat_raw=raw[expected_sel_draw],guide_edge_sat_hex=raw[expected_sel_draw].hex()),
                           "TFG selected score")
        else:
            own = core.eval_2d_edge_satisfaction_raw_f64(pred_coords,c1_indices,sm["own_edges"])
            comp = core.eval_2d_edge_satisfaction_raw_f64(pred_coords,c1_indices,sm["competitor_edges"])
            raw = [a-b for a,b in zip(own,comp)]
            pool381.equal(sm.get("guide_score_raw"),raw[expected_sel_draw],"TFG selected score")
        pool381.fields(sm,dict(all_scores_raw=raw,all_scores_hex=[v.hex() for v in raw]),"TFG guide scores")
        want = core.select_tfg_guide_top1(raw, dids)
        core.check(want == expected_sel_draw, f"TFG guide selector replay mismatch on {ctx}: want={want} != got={expected_sel_draw}")


def load_tfg_teacher_pool_v3(
    manifest_paths: Sequence[Path],
    *,
    authority_profile: str = "step2",
    expected_manifest_shas: Optional[Mapping[str, str]] = None,
    summary_paths: Optional[Sequence[Path]] = None,
    expected_summary_shas: Optional[Mapping[str, str]] = None,
    unsafe_debug_only: bool = False,
    expected_confidence_head_sha256: Optional[str] = None,
    expected_teacher_signature: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Check the complete TFG roster, including planned but excluded targets."""
    cw_by_export, cw_by_hint, cw_sha = core.load_verified_tfg_crosswalk369()
    tier1_by_id = _load_tier1_reference_index()
    norm_shas, planned_targets_by_hid, provenance = pool381.validate(
        "tfg",manifest_paths,expected_manifest_shas,summary_paths,expected_summary_shas,
        authority_profile,expected_teacher_signature,expected_confidence_head_sha256,
        unsafe_debug_only,tier1_by_id,cw_by_hint)

    manifest_shas: Dict[str, str] = {}
    qc_counts: Counter = Counter()
    saw_debug = False
    by_hint: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_export: Set[str] = set()
    batch_pins_ref: Optional[Dict[str, Any]] = None

    for mp in manifest_paths:
        rp = str(Path(mp).resolve())
        exp_sha = norm_shas[rp]
        raw = core.read_verified_bytes(Path(rp), exp_sha, label=Path(mp).name)
        manifest_shas[rp] = exp_sha

        for ln in raw.decode("utf-8").splitlines():
            if not ln.strip():
                continue
            r = core.strict_json_loads(ln)
            qc_counts["total_read"] += 1
            ep = str(r.get("export_pdb_id", "")).lower()
            core.check(bool(ep) and ep not in seen_export, f"Duplicate or empty TFG export_pdb_id: {ep!r}")
            seen_export.add(ep)

            outcome = r.get("outcome")
            core.check(isinstance(outcome, str) and outcome in core.VALID_OUTCOMES, f"HARD BLOCK (§三): Unknown TFG outcome on {ep}: {outcome!r}")
            if outcome == core.OUTCOME_ERROR:
                raise RuntimeError(f"HARD BLOCK (§0/§三): Upstream TFG ERROR record blocks batch seal on {ep}")

            if bool(r.get(core.DEBUG_MARKER, False)):
                saw_debug = True
                if not unsafe_debug_only:
                    raise RuntimeError(f"HARD BLOCK (§1.1): NON_PRODUCTION_DEBUG TFG record '{ep}' refused in production!")

            pins = _verify_pins_and_signature_strict(
                r,
                ctx=ep,
                batch_pins_ref=batch_pins_ref,
                expected_confidence_head_sha256=expected_confidence_head_sha256,
                expected_teacher_signature=expected_teacher_signature,
            )
            if batch_pins_ref is None:
                batch_pins_ref = pins

            hid = str(r.get("source_hint_id", ""))
            core.check(hid in tier1_by_id, f"HARD BLOCK (§三): Unknown TFG source_hint_id '{hid}' not in tier1_hints_index.jsonl")
            by_hint[hid].append(r)

    single_pool: List[Dict[str, Any]] = []
    multi_pool: List[Dict[str, Any]] = []
    rejected_group_ids: List[str] = []

    for hid, group in sorted(by_hint.items()):
        t1_ref = tier1_by_id[hid]
        ref_mod = str(t1_ref["modality"])
        ref_seqs = [str(s).strip().upper().replace("T", "U") for s in t1_ref["sequences"]]
        ref_chain_shas = [core.sha256_seq_rna(s) for s in ref_seqs]
        ref_chain_lens = [len(s) for s in ref_seqs]
        is_multi = ref_mod in core.MULTICONF_MODALITIES

        # Independently derive expected mode tags & export IDs from signed Tier-1 index + crosswalk369 (NEVER trust group[0]!)
        derived_exp_tags, cw_by_tag_lower = core.derive_expected_tfg_modes_from_crosswalk(t1_ref, cw_by_hint[hid])

        # Group completeness check: missing conformer mode in manifest -> ERROR!
        got_tags = [str(g.get("conformer_tag", "")) for g in group]
        core.check(
            len(group) == len(derived_exp_tags) and {t.lower() for t in got_tags} == {t.lower() for t in derived_exp_tags},
            f"HARD BLOCK (§三): Incomplete or mismatched mode tags for {hid}: got={got_tags}, derived_expected={derived_exp_tags}",
        )

        group_entries: List[Dict[str, Any]] = []
        mode_audits = []
        group_outcomes: Set[str] = set()
        group_quality_pass = True

        for r in group:
            ep = str(r["export_pdb_id"]).lower()
            conf_tag = str(r.get("conformer_tag", ""))
            group_outcomes.add(str(r["outcome"]))

            # Strict identity vs signed Tier-1 & crosswalk369!
            core.check(str(r.get("modality")) == ref_mod, f"HARD BLOCK (§三): Modality mismatch on {ep}: {r.get('modality')} != {ref_mod}")
            core.check(r.get("sequences") == ref_seqs, f"HARD BLOCK (§三): Sequences mismatch vs tier1_hints_index on {ep}")
            core.check(r.get("ordered_chain_shas") == ref_chain_shas, f"HARD BLOCK (§三): ordered_chain_shas mismatch on {ep}")
            core.check(r.get("chain_lengths") == ref_chain_lens, f"HARD BLOCK (§三): chain_lengths mismatch on {ep}")
            core.check(
                list(r.get("expected_mode_tags", [])) == derived_exp_tags,
                f"HARD BLOCK (§三): Declared expected_mode_tags {r.get('expected_mode_tags')} != derived {derived_exp_tags} on {ep}",
            )
            core.check(ep in cw_by_export, f"TFG export_pdb_id '{ep}' missing from tfg_id_crosswalk369.jsonl")
            cw = cw_by_export[ep]
            core.check(str(cw["source_hint_id"]) == hid, f"Crosswalk source_hint_id mismatch on {ep}")
            core.check(str(cw["tag"]).lower() == conf_tag.lower(), f"HARD BLOCK (§三): Swapped/wrong conformer_tag '{conf_tag}' for '{ep}' (crosswalk expects '{cw['tag']}')!")
            core.check(str(r.get("rfm_key")) == str(cw["rfm_key"]), f"TFG rfm_key mismatch vs crosswalk on {ep}")
            core.check(list(cw["rfm_chain_shas"]) == ref_chain_shas, f"Crosswalk chain SHAs mismatch on {ep}")

            # Strict policy flags: hpolish=True / pure_repair=True / wrong gate_status -> ERROR!
            core.check(
                core.require_bool(r.get("hpolish"), name=f"hpolish({ep})") is False,
                f"HARD BLOCK (§三/§5): Trajectory polishing hpolish=True FORBIDDEN on primary arm ({ep})!",
            )
            core.check(
                core.require_bool(r.get("pure_repair"), name=f"pure_repair({ep})") is False,
                f"HARD BLOCK (§三/§5): pure_repair=True FORBIDDEN on primary arm ({ep})!",
            )
            core.check(
                str(r.get("gate_status")) == core.TFG_NATIVE_TAG,
                f"HARD BLOCK (§三/§5): Unexpected gate_status on {ep}: {r.get('gate_status')!r}",
            )

            # Strict MSA depth & binary64 hex check (blocks negative depth like rna_nonq_depth=-1!)
            req_msa = core.require_bool(r.get("req_rna_msa"), name=f"req_rna_msa({ep})")
            nonq = core.require_int(r.get("rna_nonq_depth"), lo=0, name=f"rna_nonq_depth({ep})")
            if not req_msa:
                core.check(nonq == 0, f"HARD BLOCK (§三): Non-zero rna_nonq_depth={nonq} while req_rna_msa=False on {ep}")
            raw_aln_i = core.require_int(r.get("rna_unpair_num_alignments"), lo=int(req_msa), name=f"rna_unpair_num_alignments({ep})")
            exp_n, exp_d = core.depth_features(req_rna_msa=req_msa, msa_raw={"rna_unpair_num_alignments": raw_aln_i} if req_msa else {})
            core.check(nonq == exp_n, f"HARD BLOCK (§三): rna_nonq_depth mismatch on {ep}")
            rec_df = core.require_real(r.get("depth_feat_raw"), 0.0, 1.0, name=f"depth_feat_raw({ep})")
            core.check(rec_df == exp_d and str(r.get("depth_feat_hex")) == exp_d.hex(), f"HARD BLOCK (§三): depth_feat raw/hex mismatch on {ep}")

            # Verify native_npz + selected_draw_id + selected_coord_le_f32_sha256 + independent selector replay!
            npz_p = Path(str(r.get("native_npz", "")))
            npz_sha = core.require_hex64(r.get("native_npz_sha256"), name=f"tfg_npz_sha256({ep})")
            npz_raw = core.read_verified_bytes(npz_p, npz_sha, label=f"tfg_npz:{ep}")
            with np.load(io.BytesIO(npz_raw), allow_pickle=False) as z:
                core.check("pred_coords" in z.files and "selected_draw_id" in z.files, f"Corrupt TFG native_npz on {ep}")
                pred_coords = z["pred_coords"]
                pool381.equal(z["draw_ids"].tolist(),list(range(len(pred_coords))),"TFG NPZ draw roster")
                npz_sel_draw = core.require_int(z["selected_draw_id"].item(),lo=0,name="selected_draw_id")
                c1_indices = z["c1_indices"] if "c1_indices" in z.files else None
                has_npz_topo = "topo_atom_name" in z.files
                npz_topo = core.unpack_atom_topology_from_npz(z) if has_npz_topo else None

            sel_draw = core.require_int(r.get("selected_draw_id"), lo=0, hi=int(pred_coords.shape[0]) - 1, name=f"selected_draw_id({ep})")
            core.check(sel_draw == npz_sel_draw, f"HARD BLOCK (§三): Manifest selected_draw_id ({sel_draw}) != NPZ selected_draw_id ({npz_sel_draw}) on {ep}")
            core.check(bool(np.isfinite(pred_coords).all()), f"HARD BLOCK (§三): Non-finite coordinates in TFG native_npz on {ep}")

            npz_sel_bytes = core.canonical_f32_le_bytes(pred_coords[sel_draw])
            rec_coord_sha = core.require_hex64(r.get("selected_coord_le_f32_sha256"), name=f"selected_coord_le_f32_sha256({ep})")
            core.check(
                core.sha256_bytes(npz_sel_bytes) == rec_coord_sha,
                f"HARD BLOCK (§三): selected_coord_le_f32_sha256 mismatch on {ep}!",
            )

            # Independent selector replay & selection_meta check!
            _replay_tfg_selection_from_meta(
                r=r, pred_coords=pred_coords, c1_indices=c1_indices, expected_sel_draw=sel_draw, conf_tag=conf_tag, ctx=ep
            )

            # Verify .pkl.gz: MISSING PKL on ACCEPT -> ERROR (NEVER silently rejected_groups!)
            pkl_str, pkl_sha = r.get("bioassembly_pkl"), r.get("bioassembly_pkl_sha256")
            if r["outcome"] == core.OUTCOME_ACCEPT:
                core.check(
                    bool(pkl_str) and bool(pkl_sha),
                    f"HARD BLOCK (§三): ACCEPT TFG record '{ep}' missing bioassembly_pkl or bioassembly_pkl_sha256!",
                )

            recomp_geom: Dict[str, Any]
            if pkl_str or pkl_sha:
                core.check(bool(pkl_str) and bool(pkl_sha), f"Partial TFG bioassembly_pkl/sha on {ep}")
                pkl_raw = core.read_verified_bytes(Path(str(pkl_str)), str(pkl_sha), label=f"tfg_pkl:{ep}")
                bio = pickle.loads(gzip.decompress(pkl_raw))
                core.check(str(bio.get("pdb_id", "")).lower() == ep, f"TFG PKL pdb_id mismatch on {ep}")
                core.check(list(bio.get("sequences", {}).values()) == ref_seqs, f"TFG PKL seqs mismatch on {ep}")
                aa = bio["atom_array"]
                pkl_b = core.canonical_f32_le_bytes(aa.coord)
                core.check(pkl_b == npz_sel_bytes, f"HARD BLOCK (§1.5): TFG PKL coords != native NPZ draw on {ep}!")

                dm = bio.get("distill_meta")
                core.check(isinstance(dm, Mapping), f"TFG PKL missing distill_meta on {ep}")
                core.check(dm.get("source_hint_id") == hid and dm.get("export_pdb_id") == ep, f"TFG PKL distill_meta ID mismatch on {ep}")
                core.check(str(dm.get("conformer_tag", "")).lower() == conf_tag.lower(), f"TFG PKL distill_meta conformer_tag mismatch on {ep}")
                core.check(dm.get("hpolish") is False and dm.get("pure_repair") is False, f"TFG PKL distill_meta hpolish/pure_repair mismatch on {ep}")
                core.check(dm.get("selected_coord_le_f32_sha256") == rec_coord_sha, f"TFG PKL distill_meta coord SHA mismatch on {ep}")
                core.check(dm.get("native_npz_sha256") == npz_sha, f"TFG PKL distill_meta native_npz_sha256 mismatch on {ep}")
                core.check(dm.get("pins") == r["pins"], f"TFG PKL distill_meta pins mismatch on {ep}")
                pool381.fields(dm,{k:r[k] for k in ("teacher_signature","contract_version","package_edition",
                                         "NON_PRODUCTION_DEBUG","rfm_key","modality","gate_status",
                                         "selected_draw_id")},"PKL TFG identity")
                pool381.equal(dm.get("paired_modes_atomic_pass"),r["paired_modes_complete"],"PKL TFG atomic group")
                pool381.equal(dm.get("authority_sha256"),r.get("authority_sha256"),"PKL TFG authority")
                pool381.require(np.array_equal(core.extract_strict_c1_indices(aa,bio["token_array"]),c1_indices),
                                "PKL TFG C1 mapping")

                recomp_geom = core.audit_atom_array_native_rccd369(aa.coord, ref_seqs, aa)
            else:
                # REJECT without PKL: must audit via NPZ topology!
                core.check(npz_topo is not None, f"HARD BLOCK (§三): REJECT TFG record '{ep}' without PKL missing NPZ topology!")
                ak_z, b_z, el_z = npz_topo
                recomp_geom = core.native_abs_geom_audit(pred_coords[sel_draw], ref_seqs, ak_z, b_z, elements=el_z)

            rec_geom = r.get("final_export_audit")
            core.check(isinstance(rec_geom, Mapping), f"Missing final_export_audit on {ep}")
            core.check(
                core.require_bool(rec_geom.get("passes_hard_gate"), name="final_export_audit.passes_hard_gate") is bool(recomp_geom["passes_hard_gate"]),
                f"HARD BLOCK (§三): TFG geometry gate contradiction on {ep}",
            )
            mode_audits.append((conf_tag,pred_coords[sel_draw],recomp_geom))
            pool381.fields(r.get("native_abs_geom_audit"),{"passes_hard_gate":bool(recomp_geom["passes_hard_gate"])},
                           "native geometry")
            item_ok = core.tfg_accept(
                status=r.get("gate_status"),
                raw_ok=bool(recomp_geom["passes_hard_gate"]),
                export_ok=bool(rec_geom["passes_hard_gate"]),
                package_matches=True,
                hpolish=r.get("hpolish"),
                pure_repair=r.get("pure_repair"),
                paired_modes_complete=core.require_bool(r.get("paired_modes_complete"), name=f"paired_modes_complete({ep})"),
            )
            if not item_ok:
                group_quality_pass = False

            route, view, layout_len = core.classify_rfm_route_and_view(ref_chain_lens)
            group_entries.append({
                "pdb_id": ep,
                "export_pdb_id": ep,
                "rfm_key": str(cw["rfm_key"]),
                "source_hint_id": hid,
                "domain": "RNA",
                "release_date": core.require_valid_cutoff_date(str(r["release_date"]), ctx=ep),
                "bioassembly_pkl": str(pkl_str) if pkl_str else None,
                "pkl_sha256": str(pkl_sha) if pkl_sha else None,
                "n_tokens": sum(ref_chain_lens),
                "n_rna_chains": len(ref_seqs),
                "layout_len": layout_len,
                "comp_id": hid,
                "hint_id": hid,
                "modality": ref_mod,
                "conformer_tag": conf_tag,
                "tfg_tier": "multiconf" if is_multi else "singleconf",
                "rfm_route": route,
                "rfm_view": view,
                "source_kind": "tier1_tfg",
                "conf_weight": 1.0,
                "conf_weight_hex": (1.0).hex(),
                "gate_status": core.TFG_NATIVE_TAG,
                "req_rna_msa": req_msa,
                "msa_off_approved": bool(r.get("msa_off_approved", not req_msa)),
                "msa_off_approval_sha256": r.get("msa_off_approval_sha256"),
                "rna_msa_chains": list(r.get("rna_msa_chains", [])),
            })

        # All modes in a group must agree on group-level outcome!
        core.check(len(group_outcomes) == 1, f"HARD BLOCK (§三): Mixed outcomes within TFG group {hid}: {group_outcomes}")
        decl_group_outcome = next(iter(group_outcomes))

        atomic_pass, atomic_reasons = core.verify_atomic_paired_modes(mode_audits,expected_tags=derived_exp_tags)
        for r in group:
            pool381.fields(r,dict(paired_modes_complete=atomic_pass,rejection_reasons=atomic_reasons),
                           "TFG atomic QC")
        pool381.equal(atomic_pass,group_quality_pass,"TFG QC consistency")

        expected_group_outcome = core.OUTCOME_ACCEPT if group_quality_pass else core.OUTCOME_REJECT
        core.check(
            decl_group_outcome == expected_group_outcome,
            f"HARD BLOCK (§三): TFG group {hid} declared outcome '{decl_group_outcome}' != recomputed '{expected_group_outcome}'!",
        )

        if group_quality_pass:
            qc_counts["admitted_conformers"] += len(group_entries)
            if is_multi:
                multi_pool.extend(group_entries)
            else:
                single_pool.extend(group_entries)
        else:
            qc_counts["rejected_groups"] += 1
            rejected_group_ids.append(hid)

    planned_outputs = {k for k,v in planned_targets_by_hid.items() if v["outcome"] != "INELIGIBLE"}
    core.check(set(by_hint)==planned_outputs,"TFG planned and observed owners differ")
    qc_counts["ineligible_targets"] = len(planned_targets_by_hid) - len(planned_outputs)
    qc_counts["planned_targets"] = len(planned_targets_by_hid)
    qc_counts["admitted_targets"] = len(planned_outputs) - len(rejected_group_ids)
    return single_pool, multi_pool, {
        **provenance,
        "manifest_sha256s": manifest_shas,
        "crosswalk369_sha256": cw_sha,
        "qc_counts": dict(qc_counts),
        "rejected_group_ids": sorted(set(rejected_group_ids)),
        "n_singleconf": len(single_pool),
        "n_multiconf": len(multi_pool),
        "saw_debug": saw_debug,
    }


def _parse_sha_map_arg(json_path_or_inline: str) -> Dict[str, str]:
    s = str(json_path_or_inline or "").strip()
    if s.startswith("{"):
        obj = core.strict_json_loads(s)
    else:
        path = Path(s)
        pool381.require(path.is_absolute() and path == path.resolve() and pool381.J in path.parents,
                        "transport map path")
        obj = core.strict_json_loads(path.read_bytes())
    pool381.require(type(obj) is dict and obj, "empty transport digest map")
    return obj


FIXED = dict(stage_tag="STAGE2_DEBUG_SMOKE", total_steps=3, world_size=2, main_per_rank=4,
             seed=20261231, n_cycle_choices="2,3,4", force_onehop_on_last_step=1,
             ratio_real=.50, ratio_onehop=.05, ratio_rfam=.35, ratio_tfg=.10,
             w_real=1., w_onehop=.5, w_rfam=.7, w_tfg=.8)
FIXED_POLICY = dict(core.RFAM_POLICY,unsafe_debug_only=1)


def _cli_artifacts(args, source):
    out = {}
    for category in ("manifest","summary"):
        suffix = "manifests" if category=="manifest" else "summaries"
        paths = getattr(args, source+"_"+suffix).split(",")
        pool381.require(all(p.strip() and p.strip()==p for p in paths), "empty or malformed "+source+" "+category)
        digest = _parse_sha_map_arg(getattr(args,"expected_"+source+"_"+category+"_shas"))
        out[category+"_sha256s"] = core.validate_external_digest_map([Path(x) for x in paths],digest,label=source+category)
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="W14c isolated debug smoke schedule",allow_abbrev=False)
    authority = pool381.authority_module()
    authority.add_args(ap)
    ap.add_argument("--rfam_summaries", type=str, required=True)
    ap.add_argument("--expected_rfam_summary_shas", type=str, required=True)
    ap.add_argument("--freeze_dir", type=Path, default=core.FREEZE02_DIR)
    ap.add_argument("--expected_freeze_sha256sums", type=str, default=core.FREEZE02_SHA256SUMS_SHA)
    ap.add_argument("--expected_freeze_schedule_sha", type=str, default=core.FREEZE02_SCHEDULE_SHA)
    ap.add_argument("--expected_freeze_source_sha", type=str, default=core.FREEZE02_SOURCE_SHA)
    ap.add_argument("--expected_freeze_order_sha", type=str, default=core.FREEZE02_ORDER_SHA)
    ap.add_argument("--expected_freeze_sorted_sha", type=str, default=core.FREEZE02_SORTED_SHA)
    ap.add_argument("--allow_legacy_freeze01_replay", type=int, default=0, choices=[0, 1])
    ap.add_argument("--verify_real_pkl_bytes", type=int, default=1, choices=[0, 1])
    ap.add_argument("--rfam_manifests", type=str, required=True)
    ap.add_argument("--expected_rfam_manifest_shas", type=str, required=True, help="JSON file or inline dict mapping rfam manifest path -> sha256")
    ap.add_argument("--tfg_manifests", type=str, required=True)
    ap.add_argument("--expected_tfg_manifest_shas", type=str, required=True, help="JSON file or inline dict mapping tfg manifest path -> sha256")
    ap.add_argument("--tfg_summaries", type=str, required=True)
    ap.add_argument("--expected_tfg_summary_shas", type=str, required=True)
    ap.add_argument("--expected_confidence_head_sha256", type=str, default="")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--stage_tag", type=str, default="STAGE2_MIXED_DISTILL", choices=["STAGE2_MIXED_DISTILL", "STAGE2_DEBUG_SMOKE"])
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
    ap.add_argument("--rfam_allow_repaired_geom_gate", type=int, default=0, choices=[0, 1])
    ap.add_argument("--smoke_relax_rfam_gate", type=int, default=0, choices=[0, 1])
    ap.add_argument("--allow_step0_debug", type=int, default=0, choices=[0, 1])
    ap.add_argument("--unsafe_debug_only", type=int, default=0, choices=[0, 1])
    ap.add_argument("--enable_tbm", type=int, default=0, choices=[0, 1])
    ap.add_argument("--tbm_approval_json", type=Path, default=None)
    ap.add_argument("--expected_tbm_approval_sha256", type=str, default="")
    ap.add_argument("--max_real_tokens", type=int, default=0)
    ap.add_argument("--max_real_main_pool", type=int, default=0)
    ap.add_argument("--max_real_onehop_pool", type=int, default=0)
    ap.add_argument("--force_onehop_on_last_step", type=int, default=0, choices=[0, 1])
    ap.add_argument("--n_cycle_choices", type=str, default="2,3,4")
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args(argv)

    cli_policy = {
        "rfam_min_plddt": float(args.rfam_min_plddt),
        "rfam_min_pw_lddt": float(args.rfam_min_pw_lddt),
        "rfam_require_geom_gate": int(args.rfam_require_geom_gate),
        "rfam_allow_repaired_geom_gate": int(args.rfam_allow_repaired_geom_gate),
        "smoke_relax_rfam_gate": int(args.smoke_relax_rfam_gate),
        "allow_step0_debug": int(args.allow_step0_debug),
        "unsafe_debug_only": int(args.unsafe_debug_only),
        "enable_tbm": int(args.enable_tbm),
    }
    pool381.require(not args.rfam_allow_repaired_geom_gate,"schedule: repaired geometry forbidden")
    auth = authority.verify_schedule(args)
    pool381.equal(cli_policy,FIXED_POLICY,"schedule policy")
    pool381.equal({k:getattr(args,k) for k in FIXED},FIXED,"schedule parameters")
    pool381.require(not any((args.allow_legacy_freeze01_replay,args.max_real_tokens,args.max_real_main_pool,
                            args.max_real_onehop_pool,args.tbm_approval_json,args.expected_tbm_approval_sha256)),
                    "schedule input override")
    pool381.equal(str(args.freeze_dir),str(core.FREEZE02_DIR),"freeze directory")
    for key,anchor in (("expected_freeze_sha256sums",core.FREEZE02_SHA256SUMS_SHA),
                       ("expected_freeze_schedule_sha",core.FREEZE02_SCHEDULE_SHA),
                       ("expected_freeze_source_sha",core.FREEZE02_SOURCE_SHA),
                       ("expected_freeze_order_sha",core.FREEZE02_ORDER_SHA),
                       ("expected_freeze_sorted_sha",core.FREEZE02_SORTED_SHA)):
        pool381.equal(getattr(args,key),anchor,key)
    out_dir = args.out_dir
    pool381.require(not out_dir.exists() or not any(out_dir.iterdir()), "fresh output directory required")
    sched_obj, steps_rows = _build(auth, _cli_artifacts(args,"rfam"), _cli_artifacts(args,"tfg"))
    out_dir.mkdir(parents=True,exist_ok=True)
    prefix = pool381.PREFIX
    source_sha = core.atomic_write_json(out_dir/(prefix+"source.json"),sched_obj["stats"]["source"])
    pool381.equal(source_sha,sched_obj["stats"]["source_json_sha256"],"source bytes")
    sched_sha = core.atomic_write_json(out_dir/(prefix+"stage2_schedule.json"),sched_obj)
    steps_sha = core.atomic_write_jsonl(out_dir/(prefix+"stage2_steps.jsonl"),steps_rows)
    print(f"[W14c DEBUG schedule] sched_sha={sched_sha} steps_sha={steps_sha}",flush=True)


def replay_schedule(auth, stats, src):
    """Regenerate without writes and verify the entire provenance and stats."""
    pool381.equal(auth,pool381.authority_module().step2(),"replay authority")
    pool381.equal(src.get("authority_sha256"),auth["authority_sha256"],"schedule authority")
    obj, steps = _build(auth,src["rfam15_provenance"],src["tier1_tfg_provenance"])
    pool381.equal(src,obj["stats"]["source"],"schedule source replay")
    pool381.equal(stats,obj["stats"],"schedule stats replay")
    return obj["slots"],obj["onehop_slots"],steps


def replay_schedule_for_worker(auth, stats, src):
    """Prefetch replay. The parent did full PKL I/O, this process reads every selected real PKL."""
    pool381.equal(auth,pool381.authority_module().step2(),"worker authority")
    pool381.equal(src.get("authority_sha256"),auth["authority_sha256"],"worker schedule authority")
    obj, steps = _build(auth,src["rfam15_provenance"],src["tier1_tfg_provenance"],prefetch=True)
    # Compare the parent's full-read attestation without claiming that the child
    # repeated its 10,389-file inventory scan. Locally generated stats stay unchanged.
    expected_src = obj["stats"]["source"]
    parent_src = dict(expected_src, real_pdb_provenance=dict(expected_src["real_pdb_provenance"],verified_pkl_bytes=True))
    pool381.equal(src,parent_src,"worker source replay")
    parent_sha = core.sha256_bytes((core.strict_json_dumps(parent_src,indent=2)+"\n").encode())
    pool381.equal(stats,dict(obj["stats"],source=parent_src,source_json_sha256=parent_sha),"worker stats replay")
    for slot in obj["slots"] + obj["onehop_slots"]:
        if slot["source_kind"] in ("real_pdb","onehop"):
            core.read_verified_bytes(Path(slot["bioassembly_pkl"]),slot["pkl_sha256"],label="worker replay PKL")
    return obj["slots"],obj["onehop_slots"],steps


def _teacher_args(artifacts,auth,source):
    manifests = artifacts["manifest_sha256s"]
    summaries = artifacts["summary_sha256s"]
    return dict(manifest_paths=[Path(p) for p in manifests],expected_manifest_shas=manifests,
                summary_paths=[Path(p) for p in summaries],expected_summary_shas=summaries,
                authority_profile="step2",unsafe_debug_only=True,
                expected_confidence_head_sha256=auth["expected_head_sha256"],
                expected_teacher_signature=auth["expected_teacher_signature"][source])


def _build(auth,rfam,tfg,*,prefetch=False):
    args = SimpleNamespace(**FIXED)
    cli_policy = FIXED_POLICY
    non_prod_debug = True
    rfam_pool, rfam_prov = load_rfam_teacher_pool_v3(
        policy=cli_policy, **_teacher_args(rfam,auth,"rfam"))
    tfg_single, tfg_multi, tfg_prov = load_tfg_teacher_pool_v3(
        **_teacher_args(tfg,auth,"tfg"))
    real_main_pool, onehop_pool, real_prov = load_real_pdb_pools_strict(verify_pkl_bytes=not prefetch)
    core.check(len(real_main_pool) > 0, "Empty real PDB main pool!")
    core.check(len(rfam_pool) > 0, "Empty QC-passed Rfam 15.0 pool (empty pool NEVER relaxes thresholds!)")
    core.check((len(tfg_single) + len(tfg_multi)) > 0, "Empty QC-passed Tier-1 TFG pool (empty pool NEVER relaxes thresholds!)")

    rng = np.random.default_rng(int(args.seed))
    pick_real = _cycle_picker(real_main_pool, rng)
    pick_oh = _cycle_picker(onehop_pool, rng) if onehop_pool else None
    pick_rfam = _cycle_picker(rfam_pool, rng)
    pick_tfg_s = _cycle_picker(tfg_single, rng) if tfg_single else None
    pick_tfg_m = _cycle_picker(tfg_multi, rng) if tfg_multi else None

    n_main_slots = int(args.total_steps) * int(args.world_size) * int(args.main_per_rank)
    main_ratio_total = args.ratio_real + args.ratio_rfam + args.ratio_tfg
    q_real = int(round(n_main_slots * (args.ratio_real / main_ratio_total)))
    q_rfam = int(round(n_main_slots * (args.ratio_rfam / main_ratio_total)))
    q_tfg = n_main_slots - q_real - q_rfam

    source_seq: List[str] = []
    c_r = c_f = c_t = 0
    for k in range(n_main_slots):
        frac = (k + 0.5) / float(n_main_slots)
        best = max([("real_pdb", q_real * frac - c_r), ("rfam15", q_rfam * frac - c_f), ("tier1_tfg", q_tfg * frac - c_t)], key=lambda x: x[1])[0]
        source_seq.append(best)
        if best == "real_pdb":
            c_r += 1
        elif best == "rfam15":
            c_f += 1
        else:
            c_t += 1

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
    src_counts: Counter = Counter()
    tfg_tier_counts: Counter = Counter()
    slot_cursor = 0
    oh_slot_idx = n_main_slots

    for step in range(1, int(args.total_steps) + 1):
        nc = nc_choices[int(rng.integers(0, len(nc_choices)))]
        aux_per_rank = 1 if (step in oh_steps) else 0
        step_slots_tmp: List[Dict[str, Any]] = []
        step_src_counts: Counter = Counter()

        for rnk in range(int(args.world_size)):
            for lmi in range(int(args.main_per_rank)):
                sk = source_seq[slot_cursor]
                if sk == "real_pdb":
                    item = next(pick_real)
                elif sk == "rfam15":
                    item = next(pick_rfam)
                else:
                    if pick_tfg_s is not None and pick_tfg_m is not None:
                        item = next(pick_tfg_m if (tfg_alt % 2 == 0) else pick_tfg_s)
                    elif pick_tfg_m is not None:
                        item = next(pick_tfg_m)
                    else:
                        item = next(pick_tfg_s)
                    tfg_alt += 1
                    tfg_tier_counts[item["tfg_tier"]] += 1

                stag = f"rnapro_v3_stage2_s2fix369_2|{args.stage_tag}|slot{slot_cursor}|{item['pdb_id']}"
                sl: Dict[str, Any] = {
                    "slot_idx": slot_cursor,
                    "step": step,
                    "rank_owner": rnk,
                    "local_mi": lmi,
                    "mi": rnk * int(args.main_per_rank) + lmi,
                    "stream": "main",
                    "source_kind": sk,
                    "source_weight": source_w_map[sk],
                    "source_weight_hex": source_w_map[sk].hex(),
                    "conf_weight": float(item["conf_weight"]),
                    "conf_weight_hex": float(item["conf_weight"]).hex(),
                    "pdb_id": item["pdb_id"],
                    "rfm_key": item.get("rfm_key", item["pdb_id"]),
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
                if sk == "real_pdb":
                    sl["msa_source"] = "rna_msa_sequence357"
                    if "fold" in item:
                        sl["fold"] = int(item["fold"])
                else:
                    sl["msa_source"] = "distilled_signed_a3m" if not item.get("msa_off_approved", False) else "signed_msa_off"
                    sl["msa_off_approved"] = bool(item.get("msa_off_approved", False))
                    if item.get("msa_off_approval_sha256"):
                        sl["msa_off_approval_sha256"] = str(item["msa_off_approval_sha256"])
                    sl["rna_msa_chains"] = list(item.get("rna_msa_chains", []))
                    sl["layout_len"] = int(item.get("layout_len", item["n_tokens"]))
                if "tfg_tier" in item:
                    sl["tfg_tier"] = item["tfg_tier"]
                    sl["modality"] = item["modality"]
                    sl["source_hint_id"] = item["source_hint_id"]
                step_slots_tmp.append(sl)
                src_counts[sk] += 1
                step_src_counts[sk] += 1
                slot_cursor += 1

            if aux_per_rank == 1 and pick_oh is not None:
                oh_item = next(pick_oh)
                stag = f"rnapro_v3_stage2_s2fix369_2|{args.stage_tag}|aux{oh_slot_idx}|{oh_item['pdb_id']}"
                osl = {
                    "slot_idx": oh_slot_idx,
                    "step": step,
                    "rank_owner": rnk,
                    "local_mi": int(args.main_per_rank),
                    "mi": int(args.world_size) * int(args.main_per_rank) + rnk,
                    "stream": "onehop",
                    "source_kind": "onehop",
                    "source_weight": source_w_map["onehop"],
                    "source_weight_hex": source_w_map["onehop"].hex(),
                    "conf_weight": 1.0,
                    "conf_weight_hex": (1.0).hex(),
                    "pdb_id": oh_item["pdb_id"],
                    "rfm_key": "OFF",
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
                    "msa_source": "onehop_rna_off",
                    "n_cycle": nc,
                    "slot_seed_tag": stag,
                    "trunk_seed": _det_seed(f"{stag}|trunk"),
                    "diff_seed": _det_seed(f"{stag}|diff"),
                }
                step_slots_tmp.append(osl)
                src_counts["onehop"] += 1
                step_src_counts["onehop"] += 1
                oh_slot_idx += 1

        mults = core.compute_step_loss_multipliers(
            [s["source_weight"] for s in step_slots_tmp],
            [s["conf_weight"] for s in step_slots_tmp],
            world_size=int(args.world_size),
        )
        for sl, mi in zip(step_slots_tmp, mults):
            sl["slot_loss_multiplier_raw"] = mi
            sl["slot_loss_multiplier_hex"] = mi.hex()
            sl["slot_sha256"] = core.canonical_json_sha256(sl)
            if sl["stream"] == "main":
                slots.append(sl)
            else:
                onehop_slots.append(sl)

        steps_rows.append({
            "step": step,
            "n_cycle": nc,
            "main_per_rank": int(args.main_per_rank),
            "aux_per_rank": aux_per_rank,
            "slot_loss_multiplier_sum_raw": math.fsum(mults),
            "slot_loss_multiplier_sum_hex": math.fsum(mults).hex(),
            "source_counts": dict(step_src_counts),
        })

    tot_all_slots = len(slots) + len(onehop_slots)
    actual_ratios = {k: round(v / float(tot_all_slots), 5) for k, v in sorted(src_counts.items())}

    source_meta = {
        "authority_sha256": auth["authority_sha256"],
        "contract_version": core.CONTRACT_VERSION,
        "package_edition": core.PACKAGE_EDITION,
        "stage": str(args.stage_tag),
        "NON_PRODUCTION_DEBUG": non_prod_debug,
        "global_cutoff_date": core.GLOBAL_CUTOFF_DATE,
        "seed": int(args.seed),
        "real_pdb_provenance": real_prov,
        "rfam15_provenance": rfam_prov,
        "tier1_tfg_provenance": tfg_prov,
    }
    source_sha = core.sha256_bytes((core.strict_json_dumps(source_meta, indent=2)+"\n").encode())

    sched_obj = {
        "schedule_version": "rnapro_v3_stage2_mixed_s2fix369_2",
        "contract_version": core.CONTRACT_VERSION,
        "package_edition": core.PACKAGE_EDITION,
        "NON_PRODUCTION_DEBUG": non_prod_debug,
        "stats": {
            "NON_PRODUCTION_DEBUG": non_prod_debug,
            "source": source_meta,
            "source_json_sha256": source_sha,
            "total_steps": int(args.total_steps),
            "world_size": int(args.world_size),
            "main_per_rank": int(args.main_per_rank),
            "n_main_slots": len(slots),
            "n_onehop_slots": len(onehop_slots),
            "n_total_slots": tot_all_slots,
            "target_ratios": {"real_pdb": args.ratio_real, "onehop": args.ratio_onehop, "rfam15": args.ratio_rfam, "tier1_tfg": args.ratio_tfg},
            "actual_ratios_display": actual_ratios,
            "source_counts": dict(src_counts),
            "source_weights": source_w_map,
            "source_weights_hex": {k: v.hex() for k, v in source_w_map.items()},
            "tfg_tier_counts": dict(tfg_tier_counts),
            "policy": cli_policy,
        },
        "slots": slots,
        "onehop_slots": onehop_slots,
    }
    return sched_obj, steps_rows


if __name__ == "__main__":
    main()
