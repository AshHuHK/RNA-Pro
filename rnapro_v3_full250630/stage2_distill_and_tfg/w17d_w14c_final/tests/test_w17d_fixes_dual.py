#!/usr/bin/env python3
"""W17c Exhaustive Dual-Mode (`python -B` and `python -O -B`) Verification of All W17b + W17c Fixes:
  - Fix 1 (NEXT383 #1 + NEXT389 #1): Externally anchored positive template snapshot binding
    actual loaded chain cache PKL bytes (zero-TOCTOU) + local mmCIF first-revision date gating
    + 69/81 real preservation + repro383 + isolated389 attacks (0.125A cache drift, case-sensitive
    chain mismatch, same-day mmCIF reissue, resume snapshot switch)
  - Fix 2 (NEXT383 #2): External zero-leak ban cross-attestation verifier at preflight, worker, resume
  - Fix 3 (W17a): rfam[\\s_/-]*15[._]1(?![0-9]) regex fix + live W15 & W16 10k under active audit hook
  - Fix 4 (§61): Externally-authorized parameterized rnet2_max_rms_ratio (0.25 & 0.75)
  - Enh 3 (NEXT389): consume381.check_injection recomputes residual_rms / max(host_rms, 1e-12)

ZERO `assert` statements (`python -O` resilient). CPU-only.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import gzip
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Callable, Dict, List, Tuple

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
W17C = HUB / "node4090/w17d_w14c_512_student_entry_closure"
W17A = HUB / "node4090/w17a_w14c_audit_and_w15_w16_provenance"
W15_DIR = HUB / "node4090/w15_tier1_legal_rna_msa"
W16_DIR = HUB / "node4090/w16_rfam15_10k_distill_and_legal_msa"
CW16 = HUB / "nodeC_wave1/c_w1_6_w14c_stage2_closure"
C2_382 = LEGACY / "group_sync_20261218/work_codex2/phase0_382"
SRC = W17C / "src"
PT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")

for _p in (
    str(PT),
    str(SRC),
    str(LEGACY / "work_phase2_20261225/p2_data"),
    str(LEGACY / "work_phase2_20261225/p2_core"),
    str(LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"),
    str(HUB / "phase0_full250630"),
    str(HUB / "shared_code"),
    str(HUB / "nodeC_stage0/rnet2_s_only_unit_check"),
):
    if _p not in sys.path:
        sys.path.append(_p)
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(PT))

import consume381 as c381
import w14c_authority as wa
import stage2_s2fix369_core as core
import stage2_bioassembly_io_v3 as s2io
import stage2_prefetch_worker_v1_3 as worker_v13
import eval_flagship_v3_j2_v1_4 as eval_v14
import generate_stage2_tfg_teacher_v3 as tfg_v3
import numpy as np
import torch


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"W17C_FIXES_FAIL: {msg}")


def run_case(
    records: List[Dict[str, Any]],
    case_id: str,
    group: str,
    expect_error_substr: str | None,
    fn: Callable[[], Any],
) -> Any:
    try:
        val = fn()
    except Exception as exc:
        err_s = f"{type(exc).__name__}: {exc}"
        if expect_error_substr is None:
            records.append({"case_id": case_id, "group": group, "expected": "PASS", "actual": "ERROR", "primary_reason": err_s, "passed": False})
            raise RuntimeError(f"Positive case {case_id} failed unexpectedly: {err_s}") from exc
        ok = expect_error_substr.lower() in err_s.lower()
        records.append({
            "case_id": case_id, "group": group, "expected": f"REJECT({expect_error_substr})",
            "actual": "REJECT", "primary_reason": err_s, "passed": ok,
        })
        if not ok:
            raise RuntimeError(f"Negative case {case_id} wrong error: expected {expect_error_substr!r}, got {err_s!r}")
        return None
    if expect_error_substr is not None:
        records.append({
            "case_id": case_id, "group": group, "expected": f"REJECT({expect_error_substr})",
            "actual": "PASS", "primary_reason": "UNEXPECTED_ACCEPT", "passed": False,
        })
        raise RuntimeError(f"Negative case {case_id} unexpectedly PASSED (expected {expect_error_substr!r})!")
    records.append({"case_id": case_id, "group": group, "expected": "PASS", "actual": "PASS", "primary_reason": "OK", "passed": True, "evidence": val})
    return val


def write_synthetic_cif(path: Path, entry_id: str, rev_dates: List[str]) -> str:
    lines = [f"data_{entry_id.upper()}", f"_entry.id {entry_id.upper()}"]
    if rev_dates:
        lines.extend(["loop_", "_pdbx_audit_revision_history.ordinal", "_pdbx_audit_revision_history.revision_date"])
        for idx, d in enumerate(rev_dates, 1):
            lines.append(f"{idx} {d}")
    lines.append("#")
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def write_synthetic_pkl(path: Path, pdb: str, chain_id: str, hdr_date: str) -> Tuple[str, int]:
    raw = pickle.dumps({"file_id": pdb, "chain": chain_id, "release_date": hdr_date}, protocol=4)
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest(), len(raw)


def build_synthetic_dates_and_att(
    work: Path,
    dates_map: Dict[str, str],
    obs_map: Dict[str, str],
    *,
    ban_ids: Tuple[str, ...] = ("9zzz",),
    att_overrides: Dict[str, Any] | None = None,
) -> Tuple[Path, str, Path, str, Path, str, str]:
    dates_p = work / "NON_PRODUCTION_DEBUG_dates.json"
    dates_raw = json.dumps(dates_map, sort_keys=True).encode("utf-8")
    dates_p.write_bytes(dates_raw)
    dates_sha = hashlib.sha256(dates_raw).hexdigest()

    obs_p = work / "NON_PRODUCTION_DEBUG_obs.json"
    obs_raw = json.dumps(obs_map, sort_keys=True).encode("utf-8")
    obs_p.write_bytes(obs_raw)
    obs_sha = hashlib.sha256(obs_raw).hexdigest()

    ban_norm = sorted({x.strip().lower() for x in ban_ids})
    ban_sha = hashlib.sha256(("\n".join(ban_norm) + "\n").encode("utf-8")).hexdigest()

    ok_map = {}
    for k, v in dates_map.items():
        kl = k.strip().lower()
        d = dt.date.fromisoformat(v.strip())
        if d <= c381.CUTOFF:
            ok_map[kl] = d
    n_ok, id_sha, pairs_sha = c381.compute_public_id_digests(ok_map)
    inter = len(set(ok_map) & set(ban_norm))

    att_doc = {
        "schema_version": c381.BAN_ATTESTATION_SCHEMA,
        "cutoff_date": core.GLOBAL_CUTOFF_DATE,
        "parse_rule": c381.BAN_PARSE_RULE,
        "ban_normalization_rule": c381.BAN_NORM_RULE,
        "expected_ban_normalized_sha256": ban_sha,
        "ban_count": len(ban_norm),
        "public_dates_sha256": dates_sha,
        "valid_id_count": n_ok,
        "valid_id_set_sha256": id_sha,
        "valid_id_date_pairs_sha256": pairs_sha,
        "intersection_count": inter,
        "zero_intersection": (inter == 0),
        "contains_any_banned_pdb_id_plaintext": False,
    }
    if att_overrides:
        att_doc.update(att_overrides)
    att_p = work / "NON_PRODUCTION_DEBUG_att.json"
    att_raw = json.dumps(att_doc, sort_keys=True).encode("utf-8")
    att_p.write_bytes(att_raw)
    att_sha = hashlib.sha256(att_raw).hexdigest()
    return dates_p, dates_sha, obs_p, obs_sha, att_p, att_sha, ban_sha


def build_synthetic_snapshot(
    work: Path,
    name: str,
    entries_spec: List[Dict[str, Any]],
    *,
    dates_sha: str,
    obs_sha: str,
    att_sha: str,
    eq_proofs: Dict[str, Any] | None = None,
) -> Tuple[Path, str]:
    entries = {}
    for sp in entries_spec:
        dom = f"{sp['entry_id']}_{sp['chain_id']}"
        ent = {
            "domain": dom,
            "entry_id": sp["entry_id"],
            "chain_id": sp["chain_id"],
            "cache_pkl_sha256": sp["cache_pkl_sha256"],
            "cache_pkl_bytes": sp["cache_pkl_bytes"],
            "mmcif_sha256": sp["mmcif_sha256"],
            "cache_release_date": sp["cache_release_date"],
            "mmcif_first_revision_date": sp["mmcif_first_revision_date"],
            "effective_release_date": sp["effective_release_date"],
            "pkl_header_release_date": sp["pkl_header_release_date"],
            "pkl_chain_ids": [sp["chain_id"]],
            "date_rule": sp["date_rule"],
            "parser_version": c381.TEMPLATE_PARSER_VERSION,
        }
        ent["snapshot_entry_sha256"] = core.canonical_json_sha256(ent)
        entries[dom] = ent
    doc = {
        "schema_version": c381.TEMPLATE_SNAPSHOT_SCHEMA,
        "NON_PRODUCTION_DEBUG": True,
        "production_authorized": False,
        "cutoff_date": core.GLOBAL_CUTOFF_DATE,
        "parser_version": c381.TEMPLATE_PARSER_VERSION,
        "public_dates_sha256": dates_sha,
        "obsolete_map_sha256": obs_sha,
        "ban_attestation_sha256": att_sha,
        "historical_equivalence_proofs": dict(eq_proofs or {}),
        "n_entries": len(entries),
        "entries": entries,
    }
    p = work / name
    sha = core.atomic_write_json(p, doc)
    return p, sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", type=Path, required=True)
    args = ap.parse_args()

    check(not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run CPU-only")
    check(not torch.cuda.is_initialized(), "CUDA unexpectedly initialized")
    check(Path(c381.__file__).resolve().parent == SRC.resolve(), f"Wrong consume381: {c381.__file__}")
    check(Path(wa.__file__).resolve().parent == SRC.resolve(), f"Wrong w14c_authority: {wa.__file__}")

    auth = wa.step2()
    auth_sha = auth["authority_sha256"]
    ratio_auth = wa.require_rnet2_max_rms_ratio(auth)
    gate = c381.PublicDates()
    records: List[Dict[str, Any]] = []

    (W17C / "ops/tmp").mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="NON_PRODUCTION_DEBUG_w17d_fixes_", dir=str(W17C / "ops/tmp")))
    try:
        # =========================================================================
        # FIX 1 (W17b + W17c): Anchored Cache PKL + Per-Version Local mmCIF Gating
        # =========================================================================
        sched_p = CW16 / "gpu/NON_PRODUCTION_DEBUG_h800_02_plan/NON_PRODUCTION_DEBUG_schedule/NON_PRODUCTION_DEBUG_stage2_schedule.json"
        sched_obj = core.strict_json_loads(sched_p.read_bytes())
        slot_by_idx = {s["slot_idx"]: s for s in sched_obj["slots"] + sched_obj["onehop_slots"]}
        slotreader_rows = {r["i"]: r for r in (json.loads(l) for l in (C2_382 / "slotreader383.jsonl").read_text().splitlines() if l.strip())}

        # F1_01 + F1_02: Preserve ALL 19 chains / 69 legal template selections with full mmCIF & cache PKL digests + 7og4 earlier query date!
        def _f1_preserve_69():
            total_chains = 0
            total_tpls = 0
            og4_limit = None
            sel_shas = {}
            for sidx, h in sorted(slotreader_rows.items()):
                recs = copy.deepcopy(h["template_records"])
                if not recs:
                    continue
                sl = slot_by_idx[sidx]
                for r in recs:
                    for t in r["selected_templates"]:
                        dom = t["domain"]
                        pdb_k, ch_k = dom.split("_", 1)
                        ent, eff_d, _rule, ver = gate.resolve_snapshot_entry(pdb_k, ch_k)
                        t["chain_id"] = ch_k
                        t["release_date"] = eff_d.isoformat()
                        t["mmcif_sha256"] = ver["mmcif_sha256"]
                        t["cache_pkl_sha256"] = ent["cache_pkl_sha256"]
                        t["mmcif_first_revision_date"] = ver["first_revision_date"].isoformat()
                        t["parser_version"] = ent["parser_version"]
                    r["max_selected_release_date"] = max((x["release_date"] for x in r["selected_templates"]), default="")
                out = c381.audit_templates(recs, sl, gate, h["pkl_date"], require_content_sha=True)
                check(out["violations"] == 0, f"slot {sidx} violations")
                check(len(out["selection_record_sha256"]) == 64, "missing selection_record_sha256")
                check(out["template_snapshot_sha256"] == wa.PIN_TEMPLATE_SNAPSHOT_SHA, "snapshot sha mismatch")
                total_chains += out["checked_chains"]
                total_tpls += out["checked_templates"]
                sel_shas[str(sidx)] = out["selection_record_sha256"]
                if sl["pdb_id"].lower() == "7og4":
                    og4_limit = (out["schedule_date"], out["query_date"], out["date_limit"])
            check(total_chains == 19 and total_tpls == 69, f"Expected 19/69, got {total_chains}/{total_tpls}")
            check(og4_limit == ("2021-06-23", "2021-05-05", "2021-03-06"), f"7og4 query earlier-date rule broken: {og4_limit}")
            return {"checked_chains": total_chains, "checked_templates": total_tpls, "7og4_dates": og4_limit, "per_slot_selection_shas": sel_shas}

        run_case(records, "F1_01_02_preserve_69_real_and_7og4_earlier_query_date", "Fix1_TemplateVersion", None, _f1_preserve_69)

        # Build slot 13 (4as1, limit=2012-04-14) base record with true snapshot digests
        q13 = slot_by_idx[13]
        h13 = slotreader_rows[13]
        rec13_base = copy.deepcopy(h13["template_records"][0])
        for t in rec13_base["selected_templates"]:
            pdb_k, ch_k = t["domain"].split("_", 1)
            ent, eff_d, _, ver = gate.resolve_snapshot_entry(pdb_k, ch_k)
            t.update(chain_id=ch_k, release_date=eff_d.isoformat(), mmcif_sha256=ver["mmcif_sha256"], cache_pkl_sha256=ent["cache_pkl_sha256"], mmcif_first_revision_date=ver["first_revision_date"].isoformat())

        ent_4v49, _, _, ver_4v49 = gate.resolve_snapshot_entry("4v49", "BM")
        # F1_03: repro383 4as1 + 4v49_BM unproven early cache date (2003-07-15) -> REJECT!
        rec_4v49_early = copy.deepcopy(rec13_base)
        rec_4v49_early["selected_templates"][0].update(domain="4v49_BM", pdb="4v49", chain_id="BM", release_date="2003-07-15", mmcif_sha256=ver_4v49["mmcif_sha256"], cache_pkl_sha256=ent_4v49["cache_pkl_sha256"])
        run_case(records, "F1_03_repro383_4as1_4v49_unproven_early_2003_rejected", "Fix1_TemplateVersion", "unapproved template version date",
                 lambda: c381.audit_templates([rec_4v49_early], q13, gate, h13["pkl_date"]))

        # F1_04: repro383 4as1 + 4v49_BM actual current-ID initial release (2014-07-09 > 2012-04-14) -> REJECT!
        rec_4v49_late = copy.deepcopy(rec13_base)
        rec_4v49_late["selected_templates"][0].update(domain="4v49_BM", pdb="4v49", chain_id="BM", release_date="2014-07-09", mmcif_sha256=ver_4v49["mmcif_sha256"], cache_pkl_sha256=ent_4v49["cache_pkl_sha256"])
        run_case(records, "F1_04_repro383_4as1_4v49_actual_2014_after_cutoff_rejected", "Fix1_TemplateVersion", "unapproved template after cutoff",
                 lambda: c381.audit_templates([rec_4v49_late], q13, gate, h13["pkl_date"]))

        # F1_05: Unproven early cache date on 4v49_BM EVEN when query limit (9ghd 2025-01-25) is later than 2014-07-09 -> REJECT!
        q10 = slot_by_idx[10]
        h10 = slotreader_rows[10]
        rec10_early = copy.deepcopy(h10["template_records"][0])
        for t in rec10_early["selected_templates"]:
            pdb_k, ch_k = t["domain"].split("_", 1)
            ent, eff_d, _, ver = gate.resolve_snapshot_entry(pdb_k, ch_k)
            t.update(chain_id=ch_k, release_date=eff_d.isoformat(), mmcif_sha256=ver["mmcif_sha256"], cache_pkl_sha256=ent["cache_pkl_sha256"])
        rec10_early["selected_templates"][0].update(domain="4v49_BM", pdb="4v49", chain_id="BM", release_date="2003-07-15", mmcif_sha256=ver_4v49["mmcif_sha256"], cache_pkl_sha256=ent_4v49["cache_pkl_sha256"])
        run_case(records, "F1_05_unproven_early_below_limit_still_rejected", "Fix1_TemplateVersion", "unapproved template version date",
                 lambda: c381.audit_templates([rec10_early], q10, gate, h10["pkl_date"]))

        # Synthetic mmCIF + cache PKL + snapshot fixture directory
        syn_dir = scratch / "NON_PRODUCTION_DEBUG_syn_f1"
        syn_cif = syn_dir / "mmcif"
        syn_cache = syn_dir / "cache"
        syn_cif.mkdir(parents=True)
        syn_cache.mkdir(parents=True)
        sha_eq = write_synthetic_cif(syn_cif / "1eqa.cif", "1eqa", ["2012-04-14", "2020-01-01"])
        sha_p1 = write_synthetic_cif(syn_cif / "1p1a.cif", "1p1a", ["2012-04-15"])
        sha_nr = write_synthetic_cif(syn_cif / "1nra.cif", "1nra", [])
        sha_sw = write_synthetic_cif(syn_cif / "1swa.cif", "9xyz", ["2010-01-01"])
        sha_pr = write_synthetic_cif(syn_cif / "1pra.cif", "1pra", ["2014-07-09"])
        sha_dr = write_synthetic_cif(syn_cif / "1dra.cif", "1dra", ["2010-01-01"])

        pkl_shas: Dict[str, Tuple[str, int]] = {}
        for pid, hd in [("1eqa", "2012-04-14"), ("1p1a", "2012-04-15"), ("1nra", "2010-01-01"), ("1swa", "2010-01-01"), ("1pra", "2003-07-15"), ("1dra", "2010-01-01")]:
            pkl_shas[pid] = write_synthetic_pkl(syn_cache / f"{pid}_A.pkl", pid, "A", hd)

        syn_dates_map = {
            "4as1": "2012-06-13", "1eqa": "2012-04-14", "1p1a": "2012-04-15",
            "1nra": "2010-01-01", "1swa": "2010-01-01", "1pra": "2003-07-15",
            "1dra": "2010-01-01", "1old": "2003-07-15",
        }
        syn_obs_map = {"1old": "1pra"}
        dp, dsha, op, osha, ap_syn, asha, bsha = build_synthetic_dates_and_att(syn_dir, syn_dates_map, syn_obs_map)
        syn_entries = [
            dict(entry_id="1eqa", chain_id="A", cache_pkl_sha256=pkl_shas["1eqa"][0], cache_pkl_bytes=pkl_shas["1eqa"][1], mmcif_sha256=sha_eq, cache_release_date="2012-04-14", mmcif_first_revision_date="2012-04-14", effective_release_date="2012-04-14", pkl_header_release_date="2012-04-14", date_rule="cache_ge_mmcif_first_revision"),
            dict(entry_id="1p1a", chain_id="A", cache_pkl_sha256=pkl_shas["1p1a"][0], cache_pkl_bytes=pkl_shas["1p1a"][1], mmcif_sha256=sha_p1, cache_release_date="2012-04-15", mmcif_first_revision_date="2012-04-15", effective_release_date="2012-04-15", pkl_header_release_date="2012-04-15", date_rule="cache_ge_mmcif_first_revision"),
            dict(entry_id="1nra", chain_id="A", cache_pkl_sha256=pkl_shas["1nra"][0], cache_pkl_bytes=pkl_shas["1nra"][1], mmcif_sha256=sha_nr, cache_release_date="2010-01-01", mmcif_first_revision_date="2010-01-01", effective_release_date="2010-01-01", pkl_header_release_date="2010-01-01", date_rule="cache_ge_mmcif_first_revision"),
            dict(entry_id="1swa", chain_id="A", cache_pkl_sha256=pkl_shas["1swa"][0], cache_pkl_bytes=pkl_shas["1swa"][1], mmcif_sha256=sha_sw, cache_release_date="2010-01-01", mmcif_first_revision_date="2010-01-01", effective_release_date="2010-01-01", pkl_header_release_date="2010-01-01", date_rule="cache_ge_mmcif_first_revision"),
            dict(entry_id="1pra", chain_id="A", cache_pkl_sha256=pkl_shas["1pra"][0], cache_pkl_bytes=pkl_shas["1pra"][1], mmcif_sha256=sha_pr, cache_release_date="2003-07-15", mmcif_first_revision_date="2014-07-09", effective_release_date="2014-07-09", pkl_header_release_date="2003-07-15", date_rule="max_cache_and_mmcif_first_revision"),
            dict(entry_id="1dra", chain_id="A", cache_pkl_sha256=pkl_shas["1dra"][0], cache_pkl_bytes=pkl_shas["1dra"][1], mmcif_sha256=sha_dr, cache_release_date="2010-01-01", mmcif_first_revision_date="2010-01-01", effective_release_date="2010-01-01", pkl_header_release_date="2010-01-01", date_rule="cache_ge_mmcif_first_revision"),
        ]
        sp_syn, ssha_syn = build_synthetic_snapshot(syn_dir, "NON_PRODUCTION_DEBUG_syn_snap.json", syn_entries, dates_sha=dsha, obs_sha=osha, att_sha=asha)
        syn_gate = c381.PublicDates(
            ban_attestation_json=ap_syn, expected_ban_attestation_sha256=asha,
            template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
            mmcif_dir=syn_cif, template_cache_dir=syn_cache,
            release_dates_path=dp, expected_dates_sha256=dsha,
            obsolete_pdbs_path=op, expected_obsolete_sha256=osha,
            expected_ban_normalized_sha256=bsha, expected_ban_count=1,
            require_pinned_default=False,
        )

        def _make_single_rec(pdb: str, rd_str: str | None, sha_str: str | None, pkl_sha_str: str | None = None) -> List[Dict[str, Any]]:
            t: Dict[str, Any] = {"pdb": pdb, "domain": f"{pdb}_A", "chain_id": "A"}
            if rd_str is not None:
                t["release_date"] = rd_str
            if sha_str is not None:
                t["mmcif_sha256"] = sha_str
            if pkl_sha_str is not None:
                t["cache_pkl_sha256"] = pkl_sha_str
            return [{
                "pdb_id": "4as1", "sequence_uid": "4as1_A", "query_release_date": "2012-06-13",
                "cutoff": "2012-04-14", "n_selected": 1, "selected_templates": [t],
            }]

        run_case(records, "F1_06_exact_boundary_date_pass", "Fix1_TemplateVersion", None,
                 lambda: c381.audit_templates(_make_single_rec("1eqa", "2012-04-14", sha_eq, pkl_shas["1eqa"][0]), q13, syn_gate, "2012-06-13", require_content_sha=True)["selection_record_sha256"])
        run_case(records, "F1_07_one_day_late_rejected", "Fix1_TemplateVersion", "after cutoff",
                 lambda: c381.audit_templates(_make_single_rec("1p1a", "2012-04-15", sha_p1, pkl_shas["1p1a"][0]), q13, syn_gate, "2012-06-13", require_content_sha=True))
        run_case(records, "F1_08_missing_release_date_rejected", "Fix1_TemplateVersion", "missing release_date",
                 lambda: c381.audit_templates(_make_single_rec("1eqa", None, sha_eq, pkl_shas["1eqa"][0]), q13, syn_gate, "2012-06-13", require_content_sha=True))
        run_case(records, "F1_09_mmcif_missing_revision_date_rejected", "Fix1_TemplateVersion", "missing _pdbx_audit_revision_history.revision_date",
                 lambda: c381.audit_templates(_make_single_rec("1nra", "2010-01-01", sha_nr, pkl_shas["1nra"][0]), q13, syn_gate, "2012-06-13", require_content_sha=True))
        run_case(records, "F1_10a_obsolete_old_id_synthetic_rejected", "Fix1_TemplateVersion", "obsolete ID",
                 lambda: c381.audit_templates(_make_single_rec("1old", "2003-07-15", sha_pr), q13, syn_gate, "2012-06-13"))
        run_case(records, "F1_10b_obsolete_old_id_real_1ddq_rejected", "Fix1_TemplateVersion", "obsolete ID",
                 lambda: c381.audit_templates(_make_single_rec("1ddq", "2000-01-28", "0" * 64), q13, gate, h13["pkl_date"]))
        run_case(records, "F1_11_wrong_mmcif_content_sha_rejected", "Fix1_TemplateVersion", "content digest mismatch",
                 lambda: c381.audit_templates(_make_single_rec("1eqa", "2012-04-14", "0" * 64, pkl_shas["1eqa"][0]), q13, syn_gate, "2012-06-13", require_content_sha=True))
        run_case(records, "F1_12_swapped_mmcif_entry_id_rejected", "Fix1_TemplateVersion", "_entry.id mismatch",
                 lambda: c381.audit_templates(_make_single_rec("1swa", "2010-01-01", sha_sw, pkl_shas["1swa"][0]), q13, syn_gate, "2012-06-13", require_content_sha=True))

        # F1_13: Pre-read filter blocks 4v49 (late first-rev) and 1ddq (obsolete) BEFORE opening prot_template_cache, while legal 1b9h_A loads zero-TOCTOU!
        def _f1_preread_filter_test():
            from protenix.data.template.template_utils import TemplateHitProcessor
            from protenix.data.template.template_parser import TemplateHit
            from p2_assembly_dataset import KALIGN_BIN
            hp = TemplateHitProcessor(str(RT / "mmcif"), str(RT / "prot_template_cache"), KALIGN_BIN, fetch_remote=False)
            fake_tf = NS(
                banned_template_pdbs=(),
                online_featurizer=NS(_hit_processor=hp),
                get_template=lambda *a, **k: ([], 0, {}),
                _last_strict_audit=[],
            )
            c381.install_template_version_gate(fake_tf, gate)
            lim_dt = dt.datetime(2012, 4, 14)

            # Track cache PKL opens via gate.load_verified_cache_pkl spy
            load_calls = []
            orig_lv = gate.load_verified_cache_pkl
            def _spy_lv(pdb, ch, *, cache_dir=None):
                load_calls.append((pdb, ch))
                return orig_lv(pdb, ch, cache_dir=cache_dir)
            gate.load_verified_cache_pkl = _spy_lv
            try:
                r_4v49, _ = hp.process("AAAA", NS(name="4v49_BM"), lim_dt, {}, gate.obsolete_map, True)
                check(r_4v49.features is None and "denied before read" in str(r_4v49.error) and len(load_calls) == 0, f"4v49 not blocked before read: {r_4v49}, calls={load_calls}")
                r_obs, _ = hp.process("AAAA", NS(name="1ddq_A"), lim_dt, {}, gate.obsolete_map, True)
                check(r_obs.features is None and "obsolete template ID denied before read" in str(r_obs.error) and len(load_calls) == 0, f"1ddq not blocked before read: {r_obs}")

                # Legal pre-cutoff template 1b9h_A passes zero-TOCTOU verified-bytes loader!
                raw_1b9h = (RT / "prot_template_cache/1b9h_A.pkl").read_bytes()
                q_1b9h = pickle.loads(raw_1b9h).mmcif_object.chain_to_seqres["A"]
                h_1b9h = TemplateHit(1, "1b9h_A", len(q_1b9h), 1.0, q_1b9h, q_1b9h, list(range(len(q_1b9h))), list(range(len(q_1b9h))))
                r_ok, _ = hp.process(q_1b9h, h_1b9h, lim_dt, {}, gate.obsolete_map, True)
                check(r_ok.error is None and r_ok.features is not None and load_calls == [("1b9h", "A")], f"Legal 1b9h_A failed: {r_ok.error}, calls={load_calls}")
            finally:
                gate.load_verified_cache_pkl = orig_lv
            return {"blocked_4v49_err": r_4v49.error, "blocked_obsolete_err": r_obs.error, "legal_1b9h_zero_toctou_ok": True}

        run_case(records, "F1_13_preread_filter_blocks_4v49_and_obsolete_before_cache_open", "Fix1_TemplateVersion", None, _f1_preread_filter_test)

        # F1_14: Historical predecessor equivalence proof (anchored INSIDE snapshot!) positive & tampered negative!
        valid_proof = {
            "1pra": {
                "current_pdb_id": "1pra",
                "current_mmcif_sha256": sha_pr,
                "predecessor_pdb_id": "1old",
                "predecessor_initial_release_date": "2003-07-15",
                "equivalent_content_verified": True,
                "equivalence_proof_sha256": core.sha256_bytes(b"synthetic_equiv_proof_1old_to_1pra"),
            }
        }
        syn_entries_proof = copy.deepcopy(syn_entries)
        for e in syn_entries_proof:
            if e["entry_id"] == "1pra":
                e["effective_release_date"] = "2003-07-15"
                e["date_rule"] = "verified_historical_predecessor_proof"
        sp_proof, ssha_proof = build_synthetic_snapshot(syn_dir, "NON_PRODUCTION_DEBUG_syn_snap_proof.json", syn_entries_proof, dates_sha=dsha, obs_sha=osha, att_sha=asha, eq_proofs=valid_proof)
        syn_gate_proof = c381.PublicDates(
            ban_attestation_json=ap_syn, expected_ban_attestation_sha256=asha,
            template_snapshot_json=sp_proof, expected_template_snapshot_sha256=ssha_proof,
            mmcif_dir=syn_cif, template_cache_dir=syn_cache,
            release_dates_path=dp, expected_dates_sha256=dsha,
            obsolete_pdbs_path=op, expected_obsolete_sha256=osha,
            expected_ban_normalized_sha256=bsha, expected_ban_count=1,
            require_pinned_default=False,
        )
        run_case(records, "F1_14a_valid_historical_equivalence_proof_pass", "Fix1_TemplateVersion", None,
                 lambda: c381.audit_templates(_make_single_rec("1pra", "2003-07-15", sha_pr, pkl_shas["1pra"][0]), q13, syn_gate_proof, "2012-06-13", require_content_sha=True)["chain_records"][0]["templates"][0]["date_rule"])
        bad_proof = copy.deepcopy(valid_proof)
        bad_proof["1pra"]["current_mmcif_sha256"] = "0" * 64
        sp_bad_proof, ssha_bad_proof = build_synthetic_snapshot(syn_dir, "NON_PRODUCTION_DEBUG_syn_snap_badproof.json", syn_entries_proof, dates_sha=dsha, obs_sha=osha, att_sha=asha, eq_proofs=bad_proof)
        run_case(records, "F1_14b_tampered_historical_equivalence_proof_rejected", "Fix1_TemplateVersion", "current_mmcif_sha256 mismatch",
                 lambda: c381.PublicDates(
                     ban_attestation_json=ap_syn, expected_ban_attestation_sha256=asha,
                     template_snapshot_json=sp_bad_proof, expected_template_snapshot_sha256=ssha_bad_proof,
                     mmcif_dir=syn_cif, template_cache_dir=syn_cache,
                     release_dates_path=dp, expected_dates_sha256=dsha,
                     obsolete_pdbs_path=op, expected_obsolete_sha256=osha,
                     expected_ban_normalized_sha256=bsha, expected_ban_count=1,
                     require_pinned_default=False,
                 ))

        # F1_15a & F1_15b: Resume-time mmCIF disk mutation caught BOTH in-proc AND fresh resume gate via anchored snapshot!
        def _f1_resume_drift_inproc():
            rec_before = c381.audit_templates(_make_single_rec("1dra", "2010-01-01", sha_dr, pkl_shas["1dra"][0]), q13, syn_gate, "2012-06-13", require_content_sha=True)
            check(rec_before["violations"] == 0, "pre-resume baseline failed")
            write_synthetic_cif(syn_cif / "1dra.cif", "1dra", ["2015-01-01", "2016-01-01"])
            c381.audit_templates(_make_single_rec("1dra", "2010-01-01", sha_dr, pkl_shas["1dra"][0]), q13, syn_gate, "2012-06-13", require_content_sha=True)

        run_case(records, "F1_15a_inproc_mmcif_disk_drift_rejected", "Fix1_TemplateVersion", "template mmCIF digest drift vs anchored snapshot", _f1_resume_drift_inproc)

        def _f1_resume_drift_fresh():
            fresh_gate = c381.PublicDates(
                ban_attestation_json=ap_syn, expected_ban_attestation_sha256=asha,
                template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                mmcif_dir=syn_cif, template_cache_dir=syn_cache,
                release_dates_path=dp, expected_dates_sha256=dsha,
                obsolete_pdbs_path=op, expected_obsolete_sha256=osha,
                expected_ban_normalized_sha256=bsha, expected_ban_count=1,
                require_pinned_default=False,
            )
            c381.audit_templates(_make_single_rec("1dra", "2010-01-01", sha_dr, pkl_shas["1dra"][0]), q13, fresh_gate, "2012-06-13", require_content_sha=True)

        run_case(records, "F1_15b_fresh_resume_mmcif_date_change_rejected", "Fix1_TemplateVersion", "template mmCIF digest drift vs anchored snapshot", _f1_resume_drift_fresh)

        # =========================================================================
        # W17c FIX 1 (NEXT389 #1 & isolated389.sh): Anchored Cache PKL & Zero-TOCTOU!
        # =========================================================================
        iso_dir = scratch / "NON_PRODUCTION_DEBUG_iso389"
        iso_dir.mkdir()
        iso_pkl = iso_dir / "6spb_4.pkl"
        iso_cif = iso_dir / "6spb.cif"
        raw_6spb_pkl = (RT / "prot_template_cache/6spb_4.pkl").read_bytes()
        raw_6spb_cif = (RT / "mmcif/6spb.cif").read_bytes()
        iso_pkl.write_bytes(raw_6spb_pkl)
        iso_cif.write_bytes(raw_6spb_cif)
        q_6spb = pickle.loads(raw_6spb_pkl).mmcif_object.chain_to_seqres["4"]

        og4_row = next(r for r in slotreader_rows.values() if r["pdb"] == "7og4")
        og4_sl = dict(pdb_id=og4_row["pdb"], release_date=og4_row["proof"]["schedule_date"], source_kind="real_pdb")
        og4_qdate = og4_row["pkl_date"]
        og4_rec = og4_row["template_records"][0]
        og4_tpl = og4_rec["selected_templates"][0]
        check(og4_tpl["domain"] == "6spb_4" and og4_rec["cutoff"] == "2021-03-06", "7og4/6spb_4 fixture mismatch")

        def _run_iso_trial(test_gate: c381.PublicDates, hit_domain: str = "6spb_4"):
            from protenix.data.template.template_utils import TemplateHitProcessor
            from protenix.data.template.template_parser import TemplateHit
            from p2_assembly_dataset import KALIGN_BIN
            hp = TemplateHitProcessor(str(iso_dir), str(iso_dir), KALIGN_BIN, fetch_remote=False)
            h_obj = TemplateHit(1, hit_domain, len(q_6spb), 1.0, q_6spb, q_6spb, list(range(len(q_6spb))), list(range(len(q_6spb))))
            audit_list: List[Dict[str, Any]] = []
            def _consume(*_a):
                r, _ = hp.process(q_6spb, h_obj, dt.datetime.fromisoformat(og4_rec["cutoff"]), {}, {}, strict=True)
                check(r.error is None and r.features is not None, repr(r.error))
                audit_list.append(dict(og4_rec, n_selected=1, selected_templates=[dict(og4_tpl, domain=hit_domain)]))
                return r.features, 1, {}
            tf = NS(_last_strict_audit=audit_list, online_featurizer=NS(_hit_processor=hp), get_template=_consume)
            c381.install_template_version_gate(tf, test_gate)
            feats, _, _ = tf.get_template("7og4", q_6spb, og4_rec["sequence_uid"], og4_qdate, "protein")
            receipt = c381.audit_templates(audit_list, og4_sl, test_gate, og4_qdate, require_content_sha=True)
            return {
                "cache_pkl_sha256": receipt["chain_records"][0]["templates"][0]["cache_pkl_sha256"],
                "mmcif_sha256": receipt["chain_records"][0]["templates"][0]["mmcif_sha256"],
                "selection_record_sha256": receipt["selection_record_sha256"],
                "feature_sha256": hashlib.sha256(feats["template_all_atom_positions"].tobytes()).hexdigest(),
            }

        iso_gate = c381.PublicDates(mmcif_dir=iso_dir, template_cache_dir=iso_dir)
        # C1_01: Exact isolated389 baseline (7og4 / 6spb_4) -> PASS!
        run_case(records, "C1_01_isolated389_baseline_7og4_6spb_4_pass", "W17c_Fix1_CachePKLSnapshot", None,
                 lambda: _run_iso_trial(iso_gate, "6spb_4"))

        # C1_02: Exact isolated389 attack #1 — perturb ONE atom coord by +0.125A in 6spb_4.pkl -> REJECTED BEFORE FEATURE USE!
        def _c1_cache_pkl_0125_drift():
            obj = pickle.loads(raw_6spb_pkl)
            atom = next(obj.mmcif_object.structure.get_atoms())
            atom.coord[0] += 0.125
            iso_pkl.write_bytes(pickle.dumps(obj, protocol=4))
            try:
                _run_iso_trial(iso_gate, "6spb_4")
            finally:
                iso_pkl.write_bytes(raw_6spb_pkl)

        run_case(records, "C1_02_isolated389_cache_pkl_0125A_drift_rejected", "W17c_Fix1_CachePKLSnapshot", "cache_pkl_sha256 mismatch", _c1_cache_pkl_0125_drift)

        # C1_03a & C1_03b: Case-sensitive chain mismatch (1b9h_a vs 1b9h_A, and 6spb_A vs 6spb_4) -> REJECTED BEFORE READ!
        run_case(records, "C1_03a_chain_case_mismatch_1b9h_a_rejected", "W17c_Fix1_CachePKLSnapshot", "not in externally anchored snapshot (case-sensitive)",
                 lambda: gate.load_verified_cache_pkl("1b9h", "a"))
        run_case(records, "C1_03b_wrong_chain_id_6spb_A_rejected", "W17c_Fix1_CachePKLSnapshot", "not in externally anchored snapshot (case-sensitive)",
                 lambda: _run_iso_trial(iso_gate, "6spb_A"))

        # C1_04a & C1_04b: Exact isolated389 attack #3 — same-day mmCIF comment appended -> REJECTED BOTH in-proc AND fresh PublicDates (no reissue!)
        def _c1_same_day_mmcif_inproc():
            iso_cif.write_bytes(raw_6spb_cif + b"\n# disposable content change\n")
            try:
                _run_iso_trial(iso_gate, "6spb_4")
            finally:
                iso_cif.write_bytes(raw_6spb_cif)

        def _c1_same_day_mmcif_fresh():
            iso_cif.write_bytes(raw_6spb_cif + b"\n# disposable content change\n")
            try:
                fresh_iso_gate = c381.PublicDates(mmcif_dir=iso_dir, template_cache_dir=iso_dir)
                _run_iso_trial(fresh_iso_gate, "6spb_4")
            finally:
                iso_cif.write_bytes(raw_6spb_cif)

        run_case(records, "C1_04a_same_day_mmcif_reissue_inproc_rejected", "W17c_Fix1_CachePKLSnapshot", "template mmCIF digest drift vs anchored snapshot", _c1_same_day_mmcif_inproc)
        run_case(records, "C1_04b_same_day_mmcif_reissue_fresh_gate_rejected", "W17c_Fix1_CachePKLSnapshot", "template mmCIF digest drift vs anchored snapshot", _c1_same_day_mmcif_fresh)

        # C1_05: Forged/unpinned template_snapshot_json rejected!
        forged_ts = scratch / "NON_PRODUCTION_DEBUG_forged_ts.json"
        forged_ts_raw = wa.PIN_TEMPLATE_SNAPSHOT_PATH.read_bytes() + b"\n"
        forged_ts.write_bytes(forged_ts_raw)
        forged_ts_sha = hashlib.sha256(forged_ts_raw).hexdigest()
        run_case(records, "C1_05_forged_template_snapshot_rejected", "W17c_Fix1_CachePKLSnapshot", "forged or unpinned template_snapshot",
                 lambda: c381.PublicDates(template_snapshot_json=forged_ts, expected_template_snapshot_sha256=forged_ts_sha))

        # C1_06: Resume switching template_snapshot_sha256 in manifest_contract -> REJECTED!
        def _c1_resume_switch_snapshot():
            from ddp_resume_state import load_full_ddp_checkpoint
            old_ckpt_dir = CW16 / "gpu/NON_PRODUCTION_DEBUG_h800_02_student/NON_PRODUCTION_DEBUG_ddp/NON_PRODUCTION_DEBUG_smoke_ckpt_step_0002"
            old_meta = core.strict_json_loads((old_ckpt_dir / "metadata.json").read_bytes())
            switched_manifest = dict(old_meta["contract"]["manifest"])
            switched_manifest["template_snapshot_sha256"] = "1" * 64
            stub_model = NS(verify_frozen_intact=lambda: True, frozen_sha256=old_meta["contract"]["frozen_sha256"], trainable_state_dict=lambda: {})
            load_full_ddp_checkpoint(
                old_ckpt_dir, model=stub_model, ema={}, optimizer=None, scheduler=None,
                manifest=switched_manifest, config=old_meta["contract"]["config"],
                device=torch.device("cpu"),
                expected_sha256sums=core.sha256_file(old_ckpt_dir / "SHA256SUMS"),
            )

        run_case(records, "C1_06_resume_switch_template_snapshot_rejected", "W17c_Fix1_CachePKLSnapshot", "manifest", _c1_resume_switch_snapshot)

        # C1_07: Verify ALL 81 anchored entries (crop384=69 + crop512=73 union) load zero-TOCTOU cleanly!
        def _c1_verify_all_81_zero_toctou():
            entries = gate.template_snapshot["entries"]
            check(len(entries) == 81, f"Expected 81 snapshot entries, got {len(entries)}")
            for dom, ent in sorted(entries.items()):
                res, got_ent, _eff, _rule, _ver, got_sha = gate.load_verified_cache_pkl(ent["entry_id"], ent["chain_id"])
                check(got_sha == ent["cache_pkl_sha256"] and res.mmcif_object is not None, f"failed on {dom}")
            return {"n_verified_zero_toctou": len(entries), "snapshot_sha256": gate.template_snapshot_sha256}

        run_case(records, "C1_07_all_81_anchored_cache_pkls_zero_toctou_pass", "W17c_Fix1_CachePKLSnapshot", None, _c1_verify_all_81_zero_toctou)

        # C1_08a & C1_08b: Uncached non-anchored HMM hit (6z1p_AE, absent .pkl on disk) skips cleanly ONLY under strict=False;
        # dropping a rogue unlisted .pkl on disk OR calling strict=True HARD-RAISES!
        def _c1_uncached_non_anchored_skip():
            from protenix.data.template.template_utils import TemplateHitProcessor
            from protenix.data.template.template_parser import TemplateHit
            from p2_assembly_dataset import KALIGN_BIN
            hp_u = TemplateHitProcessor(str(RT / "mmcif"), str(RT / "prot_template_cache"), KALIGN_BIN, fetch_remote=False)
            tf_u = NS(_last_strict_audit=[], online_featurizer=NS(_hit_processor=hp_u), get_template=lambda *a, **k: (None, 0, {}))
            c381.install_template_version_gate(tf_u, gate)
            h_u = TemplateHit(1, "6z1p_AE", len(q_6spb), 1.0, q_6spb, q_6spb, list(range(len(q_6spb))), list(range(len(q_6spb))))
            r_u, _ = hp_u.process(q_6spb, h_u, dt.datetime.fromisoformat("2021-03-06"), {}, {}, strict=False)
            check(r_u.features is None and r_u.error is None, f"Unexpected result on uncached 6z1p_AE: {r_u}")
            return {"domain": "6z1p_AE", "skipped_without_reading_cache": True}

        def _c1_rogue_unlisted_pkl_rejected():
            from protenix.data.template.template_utils import TemplateHitProcessor
            from protenix.data.template.template_parser import TemplateHit
            from p2_assembly_dataset import KALIGN_BIN
            rogue_pkl = iso_dir / "6z1p_AE.pkl"
            rogue_cif = iso_dir / "6z1p.cif"
            rogue_pkl.write_bytes(raw_6spb_pkl)
            rogue_cif.write_bytes((RT / "mmcif/6z1p.cif").read_bytes())
            try:
                hp_r = TemplateHitProcessor(str(iso_dir), str(iso_dir), KALIGN_BIN, fetch_remote=False)
                tf_r = NS(_last_strict_audit=[], online_featurizer=NS(_hit_processor=hp_r), get_template=lambda *a, **k: (None, 0, {}))
                c381.install_template_version_gate(tf_r, iso_gate)
                h_r = TemplateHit(1, "6z1p_AE", len(q_6spb), 1.0, q_6spb, q_6spb, list(range(len(q_6spb))), list(range(len(q_6spb))))
                hp_r.process(q_6spb, h_r, dt.datetime.fromisoformat("2021-03-06"), {}, {}, strict=False)
            finally:
                if rogue_pkl.exists():
                    rogue_pkl.unlink()
                if rogue_cif.exists():
                    rogue_cif.unlink()

        run_case(records, "C1_08a_uncached_non_anchored_hit_6z1p_AE_skips_cleanly", "W17c_Fix1_CachePKLSnapshot", None, _c1_uncached_non_anchored_skip)
        run_case(records, "C1_08b_rogue_unlisted_pkl_on_disk_rejected", "W17c_Fix1_CachePKLSnapshot", "not in externally anchored snapshot (case-sensitive)", _c1_rogue_unlisted_pkl_rejected)

        # =========================================================================
        # FIX 2: External Zero-Leak Ban Cross-Attestation Verifier
        # =========================================================================
        run_case(records, "F2_01_live_pinned_w17a_ban_attestation_pass", "Fix2_BanAttestation", None,
                 lambda: {k: gate.ban_attestation_receipt[k] for k in ("attestation_sha256", "ban_count", "valid_id_count", "intersection_count", "zero_intersection", "contains_any_banned_pdb_id_plaintext")})

        run_case(records, "F2_02a_missing_attestation_public_dates_rejected", "Fix2_BanAttestation", "missing ban_attestation_json",
                 lambda: c381.PublicDates(ban_attestation_json="", expected_ban_attestation_sha256=""))
        base_student_ns = dict(
            authority_json=wa.A, expected_authority_sha256=auth_sha, unsafe_debug_only=1, allow_step0_debug=0, enable_tbm=0,
            expected_confidence_head_sha256=wa.HEAD, init_from_stage1_ema=str(wa.PAR / "ema_eval.pt"),
            expected_parent_ema_sha256=wa.EMA, expected_parent_step=2, expected_parent_arm=wa.ARM,
            expected_parent_dir=str(wa.PAR), out_dir=scratch / "NON_PRODUCTION_DEBUG_st",
            ban_attestation_json=wa.PIN_BAN_ATTESTATION_PATH, expected_ban_attestation_sha256=wa.PIN_BAN_ATTESTATION_SHA,
            template_snapshot_json=wa.PIN_TEMPLATE_SNAPSHOT_PATH, expected_template_snapshot_sha256=wa.PIN_TEMPLATE_SNAPSHOT_SHA,
            rnet2_max_rms_ratio=ratio_auth,
            crop_size=384, full_max_tokens=384,
        )
        run_case(records, "F2_02b_missing_attestation_student_preflight_rejected", "Fix2_BanAttestation", "ban_attestation_json required",
                 lambda: wa.verify_student(NS(**{**base_student_ns, "ban_attestation_json": None})))
        base_worker_cfg = {
            "enable_rna_msa": True, "use_rfm": True, "use_rnet2": True, "rnp_interface_safe_crop": True,
            "allow_custom_rna_msa_index": False, "enable_tbm": False,
            "rna_msa_drop_prob": 0.5, "rfm_drop_prob": 0.25, "rfm_corrupt_prob": 0.2, "rnet2_drop_prob": 0.25,
            "rna_msa_index_json": str(core.PHASE0 / "stage0_shards/rna_msa_sequence357.json"),
            "rfm_oof_bindings": str(core.OOF6107_BINDINGS_PATH),
            "folds_jsonl": str(core.FREEZE02_DIR / "folds.jsonl"),
            "rfm_stage2_full_bindings": str(core.DEFAULT_W12_BINDINGS_PATH),
            "rnet2_search_dirs": list(core.PINNED_RNET2_DIR_ANCHORS.keys()),
            "ban_attestation_json": str(wa.PIN_BAN_ATTESTATION_PATH),
            "expected_ban_attestation_sha256": wa.PIN_BAN_ATTESTATION_SHA,
            "template_snapshot_json": str(wa.PIN_TEMPLATE_SNAPSHOT_PATH),
            "expected_template_snapshot_sha256": wa.PIN_TEMPLATE_SNAPSHOT_SHA,
            "crop_size": 384,
            "full_max_tokens": 384,
        }
        run_case(records, "F2_02c_missing_attestation_worker_cfg_rejected", "Fix2_BanAttestation", "missing ban_attestation_json",
                 lambda: c381.check_cfg({k: v for k, v in base_worker_cfg.items() if k != "ban_attestation_json"}))

        f2_dir = scratch / "NON_PRODUCTION_DEBUG_f2"
        f2_dir.mkdir()
        dp2, dsha2, op2, osha2, ap2_bad_date, asha2_bad_date, bsha2 = build_synthetic_dates_and_att(
            f2_dir, {"1aaa": "2010-01-01"}, {}, att_overrides={"public_dates_sha256": "0" * 64}
        )
        # Note: ban_attestation verification runs BEFORE template_snapshot verification in PublicDates!
        run_case(records, "F2_03_changed_public_dates_sha_rejected", "Fix2_BanAttestation", "public_dates_sha256 mismatch",
                 lambda: c381.PublicDates(ban_attestation_json=ap2_bad_date, expected_ban_attestation_sha256=asha2_bad_date,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp2, expected_dates_sha256=dsha2,
                                          obsolete_pdbs_path=op2, expected_obsolete_sha256=osha2,
                                          expected_ban_normalized_sha256=bsha2, expected_ban_count=1, require_pinned_default=False))

        _, _, _, _, ap2_bad_ban, asha2_bad_ban, _ = build_synthetic_dates_and_att(
            f2_dir, {"1aaa": "2010-01-01"}, {}, att_overrides={"expected_ban_normalized_sha256": "1" * 64}
        )
        run_case(records, "F2_04a_changed_ban_norm_sha_rejected", "Fix2_BanAttestation", "expected_ban_normalized_sha256 mismatch",
                 lambda: c381.PublicDates(ban_attestation_json=ap2_bad_ban, expected_ban_attestation_sha256=asha2_bad_ban,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp2, expected_dates_sha256=dsha2,
                                          obsolete_pdbs_path=op2, expected_obsolete_sha256=osha2,
                                          expected_ban_normalized_sha256=bsha2, expected_ban_count=1, require_pinned_default=False))
        _, _, _, _, ap2_bad_cnt, asha2_bad_cnt, _ = build_synthetic_dates_and_att(
            f2_dir, {"1aaa": "2010-01-01"}, {}, att_overrides={"ban_count": 999}
        )
        run_case(records, "F2_04b_changed_ban_count_rejected", "Fix2_BanAttestation", "ban_count mismatch",
                 lambda: c381.PublicDates(ban_attestation_json=ap2_bad_cnt, expected_ban_attestation_sha256=asha2_bad_cnt,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp2, expected_dates_sha256=dsha2,
                                          obsolete_pdbs_path=op2, expected_obsolete_sha256=osha2,
                                          expected_ban_normalized_sha256=bsha2, expected_ban_count=1, require_pinned_default=False))

        _, _, _, _, ap2_inter, asha2_inter, bsha_inter = build_synthetic_dates_and_att(
            f2_dir, {"1aaa": "2010-01-01"}, {}, ban_ids=("1aaa",)
        )
        run_case(records, "F2_05_nonempty_intersection_rejected", "Fix2_BanAttestation", "non-empty intersection",
                 lambda: c381.PublicDates(ban_attestation_json=ap2_inter, expected_ban_attestation_sha256=asha2_inter,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp2, expected_dates_sha256=dsha2,
                                          obsolete_pdbs_path=op2, expected_obsolete_sha256=osha2,
                                          expected_ban_normalized_sha256=bsha_inter, expected_ban_count=1, require_pinned_default=False))

        _, _, _, _, ap2_uc, asha2_uc, _ = build_synthetic_dates_and_att(
            f2_dir, {"1aaa": "2010-01-01"}, {}, att_overrides={"expected_ban_normalized_sha256": bsha2.upper()}
        )
        run_case(records, "F2_06a_uppercase_hex_tamper_rejected", "Fix2_BanAttestation", "invalid lowercase hex64",
                 lambda: c381.PublicDates(ban_attestation_json=ap2_uc, expected_ban_attestation_sha256=asha2_uc,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp2, expected_dates_sha256=dsha2,
                                          obsolete_pdbs_path=op2, expected_obsolete_sha256=osha2,
                                          expected_ban_normalized_sha256=bsha2, expected_ban_count=1, require_pinned_default=False))
        dp_uc, dsha_uc, op_uc, osha_uc, ap_uc2, asha_uc2, bsha_uc2 = build_synthetic_dates_and_att(f2_dir, {"1AAA": "2010-01-01"}, {})
        run_case(records, "F2_06b_uppercase_key_in_dates_rejected", "Fix2_BanAttestation", "noncanonical key",
                 lambda: c381.PublicDates(ban_attestation_json=ap_uc2, expected_ban_attestation_sha256=asha_uc2,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp_uc, expected_dates_sha256=dsha_uc,
                                          obsolete_pdbs_path=op_uc, expected_obsolete_sha256=osha_uc,
                                          expected_ban_normalized_sha256=bsha_uc2, expected_ban_count=1, require_pinned_default=False))
        dp_ws, dsha_ws, op_ws, osha_ws, ap_ws2, asha_ws2, bsha_ws2 = build_synthetic_dates_and_att(f2_dir, {"1aaa": " 2010-01-01 "}, {})
        run_case(records, "F2_06c_whitespace_date_tamper_rejected", "Fix2_BanAttestation", "whitespace-tampered date",
                 lambda: c381.PublicDates(ban_attestation_json=ap_ws2, expected_ban_attestation_sha256=asha_ws2,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp_ws, expected_dates_sha256=dsha_ws,
                                          obsolete_pdbs_path=op_ws, expected_obsolete_sha256=osha_ws,
                                          expected_ban_normalized_sha256=bsha_ws2, expected_ban_count=1, require_pinned_default=False))

        forged_p = f2_dir / "NON_PRODUCTION_DEBUG_forged_att.json"
        forged_raw = wa.PIN_BAN_ATTESTATION_PATH.read_bytes() + b"\n"
        forged_p.write_bytes(forged_raw)
        forged_sha = hashlib.sha256(forged_raw).hexdigest()
        run_case(records, "F2_07a_forged_self_reported_attestation_public_dates_rejected", "Fix2_BanAttestation", "forged or unpinned",
                 lambda: c381.PublicDates(ban_attestation_json=forged_p, expected_ban_attestation_sha256=forged_sha))
        run_case(records, "F2_07b_forged_self_reported_attestation_student_cli_rejected", "Fix2_BanAttestation", "unapproved ban_attestation_json",
                 lambda: wa.verify_student(NS(**{**base_student_ns, "ban_attestation_json": forged_p, "expected_ban_attestation_sha256": forged_sha})))

        _, _, _, _, ap2_pt, asha2_pt, _ = build_synthetic_dates_and_att(f2_dir, {"1aaa": "2010-01-01"}, {}, att_overrides={"contains_any_banned_pdb_id_plaintext": True})
        run_case(records, "F2_08a_plaintext_flag_true_rejected", "Fix2_BanAttestation", "plaintext disclosure flag",
                 lambda: c381.PublicDates(ban_attestation_json=ap2_pt, expected_ban_attestation_sha256=asha2_pt,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp2, expected_dates_sha256=dsha2,
                                          obsolete_pdbs_path=op2, expected_obsolete_sha256=osha2,
                                          expected_ban_normalized_sha256=bsha2, expected_ban_count=1, require_pinned_default=False))
        _, _, _, _, ap2_fk, asha2_fk, _ = build_synthetic_dates_and_att(f2_dir, {"1aaa": "2010-01-01"}, {}, att_overrides={"banned_pdb_ids": ["9zzz"]})
        run_case(records, "F2_08b_forbidden_ban_key_injected_rejected", "Fix2_BanAttestation", "forbidden raw ban field",
                 lambda: c381.PublicDates(ban_attestation_json=ap2_fk, expected_ban_attestation_sha256=asha2_fk,
                                          template_snapshot_json=sp_syn, expected_template_snapshot_sha256=ssha_syn,
                                          release_dates_path=dp2, expected_dates_sha256=dsha2,
                                          obsolete_pdbs_path=op2, expected_obsolete_sha256=osha2,
                                          expected_ban_normalized_sha256=bsha2, expected_ban_count=1, require_pinned_default=False))

        def _f2_old_run_resume_mismatch():
            from ddp_resume_state import load_full_ddp_checkpoint
            old_ckpt_dir = CW16 / "gpu/NON_PRODUCTION_DEBUG_h800_02_student/NON_PRODUCTION_DEBUG_ddp/NON_PRODUCTION_DEBUG_smoke_ckpt_step_0002"
            old_meta = core.strict_json_loads((old_ckpt_dir / "metadata.json").read_bytes())
            new_manifest = dict(old_meta["contract"]["manifest"])
            new_manifest.update({
                "ban_attestation_sha256": gate.ban_attestation_sha256,
                "expected_ban_normalized_sha256": gate.ban_attestation_receipt["expected_ban_normalized_sha256"],
                "valid_id_set_sha256": gate.ban_attestation_receipt["valid_id_set_sha256"],
                "obsolete_map_sha256": gate.obsolete_map_sha256,
                "template_date_policy": c381.TEMPLATE_DATE_POLICY,
                "template_snapshot_sha256": gate.template_snapshot_sha256,
                "template_parser_version": gate.template_parser_version,
                "template_snapshot_n_entries": gate.template_snapshot["n_entries"],
                "expected_rnet2_max_rms_ratio_hex": ratio_auth.hex(),
            })
            stub_model = NS(verify_frozen_intact=lambda: True, frozen_sha256=old_meta["contract"]["frozen_sha256"], trainable_state_dict=lambda: {})
            load_full_ddp_checkpoint(
                old_ckpt_dir, model=stub_model, ema={}, optimizer=None, scheduler=None,
                manifest=new_manifest, config=old_meta["contract"]["config"],
                device=torch.device("cpu"),
                expected_sha256sums=core.sha256_file(old_ckpt_dir / "SHA256SUMS"),
            )

        run_case(records, "F2_09_old_cw16_ckpt_resume_contract_mismatch_rejected", "Fix2_BanAttestation", "manifest", _f2_old_run_resume_mismatch)
        run_case(records, "F2_10a_raw_ban_list_still_denied_before_read", "Fix2_BanAttestation", "out-of-scope input denied before read",
                 lambda: (LEGACY / "work_protenix_v1_0630_20261226/manifests/banned_template_pdbs_250630.json").read_bytes())
        run_case(records, "F2_10b_debug_to_prod_promotion_still_blocked", "Fix2_BanAttestation", "no production",
                 lambda: wa.verify_student(NS(**{**base_student_ns, "unsafe_debug_only": 0})))

        # =========================================================================
        # FIX 3: rfam15_10k Regex Fix & Live W15/W16 Integration Under Active Audit Hook!
        # =========================================================================
        def _f3_regex_checks():
            must_block = ["/data/rfam15.1/Rfam.cm", "/data/rfam_15_1/seed", "/data/Rfam 15.1/x", "/data/RFAM-15.1/x", "/data/rfam/15_1/x"]
            must_allow = [
                str(W16_DIR / "rfam15_10k_legal_msa_manifest.json"),
                str(W16_DIR / "rfam15_3k_enriched_msa_manifest.json"),
                str(W17A / "task1_provenance_and_rfam_only/w16_rfam_only_10k/w16_rfam15_10k_rfam_only_manifest.json"),
                str(W17A / "task1_provenance_and_rfam_only/w16_rfam_only_10k/w16_rfam15_3k_rfam_only_manifest.json"),
            ]
            for p in must_block:
                check(bool(c381.blocked(p)), f"Failed to block forbidden path: {p}")
            for p in must_allow:
                check(not bool(c381.blocked(p)), f"False-blocked legal W16 10k path: {p}")
            s_10k_full = core.sha256_bytes((W16_DIR / "rfam15_10k_legal_msa_manifest.json").read_bytes())
            s_10k_pure = core.sha256_bytes((W17A / "task1_provenance_and_rfam_only/w16_rfam_only_10k/w16_rfam15_10k_rfam_only_manifest.json").read_bytes())
            s_3k_pure = core.sha256_bytes((W17A / "task1_provenance_and_rfam_only/w16_rfam_only_10k/w16_rfam15_3k_rfam_only_manifest.json").read_bytes())
            check(s_10k_full == "86cf499b5e86acf5b955364ea9a6abb5d743ddd34840ffded0f7edaf0fabb7b1", "W16 10k full sha")
            check(s_10k_pure == "095084a384acafa1fab7b45688d3a3a7e7c440504b531278aa97d8ef4b8a0898", "W16 10k pure-Rfam sha")
            check(s_3k_pure == "82567d8d1ea41f05b4a133693564a664cf342e0158d6c2c1ae392641e38d1d49", "W16 3k pure-Rfam sha")
            return {"blocked_5_variants": True, "live_read_w16_10k_full_sha": s_10k_full, "live_read_w16_10k_pure_sha": s_10k_pure, "live_read_w16_3k_pure_sha": s_3k_pure}

        run_case(records, "F3_01_02_regex_blocks_15_1_and_live_reads_w16_10k_under_audit_hook", "Fix3_RegexAndW15W16", None, _f3_regex_checks)

        def _f3_w15_and_w16_live_integration():
            from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
            slot16 = slot_by_idx[16]
            raw_pkl = core.read_verified_bytes(Path(slot16["bioassembly_pkl"]), slot16["pkl_sha256"], label="add71_pkl")
            add71_bio = pickle.loads(gzip.decompress(raw_pkl))
            add71_hid = slot16["source_hint_id"]
            w15_res = {}
            for label, mf_p, mf_sha in [
                ("w15_full_655", W15_DIR / "tier1_legal_msa_manifest.json", wa.ON),
                ("w15_pure_rfam_647", W17A / "task1_provenance_and_rfam_only/w15_rfam_only_647/w15_tier1_rfam_only_647_manifest.json", "8a10cdf2bfb29028e3483583ceceb2b62eab8cf4115eef0b0dcdfae2d7715623"),
            ]:
                req_on, ver_sha, norm_map, _ = tfg_v3.verify_tfg_msa_contract(
                    tfg_msa_manifest=str(mf_p), expected_tfg_msa_manifest_sha256=mf_sha,
                    explicit_msa_off_arm=False, msa_off_approval_json="", expected_msa_off_approval_sha256="",
                )
                check(req_on and ver_sha == mf_sha and len(norm_map) == 736, f"{label} contract fail")
                feats, _ = worker_v13.verify_and_build_distilled_a3m_features(
                    add71_bio, {"pdb_id": slot16["pdb_id"], "rna_msa_chains": norm_map[add71_hid]},
                    atom_array_cropped=add71_bio["atom_array"], InferenceMSAFeaturizer=InferenceMSAFeaturizer,
                )
                rc = core.extract_msa_raw_int_counters(feats)
                nonq, df = core.depth_features(req_rna_msa=True, msa_raw=rc)
                check(int(feats["msa"].shape[0]) == 209 and rc["rna_unpair_num_alignments"] == 208 and nonq == 207, f"{label} ADD71 count mismatch")
                w15_res[label] = {"nonq": nonq, "rows": int(feats["msa"].shape[0]), "depth_hex": df.hex()}

            rnet_dirs = [Path(k) for k in core.PINNED_RNET2_DIR_ANCHORS.keys()] + [W16_DIR / "rnet2_s_only"]
            rprov = s2io.Stage2StrictRNet2Provider(rnet_dirs)
            check(len(rprov._signed_inventory) == 15231, f"Expected 15231 RNet2 chains, got {len(rprov._signed_inventory)}")
            rfm_all_p = W16_DIR / "rfm_v4_full_stage2_all_10744_bindings.json"
            rfm_router = core.StrictSignedRFMv4Stage2Router(
                bindings_json=rfm_all_p,
                expected_bindings_sha256="27e32c3e497e07c32d724923440de84844dd321446e25187ffe7ac96cfd8531e",
            )
            check(len(rfm_router.provider.bindings) == 10744, f"Expected 10744 RFM bindings, got {len(rfm_router.provider.bindings)}")
            return {
                "w15": w15_res,
                "w16_rnet2_5dirs_chains": len(rprov._signed_inventory),
                "w16_rnet2_manifest_sha256": rprov.rnet2_manifest_sha256,
                "w16_rfm_10744_bindings": len(rfm_router.provider.bindings),
                "all_under_active_consume381_audit_hook": True,
            }

        run_case(records, "F3_03_04_live_w15_and_w16_10k_integration_under_consume381_hook", "Fix3_RegexAndW15W16", None, _f3_w15_and_w16_live_integration)

        # =========================================================================
        # FIX 4: Externally-Authorized Parameterized rnet2_max_rms_ratio (0.25 & 0.75)
        # =========================================================================
        real_ck = torch.load(wa.PAR / "ema_eval.pt", map_location="cpu", weights_only=True, mmap=True)
        real_sd = real_ck["ema"]

        run_case(records, "F4_01_smoke2_025_with_auth_025_pass", "Fix4_RNet2Ratio", None,
                 lambda: {
                     "step": wa.validate_archive_for_authority(real_ck, real_sd, auth)[1],
                     "verify_student_auth_sha": wa.verify_student(NS(**base_student_ns))["authority_sha256"],
                     "ratio": wa.require_rnet2_max_rms_ratio(auth),
                 })

        auth_wrong_075 = copy.deepcopy(auth)
        auth_wrong_075["expected_rnet2_max_rms_ratio"] = 0.75
        auth_wrong_075["expected_rnet2_max_rms_ratio_hex"] = (0.75).hex()
        run_case(records, "F4_02_smoke2_025_with_auth_075_rejected", "Fix4_RNet2Ratio", "parent rnet2_max_rms_ratio mismatch",
                 lambda: wa.validate_archive_for_authority(real_ck, real_sd, auth_wrong_075))

        syn_ck_075 = copy.deepcopy(real_ck)
        syn_ck_075["step"] = 2500
        syn_ck_075["contract"]["config"]["rnet2_max_rms_ratio"] = 0.75
        syn_contract_sha_075 = wa.sha(wa.canonical(syn_ck_075["contract"]))
        syn_auth_075 = copy.deepcopy(auth)
        syn_auth_075["expected_rnet2_max_rms_ratio"] = 0.75
        syn_auth_075["expected_rnet2_max_rms_ratio_hex"] = (0.75).hex()
        syn_auth_075["parent"] = dict(auth["parent"], step=2500, contract_sha256=syn_contract_sha_075)

        def _f4_syn_075_pass():
            _, st_075, ct_075 = wa.validate_archive_for_authority(syn_ck_075, real_sd, syn_auth_075)
            check(st_075 == 2500 and ct_075["config"]["rnet2_max_rms_ratio"] == 0.75, "syn 0.75 mismatch")
            c381.check_injection([{"cycle": 0, "layer": "L308", "active": 10, "host_rms": 1.0, "residual_rms": 0.50, "ratio": 0.50}], 1, 10, 0.75)
            return {"step": st_075, "parent_ratio": ct_075["config"]["rnet2_max_rms_ratio"], "check_injection_050_under_075": True}

        run_case(records, "F4_03a_synthetic_075_parent_with_auth_075_pass", "Fix4_RNet2Ratio", None, _f4_syn_075_pass)
        run_case(records, "F4_03b_check_injection_080_over_075_rejected", "Fix4_RNet2Ratio", "RNet2 injection ratio",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 10, "host_rms": 1.0, "residual_rms": 0.80, "ratio": 0.80}], 1, 10, 0.75))
        run_case(records, "F4_03c_check_injection_030_over_025_rejected", "Fix4_RNet2Ratio", "RNet2 injection ratio",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 10, "host_rms": 1.0, "residual_rms": 0.30, "ratio": 0.30}], 1, 10, 0.25))

        syn_auth_wrong_025 = copy.deepcopy(syn_auth_075)
        syn_auth_wrong_025["expected_rnet2_max_rms_ratio"] = 0.25
        syn_auth_wrong_025["expected_rnet2_max_rms_ratio_hex"] = (0.25).hex()
        run_case(records, "F4_04_synthetic_075_parent_with_auth_025_rejected", "Fix4_RNet2Ratio", "parent rnet2_max_rms_ratio mismatch",
                 lambda: wa.validate_archive_for_authority(syn_ck_075, real_sd, syn_auth_wrong_025))

        for sub_id, bad_val, sub_err in [
            ("none_no_self_fill", None, "required positive finite"),
            ("zero", 0.0, "must be finite > 0"),
            ("negative", -0.25, "must be finite > 0"),
            ("nan", float("nan"), "must be finite > 0"),
            ("inf", float("inf"), "must be finite > 0"),
            ("bool_true", True, "required positive finite"),
        ]:
            run_case(records, f"F4_05_validate_archive_{sub_id}_rejected", "Fix4_RNet2Ratio", sub_err,
                     lambda bv=bad_val: wa.validate_archive(real_ck, real_sd, expected_parent_step=2, expected_parent_arm=wa.ARM, expected_rnet2_max_rms_ratio=bv))
        run_case(records, "F4_05_missing_from_authority_rejected", "Fix4_RNet2Ratio", "expected_rnet2_max_rms_ratio missing",
                 lambda: wa.require_rnet2_max_rms_ratio({k: v for k, v in auth.items() if k != "expected_rnet2_max_rms_ratio"}))
        run_case(records, "F4_05_student_cli_missing_ratio_rejected", "Fix4_RNet2Ratio", "required positive finite",
                 lambda: wa.verify_student(NS(**{**base_student_ns, "rnet2_max_rms_ratio": None})))
        run_case(records, "F4_05_student_cli_wrong_ratio_075_rejected", "Fix4_RNet2Ratio", "rnet2_max_rms_ratio mismatch",
                 lambda: wa.verify_student(NS(**{**base_student_ns, "rnet2_max_rms_ratio": 0.75})))
        run_case(records, "F4_05_check_injection_none_ratio_rejected", "Fix4_RNet2Ratio", "required positive finite",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 10, "host_rms": 1.0, "residual_rms": 0.1, "ratio": 0.1}], 1, 10, None))

        def _f4_check_inference_source_guard():
            src_txt = (SRC / "w14c_inference.py").read_text(encoding="utf-8")
            check("HARD BLOCK: model.rnet2_max_rms_ratio must be positive finite" in src_txt, "Missing hard block in w14c_inference.py")
            panel_row = core.strict_json_loads(wa.verified(wa.PANEL, auth["eval"]["panel_sha256"]))
            ev_meta = {
                "production_authorized": False, "ckpt_path": str(wa.PAR / "ema_eval.pt"),
                "parent_sums_sha256": wa.SUM, "parent_contract": real_ck["contract"],
                "rnet2_max_rms_ratio_hex": (0.75).hex(),
            }
            eval_v14.infer_and_score_v1_2(
                [panel_row],
                model=NS(use_rfm_branch=True, use_rnet2_s_only=True, prebuild_tbm_bridge=True, rnet2_max_rms_ratio=0.75),
                cfg=None, model_meta=ev_meta, out_dir=scratch / "NON_PRODUCTION_DEBUG_ev",
                tag=wa.PRE + "w14c_6u79", seed_prefix="W14C_381_EVAL", device=torch.device("cpu"),
                non_prod_debug=True, rfm_provider=object(), rnet2_provider=object(),
            )

        run_case(records, "F4_06_eval_direct_api_wrong_ratio_075_rejected", "Fix4_RNet2Ratio", "evaluation rnet2_max_rms_ratio", _f4_check_inference_source_guard)

        # =========================================================================
        # W17c ENHANCEMENT 3 (NEXT389): check_injection Recomputed Ratio Validation!
        # =========================================================================
        run_case(records, "C3_01_next389_forged_ratio_host05_res04_rep01_cap075_rejected", "W17c_Enh3_CheckInjection", "ratio mismatch",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": 0.5, "residual_rms": 0.4, "ratio": 0.1}], 1, 1, 0.75))
        run_case(records, "C3_02_recomputed_consistent_in_cap_pass", "W17c_Enh3_CheckInjection", None,
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": 0.5, "residual_rms": 0.35, "ratio": 0.7}], 1, 1, 0.75) or {"ok": True})
        run_case(records, "C3_03_recomputed_consistent_over_cap_rejected", "W17c_Enh3_CheckInjection", "exceeds cap",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": 0.5, "residual_rms": 0.4, "ratio": 0.8}], 1, 1, 0.75))
        run_case(records, "C3_04a_negative_host_rms_rejected", "W17c_Enh3_CheckInjection", "non-negative finite",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": -0.5, "residual_rms": 0.1, "ratio": 0.2}], 1, 1, 0.75))
        run_case(records, "C3_04b_negative_residual_rms_rejected", "W17c_Enh3_CheckInjection", "non-negative finite",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": 0.5, "residual_rms": -0.1, "ratio": 0.2}], 1, 1, 0.75))
        run_case(records, "C3_05a_nan_residual_rms_rejected", "W17c_Enh3_CheckInjection", "non-negative finite",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": 0.5, "residual_rms": float("nan"), "ratio": 0.0}], 1, 1, 0.75))
        run_case(records, "C3_05b_bool_host_rms_rejected", "W17c_Enh3_CheckInjection", "must be numeric",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": True, "residual_rms": 0.0, "ratio": 0.0}], 1, 1, 0.75))
        run_case(records, "C3_06a_zero_host_zero_res_pass", "W17c_Enh3_CheckInjection", None,
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": 0.0, "residual_rms": 0.0, "ratio": 0.0}], 1, 1, 0.75) or {"ok": True})
        run_case(records, "C3_06b_zero_host_nonzero_res_fake_zero_rejected", "W17c_Enh3_CheckInjection", "ratio mismatch",
                 lambda: c381.check_injection([{"cycle": 0, "layer": "L308", "active": 1, "host_rms": 0.0, "residual_rms": 1e-6, "ratio": 0.0}], 1, 1, 0.75))

        # =========================================================================
        # W17d (NEXT391): Externally Authorized Paired Student Sizes (384/384 & 512/512) + Cross-Size Resume!
        # =========================================================================
        import train_rnapro_v3_stage2_distill_ddp_v1_3 as train_v13
        from ddp_resume_state import save_full_ddp_checkpoint, load_full_ddp_checkpoint

        cli_probe_dir = scratch / "NON_PRODUCTION_DEBUG_cli391_unused"
        base_cli_391 = [
            "--arm", wa.PRE + "student_w17d_probe",
            "--out_dir", str(cli_probe_dir),
            "--schedule_dir", str(CW16 / "gpu/NON_PRODUCTION_DEBUG_h800_02_plan/NON_PRODUCTION_DEBUG_schedule"),
            "--authority_json", str(wa.A),
            "--expected_authority_sha256", auth_sha,
            "--unsafe_debug_only", "1",
            "--allow_step0_debug", "0",
            "--enable_tbm", "0",
            "--expected_confidence_head_sha256", wa.HEAD,
            "--expected_parent_dir", str(wa.PAR),
            "--init_from_stage1_ema", str(wa.PAR / "ema_eval.pt"),
            "--expected_parent_step", "2",
            "--expected_parent_arm", wa.ARM,
            "--expected_parent_ema_sha256", wa.EMA,
            "--rnet2_max_rms_ratio", str(ratio_auth),
            "--ban_attestation_json", str(wa.PIN_BAN_ATTESTATION_PATH),
            "--expected_ban_attestation_sha256", wa.PIN_BAN_ATTESTATION_SHA,
            "--template_snapshot_json", str(wa.PIN_TEMPLATE_SNAPSHOT_PATH),
            "--expected_template_snapshot_sha256", wa.PIN_TEMPLATE_SNAPSHOT_SHA,
            "--total_steps", "3",
            "--parity_smoke", "3",
            "--seed", "20261231",
            "--diff_bs", "4",
            "--diff_chunk", "2",
        ]

        def _run_student_cli_to_ddp_boundary(extra_args: List[str]):
            old_ws = os.environ.get("WORLD_SIZE")
            os.environ["WORLD_SIZE"] = "1"
            try:
                try:
                    train_v13.main(list(base_cli_391) + list(extra_args))
                except RuntimeError as exc:
                    check("Expected 2-GPU DDP (world_size=2), got 1" in str(exc), f"Wrong stop error: {exc}")
                    check(not torch.cuda.is_initialized(), "CUDA unexpectedly initialized")
                    check(not cli_probe_dir.exists(), "CLI preflight created out_dir")
                    return {"reached_world_size_boundary": True, "stop": str(exc)}
                raise RuntimeError("Student CLI unexpectedly returned without hitting WORLD_SIZE=1 guard")
            finally:
                if old_ws is None:
                    os.environ.pop("WORLD_SIZE", None)
                else:
                    os.environ["WORLD_SIZE"] = old_ws

        def _run_student_cli_raw(extra_args: List[str]):
            old_ws = os.environ.get("WORLD_SIZE")
            os.environ["WORLD_SIZE"] = "1"
            try:
                train_v13.main(list(base_cli_391) + list(extra_args))
            finally:
                if old_ws is None:
                    os.environ.pop("WORLD_SIZE", None)
                else:
                    os.environ["WORLD_SIZE"] = old_ws

        run_case(records, "D1_01_cli_default_384_384_reaches_ddp_boundary", "W17d_Next391_PairedStudentSizes", None,
                 lambda: _run_student_cli_to_ddp_boundary([]))
        run_case(records, "D1_02_cli_explicit_384_384_reaches_ddp_boundary", "W17d_Next391_PairedStudentSizes", None,
                 lambda: _run_student_cli_to_ddp_boundary(["--crop_size", "384", "--full_max_tokens", "384"]))
        run_case(records, "D1_03_cli_explicit_512_512_reaches_ddp_boundary", "W17d_Next391_PairedStudentSizes", None,
                 lambda: _run_student_cli_to_ddp_boundary(["--crop_size", "512", "--full_max_tokens", "512"]))
        run_case(records, "D1_04_cli_mixed_384_512_rejected", "W17d_Next391_PairedStudentSizes", "mismatched student debug size",
                 lambda: _run_student_cli_raw(["--crop_size", "384", "--full_max_tokens", "512"]))
        run_case(records, "D1_05_cli_mixed_512_384_rejected", "W17d_Next391_PairedStudentSizes", "mismatched student debug size",
                 lambda: _run_student_cli_raw(["--crop_size", "512", "--full_max_tokens", "384"]))
        run_case(records, "D1_06_cli_unapproved_256_256_rejected", "W17d_Next391_PairedStudentSizes", "unapproved student debug size",
                 lambda: _run_student_cli_raw(["--crop_size", "256", "--full_max_tokens", "256"]))
        run_case(records, "D1_07_cli_unapproved_640_640_rejected", "W17d_Next391_PairedStudentSizes", "unapproved student debug size",
                 lambda: _run_student_cli_raw(["--crop_size", "640", "--full_max_tokens", "640"]))
        run_case(records, "D1_08_authority_missing_allowed_sizes_rejected", "W17d_Next391_PairedStudentSizes", "allowed_student_debug_sizes missing",
                 lambda: wa.require_allowed_student_debug_sizes({k: v for k, v in auth.items() if k != "allowed_student_debug_sizes"}))
        run_case(records, "D1_09a_authority_tampered_extra_size_rejected", "W17d_Next391_PairedStudentSizes", "unapproved allowed_student_debug_sizes",
                 lambda: wa.require_allowed_student_debug_sizes({**auth, "allowed_student_debug_sizes": [[384, 384], [512, 512], [640, 640]]}))
        run_case(records, "D1_09b_authority_tampered_mixed_pair_rejected", "W17d_Next391_PairedStudentSizes", "must be matched pairs",
                 lambda: wa.require_allowed_student_debug_sizes({**auth, "allowed_student_debug_sizes": [[384, 512]]}))
        run_case(records, "D1_10_worker_cfg_mixed_384_512_rejected", "W17d_Next391_PairedStudentSizes", "mismatched student debug size",
                 lambda: c381.check_cfg({**base_worker_cfg, "crop_size": 384, "full_max_tokens": 512}))

        # Real sealed DDP checkpoint save/restore for BOTH 384/384 and 512/512 + cross-size resume rejection in BOTH directions!
        class _ToyDDPModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 2)
                self.frozen_sha256 = "f" * 64
            def verify_frozen_intact(self):
                return True
            def trainable_state_dict(self):
                return {k: v.detach().clone() for k, v in self.state_dict().items()}
            def load_trainable_state_dict(self, sd):
                self.load_state_dict(sd, strict=True)

        def _make_contracts(sz: int):
            m_ct = {
                "authority_sha256": auth_sha,
                "template_snapshot_sha256": wa.PIN_TEMPLATE_SNAPSHOT_SHA,
                "student_debug_crop_size": sz,
                "student_debug_full_max_tokens": sz,
                "allowed_student_debug_sizes": [[384, 384], [512, 512]],
            }
            c_ct = {"crop_size": sz, "full_max_tokens": sz, "seed": 20261231, "total_steps": 3, "diff_bs": 4, "diff_chunk": 2}
            return m_ct, c_ct

        def _save_toy_ckpt(sz: int) -> Tuple[Path, str]:
            torch.manual_seed(1234 + sz)
            m = _ToyDDPModel()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
            ema = m.trainable_state_dict()
            m_ct, c_ct = _make_contracts(sz)
            cdir = scratch / f"NON_PRODUCTION_DEBUG_ckpt_{sz}"
            rc = save_full_ddp_checkpoint(
                cdir, step=2, model=m, ema=ema, optimizer=opt, scheduler=sch,
                manifest=m_ct, config=c_ct, cursor={"next_step": 3, "cum_stats": {}},
                device=torch.device("cpu"),
            )
            return cdir, rc["sha256sums_sha256"]

        def _try_resume_toy(cdir: Path, sums_sha: str, target_sz: int):
            m = _ToyDDPModel()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
            ema = m.trainable_state_dict()
            m_ct, c_ct = _make_contracts(target_sz)
            return load_full_ddp_checkpoint(
                cdir, model=m, ema=ema, optimizer=opt, scheduler=sch,
                manifest=m_ct, config=c_ct, device=torch.device("cpu"),
                expected_sha256sums=sums_sha,
            )

        ckpt384_dir, ckpt384_sha = _save_toy_ckpt(384)
        ckpt512_dir, ckpt512_sha = _save_toy_ckpt(512)
        run_case(records, "D1_11a_resume_384_ckpt_with_384_pass", "W17d_Next391_PairedStudentSizes", None,
                 lambda: {"step": _try_resume_toy(ckpt384_dir, ckpt384_sha, 384)["step"]})
        run_case(records, "D1_11b_resume_384_ckpt_with_512_rejected", "W17d_Next391_PairedStudentSizes", "contract mismatch on resume",
                 lambda: _try_resume_toy(ckpt384_dir, ckpt384_sha, 512))
        run_case(records, "D1_12a_resume_512_ckpt_with_512_pass", "W17d_Next391_PairedStudentSizes", None,
                 lambda: {"step": _try_resume_toy(ckpt512_dir, ckpt512_sha, 512)["step"]})
        run_case(records, "D1_12b_resume_512_ckpt_with_384_rejected", "W17d_Next391_PairedStudentSizes", "contract mismatch on resume",
                 lambda: _try_resume_toy(ckpt512_dir, ckpt512_sha, 384))

    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    n_total = len(records)
    n_pass = sum(1 for r in records if r["passed"])
    check(n_pass == n_total and n_total == 89, f"Case failure: {n_pass}/{n_total}")
    out = {
        "schema_version": "w17d_fixes_dual_mode_audit_v1",
        "NON_PRODUCTION_DEBUG": True,
        "production_authorized": False,
        "python_optimize": int(sys.flags.optimize),
        "generated_utc": dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authority_sha256": auth_sha,
        "template_snapshot_sha256": wa.PIN_TEMPLATE_SNAPSHOT_SHA,
        "allowed_student_debug_sizes": [list(p) for p in wa.require_allowed_student_debug_sizes(auth)],
        "n_total": n_total,
        "n_passed": n_pass,
        "all_passed": True,
        "cases": records,
    }
    sha = core.atomic_write_json(args.out_json, out)
    print(f"[W17d FIXES opt={sys.flags.optimize} ALL PASS] {n_pass}/{n_total} sha={sha[:16]}", flush=True)


if __name__ == "__main__":
    main()
