#!/usr/bin/env python3
"""Phase 5 Card #3 Stage-1C: Controlled Single-Shot Reference Diagnostic Evaluator (v4).

Preserves v1 (`ec462790`), v2 (`4673dd88`), & v3 (`e0fa2e40`) unmodified; minimal surgical
increment over v3 per Codex #1 §154 (Option A):
  1. Adds explicit `--native_cif_path` (strictly constrained on `--run_9n9c_stage1c` to
     `C3_DIR/stage1c_9N9C_ref_only_v1/9N9C-assembly1.cif.gz` — NEVER falls back to sealed
     `refs_asm1`), with pre-open dir/entry/non-symlink/owner/mode (`0750 root:65534` dir,
     two `0444 root:root` regular files) validation, staged manifest & copy SHA verification,
     and inclusion of BOTH the scored CIF copy AND its staged `PUBLISH_MANIFEST.json` in
     `full_snap` for final P78 read-only verification.
  2. Adds `--prevalidate_only` CLI mode to verify all upstream files, production tensor SHAs,
     prelock/param_set.h, DockQ 2.1.3 modules, and pre-bound parameters BEFORE staging the
     real reference (0 CIF/projection opens, 0 output dirs created, 0 scoring — P47).
  3. All Layer-1/Layer-2 metrics, D0-D5 tree, projection binding, non-finite sanitization,
     1e-13 roundtrip verifier, and atomic rollback logic remain identical to v3 (`e0fa2e40`).
"""
from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import gzip
import hashlib
import importlib.util
import json
import math
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import gemmi
import numpy as np
from scipy.spatial import cKDTree
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C2B_DIR = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
C3_DIR = ROOT / "RFM_rnp_exec" / "phase5_card3_native_constraint"
DOCKQ_PY = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python")
PARAM_SET_H_PATH = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/projects/trRosettaRNA2/USalign/param_set.h")

if str(C3_DIR) not in sys.path:
    sys.path.insert(0, str(C3_DIR))

from project_9n9c_layer2_manifest_v3 import (
    EXPECTED_4_CELLS,
    EXPECTED_SELECTED_OIDS,
    VALID_AUTH_MODES,
    execute_projection_atomic_0444,
    validate_projection_schema_strict,
    verify_published_projection_roundtrip,
)
from stage_9n9c_ref_only_v1 import (
    EXPECTED_9N9C_CIF_SHA256,
    EXPECTED_STEP1_PROJECTION_SHA256,
    REAL_OUT_DIR as REAL_STAGED_REF_DIR,
    REAL_STAGED_DIR_GID,
    REAL_STAGED_DIR_MODE,
    REAL_STAGED_DIR_UID,
    REAL_STAGED_FILE_GID,
    REAL_STAGED_FILE_UID,
    TARGET_CIF_FILENAME,
    execute_stage_ref_only_atomic,
    validate_staged_ref_dir_pre_open,
    verify_staged_ref_only_dir,
)
REAL_AUTHORIZED_STAGED_CIF = REAL_STAGED_REF_DIR / TARGET_CIF_FILENAME

# ---------------------------------------------------------------------------
# Frozen Expected SHAs (Pre-Locked in c9a3d3bd + 209412f0)
# ---------------------------------------------------------------------------

EXPECTED_PRELOCK_SHAS = {
    "prelock_s1c_v2_sha256": "c9a3d3bd1705f4524cbeb0b157bbf53ea7ed0a11c4b8d2d58fdca55393a35c11",
    "stat_addendum_v21_sha256": "209412f0033a7f370468a8da8d34aa271a259c7da14f05fbdd8fbb69466951e7",
    "param_set_h_sha256": "7fc7a3996086af1a58852548a52660eec7fdabb75ba83b6e0577d0f61d029e27",
}

EXPECTED_DOCKQ213_SHAS = {
    "DockQ.py": "7b9d112c9abd18711de43f1f56145301944460dc59b8bc52853b464cf6d7a887",
    "parsers.py": "878921b9b4d6f2e92cd39920dd1abc83142511c06956afb4c5e4c22dcb1f76e0",
    "constants.py": "431767db749faa74e2cb876f768cee6e43cfbb30da263725d47d6574fed3ec18",
    "operations": "9e10efdeb04dfb878fe0dd2e6e4e2768617c7921eba404f124aa65b32386899c",
}

EXPECTED_STAGE1_SHAS = {
    "PUBLISH_MANIFEST.json": "229e722370aabf5962e24016f577f2e7aad091c9526b727aad7de10801d92275",
    "stage1_9N9C_u_boltz2_blind_lock.json": "3339f7dbf31cc984eb4db36ae6dc526a2bf057ad53dd5c1e89a52a50cbdfbbb8",
    "stage1_9N9C_u_boltz2_raw_coords.pt": "eba2916449e65918c6c36057810d23c077191fb50713003ac8a707cc63e617ef",
    "r2_repeat_excluded_coords.pt": "d5a4abda9a13ce2ad5d032bc3c7dc445d458e5109587995c1cbb8a64be45a962",
}

EXPECTED_STAGE1B_SHAS = {
    "PUBLISH_MANIFEST.json": "8c26c94796b67e787be0f18684125379ff3575874e60caa27842854293293364",
    "boltz2_9n9c_8013_ref_free_topology.json": "6070a994f13f8305dcaa7e4b385bd27a7616930d779e09e0a3a6895df39235b2",
    "stage1b_9N9C_u_intrinsic_geom_audit.json": "a294b623348dafcd4c8c8a4aa62c282417a23b83f72afeb4194299ddb5a67799",
}

EXPECTED_PUBLIC_SHAS = {
    "blind_packets_sha256": "260d0a8de57da5adc7f73e356a84900d04ecb27a285c03b4efdf4606d72a02c4",
    "public_summary_sha256": "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3",
    "blind_inputs_manifest_v2_sha256": "1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac",
}

EXPECTED_SEALED_MANIFEST_SHA256 = "4cd5ed2cb3ffe70aecdb9168dbc8bf5cc16ffc2aa8e168df6662935b92848f8b"

Z_TO_ELEM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "NA", 12: "MG",
    15: "P", 16: "S", 17: "CL", 19: "K", 20: "CA", 25: "MN", 26: "FE",
    30: "ZN", 34: "SE", 35: "BR", 53: "I",
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
RNA3_TO_1 = {"A": "A", "C": "C", "G": "G", "U": "U", "ADE": "A", "CYT": "C", "GUA": "G", "URA": "U"}
CANONICAL_PROT_3 = frozenset(AA3_TO_1.keys())
CANONICAL_RNA_3 = frozenset({"A", "C", "G", "U"})

TIE_TOL = 1e-12
ROUNDTRIP_TOL = 1e-13  # Strictly tighter than 1e-12 decision boundary (§148.5)!
STRICT_IMPROVE_TOL = 1e-15
MM_MONOTONICITY_TOL = 1e-14  # Exact Pre-Lock v2 L154 tolerance (§148.6)!
INVALID_MAP_BUCKET = "INVALID_PRIMARY_MISSING"


# ---------------------------------------------------------------------------
# Basic Guards, Production Tensor Hashing & Snapshot Helpers
# ---------------------------------------------------------------------------

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__:
        raise RuntimeError("Python optimization (-O / -OO) is strictly forbidden for Stage-1C.")


def _install_network_hard_block() -> None:
    class _BlockedSocket(socket.socket):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_OFFLINE_ONLY")

        def connect(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_OFFLINE_ONLY")

    def _blocked_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("URLLIB_HARD_BLOCKED_OFFLINE_ONLY")

    socket.socket = _BlockedSocket  # type: ignore[misc]
    urllib.request.urlopen = _blocked_urlopen  # type: ignore[assignment]


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensor(t: torch.Tensor) -> str:
    """Exact production Stage-1/1B tensor digest (`2bc4a130` L382-390, `d26db3b8` L294-303):
    ASCII(dtype) + '|' + ASCII(comma-joined shape) + '|' + C-contiguous little-endian bytes.
    """
    arr = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(b"|")
    h.update(",".join(str(s) for s in arr.shape).encode("ascii"))
    h.update(b"|")
    h.update(arr.numpy().tobytes())
    return h.hexdigest()


def _is_hex64(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _snapshot_files(paths: Sequence[Path]) -> Dict[str, Dict[str, Any]]:
    snap: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        _require(p.exists(), f"Missing required read-only source file: {p}")
        st = p.stat()
        snap[str(p)] = {
            "mode": oct(stat.S_IMODE(st.st_mode)),
            "uid": int(st.st_uid),
            "gid": int(st.st_gid),
            "size_bytes": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": sha256_file(p),
        }
    return snap


def _verify_snapshot_unchanged(before: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    for ps, exp in before.items():
        p = Path(ps)
        _require(p.exists(), f"Read-only source disappeared: {p}")
        st = p.stat()
        cur = {
            "mode": oct(stat.S_IMODE(st.st_mode)),
            "uid": int(st.st_uid),
            "gid": int(st.st_gid),
            "size_bytes": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": sha256_file(p),
        }
        _require(cur == dict(exp), f"Read-only source mutated during run ({p}): before={exp}, after={cur}")
    return {"all_unchanged": True, "n_files": len(before)}


def _frac_to_str(f: Optional[Fraction]) -> Optional[str]:
    return None if f is None else f"{f.numerator}/{f.denominator}"


def _frac_to_float(f: Optional[Fraction]) -> Optional[float]:
    return None if f is None else float(f)


def _canonical_restraint_tuples(rows: Sequence[Mapping[str, Any]]) -> List[Tuple[int, int, str, int, int, str, float, float]]:
    out = []
    for r in rows:
        out.append((
            int(r["entity_a"]), int(r["res_a"]), str(r["atom_a"]),
            int(r["entity_b"]), int(r["res_b"]), str(r["atom_b"]),
            float(r.get("upper_A", 18.0)), float(r.get("weight", 1.0)),
        ))
    out.sort()
    return out


# ---------------------------------------------------------------------------
# Embedded DockQ 2.1.3 Worker (Pre-Flight Module Audit + Isolated Scoring)
# ---------------------------------------------------------------------------

DOCKQ213_WORKER_SOURCE = r'''
import hashlib
import inspect
import json
import socket
import sys
import urllib.request
from pathlib import Path

import numpy as np
import DockQ.DockQ as dq
import DockQ.parsers as dp
import DockQ.constants as dc
import DockQ.operations as dop

class _BlockedSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        raise RuntimeError("WORKER_NETWORK_BLOCKED")
socket.socket = _BlockedSocket
urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("WORKER_URLLIB_BLOCKED"))

def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def _clear_all_dockq_caches():
    for fn_name in ("align_chains", "get_aligned_residues", "get_residue_distances", "list_atoms_per_residue", "run_on_chains", "subset_atoms"):
        fn = getattr(dq, fn_name, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()

def _parse_clean_cif_text_coords(cif_path):
    coords = {}
    with open(cif_path, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.startswith("ATOM "):
                continue
            parts = ln.split()
            aname = parts[3].strip('"')
            alias = parts[6]
            rnum = int(parts[8])
            xyz = [float(parts[10]), float(parts[11]), float(parts[12])]
            coords.setdefault(alias, {})[f"{rnum}:{aname}"] = xyz
    return coords

def _chain_fp32_coords_check(model, cif_path):
    expected_text_coords_by_chain = _parse_clean_cif_text_coords(cif_path)
    max_fp32_round_err = 0.0
    max_vs_fp64_err = 0.0
    n_checked = 0
    for ch in model:
        exp_map = expected_text_coords_by_chain.get(ch.id)
        if exp_map is None:
            raise ValueError(f"Unexpected chain {ch.id} loaded by DockQ from {cif_path}")
        for res in ch:
            rnum = int(res.id[1])
            for at in res.get_atoms():
                key = f"{rnum}:{at.id}"
                if key not in exp_map:
                    raise ValueError(f"Unexpected atom {ch.id}:{key} loaded by DockQ")
                exp64 = np.asarray(exp_map[key], dtype=np.float64)
                exp32 = exp64.astype(np.float32).astype(np.float64)
                got = np.asarray(at.coord, dtype=np.float64)
                e32 = float(np.max(np.abs(got - exp32)))
                e64 = float(np.max(np.abs(got - exp64)))
                if e32 > max_fp32_round_err:
                    max_fp32_round_err = e32
                if e64 > max_vs_fp64_err:
                    max_vs_fp64_err = e64
                n_checked += 1
    expected_tot = sum(len(v) for v in expected_text_coords_by_chain.values())
    if n_checked != expected_tot:
        raise ValueError(f"DockQ atom count mismatch on {cif_path}: loaded {n_checked} != text {expected_tot}")
    return max_fp32_round_err, max_vs_fp64_err, n_checked

def _compute_iface_coverage_and_bb(nat_ch1, nat_ch2, pred_ch1, pred_ch2):
    aln1 = dq.align_chains(pred_ch1, nat_ch1, use_numbering=True)
    aln2 = dq.align_chains(pred_ch2, nat_ch2, use_numbering=True)
    fmt1 = tuple(dq.format_alignment(aln1).values())
    fmt2 = tuple(dq.format_alignment(aln2).values())
    as1, ar1 = dq.get_aligned_residues(pred_ch1, nat_ch1, fmt1)
    as2, ar2 = dq.get_aligned_residues(pred_ch2, nat_ch2, fmt2)

    ref_d2_full = np.asarray(dq.get_residue_distances(nat_ch1, nat_ch2, "ref"))
    ip_full = dq.get_interacting_pairs(ref_d2_full, threshold=(dq.INTERFACE_THRESHOLD ** 2))
    nat_r1_list = list(nat_ch1.get_residues())
    nat_r2_list = list(nat_ch2.get_residues())
    full_iface_r1 = {int(nat_r1_list[i].id[1]) for i in set(ip_full[0])}
    full_iface_r2 = {int(nat_r2_list[j].id[1]) for j in set(ip_full[1])}
    n_nat_iface_tot = len(full_iface_r1) + len(full_iface_r2)

    aligned_r1_ids = {int(r.id[1]) for r in ar1}
    aligned_r2_ids = {int(r.id[1]) for r in ar2}
    n_nat_iface_aligned = len(full_iface_r1 & aligned_r1_ids) + len(full_iface_r2 & aligned_r2_ids)
    cov = (float(n_nat_iface_aligned) / float(n_nat_iface_tot)) if n_nat_iface_tot > 0 else None

    ref_d2_aln = np.asarray(dq.get_residue_distances(ar1, ar2, "ref"))
    ip_aln = dq.get_interacting_pairs(ref_d2_aln, threshold=(dq.INTERFACE_THRESHOLD ** 2))
    si1, _ = dq.subset_atoms(as1, ar1, atom_types=dq.BACKBONE_ATOMS, residue_subset=ip_aln[0])
    si2, _ = dq.subset_atoms(as2, ar2, atom_types=dq.BACKBONE_ATOMS, residue_subset=ip_aln[1])
    return {
        "n_nat_iface_res_total": int(n_nat_iface_tot),
        "n_nat_iface_res_aligned": int(n_nat_iface_aligned),
        "aligned_interface_coverage": cov,
        "n_common_bb_atoms": int(len(si1) + len(si2)),
    }

def main():
    req = json.loads(sys.stdin.read())
    mod_shas = {
        "DockQ.py": _sha(inspect.getfile(dq)),
        "parsers.py": _sha(inspect.getfile(dp)),
        "constants.py": _sha(inspect.getfile(dc)),
        "operations": _sha(inspect.getfile(dop)),
    }
    prov = {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "module_files": {
            "DockQ.py": str(inspect.getfile(dq)),
            "parsers.py": str(inspect.getfile(dp)),
            "constants.py": str(inspect.getfile(dc)),
            "operations": str(inspect.getfile(dop)),
        },
        "module_shas": mod_shas,
    }
    if req.get("check_modules_only"):
        print(json.dumps({"provenance": prov, "check_modules_only": True}))
        return

    nat_cif = req["native_cif"]
    results = {}
    max_nat_fp32_err = 0.0
    max_nat_vs_fp64_err = 0.0
    max_pred_fp32_err = 0.0
    max_pred_vs_fp64_err = 0.0
    n_dockq_calls = 0
    n_pred_atoms_verified = 0
    nat_checked_once = False

    for item in req["pred_items"]:
        tag = item["tag"]
        pred_cif = item["pred_cif"]
        exp_intersections = item["expected_intersections"]
        item_out = {"maps": {}}
        pred_checked_once = False
        for map_name, cm in item["chain_maps"].items():
            _clear_all_dockq_caches()
            nat_model = dq.load_PDB(nat_cif)
            pred_model = dq.load_PDB(pred_cif)
            if not nat_checked_once:
                e32, e64, _ = _chain_fp32_coords_check(nat_model, nat_cif)
                max_nat_fp32_err = max(max_nat_fp32_err, e32)
                max_nat_vs_fp64_err = max(max_nat_vs_fp64_err, e64)
                nat_checked_once = True
            if not pred_checked_once:
                e32, e64, nc = _chain_fp32_coords_check(pred_model, pred_cif)
                max_pred_fp32_err = max(max_pred_fp32_err, e32)
                max_pred_vs_fp64_err = max(max_pred_vs_fp64_err, e64)
                n_pred_atoms_verified += nc
                pred_checked_once = True

            for nat_cid, pred_cid in cm.items():
                nat_ch = nat_model[nat_cid]
                pred_ch = pred_model[pred_cid]
                aln = dq.align_chains(pred_ch, nat_ch, use_numbering=True)
                fmt = tuple(dq.format_alignment(aln).values())
                as_ch, ar_ch = dq.get_aligned_residues(pred_ch, nat_ch, fmt)
                got_pairs = [(int(rm.id[1]), rm.resname.strip(), int(rn.id[1]), rn.resname.strip()) for rm, rn in zip(as_ch, ar_ch)]
                exp_list = exp_intersections[f"{nat_cid}->{pred_cid}"]
                if len(exp_list) == 0:
                    raise ValueError(f"Empty expected intersection for {tag} {map_name} {nat_cid}->{pred_cid}")
                if len(got_pairs) != len(exp_list):
                    raise ValueError(f"Alignment length mismatch for {tag} {map_name} {nat_cid}->{pred_cid}: got {len(got_pairs)} vs exp {len(exp_list)}")
                for (mn, mname, nn, nname), (en, ename) in zip(got_pairs, exp_list):
                    if not (mn == nn == int(en) and mname == nname == str(ename)):
                        raise ValueError(f"Residue shift/mismatch in {tag} {map_name} {nat_cid}->{pred_cid}: got ({mn},{mname},{nn},{nname}) vs exp ({en},{ename})")

            res_map, total_dq = dq.run_on_all_native_interfaces(
                pred_model, nat_model, chain_map=cm, no_align=True, capri_peptide=False
            )
            n_dockq_calls += 1
            ifaces_clean = {}
            for ik, vals in sorted(res_map.items()):
                c1, c2 = ik[0], ik[1]
                cov_info = _compute_iface_coverage_and_bb(
                    nat_model[c1], nat_model[c2], pred_model[cm[c1]], pred_model[cm[c2]]
                )
                ifaces_clean[ik] = {
                    "DockQ": float(vals["DockQ"]),
                    "fnat": float(vals["fnat"]),
                    "fnonnat": float(vals["fnonnat"]),
                    "iRMSD": float(vals["iRMSD"]),
                    "LRMSD": float(vals["LRMSD"]),
                    "F1": float(vals["F1"]),
                    "clashes": int(vals["clashes"]),
                    "nat_correct": int(vals["nat_correct"]),
                    "nat_total": int(vals["nat_total"]),
                    "nonnat_count": int(vals["nonnat_count"]),
                    "model_total": int(vals["model_total"]),
                    "len1": int(vals["len1"]),
                    "len2": int(vals["len2"]),
                    "class1": str(vals["class1"]),
                    "class2": str(vals["class2"]),
                    "chain1_pred": str(vals["chain1"]),
                    "chain2_pred": str(vals["chain2"]),
                    **cov_info,
                }
            item_out["maps"][map_name] = {
                "chain_map": dict(cm),
                "total_dockq": float(total_dq),
                "interfaces": ifaces_clean,
            }
        results[tag] = item_out

    print(json.dumps({
        "provenance": prov,
        "n_dockq_calls": n_dockq_calls,
        "fp32_readback_audit": {
            "max_nat_fp32_round_err_A": max_nat_fp32_err,
            "max_nat_vs_fp64_err_A": max_nat_vs_fp64_err,
            "max_pred_fp32_round_err_A": max_pred_fp32_err,
            "max_pred_vs_fp64_err_A": max_pred_vs_fp64_err,
            "n_pred_atoms_verified_across_all_slots": n_pred_atoms_verified,
        },
        "results": results,
    }))

if __name__ == "__main__":
    main()
'''
DOCKQ213_WORKER_SOURCE_BYTES = DOCKQ213_WORKER_SOURCE.encode("utf-8")
DOCKQ213_WORKER_SOURCE_SHA256 = sha256_bytes(DOCKQ213_WORKER_SOURCE_BYTES)
# Independently pinned literal checked by parent BEFORE spawning worker (§148.2)!
PINNED_DOCKQ213_WORKER_SOURCE_SHA256 = "9bab551ceacd5d168290e6553376b464ae7c6f7fa74cd39bcd8718aae8d7801f"


def _invoke_dockq_worker_raw(payload: Mapping[str, Any], *, verify_expected_shas: bool = True) -> Dict[str, Any]:
    _reject_optimized_mode()
    _require(DOCKQ_PY.exists(), f"Missing DockQ 2.1.3 interpreter: {DOCKQ_PY}")
    src_sha = sha256_bytes(DOCKQ213_WORKER_SOURCE.encode("utf-8"))
    _require(src_sha == DOCKQ213_WORKER_SOURCE_SHA256 == PINNED_DOCKQ213_WORKER_SOURCE_SHA256,
             f"Worker source SHA {src_sha} != pinned {PINNED_DOCKQ213_WORKER_SOURCE_SHA256}")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONHASHSEED"] = "0"
    proc = subprocess.run(
        [str(DOCKQ_PY), "-c", DOCKQ213_WORKER_SOURCE],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"DockQ 2.1.3 worker failed (rc={proc.returncode}):\nSTDOUT:{proc.stdout[-800:]}\nSTDERR:{proc.stderr[-1500:]}")
    out = json.loads(proc.stdout)
    prov = out["provenance"]
    prov["worker_source_sha256"] = src_sha  # Computed directly by parent on actual -c bytes!
    if verify_expected_shas:
        for k, exp_sha in EXPECTED_DOCKQ213_SHAS.items():
            got = prov["module_shas"].get(k)
            _require(got == exp_sha, f"DockQ 2.1.3 module SHA mismatch for {k}: {got} != {exp_sha}")
    return out


def preflight_verify_dockq213_modules(*, verify_expected_shas: bool = True) -> Dict[str, Any]:
    """Pre-flight DockQ 2.1.3 module SHA verification strictly BEFORE opening any reference CIF (§148.2)."""
    out = _invoke_dockq_worker_raw({"check_modules_only": True}, verify_expected_shas=verify_expected_shas)
    return out["provenance"]


def run_dockq213_worker_batch(
    native_cif: Path,
    pred_items: List[Dict[str, Any]],
    *,
    verify_expected_shas: bool = True,
) -> Dict[str, Any]:
    out = _invoke_dockq_worker_raw(
        {"check_modules_only": False, "native_cif": str(native_cif), "pred_items": pred_items},
        verify_expected_shas=verify_expected_shas,
    )
    fp32_aud = out["fp32_readback_audit"]
    _require(fp32_aud["max_nat_fp32_round_err_A"] <= 1e-5, f"Native FP32 rounding err too large: {fp32_aud}")
    _require(fp32_aud["max_pred_fp32_round_err_A"] <= 1e-5, f"Pred FP32 rounding err too large: {fp32_aud}")
    return out


# ---------------------------------------------------------------------------
# Deterministic mmCIF Cleaning, Raw Token Preservation & Reversible Serialization
# ---------------------------------------------------------------------------

def _cif_raw_col(block: Any, tag: str) -> List[str]:
    """Return raw CIF tokens WITHOUT losing bare '.' and '?' (fixing gemmi as_string bug §148.4!)."""
    col = block.find_values(tag)
    if not col:
        return []
    return [str(v) for v in col]


def _cif_unquote_nonmissing(raw_tok: str) -> str:
    """Preserve bare '.' and '?' verbatim; unquote quoted CIF tokens (e.g. \"C1'\")."""
    if raw_tok in (".", "?"):
        return raw_tok
    return gemmi.cif.as_string(raw_tok)


def _altloc_rank(raw_alt: str) -> Tuple[int, str]:
    """Exact Pre-Lock v2 §3.2 priority: '.' / '?' (rank 0) > 'A' (rank 1) > other altloc lex order."""
    if raw_alt in (".", "?"):
        return (0, "")
    if raw_alt == "A":
        return (1, "A")
    return (2, raw_alt)


def parse_native_ba1_cif(
    cif_path: Path,
    input_sequences: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Parse native BA1 mmCIF with:
      1. Full polymer inventory FIRST (`_pdbx_poly_seq_scheme` if present else explicit 1..L default),
      2. Raw `.` / `?` token preservation for altloc/seq_id (fixing gemmi.cif.as_string('.') == ''!),
      3. Non-canonical polymer HETATM logged & excluded without shifting label_seq_id; canonical
         polymer HETATM explicitly logged, normalized to ATOM, and audited vs Card #2B ATOM-only filter,
      4. Separate CA / C3' / C1' vs full heavy-atom residue maps, and case-sensitive reversible aliases.
    """
    _require(cif_path.exists(), f"Native CIF not found: {cif_path}")
    doc = gemmi.cif.read(str(cif_path))
    block = doc.sole_block()

    # 1. Polymer inventory BEFORE filtering _atom_site
    ep_eids = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_entity_poly.entity_id")]
    ep_seqs = [_cif_unquote_nonmissing(v).replace("\n", "").replace(" ", "").upper() for v in _cif_raw_col(block, "_entity_poly.pdbx_seq_one_letter_code_can")]
    _require(len(ep_eids) == len(ep_seqs) and len(ep_eids) > 0, f"{cif_path.name}: missing _entity_poly")

    cif_eid_to_inp: Dict[str, int] = {}
    for eid, cseq in zip(ep_eids, ep_seqs):
        matched = [i for i, inp in enumerate(input_sequences) if str(inp["sequence"]).upper() == cseq]
        _require(len(matched) == 1, f"{cif_path.name}: CIF entity {eid} (len={len(cseq)}) matched {matched}")
        cif_eid_to_inp[eid] = matched[0]
    _require(len(cif_eid_to_inp) == len(input_sequences), f"{cif_path.name}: entity count mismatch")

    # Full polymer scheme inventory (`_pdbx_poly_seq_scheme` verified against entity 1..L when present!)
    scheme_asym = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_pdbx_poly_seq_scheme.asym_id")]
    scheme_eid = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_pdbx_poly_seq_scheme.entity_id")]
    scheme_seq = _cif_raw_col(block, "_pdbx_poly_seq_scheme.seq_id")
    scheme_mon = [_cif_unquote_nonmissing(v).upper() for v in _cif_raw_col(block, "_pdbx_poly_seq_scheme.mon_id")]
    polymer_inventory_by_asym: Dict[str, Dict[str, Any]] = {}
    if scheme_asym and len(scheme_asym) == len(scheme_seq) == len(scheme_mon):
        polymer_inventory_source = "pdbx_poly_seq_scheme"
        per_a: Dict[str, List[Tuple[int, str, Optional[str]]]] = {}
        for i in range(len(scheme_asym)):
            a = scheme_asym[i]
            e = scheme_eid[i] if len(scheme_eid) == len(scheme_asym) else None
            if e is not None and e not in cif_eid_to_inp:
                continue
            per_a.setdefault(a, []).append((int(scheme_seq[i]), scheme_mon[i], e))
        for a, rows in sorted(per_a.items()):
            rows.sort(key=lambda x: x[0])
            seq_nums = [r[0] for r in rows]
            eid_a = rows[0][2]
            exp_len = int(input_sequences[cif_eid_to_inp[eid_a]]["length"]) if (eid_a in cif_eid_to_inp) else len(rows)
            _require(seq_nums == list(range(1, exp_len + 1)), f"{cif_path.name}: _pdbx_poly_seq_scheme seq_id gap/mismatch on {a}: len={len(seq_nums)} vs {exp_len}")
            polymer_inventory_by_asym[a] = {"n_residues": len(rows), "entity_id": eid_a}
    else:
        polymer_inventory_source = "entity_poly_default_1_to_L"

    # 2. Read raw _atom_site columns (preserving bare '.' and '?'!)
    groups = [_cif_unquote_nonmissing(v).upper() for v in _cif_raw_col(block, "_atom_site.group_PDB")]
    models = _cif_raw_col(block, "_atom_site.pdbx_PDB_model_num")
    eids = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_atom_site.label_entity_id")]
    asyms = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_atom_site.label_asym_id")]
    auth_asyms = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_atom_site.auth_asym_id")]
    seq_ids_raw = _cif_raw_col(block, "_atom_site.label_seq_id")
    comp_ids = [_cif_unquote_nonmissing(v).upper() for v in _cif_raw_col(block, "_atom_site.label_comp_id")]
    atom_ids = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(block, "_atom_site.label_atom_id")]
    elems = [_cif_unquote_nonmissing(v).upper() for v in _cif_raw_col(block, "_atom_site.type_symbol")]
    alt_ids_raw = _cif_raw_col(block, "_atom_site.label_alt_id")
    xs = _cif_raw_col(block, "_atom_site.Cartn_x")
    ys = _cif_raw_col(block, "_atom_site.Cartn_y")
    zs = _cif_raw_col(block, "_atom_site.Cartn_z")

    n_rows = len(groups)
    _require(n_rows > 0, f"{cif_path.name}: empty _atom_site")
    if not models:
        models = ["1"] * n_rows
    if not auth_asyms:
        auth_asyms = list(asyms)
    if not alt_ids_raw:
        alt_ids_raw = ["."] * n_rows

    entity_asyms_set: Dict[int, Set[str]] = {i: set() for i in range(len(input_sequences))}
    asym_to_auth: Dict[str, str] = {}
    selected_atom: Dict[Tuple[int, str, int, str], Dict[str, Any]] = {}
    modified_hetatm_by_res: Dict[Tuple[int, str, int, str], List[str]] = {}
    canonical_hetatm_normalized: Dict[Tuple[int, str, int, str], List[str]] = {}
    n_h_stripped = 0
    n_nonpoly_stripped = 0
    n_altloc_dropped = 0
    n_dup_atom_conflicts = 0
    card2b_kept_atom_keys: Set[Tuple[int, str, int, str]] = set()
    res_comp_seen: Dict[Tuple[int, str, int], str] = {}

    for idx in range(n_rows):
        if models[idx] != "1":
            continue
        el = elems[idx]
        if el in ("H", "D"):
            n_h_stripped += 1
            continue
        eid = eids[idx]
        if eid not in cif_eid_to_inp:
            n_nonpoly_stripped += 1
            continue
        sid_raw = seq_ids_raw[idx]
        if sid_raw in (".", "?"):
            n_nonpoly_stripped += 1
            continue
        inp_idx = cif_eid_to_inp[eid]
        etype = str(input_sequences[inp_idx]["entity_type"])
        asym = asyms[idx]
        aasym = auth_asyms[idx]
        res1 = int(sid_raw)
        comp = comp_ids[idx]
        aname = atom_ids[idx]
        alt_raw = _cif_unquote_nonmissing(alt_ids_raw[idx])  # '.' and '?' stay '.' and '?'!
        grp = groups[idx]

        entity_asyms_set[inp_idx].add(asym)
        if asym in asym_to_auth:
            _require(asym_to_auth[asym] == aasym, f"Inconsistent auth_asym_id for {asym}: {asym_to_auth[asym]} vs {aasym}")
        else:
            asym_to_auth[asym] = aasym

        seq_str = str(input_sequences[inp_idx]["sequence"]).upper()
        _require(1 <= res1 <= len(seq_str), f"{cif_path.name}: label_seq_id {res1} out of range [1,{len(seq_str)}]")

        is_can_name = (comp in CANONICAL_PROT_3) if etype == "proteinChain" else (comp in CANONICAL_RNA_3)
        if grp != "ATOM":
            if not is_can_name:
                modified_hetatm_by_res.setdefault((inp_idx, asym, res1, comp), []).append(aname)
                continue
            # Canonical-name polymer HETATM: explicitly log, verify canonical sequence, and normalize to ATOM (§146.2/§148.4)!
            canonical_hetatm_normalized.setdefault((inp_idx, asym, res1, comp), []).append(aname)

        # Canonical sequence match check (fail closed on mismatch!)
        if etype == "proteinChain":
            _require(comp in AA3_TO_1, f"{cif_path.name}: non-canonical ATOM comp {comp} at {asym}:{res1}")
            _require(AA3_TO_1[comp] == seq_str[res1 - 1], f"{cif_path.name}: sequence mismatch at {asym}:{res1}: CIF={comp}({AA3_TO_1[comp]}) vs seq={seq_str[res1-1]}")
        else:
            _require(comp in RNA3_TO_1, f"{cif_path.name}: non-canonical RNA ATOM comp {comp} at {asym}:{res1}")
            _require(RNA3_TO_1[comp] == seq_str[res1 - 1], f"{cif_path.name}: RNA sequence mismatch at {asym}:{res1}: CIF={comp}({RNA3_TO_1[comp]}) vs seq={seq_str[res1-1]}")

        rkey = (inp_idx, asym, res1)
        if rkey in res_comp_seen:
            _require(res_comp_seen[rkey] == comp, f"Conflicting comp_id at {rkey}: {res_comp_seen[rkey]} vs {comp}")
        else:
            res_comp_seen[rkey] = comp

        xyz = [float(xs[idx]), float(ys[idx]), float(zs[idx])]
        _require(all(math.isfinite(v) for v in xyz), f"Non-finite native coord at {asym}:{res1}:{aname}")

        akey = (inp_idx, asym, res1, aname)
        # Card #2B build_stage1_packets.py L97 filter: strict grp=="ATOM" and alt in {'.','?','A'}
        if grp == "ATOM" and alt_raw in (".", "?", "A"):
            card2b_kept_atom_keys.add(akey)

        rk = _altloc_rank(alt_raw)
        if akey not in selected_atom:
            selected_atom[akey] = {
                "rank": rk, "alt": alt_raw, "comp": comp, "elem": el, "xyz": xyz, "order": idx, "orig_grp": grp,
            }
        else:
            prev = selected_atom[akey]
            if rk < prev["rank"]:
                n_altloc_dropped += 1
                selected_atom[akey] = {
                    "rank": rk, "alt": alt_raw, "comp": comp, "elem": el, "xyz": xyz, "order": idx, "orig_grp": grp,
                }
            elif rk == prev["rank"]:
                n_dup_atom_conflicts += 1
            else:
                n_altloc_dropped += 1

    entity_asyms: Dict[int, List[str]] = {}
    for inp_idx, inp in enumerate(input_sequences):
        al = sorted(entity_asyms_set[inp_idx])
        _require(len(al) == int(inp["count"]), f"{cif_path.name}: entity {inp_idx} found {len(al)} copies ({al}) vs expected {inp['count']}")
        entity_asyms[inp_idx] = al
        if polymer_inventory_source == "entity_poly_default_1_to_L":
            for a in al:
                polymer_inventory_by_asym[a] = {"n_residues": int(inp["length"]), "entity_id": str(inp_idx + 1)}

    prot_ents = [i for i, s in enumerate(input_sequences) if s["entity_type"] == "proteinChain"]
    rna_ents = [i for i, s in enumerate(input_sequences) if s["entity_type"] == "rnaSequence"]
    _require(prot_ents == [0] and rna_ents == [1] and len(entity_asyms[0]) == 2 and len(entity_asyms[1]) == 1,
             f"Expected 2 protein copies (ent 0) + 1 RNA (ent 1), got {entity_asyms}")

    n_p1, n_p2 = entity_asyms[0][0], entity_asyms[0][1]
    n_r = entity_asyms[1][0]
    alias_to_label = {"X": n_p1, "Y": n_p2, "Z": n_r}
    label_to_alias = {v: k for k, v in alias_to_label.items()}
    _require(len(set(alias_to_label.values())) == 3, "Duplicate native label_asym_id")
    _require(len({asym_to_auth[a] for a in alias_to_label.values()}) == 3, "Ambiguous native auth_asym_id")

    ca_coords: Dict[str, Dict[int, np.ndarray]] = {n_p1: {}, n_p2: {}}
    c3p_coords: Dict[str, Dict[int, np.ndarray]] = {n_r: {}}
    c1p_coords: Dict[str, Dict[int, np.ndarray]] = {n_r: {}}
    heavy_by_chain_res: Dict[str, Dict[int, List[np.ndarray]]] = {n_p1: {}, n_p2: {}, n_r: {}}
    resname_by_chain_res: Dict[str, Dict[int, str]] = {n_p1: {}, n_p2: {}, n_r: {}}
    clean_atoms_by_alias: Dict[str, List[Dict[str, Any]]] = {"X": [], "Y": [], "Z": []}

    for (inp_idx, asym, res1, aname), rec in sorted(selected_atom.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[1]["order"])):
        xyz_np = np.asarray(rec["xyz"], dtype=np.float64)
        heavy_by_chain_res[asym].setdefault(res1, []).append(xyz_np)
        resname_by_chain_res[asym][res1] = rec["comp"]
        if inp_idx == 0 and aname == "CA":
            ca_coords[asym][res1] = xyz_np
        elif inp_idx == 1:
            if aname == "C3'":
                c3p_coords[asym][res1] = xyz_np
            elif aname == "C1'":
                c1p_coords[asym][res1] = xyz_np
        alias = label_to_alias[asym]
        clean_atoms_by_alias[alias].append({
            "entity_id": inp_idx + 1, "alias": alias, "res_1b": res1,
            "comp": rec["comp"], "atom_name": aname, "elem": rec["elem"], "xyz": rec["xyz"],
        })

    # Standalone FP64 <= 5.0 A native PR contacts (case-sensitive native label_asym_id keys!)
    native_pr_contacts_fp64: Dict[str, List[List[int]]] = {}
    native_pr_ifaces_meta: Dict[str, Dict[str, Any]] = {}
    for pa in (n_p1, n_p2):
        ik = f"{pa}:{n_r}"
        alias_ik = f"{label_to_alias[pa]}{label_to_alias[n_r]}"
        p_pts, p_res = [], []
        for r1, pts in sorted(heavy_by_chain_res[pa].items()):
            for pt in pts:
                p_pts.append(pt); p_res.append(r1)
        r_pts, r_res = [], []
        for r1, pts in sorted(heavy_by_chain_res[n_r].items()):
            for pt in pts:
                r_pts.append(pt); r_res.append(r1)
        pairs_set: Set[Tuple[int, int]] = set()
        if p_pts and r_pts:
            tp = cKDTree(np.asarray(p_pts, dtype=np.float64))
            tr = cKDTree(np.asarray(r_pts, dtype=np.float64))
            for li, rlist in enumerate(tp.query_ball_tree(tr, r=5.0)):
                pr1 = p_res[li]
                for lj in rlist:
                    pairs_set.add((pr1, r_res[lj]))
        native_pr_contacts_fp64[ik] = [[int(a), int(b)] for a, b in sorted(pairs_set)]
        native_pr_ifaces_meta[ik] = {
            "prot_label_asym": pa, "prot_auth_asym": asym_to_auth[pa], "prot_alias": label_to_alias[pa],
            "rna_label_asym": n_r, "rna_auth_asym": asym_to_auth[n_r], "rna_alias": label_to_alias[n_r],
            "dockq_alias_iface_key": alias_ik, "fp64_le_5p0_contact_count": len(pairs_set),
        }

    only_ours = len(set(selected_atom.keys()) - card2b_kept_atom_keys)
    only_c2b = len(card2b_kept_atom_keys - set(selected_atom.keys()))

    return {
        "cif_path": str(cif_path),
        "cif_sha256": sha256_file(cif_path),
        "entity_asyms": entity_asyms,
        "alias_to_label": alias_to_label,
        "label_to_alias": label_to_alias,
        "asym_to_auth": asym_to_auth,
        "ca_coords": ca_coords,
        "c3p_coords": c3p_coords,
        "c1p_coords": c1p_coords,
        "heavy_by_chain_res": heavy_by_chain_res,
        "resname_by_chain_res": resname_by_chain_res,
        "clean_atoms_by_alias": clean_atoms_by_alias,
        "native_pr_contacts_fp64": native_pr_contacts_fp64,
        "native_pr_ifaces_meta": native_pr_ifaces_meta,
        "native_structure_audit": {
            "polymer_inventory_source": polymer_inventory_source,
            "polymer_inventory_by_asym": polymer_inventory_by_asym,
            "n_h_stripped": n_h_stripped,
            "n_nonpoly_stripped": n_nonpoly_stripped,
            "n_altloc_dropped": n_altloc_dropped,
            "n_duplicate_atom_conflicts": n_dup_atom_conflicts,
            "modified_polymer_residues": [
                {"entity_idx": k[0], "label_asym_id": k[1], "label_seq_id": k[2], "comp_id": k[3], "atoms": sorted(set(v))}
                for k, v in sorted(modified_hetatm_by_res.items())
            ],
            "canonical_polymer_hetatm_normalized_to_atom": [
                {"entity_idx": k[0], "label_asym_id": k[1], "label_seq_id": k[2], "comp_id": k[3], "atoms": sorted(set(v))}
                for k, v in sorted(canonical_hetatm_normalized.items())
            ],
            "filter_diff_vs_card2b_build_L97": {"only_stage1c": only_ours, "only_card2b": only_c2b},
            "resolved_counts": {
                "prot_p1_CA": len(ca_coords[n_p1]), "prot_p1_heavy_res": len(heavy_by_chain_res[n_p1]),
                "prot_p2_CA": len(ca_coords[n_p2]), "prot_p2_heavy_res": len(heavy_by_chain_res[n_p2]),
                "rna_C3p": len(c3p_coords[n_r]), "rna_C1p": len(c1p_coords[n_r]), "rna_heavy_res": len(heavy_by_chain_res[n_r]),
            },
        },
    }


def _quote_cif_atom(name: str) -> str:
    return f'"{name}"' if "'" in name else name


def write_clean_cif_and_verify_fp64(
    atoms_by_alias: Mapping[str, Sequence[Mapping[str, Any]]],
    dst_cif: Path,
    *,
    entry_id: str = "CLEAN",
    tol_fp64_A: float = 1e-5,
) -> Dict[str, Dict[str, List[float]]]:
    """Write deterministic gap-preserving clean mmCIF with auth_asym_id=label_asym_id=alias,
    auth_seq_id=label_seq_id, ins_code=?, %.6f coords, and verify FP64 text readback.
    """
    lines = [
        f"data_{entry_id}", "#", "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol",
        "_atom_site.label_atom_id", "_atom_site.label_alt_id", "_atom_site.label_comp_id",
        "_atom_site.label_asym_id", "_atom_site.label_entity_id", "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code", "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
        "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id", "_atom_site.pdbx_PDB_model_num",
    ]
    serial = 0
    expected_coords: Dict[str, Dict[str, List[float]]] = {}
    for alias in sorted(atoms_by_alias.keys()):
        cmap: Dict[str, List[float]] = {}
        for at in atoms_by_alias[alias]:
            serial += 1
            x, y, z = float(at["xyz"][0]), float(at["xyz"][1]), float(at["xyz"][2])
            _require(math.isfinite(x) and math.isfinite(y) and math.isfinite(z), f"Non-finite coord on write {alias}:{at}")
            r1 = int(at["res_1b"])
            aname = str(at["atom_name"])
            qa = _quote_cif_atom(aname)
            comp = str(at["comp"])
            el = str(at["elem"]).upper()
            eid = int(at["entity_id"])
            lines.append(
                f"ATOM {serial} {el} {qa} . {comp} {alias} {eid} {r1} ? "
                f"{x:.6f} {y:.6f} {z:.6f} 1.00 20.00 {r1} {comp} {alias} {qa} 1"
            )
            key = f"{r1}:{aname}"
            _require(key not in cmap, f"Duplicate atom key during clean CIF write: {alias}:{key}")
            cmap[key] = [float(f"{x:.6f}"), float(f"{y:.6f}"), float(f"{z:.6f}")]
        expected_coords[alias] = cmap

    dst_cif.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Immediate FP64 text readback check via gemmi.cif
    doc = gemmi.cif.read(str(dst_cif))
    blk = doc.sole_block()
    rb_asym = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(blk, "_atom_site.label_asym_id")]
    rb_aasym = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(blk, "_atom_site.auth_asym_id")]
    rb_seq = _cif_raw_col(blk, "_atom_site.label_seq_id")
    rb_aseq = _cif_raw_col(blk, "_atom_site.auth_seq_id")
    rb_aname = [_cif_unquote_nonmissing(v) for v in _cif_raw_col(blk, "_atom_site.label_atom_id")]
    rb_x = _cif_raw_col(blk, "_atom_site.Cartn_x")
    rb_y = _cif_raw_col(blk, "_atom_site.Cartn_y")
    rb_z = _cif_raw_col(blk, "_atom_site.Cartn_z")
    _require(len(rb_asym) == serial, f"CIF readback count mismatch: {len(rb_asym)} != {serial}")
    seen_rb: Dict[str, Set[str]] = {}
    max_err = 0.0
    for i in range(serial):
        a = rb_asym[i]
        _require(a == rb_aasym[i] and rb_seq[i] == rb_aseq[i], f"CIF readback auth!=label at row {i}")
        key = f"{int(rb_seq[i])}:{rb_aname[i]}"
        _require(a in expected_coords and key in expected_coords[a], f"CIF readback unexpected key {a}:{key}")
        seen_rb.setdefault(a, set()).add(key)
        ex, ey, ez = expected_coords[a][key]
        err = max(abs(float(rb_x[i]) - ex), abs(float(rb_y[i]) - ey), abs(float(rb_z[i]) - ez))
        if err > max_err:
            max_err = err
    _require(max_err <= tol_fp64_A, f"CIF FP64 readback error {max_err} > {tol_fp64_A}")
    for a, cmap in expected_coords.items():
        _require(seen_rb.get(a, set()) == set(cmap.keys()), f"CIF readback key set mismatch on chain {a}")
    return expected_coords


def build_pred_atoms_by_alias(
    coords_valid_fp64: np.ndarray,
    topo: Mapping[str, Any],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[int, List[np.ndarray]]], Dict[str, Dict[int, np.ndarray]], Dict[str, Dict[int, np.ndarray]], Dict[str, Dict[int, np.ndarray]], Dict[str, Dict[int, str]]]:
    atoms = topo["atoms"]
    n_valid = int(topo["dimensions"]["n_valid_atoms"])
    _require(coords_valid_fp64.shape == (n_valid, 3), f"Bad valid coords shape {coords_valid_fp64.shape} != ({n_valid}, 3)")
    _require(np.isfinite(coords_valid_fp64).all(), "Non-finite predicted valid coordinates")
    asym_to_cid = {0: "A", 1: "B", 2: "C"}
    atoms_by_alias: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": [], "C": []}
    heavy_by_cid: Dict[str, Dict[int, List[np.ndarray]]] = {"A": {}, "B": {}, "C": {}}
    ca_by_cid: Dict[str, Dict[int, np.ndarray]] = {"A": {}, "B": {}}
    c3p_by_cid: Dict[str, Dict[int, np.ndarray]] = {"C": {}}
    c1p_by_cid: Dict[str, Dict[int, np.ndarray]] = {"C": {}}
    resname_by_cid: Dict[str, Dict[int, str]] = {"A": {}, "B": {}, "C": {}}

    for ai, rec in enumerate(atoms):
        ez = int(rec["elem_z"])
        _require(ez > 1, f"Hydrogen atom found in heavy topology at idx {ai}")
        asym = int(rec["asym_id"])
        _require(asym in asym_to_cid, f"Unexpected pred asym_id {asym}")
        cid = asym_to_cid[asym]
        r1 = int(rec["res_idx_0b"]) + 1
        aname = str(rec["name"])
        comp = str(rec["res_name"]).upper()
        el = Z_TO_ELEM.get(ez, "C")
        pt = coords_valid_fp64[ai]
        atoms_by_alias[cid].append({
            "entity_id": int(rec["entity_id"]) + 1, "alias": cid, "res_1b": r1,
            "comp": comp, "atom_name": aname, "elem": el, "xyz": [float(pt[0]), float(pt[1]), float(pt[2])],
        })
        heavy_by_cid[cid].setdefault(r1, []).append(pt)
        resname_by_cid[cid][r1] = comp
        if cid in ("A", "B") and aname == "CA":
            ca_by_cid[cid][r1] = pt
        elif cid == "C":
            if aname == "C3'":
                c3p_by_cid[cid][r1] = pt
            elif aname == "C1'":
                c1p_by_cid[cid][r1] = pt
    return atoms_by_alias, heavy_by_cid, ca_by_cid, c3p_by_cid, c1p_by_cid, resname_by_cid


def extract_pred_pr_contacts_fp64(
    heavy_by_cid: Mapping[str, Mapping[int, Sequence[np.ndarray]]],
    prot_cid: str,
    rna_cid: str = "C",
    cutoff_A: float = 5.0,
) -> List[List[int]]:
    p_pts, p_res = [], []
    for r1, pts in sorted(heavy_by_cid[prot_cid].items()):
        for pt in pts:
            p_pts.append(pt); p_res.append(r1)
    r_pts, r_res = [], []
    for r1, pts in sorted(heavy_by_cid[rna_cid].items()):
        for pt in pts:
            r_pts.append(pt); r_res.append(r1)
    if not p_pts or not r_pts:
        return []
    tp = cKDTree(np.asarray(p_pts, dtype=np.float64))
    tr = cKDTree(np.asarray(r_pts, dtype=np.float64))
    out: Set[Tuple[int, int]] = set()
    for li, rlist in enumerate(tp.query_ball_tree(tr, r=cutoff_A)):
        pr1 = p_res[li]
        for lj in rlist:
            out.add((pr1, r_res[lj]))
    return [[int(a), int(b)] for a, b in sorted(out)]


# ---------------------------------------------------------------------------
# Global Homomer Bijection Selection (All 4 PR Metrics Finite + Strict PP Handling)
# ---------------------------------------------------------------------------

def _is_finite_number(v: Any) -> bool:
    return (v is not None) and (not isinstance(v, bool)) and isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v))


def _sanitize_dockq_map_result(
    map_res: Mapping[str, Any],
    map_name: str,
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Boundary sanitizer converting any non-finite DockQ score field (`NaN` / `±Inf`)
    to `None` with explicit `(map, iface, field, reason)` audit so `allow_nan=False`
    serialization and `D0` / `S_MAP_1` flow never abort on non-finite score output (§150.2).
    """
    audit: List[Dict[str, str]] = []
    out: Dict[str, Any] = {}
    if "chain_map" in map_res:
        out["chain_map"] = dict(map_res["chain_map"])
    td = map_res.get("total_dockq")
    if td is None:
        out["total_dockq"] = None
    elif _is_finite_number(td):
        out["total_dockq"] = float(td)
    else:
        out["total_dockq"] = None
        audit.append({
            "map": map_name, "iface": "__map_level__", "field": "total_dockq",
            "reason": "nonfinite_float_sanitized_to_null",
        })

    clean_ifaces: Dict[str, Dict[str, Any]] = {}
    for ik, iv in sorted(map_res.get("interfaces", {}).items()):
        civ: Dict[str, Any] = {}
        for fk, fv in iv.items():
            if isinstance(fv, (float, np.floating)):
                if math.isfinite(float(fv)):
                    civ[fk] = float(fv)
                else:
                    civ[fk] = None
                    audit.append({
                        "map": map_name, "iface": str(ik), "field": str(fk),
                        "reason": "nonfinite_float_sanitized_to_null",
                    })
            else:
                civ[fk] = fv
        clean_ifaces[str(ik)] = civ
    out["interfaces"] = clean_ifaces
    return out, audit


def _iface_all_4_finite(iface: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(iface, Mapping):
        return False
    for k in ("DockQ", "fnat", "iRMSD", "LRMSD"):
        if not _is_finite_number(iface.get(k)):
            return False
    return True


def _extract_map_metrics_summary(
    map_res: Mapping[str, Any],
    pr_alias_keys: Tuple[str, str],
    pp_alias_key: str,
) -> Dict[str, Any]:
    ifaces = map_res.get("interfaces", {})
    pr1_ok = _iface_all_4_finite(ifaces.get(pr_alias_keys[0]))
    pr2_ok = _iface_all_4_finite(ifaces.get(pr_alias_keys[1]))
    pp_ok = _iface_all_4_finite(ifaces.get(pp_alias_key))
    if pr1_ok and pr2_ok:
        i1, i2 = ifaces[pr_alias_keys[0]], ifaces[pr_alias_keys[1]]
        q_pr = 0.5 * (float(i1["DockQ"]) + float(i2["DockQ"]))
        fnat_pr = 0.5 * (float(i1["fnat"]) + float(i2["fnat"]))
        irms_pr = 0.5 * (float(i1["iRMSD"]) + float(i2["iRMSD"]))
        lrms_pr = 0.5 * (float(i1["LRMSD"]) + float(i2["LRMSD"]))
    else:
        q_pr = fnat_pr = irms_pr = lrms_pr = None
    # Strictly None when PP is absent or non-finite (NEVER call partial sum full_ba1_total_dockq! §148.6/§150.2)
    if pr1_ok and pr2_ok and pp_ok:
        tot_dq = float(ifaces[pr_alias_keys[0]]["DockQ"]) + float(ifaces[pr_alias_keys[1]]["DockQ"]) + float(ifaces[pp_alias_key]["DockQ"])
    else:
        tot_dq = None
    rt_raw = map_res.get("total_dockq")
    raw_tot = float(rt_raw) if _is_finite_number(rt_raw) else None
    return {
        "pr_complete": bool(pr1_ok and pr2_ok),
        "pp_present": bool(pp_ok),
        "pr_dockq_equal2": q_pr,
        "pr_fnat_equal2": fnat_pr,
        "pr_irmsd_equal2": irms_pr,
        "pr_lrmsd_equal2": lrms_pr,
        "full_ba1_total_dockq": tot_dq,
        "raw_total_dockq": raw_tot,
    }


def _choose_between_m0_m1(
    s0: Mapping[str, Any],
    s1: Mapping[str, Any],
    criteria: Sequence[Tuple[str, bool]],
    tol: float = TIE_TOL,
) -> Tuple[str, str]:
    for key, higher_better in criteria:
        v0, v1 = s0.get(key), s1.get(key)
        if v0 is None or v1 is None:
            continue
        diff = float(v0) - float(v1)
        if abs(diff) > tol:
            if (diff > 0) if higher_better else (diff < 0):
                return "M0", f"decided_by:{key}"
            return "M1", f"decided_by:{key}"
    return "M0", "lexicographic_tie_M0"


def select_global_homomer_bijection(
    m0_res: Mapping[str, Any],
    m1_res: Mapping[str, Any],
    pr_alias_keys: Tuple[str, str] = ("XZ", "YZ"),
    pp_alias_key: str = "XY",
    tol: float = TIE_TOL,
) -> Dict[str, Any]:
    s0 = _extract_map_metrics_summary(m0_res, pr_alias_keys, pp_alias_key)
    s1 = _extract_map_metrics_summary(m1_res, pr_alias_keys, pp_alias_key)

    if not (s0["pr_complete"] and s1["pr_complete"]):
        return {
            "primary_valid": False,
            "primary_invalid_reason": "missing_or_nonfinite_pr_interface_on_M0_or_M1",
            "primary_selected_map": None,
            "primary_tie_reason": None,
            "s_map_1_full_ba1_defined": False,
            "s_map_1_reason": "missing_pr_interface",
            "s_map_1_selected_map": None,
            "s_map_1_stock_strict_gt_map": None,
            "s_map_1_disagrees_with_primary": None,
            "M0_summary": s0,
            "M1_summary": s1,
        }

    prim_map, prim_reason = _choose_between_m0_m1(
        s0, s1,
        criteria=[
            ("pr_dockq_equal2", True),
            ("full_ba1_total_dockq", True),
            ("pr_fnat_equal2", True),
            ("pr_irmsd_equal2", False),
        ],
        tol=tol,
    )

    if s0["pp_present"] and s1["pp_present"]:
        s1_map, s1_reason = _choose_between_m0_m1(
            s0, s1,
            criteria=[
                ("full_ba1_total_dockq", True),
                ("pr_dockq_equal2", True),
                ("pr_fnat_equal2", True),
                ("pr_irmsd_equal2", False),
            ],
            tol=tol,
        )
        stock_gt_map = "M1" if float(s1["full_ba1_total_dockq"]) > float(s0["full_ba1_total_dockq"]) else "M0"
        s1_defined = True
        s1_disagree = (s1_map != prim_map)
    else:
        s1_defined = False
        s1_map = None
        s1_reason = "missing_pp_interface"
        stock_gt_map = None
        s1_disagree = None

    return {
        "primary_valid": True,
        "primary_invalid_reason": None,
        "primary_selected_map": prim_map,
        "primary_tie_reason": prim_reason,
        "s_map_1_full_ba1_defined": s1_defined,
        "s_map_1_reason": s1_reason,
        "s_map_1_selected_map": s1_map,
        "s_map_1_stock_strict_gt_map": stock_gt_map,
        "s_map_1_disagrees_with_primary": s1_disagree,
        "M0_summary": s0,
        "M1_summary": s1,
    }


# ---------------------------------------------------------------------------
# Internal RNA TM-score (Exact MM Tangent Weight (1+s/d0^2)^-2, 1e-14 Tol),
# lDDT, Contiguous Windows + Paired Same-Start Deltas, Chirality & Frame Decomp
# ---------------------------------------------------------------------------

def rna_tm_d0_param_set_h(L_norm: float) -> float:
    L = float(L_norm)
    _require(L > 0.0, f"L_norm must be > 0, got {L}")
    if L <= 11.0:
        return 0.3
    if L <= 15.0:
        return 0.4
    if L <= 19.0:
        return 0.5
    if L <= 23.0:
        return 0.6
    if L < 30.0:
        return 0.7
    return float(0.6 * math.sqrt(L - 0.5) - 2.5)


def weighted_kabsch_fit(
    P: np.ndarray,
    Q: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    allow_reflection: bool = False,
    min_sv2_tol: float = 1e-9,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    P64 = np.asarray(P, dtype=np.float64)
    Q64 = np.asarray(Q, dtype=np.float64)
    if P64.ndim != 2 or Q64.ndim != 2 or P64.shape != Q64.shape or P64.shape[1] != 3 or P64.shape[0] < 3:
        return None
    if weights is None:
        w = np.ones(P64.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (P64.shape[0],) or np.any(w < 0.0):
            return None
    wsum = float(w.sum())
    if not math.isfinite(wsum) or wsum <= 1e-15:
        return None
    wn = w / wsum
    mu_p = np.sum(wn[:, None] * P64, axis=0)
    mu_q = np.sum(wn[:, None] * Q64, axis=0)
    Pc = P64 - mu_p[None, :]
    Qc = Q64 - mu_q[None, :]
    sw = np.sqrt(wn)[:, None]
    sv_p = np.linalg.svd(Pc * sw, compute_uv=False)
    sv_q = np.linalg.svd(Qc * sw, compute_uv=False)
    if sv_p[1] <= min_sv2_tol or sv_q[1] <= min_sv2_tol:
        return None

    H = (Pc * wn[:, None]).T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = float(np.linalg.det(Vt.T @ U.T))
    D = np.eye(3, dtype=np.float64)
    if (not allow_reflection) and (d < 0.0):
        D[2, 2] = -1.0
    elif allow_reflection and (d > 0.0):
        D[2, 2] = -1.0
    R = Vt.T @ D @ U.T
    t = mu_q - (R @ mu_p)
    return R, t


def kabsch_rmsd_fp64(P: np.ndarray, Q: np.ndarray, *, allow_reflection: bool = False) -> Optional[float]:
    fit = weighted_kabsch_fit(P, Q, allow_reflection=allow_reflection)
    if fit is None:
        return None
    R, t = fit
    diff = (np.asarray(P, dtype=np.float64) @ R.T + t[None, :]) - np.asarray(Q, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def _eval_tm_objective(P: np.ndarray, Q: np.ndarray, R: np.ndarray, t: np.ndarray, d0: float, L_norm: float) -> Tuple[float, np.ndarray]:
    diff = (P @ R.T + t[None, :]) - Q
    s2 = np.sum(diff * diff, axis=-1)
    tm = float(np.sum(1.0 / (1.0 + s2 / (d0 * d0))) / float(L_norm))
    return tm, s2


def compute_rna_tm_score_fixed_corr(
    pred_pts: np.ndarray,
    nat_pts: np.ndarray,
    seq_ids: Sequence[int],
    L_norm: float,
    *,
    max_expand: int = 20,
    max_mm_iters: int = 50,
    mm_tol: float = 1e-12,
    tie_tol: float = TIE_TOL,
) -> Dict[str, Any]:
    P = np.asarray(pred_pts, dtype=np.float64)
    Q = np.asarray(nat_pts, dtype=np.float64)
    n = int(P.shape[0])
    if n < 4 or Q.shape != (n, 3):
        return {"defined": False, "reason": "n_aln_lt_4", "tm_score": None, "n_aln": n, "L_norm": float(L_norm), "d0_A": None}

    d0 = rna_tm_d0_param_set_h(L_norm)
    d0_search = min(8.0, max(4.5, d0))

    raw_lens = [n, n // 2, n // 4, n // 8, 12, 8, 4]
    frag_lens: List[int] = []
    for Lf in raw_lens:
        clamped = min(n, max(4, int(Lf)))
        if clamped not in frag_lens:
            frag_lens.append(clamped)

    best_tm = -1.0
    best_R: Optional[np.ndarray] = None
    best_t: Optional[np.ndarray] = None
    best_meta: Optional[Dict[str, Any]] = None
    n_valid_starts = 0
    n_skipped_collinear = 0

    for Lf in frag_lens:
        for start in range(0, n - Lf + 1):
            end = start + Lf
            fit0 = weighted_kabsch_fit(P[start:end], Q[start:end], allow_reflection=False)
            if fit0 is None:
                n_skipped_collinear += 1
                continue
            n_valid_starts += 1
            R, t = fit0
            tm, s2 = _eval_tm_objective(P, Q, R, t, d0, L_norm)

            d_cut = d0_search
            cand_fit = None
            for _ in range(max_expand + 1):
                inliers = np.nonzero(s2 <= (d_cut * d_cut))[0]
                if inliers.size >= 3:
                    cand_fit = weighted_kabsch_fit(P[inliers], Q[inliers], allow_reflection=False)
                    if cand_fit is not None:
                        break
                d_cut += 0.5
            if cand_fit is not None:
                tm_c, s2_c = _eval_tm_objective(P, Q, cand_fit[0], cand_fit[1], d0, L_norm)
                if tm_c > tm + STRICT_IMPROVE_TOL:
                    R, t, tm, s2 = cand_fit[0], cand_fit[1], tm_c, s2_c

            for _ in range(max_mm_iters):
                w = 1.0 / np.square(1.0 + s2 / (d0 * d0))
                fit_mm = weighted_kabsch_fit(P, Q, weights=w, allow_reflection=False)
                if fit_mm is None:
                    break
                tm_new, s2_new = _eval_tm_objective(P, Q, fit_mm[0], fit_mm[1], d0, L_norm)
                # Exact Pre-Lock v2 L154 monotonicity tolerance (1e-14)!
                _require(tm_new >= tm - MM_MONOTONICITY_TOL, f"MM tangent step decreased TM: {tm} -> {tm_new}")
                delta = tm_new - tm
                if delta > STRICT_IMPROVE_TOL:
                    R, t, tm, s2 = fit_mm[0], fit_mm[1], tm_new, s2_new
                if delta <= mm_tol:
                    break

            if best_R is None or (tm > best_tm + tie_tol):
                best_tm = tm
                best_R = R
                best_t = t
                span_gap = int(seq_ids[end - 1]) - int(seq_ids[start]) + 1 - Lf
                best_meta = {
                    "frag_len": int(Lf), "start_idx": int(start),
                    "start_label_seq": int(seq_ids[start]), "end_label_seq": int(seq_ids[end - 1]),
                    "internal_label_gap_span": int(span_gap),
                }

    if best_R is None:
        return {
            "defined": False, "reason": "no_valid_noncollinear_start", "tm_score": None,
            "n_aln": n, "L_norm": float(L_norm), "d0_A": d0,
            "n_valid_starts": n_valid_starts, "n_skipped_collinear": n_skipped_collinear,
        }

    return {
        "defined": True, "reason": None, "tm_score": float(best_tm),
        "n_aln": n, "L_norm": float(L_norm), "d0_A": d0, "d0_search_A": d0_search,
        "n_valid_starts": n_valid_starts, "n_skipped_collinear": n_skipped_collinear,
        "best_start_meta": best_meta,
    }


def compute_lddt_exact(
    pred_pts: np.ndarray,
    nat_pts: np.ndarray,
    cutoff_A: float = 15.0,
    thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> Dict[str, Any]:
    P = np.asarray(pred_pts, dtype=np.float64)
    Q = np.asarray(nat_pts, dtype=np.float64)
    n = int(P.shape[0])
    if n < 2 or Q.shape != (n, 3):
        return {"defined": False, "reason": "n_res_lt_2", "lddt": None, "pair_weighted_lddt": None, "n_res": n, "n_res_with_neighbors": 0, "n_ref_pairs": 0}
    d_ref = np.linalg.norm(Q[:, None, :] - Q[None, :, :], axis=-1)
    d_pred = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    iu, ju = np.triu_indices(n, k=1)
    dr, dp = d_ref[iu, ju], d_pred[iu, ju]
    valid = (dr > 1e-6) & (dr < cutoff_A)
    n_pairs = int(np.sum(valid))
    if n_pairs == 0:
        return {"defined": False, "reason": "empty_ref_pair_denominator", "lddt": None, "pair_weighted_lddt": None, "n_res": n, "n_res_with_neighbors": 0, "n_ref_pairs": 0}

    diff = np.abs(dp[valid] - dr[valid])
    pair_sc = np.zeros(n_pairs, dtype=np.float64)
    for thr in thresholds:
        pair_sc += (diff < thr).astype(np.float64)
    pair_sc /= float(len(thresholds))
    pair_weighted = float(np.mean(pair_sc))

    res_sum = np.zeros(n, dtype=np.float64)
    res_cnt = np.zeros(n, dtype=np.int64)
    vi, vj = iu[valid], ju[valid]
    np.add.at(res_sum, vi, pair_sc)
    np.add.at(res_cnt, vi, 1)
    np.add.at(res_sum, vj, pair_sc)
    np.add.at(res_cnt, vj, 1)
    has_nb = res_cnt > 0
    return {
        "defined": True, "reason": None, "lddt": float(np.mean(res_sum[has_nb] / res_cnt[has_nb])),
        "pair_weighted_lddt": pair_weighted, "n_res": n,
        "n_res_with_neighbors": int(np.sum(has_nb)), "n_ref_pairs": n_pairs,
    }


def compute_contiguous_label_windows(
    pred_by_seq: Mapping[int, np.ndarray],
    nat_by_seq: Mapping[int, np.ndarray],
    window_lens: Sequence[int] = (5, 9, 15, 25),
) -> Dict[str, Any]:
    common = sorted(set(pred_by_seq.keys()) & set(nat_by_seq.keys()))
    common_set = set(common)
    out: Dict[str, Any] = {}
    for L in window_lens:
        per_start: Dict[str, float] = {}
        n_skipped_collinear = 0
        if common:
            for s in common:
                if all((s + k) in common_set for k in range(L)):
                    P = np.asarray([pred_by_seq[s + k] for k in range(L)], dtype=np.float64)
                    Q = np.asarray([nat_by_seq[s + k] for k in range(L)], dtype=np.float64)
                    rm = kabsch_rmsd_fp64(P, Q, allow_reflection=False)
                    if rm is None:
                        n_skipped_collinear += 1
                    else:
                        per_start[str(s)] = float(rm)
        vals = list(per_start.values())
        if vals:
            out[f"L{L}"] = {
                "defined": True, "reason": None, "window_len": int(L),
                "n_windows": len(vals), "n_skipped_collinear": n_skipped_collinear,
                "median_A": float(np.median(vals)), "mean_A": float(np.mean(vals)), "max_A": float(np.max(vals)),
                "per_start_rmsd_A": per_start,
            }
        else:
            out[f"L{L}"] = {
                "defined": False, "reason": "no_complete_contiguous_label_window", "window_len": int(L),
                "n_windows": 0, "n_skipped_collinear": n_skipped_collinear,
                "median_A": None, "mean_A": None, "max_A": None, "per_start_rmsd_A": {},
            }
    return out


def compute_paired_same_start_window_deltas(
    arm_windows: Mapping[str, Mapping[str, Any]],
    ref_windows: Mapping[str, Mapping[str, Any]],
    window_lens: Sequence[int] = (5, 9, 15, 25),
) -> Dict[str, Any]:
    """Paired same-start per-window delta Δ(start) = RMSD_arm(start) - RMSD_ref(start)
    STRICTLY over identical window start label_seq_id keys present in both (§148.6 & v2 P165/P221)!
    """
    out: Dict[str, Any] = {}
    for L in window_lens:
        lk = f"L{L}"
        aw = arm_windows.get(lk, {}).get("per_start_rmsd_A", {})
        rw = ref_windows.get(lk, {}).get("per_start_rmsd_A", {})
        common_starts = sorted(set(aw.keys()) & set(rw.keys()), key=lambda s: int(s))
        if not common_starts:
            out[lk] = {
                "defined": False, "reason": "no_common_window_starts",
                "n_paired_windows": 0, "n_arm_only_starts": len(set(aw.keys()) - set(rw.keys())),
                "n_ref_only_starts": len(set(rw.keys()) - set(aw.keys())),
                "median_delta_A": None, "mean_delta_A": None, "n_closer_to_native": 0, "n_farther_from_native": 0,
            }
        else:
            deltas = [float(aw[st]) - float(rw[st]) for st in common_starts]
            out[lk] = {
                "defined": True, "reason": None,
                "n_paired_windows": len(common_starts),
                "n_arm_only_starts": len(set(aw.keys()) - set(rw.keys())),
                "n_ref_only_starts": len(set(rw.keys()) - set(aw.keys())),
                "paired_starts_label_seq": [int(st) for st in common_starts],
                "median_delta_A": float(np.median(deltas)),
                "mean_delta_A": float(np.mean(deltas)),
                "n_closer_to_native": sum(1 for d in deltas if d < -TIE_TOL),
                "n_farther_from_native": sum(1 for d in deltas if d > TIE_TOL),
            }
    return out


def compute_chirality_mirror_diag(pred_pts: np.ndarray, nat_pts: np.ndarray) -> Dict[str, Any]:
    P = np.asarray(pred_pts, dtype=np.float64)
    Q = np.asarray(nat_pts, dtype=np.float64)
    if P.shape[0] < 3 or Q.shape != P.shape:
        return {"defined": False, "reason": "n_pts_lt_3", "rmsd_det_pos1_A": None, "rmsd_det_neg1_A": None, "is_planar_ambiguous": None, "mirror_preferred": None}
    sv_p = np.linalg.svd(P - P.mean(axis=0, keepdims=True), compute_uv=False)
    sv_q = np.linalg.svd(Q - Q.mean(axis=0, keepdims=True), compute_uv=False)
    r_pos = kabsch_rmsd_fp64(P, Q, allow_reflection=False)
    r_neg = kabsch_rmsd_fp64(P, Q, allow_reflection=True)
    if r_pos is None or r_neg is None:
        return {"defined": False, "reason": "collinear_or_degenerate", "rmsd_det_pos1_A": None, "rmsd_det_neg1_A": None, "is_planar_ambiguous": True, "mirror_preferred": None}
    planar = bool(sv_p[2] <= 1e-6 or sv_q[2] <= 1e-6)
    mp = bool((not planar) and (r_neg + 0.5 < r_pos))
    return {
        "defined": True, "reason": None, "rmsd_det_pos1_A": float(r_pos), "rmsd_det_neg1_A": float(r_neg),
        "min_singular_val_pred": float(sv_p[2]), "min_singular_val_nat": float(sv_q[2]),
        "is_planar_ambiguous": planar, "mirror_preferred": mp,
    }


def compute_protein_frame_rna_decomp(
    prot_pred_pts: np.ndarray,
    prot_nat_pts: np.ndarray,
    rna_pred_pts: np.ndarray,
    rna_nat_pts: np.ndarray,
) -> Dict[str, Any]:
    fit_p = weighted_kabsch_fit(prot_pred_pts, prot_nat_pts, allow_reflection=False)
    if fit_p is None or rna_pred_pts.shape[0] < 3 or rna_pred_pts.shape != rna_nat_pts.shape:
        return {
            "defined": False, "reason": "insufficient_or_collinear_points",
            "rna_frame_rmsd_A": None, "rna_com_err_A": None,
            "rna_frame_centered_rmsd_A": None, "rna_internal_opt_rmsd_A": None,
            "pythagorean_residual_A2": None, "frame_ge_internal_opt": None,
        }
    Rp, tp = fit_p
    X_frame = np.asarray(rna_pred_pts, dtype=np.float64) @ Rp.T + tp[None, :]
    Y_nat = np.asarray(rna_nat_pts, dtype=np.float64)

    mu_x = X_frame.mean(axis=0)
    mu_y = Y_nat.mean(axis=0)
    com_err = float(np.linalg.norm(mu_x - mu_y))
    frame_rmsd = float(np.sqrt(np.mean(np.sum((X_frame - Y_nat) ** 2, axis=-1))))
    centered_rmsd = float(np.sqrt(np.mean(np.sum(((X_frame - mu_x[None, :]) - (Y_nat - mu_y[None, :])) ** 2, axis=-1))))
    internal_opt = kabsch_rmsd_fp64(rna_pred_pts, rna_nat_pts, allow_reflection=False)
    pyth_res = abs((frame_rmsd * frame_rmsd) - (com_err * com_err + centered_rmsd * centered_rmsd))
    _require(pyth_res <= 1e-8, f"Pythagorean frame identity failed: residual={pyth_res}")
    ge_int = None if internal_opt is None else bool(frame_rmsd >= internal_opt - 1e-8)
    if ge_int is not None:
        _require(ge_int, f"Frame RMSD {frame_rmsd} < internal optimal RMSD {internal_opt}")

    return {
        "defined": True, "reason": None,
        "n_rna_pts": int(Y_nat.shape[0]), "n_prot_pts": int(prot_nat_pts.shape[0]),
        "rna_frame_rmsd_A": frame_rmsd, "rna_com_err_A": com_err,
        "rna_frame_centered_rmsd_A": centered_rmsd, "rna_internal_opt_rmsd_A": internal_opt,
        "pythagorean_residual_A2": float(pyth_res), "frame_ge_internal_opt": ge_int,
    }


# ---------------------------------------------------------------------------
# Exact Rational (Fraction) Masked Fnat_unrestrained & Native Restraint Audit
# ---------------------------------------------------------------------------

def _member_digest16(pairs: Iterable[Tuple[int, int]]) -> str:
    h = hashlib.sha256()
    for a, b in sorted(pairs):
        h.update(f"{a}:{b};".encode("utf-8"))
    return h.hexdigest()[:16]


def compute_masked_fnat_precision_dual_iface(
    native_contacts_by_iface: Mapping[str, Sequence[Sequence[int]]],
    pred_contacts_by_iface: Optional[Mapping[str, Sequence[Sequence[int]]]],
    prot_masked_res: Sequence[int],
    rna_masked_res: Sequence[int],
    radius: int,
    *,
    mask_name: str,
) -> Dict[str, Any]:
    mp = tuple(sorted({int(x) for x in prot_masked_res}))
    mr = tuple(sorted({int(x) for x in rna_masked_res}))
    mask_sig = hashlib.sha256(f"{mask_name}|r={radius}|p={mp}|rn={mr}".encode("utf-8")).hexdigest()[:16]

    def _keep(p: int, r: int) -> bool:
        return all(abs(p - ep) > radius for ep in mp) and all(abs(r - er) > radius for er in mr)

    per_iface: Dict[str, Any] = {}
    all_keys = sorted(native_contacts_by_iface.keys())
    tot_kept = 0
    tot_rec = 0
    tot_fp = 0
    pred_missing = (pred_contacts_by_iface is None)
    defined_ifaces: List[str] = []

    for ik in all_keys:
        nat_set = {(int(a), int(b)) for a, b in native_contacts_by_iface[ik]}
        kept_nat = {(a, b) for (a, b) in nat_set if _keep(a, b)}
        n_kept = len(kept_nat)
        tot_kept += n_kept
        if pred_missing or (ik not in pred_contacts_by_iface):
            per_iface[ik] = {
                "pred_available": False, "total_native": len(nat_set), "kept_denominator": n_kept,
                "recovered": None, "false_contacts": None,
                "fnat_defined": False, "fnat_reason": "pred_unavailable", "fnat": None, "fnat_exact": None,
                "precision_defined": False, "precision_reason": "pred_unavailable", "precision": None, "precision_exact": None,
                "kept_nat_digest16": _member_digest16(kept_nat),
            }
            pred_missing = True
            continue

        pred_set = {(int(a), int(b)) for a, b in pred_contacts_by_iface[ik]}
        kept_pred = {(a, b) for (a, b) in pred_set if _keep(a, b)}
        rec = kept_nat & kept_pred
        fp = kept_pred - kept_nat
        n_rec, n_fp = len(rec), len(fp)
        tot_rec += n_rec
        tot_fp += n_fp

        if n_kept > 0:
            fn_f = Fraction(n_rec, n_kept)
            defined_ifaces.append(ik)
            fn_def, fn_rsn = True, None
        else:
            fn_f = None
            fn_def, fn_rsn = False, "native_kept_denominator_zero"

        pred_denom = n_rec + n_fp
        if pred_denom > 0:
            pr_f = Fraction(n_rec, pred_denom)
            pr_def, pr_rsn = True, None
        else:
            pr_f = None
            pr_def, pr_rsn = False, "pred_tp_plus_fp_zero"

        per_iface[ik] = {
            "pred_available": True, "total_native": len(nat_set), "kept_denominator": n_kept,
            "recovered": n_rec, "false_contacts": n_fp,
            "fnat_defined": fn_def, "fnat_reason": fn_rsn, "fnat": _frac_to_float(fn_f), "fnat_exact": _frac_to_str(fn_f),
            "precision_defined": pr_def, "precision_reason": pr_rsn, "precision": _frac_to_float(pr_f), "precision_exact": _frac_to_str(pr_f),
            "kept_nat_digest16": _member_digest16(kept_nat),
        }

    if pred_missing or len(all_keys) == 0:
        pooled_f = ieq_f = prec_f = None
        status = "pred_unavailable" if pred_missing else "no_interfaces"
    else:
        pooled_f = Fraction(tot_rec, tot_kept) if tot_kept > 0 else None
        ieq_f = (
            sum(Fraction(per_iface[k]["recovered"], per_iface[k]["kept_denominator"]) for k in defined_ifaces)
            / Fraction(len(defined_ifaces), 1)
            if defined_ifaces else None
        )
        prec_f = Fraction(tot_rec, tot_rec + tot_fp) if (tot_rec + tot_fp) > 0 else None
        if len(defined_ifaces) == len(all_keys):
            status = "all_defined"
        elif len(defined_ifaces) > 0:
            status = "partial_defined"
        else:
            status = "all_native_kept_zero"

    risk_sig = [(k, per_iface[k]["kept_denominator"], per_iface[k]["kept_nat_digest16"], mask_sig) for k in all_keys]
    return {
        "mask_name": mask_name, "radius": int(radius),
        "mask_spec_digest16": mask_sig,
        "risk_set_digest16": hashlib.sha256(json.dumps(risk_sig).encode("utf-8")).hexdigest()[:16],
        "status": status, "defined_interfaces": defined_ifaces,
        "pooled_counts": {"kept": tot_kept, "recovered": None if pred_missing else tot_rec, "false_contacts": None if pred_missing else tot_fp},
        "pooled_contact_weighted_fnat": _frac_to_float(pooled_f),
        "pooled_contact_weighted_fnat_exact": _frac_to_str(pooled_f),
        "interface_equal_fnat": _frac_to_float(ieq_f),
        "interface_equal_fnat_exact": _frac_to_str(ieq_f),
        "pooled_precision": _frac_to_float(prec_f),
        "pooled_precision_exact": _frac_to_str(prec_f),
        "pooled_precision_reason": None if prec_f is not None else ("pred_unavailable" if pred_missing else "pred_tp_plus_fp_zero"),
        "per_interface": per_iface,
    }


def compute_native_restraint_satisfaction(
    restraints: Sequence[Mapping[str, Any]],
    native_parsed: Mapping[str, Any],
) -> Dict[str, Any]:
    p_chains = native_parsed["entity_asyms"][0]
    r_chains = native_parsed["entity_asyms"][1]
    ca_coords = native_parsed["ca_coords"]
    c1p_coords = native_parsed["c1p_coords"]

    items: List[Dict[str, Any]] = []
    n_sat = 0
    n_resolved = 0
    for r in _canonical_restraint_tuples(restraints):
        ea, ra, aa, eb, rb, ab, ub, wt = r
        _require(ea == 0 and eb == 1 and aa == "CA" and ab == "C1'", f"Unsupported restraint tuple {r}")
        dists: List[float] = []
        for pc in p_chains:
            pa = ca_coords[pc].get(ra)
            for rc in r_chains:
                pb = c1p_coords[rc].get(rb)
                if pa is not None and pb is not None:
                    dists.append(float(np.linalg.norm(pa - pb)))
        if dists:
            dmin = float(min(dists))
            n_resolved += 1
            sat = bool(dmin <= ub)
            if sat:
                n_sat += 1
        else:
            dmin = None
            sat = None
        items.append({
            "res_a_1b": int(ra), "res_b_1b": int(rb), "upper_A": float(ub),
            "native_copy_sym_min_dist_A": dmin, "n_copies_evaluated": len(dists), "satisfied_le_upper": sat,
        })
    return {
        "n_restraints": len(items), "n_resolved_in_native": n_resolved,
        "n_satisfied_le_upper": n_sat, "items": items,
    }


# ---------------------------------------------------------------------------
# Hierarchical Packet-Equal Estimands, LONO, LOPO, Packet-Equal LOCO,
# Weighted Single-Cell Leverage, Cross-Packet Cancellation & D0-D5 Tree
# ---------------------------------------------------------------------------

def _hierarchical_packet_equal_mean_exact(
    vals_by_pkt: Mapping[str, Sequence[Optional[float]]],
    pids: Sequence[str],
    *,
    use_fraction: bool = False,
) -> Tuple[Optional[Any], Dict[str, int], Dict[Tuple[str, int], float]]:
    nonempty_pids: List[str] = []
    per_pkt_valid: Dict[str, int] = {}
    per_pkt_means: List[Any] = []
    for pid in pids:
        row = vals_by_pkt.get(pid, [])
        valid_entries = [v for v in row if v is not None]
        per_pkt_valid[pid] = len(valid_entries)
        if valid_entries:
            nonempty_pids.append(pid)
            if use_fraction:
                per_pkt_means.append(sum(valid_entries, Fraction(0, 1)) / Fraction(len(valid_entries), 1))
            else:
                per_pkt_means.append(sum(float(v) for v in valid_entries) / float(len(valid_entries)))
    if not nonempty_pids:
        return None, per_pkt_valid, {}
    n_p = len(nonempty_pids)
    mean_val = (sum(per_pkt_means, Fraction(0, 1)) / Fraction(n_p, 1)) if use_fraction else (sum(per_pkt_means) / float(n_p))
    weights: Dict[Tuple[str, int], float] = {}
    for pid in nonempty_pids:
        nv = per_pkt_valid[pid]
        w = 1.0 / (float(n_p) * float(nv))
        for si, v in enumerate(vals_by_pkt[pid]):
            if v is not None:
                weights[(pid, si)] = w
    return mean_val, per_pkt_valid, weights


def compute_hierarchical_contrast_stats(
    vals_by_pkt: Mapping[str, Sequence[Optional[float]]],
    expected_pids: Sequence[str],
    *,
    n_samples: int = 5,
    tol: float = TIE_TOL,
) -> Dict[str, Any]:
    pids = list(expected_pids)
    n_expected_cells = len(pids) * n_samples
    if len(pids) == 0:
        return {
            "n_expected_packets": 0, "n_expected_cells": 0, "n_valid_cells": 0, "n_missing_cells": 0,
            "is_complete": False, "complete_mean": None, "observed_mean": None,
            "per_packet_means": {}, "per_packet_denominators": {},
            "win_tie_loss_missing": {"win": 0, "tie": 0, "loss": 0, "missing": 0},
            "lono": {"defined": False, "reason": "empty_stratum"},
            "lopo": {"defined": False, "reason": "empty_stratum"},
            "loco": {"defined": False, "reason": "empty_stratum"},
            "single_cell_leverage": {"defined": False, "reason": "empty_stratum"},
        }

    grid: Dict[str, List[Optional[float]]] = {}
    n_valid = 0
    win = tie = loss = miss = 0
    per_pkt_means: Dict[str, Optional[float]] = {}
    per_pkt_denoms: Dict[str, Dict[str, int]] = {}
    raw_valid_vals: List[Tuple[str, int, float]] = []

    for pid in pids:
        row_in = list(vals_by_pkt.get(pid, [None] * n_samples))
        _require(len(row_in) == n_samples, f"Packet {pid}: expected {n_samples} cells, got {len(row_in)}")
        row_clean: List[Optional[float]] = []
        vlist: List[float] = []
        for si, v in enumerate(row_in):
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                row_clean.append(None)
                miss += 1
            else:
                fv = float(v)
                row_clean.append(fv)
                vlist.append(fv)
                raw_valid_vals.append((pid, si, fv))
                n_valid += 1
                if fv > tol:
                    win += 1
                elif fv < -tol:
                    loss += 1
                else:
                    tie += 1
        grid[pid] = row_clean
        per_pkt_means[pid] = (sum(vlist) / float(len(vlist))) if vlist else None
        per_pkt_denoms[pid] = {"valid": len(vlist), "expected": n_samples}

    obs_mean, _, weights = _hierarchical_packet_equal_mean_exact(grid, pids, use_fraction=False)
    is_complete = (n_valid == n_expected_cells)
    complete_mean = obs_mean if is_complete else None

    if obs_mean is None or not raw_valid_vals:
        leverage = {"defined": False, "reason": "no_valid_cells", "max_abs_weighted_contrib": None, "estimand_mean": None, "leverage_ratio": None, "top_cell": None, "descriptive_raw_sum": None}
    else:
        weighted_contribs = [(pid, si, weights[(pid, si)] * fv, fv, weights[(pid, si)]) for (pid, si, fv) in raw_valid_vals]
        top_pid, top_si, top_wc, top_raw, top_w = max(weighted_contribs, key=lambda x: (abs(x[2]), -pids.index(x[0]), -x[1]))
        raw_sum = sum(fv for _, _, fv in raw_valid_vals)
        if abs(obs_mean) <= tol:
            leverage = {
                "defined": False, "reason": "zero_net_mean",
                "max_abs_weighted_contrib": float(abs(top_wc)), "estimand_mean": float(obs_mean),
                "leverage_ratio": None,
                "top_cell": {"packet_id": top_pid, "sample_idx": int(top_si), "raw_value": float(top_raw), "weight": float(top_w), "weighted_contrib": float(top_wc)},
                "descriptive_raw_sum": float(raw_sum),
            }
        else:
            leverage = {
                "defined": True, "reason": None,
                "max_abs_weighted_contrib": float(abs(top_wc)), "estimand_mean": float(obs_mean),
                "leverage_ratio": float(abs(top_wc) / abs(obs_mean)),
                "top_cell": {"packet_id": top_pid, "sample_idx": int(top_si), "raw_value": float(top_raw), "weight": float(top_w), "weighted_contrib": float(top_wc)},
                "descriptive_raw_sum": float(raw_sum),
            }

    if not is_complete:
        lono = {"defined": False, "reason": "incomplete_grid"}
        lopo = {"defined": False, "reason": "incomplete_grid"}
        loco = {"defined": False, "reason": "incomplete_grid"}
    else:
        lono_vals: Dict[str, float] = {}
        for drop_s in range(n_samples):
            sub_grid = {p: [grid[p][si] for si in range(n_samples) if si != drop_s] for p in pids}
            m_sub, _, _ = _hierarchical_packet_equal_mean_exact(sub_grid, pids, use_fraction=False)
            lono_vals[f"drop_s{drop_s}"] = float(m_sub)
        lv = list(lono_vals.values())
        lono = {
            "defined": True, "reason": None, "n_subsets": len(lv),
            "min_mean": float(min(lv)), "max_mean": float(max(lv)),
            "n_pos": sum(1 for x in lv if x > tol), "n_nonpos": sum(1 for x in lv if x <= tol), "n_neg": sum(1 for x in lv if x < -tol),
            "all_pos": all(x > tol for x in lv), "all_neg": all(x < -tol for x in lv),
            "by_dropped_s": lono_vals,
        }

        if len(pids) <= 1:
            lopo = {"defined": False, "reason": "singleton_stratum"}
        else:
            lopo_vals: Dict[str, float] = {}
            for drop_p in pids:
                rem_pids = [p for p in pids if p != drop_p]
                m_sub, _, _ = _hierarchical_packet_equal_mean_exact(grid, rem_pids, use_fraction=False)
                lopo_vals[f"drop_{drop_p}"] = float(m_sub)
            pv = list(lopo_vals.values())
            lopo = {
                "defined": True, "reason": None, "n_subsets": len(pv),
                "min_mean": float(min(pv)), "max_mean": float(max(pv)),
                "n_pos": sum(1 for x in pv if x > tol), "n_nonpos": sum(1 for x in pv if x <= tol), "n_neg": sum(1 for x in pv if x < -tol),
                "all_pos": all(x > tol for x in pv), "all_neg": all(x < -tol for x in pv),
                "by_dropped_packet": lopo_vals,
            }

        loco_vals: Dict[str, float] = {}
        loco_raw_sums: Dict[str, float] = {}
        loco_flat_means: Dict[str, float] = {}
        full_raw_sum = sum(fv for _, _, fv in raw_valid_vals)
        for drop_p in pids:
            for drop_s in range(n_samples):
                sub_grid = {
                    p: [None if (p == drop_p and si == drop_s) else grid[p][si] for si in range(n_samples)]
                    for p in pids
                }
                m_hier, _, _ = _hierarchical_packet_equal_mean_exact(sub_grid, pids, use_fraction=False)
                k = f"drop_{drop_p}__s{drop_s}"
                loco_vals[k] = float(m_hier)
                rem_sum = full_raw_sum - float(grid[drop_p][drop_s])
                loco_raw_sums[k] = float(rem_sum)
                loco_flat_means[k] = float(rem_sum / float(n_expected_cells - 1))
        cv = list(loco_vals.values())
        worst_k = min(loco_vals.keys(), key=lambda k: loco_vals[k])
        loco = {
            "defined": True, "reason": None, "weighting_rule": "hierarchical_packet_equal_reestimation",
            "n_subsets": len(cv), "min_mean": float(min(cv)), "max_mean": float(max(cv)),
            "n_pos": sum(1 for x in cv if x > tol), "n_nonpos": sum(1 for x in cv if x <= tol), "n_neg": sum(1 for x in cv if x < -tol),
            "all_pos": all(x > tol for x in cv), "all_neg": all(x < -tol for x in cv),
            "worst_deleted_cell": worst_k,
            "descriptive_unweighted_remaining_sum_min": float(min(loco_raw_sums.values())),
            "descriptive_flat_pooled_mean_min_not_primary": float(min(loco_flat_means.values())),
            "by_deleted_cell": loco_vals,
        }

    return {
        "n_expected_packets": len(pids), "n_expected_cells": n_expected_cells,
        "n_valid_cells": n_valid, "n_missing_cells": miss, "is_complete": is_complete,
        "complete_mean": float(complete_mean) if complete_mean is not None else None,
        "observed_mean": float(obs_mean) if obs_mean is not None else None,
        "per_packet_means": per_pkt_means, "per_packet_denominators": per_pkt_denoms,
        "win_tie_loss_missing": {"win": win, "tie": tie, "loss": loss, "missing": miss, "tie_tol": tol},
        "lono": lono, "lopo": lopo, "loco": loco, "single_cell_leverage": leverage,
    }


def compute_exact_fraction_hierarchical_contrast(
    frac_by_pkt: Mapping[str, Sequence[Optional[Fraction]]],
    expected_pids: Sequence[str],
    *,
    n_samples: int = 5,
) -> Dict[str, Any]:
    pids = list(expected_pids)
    if not pids:
        return {"is_complete": False, "complete_mean_exact": None, "complete_mean": None, "observed_mean_exact": None, "observed_mean": None, "n_valid_cells": 0, "n_expected_cells": 0}
    n_valid = sum(1 for p in pids for v in frac_by_pkt.get(p, []) if v is not None)
    obs_f, per_pkt_v, _ = _hierarchical_packet_equal_mean_exact(frac_by_pkt, pids, use_fraction=True)
    is_comp = (n_valid == len(pids) * n_samples)
    comp_f = obs_f if is_comp else None
    per_pkt_exact: Dict[str, Optional[str]] = {}
    for p in pids:
        vs = [v for v in frac_by_pkt.get(p, []) if v is not None]
        per_pkt_exact[p] = _frac_to_str(sum(vs, Fraction(0, 1)) / Fraction(len(vs), 1)) if vs else None
    return {
        "n_expected_cells": len(pids) * n_samples, "n_valid_cells": n_valid, "is_complete": is_comp,
        "complete_mean_exact": _frac_to_str(comp_f), "complete_mean": _frac_to_float(comp_f),
        "observed_mean_exact": _frac_to_str(obs_f), "observed_mean": _frac_to_float(obs_f),
        "per_packet_exact": per_pkt_exact, "per_packet_valid": per_pkt_v,
    }


def audit_cross_packet_cancellation_01_06(
    mirror_c_01: Sequence[Optional[float]],
    mirror_w_01: Sequence[Optional[float]],
    mirror_c_06: Sequence[Optional[float]],
    mirror_w_06: Sequence[Optional[float]],
    *,
    metric_is_packet_independent: bool,
    weights_01: Sequence[Optional[float]],
    weights_06: Sequence[Optional[float]],
) -> Dict[str, Any]:
    per_s: List[Dict[str, Any]] = []
    n_cancel = 0
    max_resid = 0.0
    for s in range(len(mirror_c_01)):
        c1, w1, c6, w6 = mirror_c_01[s], mirror_w_01[s], mirror_c_06[s], mirror_w_06[s]
        wt1, wt6 = weights_01[s], weights_06[s]
        joint_obs = all(v is not None for v in (c1, w1, c6, w6))
        eq_wt = (wt1 is not None and wt6 is not None and abs(float(wt1) - float(wt6)) <= 1e-15)
        cancels = bool(metric_is_packet_independent and joint_obs and eq_wt and abs(float(c1) - float(w6)) <= 1e-12)
        resid = None
        if joint_obs:
            lhs = (float(c1) - float(w1)) + (float(c6) - float(w6))
            rhs = float(c6) - float(w1)
            resid = abs(lhs - rhs)
            if cancels and resid > max_resid:
                max_resid = resid
        if cancels:
            n_cancel += 1
        per_s.append({
            "sample_idx": s, "jointly_observed": joint_obs, "equal_weight": eq_wt,
            "c01_eq_w06": (abs(float(c1) - float(w6)) <= 1e-12) if (c1 is not None and w6 is not None) else False,
            "cancels_at_index": cancels, "algebraic_residual": resid,
        })
    return {
        "metric_is_packet_independent": bool(metric_is_packet_independent),
        "n_indices_cancelled": n_cancel, "n_total_indices": len(mirror_c_01),
        "all_indices_cancel_on_mean": bool(n_cancel == len(mirror_c_01)),
        "max_algebraic_residual": float(max_resid), "per_index": per_s,
    }


def classify_decision_tree_d0_to_d5(
    *,
    layer2_available: bool,
    overall_cb: Mapping[str, Any],
    overall_cw: Mapping[str, Any],
    overall_joint_n_valid: int,
    clean_cb: Optional[Mapping[str, Any]],
    clean_cw: Optional[Mapping[str, Any]],
    clean_joint_n_valid: int,
    within_draw_clean_minus_perm: Optional[Mapping[str, Any]],
    overall_rna_tm_cb: Optional[float],
    overall_rna_lddt_cb: Optional[float],
    clean_rna_tm_cb: Optional[float],
    clean_rna_lddt_cb: Optional[float],
    tol: float = TIE_TOL,
    rna_gate_floor: float = -0.05,
) -> Dict[str, Any]:
    missing_reasons: List[str] = []
    if not layer2_available:
        missing_reasons.append("layer2_projection_unavailable")
    if not overall_cb.get("is_complete") or not overall_cw.get("is_complete") or overall_joint_n_valid != 20:
        missing_reasons.append(f"overall_primary_incomplete(joint={overall_joint_n_valid}/20)")
    if clean_cb is None or clean_cw is None or (not clean_cb.get("is_complete")) or (not clean_cw.get("is_complete")) or clean_joint_n_valid != 10:
        missing_reasons.append(f"clean_stratum_incomplete(joint={clean_joint_n_valid}/10)")

    if within_draw_clean_minus_perm is None or (not within_draw_clean_minus_perm.get("is_complete")) or within_draw_clean_minus_perm.get("complete_mean") is None:
        missing_reasons.append("missing_within_draw_clean_minus_permnull")
    if overall_rna_tm_cb is None or not math.isfinite(float(overall_rna_tm_cb)):
        missing_reasons.append("missing_overall_rna_tm_cb")
    if overall_rna_lddt_cb is None or not math.isfinite(float(overall_rna_lddt_cb)):
        missing_reasons.append("missing_overall_rna_lddt_cb")
    if clean_rna_tm_cb is None or not math.isfinite(float(clean_rna_tm_cb)):
        missing_reasons.append("missing_clean_rna_tm_cb")
    if clean_rna_lddt_cb is None or not math.isfinite(float(clean_rna_lddt_cb)):
        missing_reasons.append("missing_clean_rna_lddt_cb")

    if missing_reasons:
        return {"bucket": "D0_UNDETERMINED_OR_INCOMPLETE", "missing_auxiliary_or_primary_reasons": missing_reasons, "checks": {}}

    ov_cb = float(overall_cb["complete_mean"])
    ov_cw = float(overall_cw["complete_mean"])
    cl_cb = float(clean_cb["complete_mean"])  # type: ignore[index]
    cl_cw = float(clean_cw["complete_mean"])  # type: ignore[index]
    wd_cp = float(within_draw_clean_minus_perm["complete_mean"])  # type: ignore[index]

    ov_cb_pos = ov_cb > tol
    ov_cw_pos = ov_cw > tol
    cl_cb_pos = cl_cb > tol
    cl_cw_pos = cl_cw > tol
    wd_cp_pos = wd_cp > tol

    stab_ov_cb = bool(overall_cb["lono"]["all_pos"] and overall_cb["lopo"]["all_pos"] and overall_cb["loco"]["all_pos"])
    stab_ov_cw = bool(overall_cw["lono"]["all_pos"] and overall_cw["lopo"]["all_pos"] and overall_cw["loco"]["all_pos"])
    stab_cl_cb = bool(clean_cb["lono"]["all_pos"] and clean_cb["lopo"]["all_pos"] and clean_cb["loco"]["all_pos"])  # type: ignore[index]
    stab_cl_cw = bool(clean_cw["lono"]["all_pos"] and clean_cw["lopo"]["all_pos"] and clean_cw["loco"]["all_pos"])  # type: ignore[index]
    all_stability_pass = bool(ov_cb_pos and ov_cw_pos and cl_cb_pos and cl_cw_pos and wd_cp_pos and stab_ov_cb and stab_ov_cw and stab_cl_cb and stab_cl_cw)

    rna_ov_tm_pass = float(overall_rna_tm_cb) >= rna_gate_floor
    rna_ov_ld_pass = float(overall_rna_lddt_cb) >= rna_gate_floor
    rna_cl_tm_pass = float(clean_rna_tm_cb) >= rna_gate_floor
    rna_cl_ld_pass = float(clean_rna_lddt_cb) >= rna_gate_floor
    all_rna_pass = bool(rna_ov_tm_pass and rna_ov_ld_pass and rna_cl_tm_pass and rna_cl_ld_pass)

    checks = {
        "overall_cb_pos": ov_cb_pos, "overall_cw_pos": ov_cw_pos,
        "clean_cb_pos": cl_cb_pos, "clean_cw_pos": cl_cw_pos,
        "within_draw_clean_minus_perm_pos": wd_cp_pos,
        "stab_overall_cb": stab_ov_cb, "stab_overall_cw": stab_ov_cw,
        "stab_clean_cb": stab_cl_cb, "stab_clean_cw": stab_cl_cw,
        "all_stability_pass": all_stability_pass,
        "rna_ov_tm_pass": rna_ov_tm_pass, "rna_ov_lddt_pass": rna_ov_ld_pass,
        "rna_cl_tm_pass": rna_cl_tm_pass, "rna_cl_lddt_pass": rna_cl_ld_pass,
        "all_rna_pass": all_rna_pass,
    }
    if all_stability_pass and all_rna_pass:
        bucket = "D1_DIRECTIONAL_POSITIVE_CANDIDATE_FOR_MULTITARGET"
    elif (not ov_cb_pos) and (not cl_cb_pos):
        bucket = "D4_DIRECTIONAL_NEGATIVE_OR_NULL"
    elif cl_cb_pos and (not cl_cw_pos):
        bucket = "D2_NO_OBSERVED_ADVANTAGE_OVER_MISMATCH_W"
    elif cl_cb_pos and cl_cw_pos and ((not all_stability_pass) or (not all_rna_pass)):
        bucket = "D3_FRAGILE_OR_RNA_DEGRADED"
    else:
        bucket = "D5_MIXED_OR_UNDETERMINED"
    return {"bucket": bucket, "missing_auxiliary_or_primary_reasons": [], "checks": checks}


# ---------------------------------------------------------------------------
# Phase-1 Upstream-Only Pre-Validation (ZERO CIF Opens, ZERO Projection Opens)
# ---------------------------------------------------------------------------

def _pair_metric_grid_for_contrast(
    slots_90: Mapping[str, Sequence[Mapping[str, Any]]],
    pids: Sequence[str],
    extractor: Callable[[Mapping[str, Any]], Optional[float]],
    role_left: str,
    role_right: str,
    *,
    n_samples: int = 5,
) -> Dict[str, List[Optional[float]]]:
    def _val_side(pid: str, role: str, s: int) -> Optional[float]:
        if role in ("U", "B"):
            return extractor(slots_90[role][s])
        if role in ("C", "W"):
            va = extractor(slots_90[f"{pid}__{role}_A"][s])
            vb = extractor(slots_90[f"{pid}__{role}_B"][s])
            return None if (va is None or vb is None) else 0.5 * (float(va) + float(vb))
        if role in ("C_A", "C_B", "W_A", "W_B"):
            return extractor(slots_90[f"{pid}__{role}"][s])
        raise ValueError(f"Unknown role {role}")

    out: Dict[str, List[Optional[float]]] = {}
    for pid in pids:
        row: List[Optional[float]] = []
        for s in range(n_samples):
            vl = _val_side(pid, role_left, s)
            vr = _val_side(pid, role_right, s)
            row.append(None if (vl is None or vr is None) else float(vl - vr))
        out[pid] = row
    return out


def _compute_contrast_bundle_for_metric(
    slots_90: Mapping[str, Sequence[Mapping[str, Any]]],
    pids: Sequence[str],
    extractor: Callable[[Mapping[str, Any]], Optional[float]],
    *,
    metric_is_packet_independent: bool,
    fixed_top1_idx_U: int,
    n_samples: int = 5,
) -> Dict[str, Any]:
    cb_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "C", "B", n_samples=n_samples)
    cw_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "C", "W", n_samples=n_samples)
    cu_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "C", "U", n_samples=n_samples)
    bu_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "B", "U", n_samples=n_samples)
    wb_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "W", "B", n_samples=n_samples)
    wu_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "W", "U", n_samples=n_samples)
    ca_b_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "C_A", "B", n_samples=n_samples)
    cb_b_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "C_B", "B", n_samples=n_samples)
    wa_b_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "W_A", "B", n_samples=n_samples)
    wb_b_grid = _pair_metric_grid_for_contrast(slots_90, pids, extractor, "W_B", "B", n_samples=n_samples)

    joint_cb: Dict[str, List[Optional[float]]] = {}
    joint_cw: Dict[str, List[Optional[float]]] = {}
    joint_n = 0
    for pid in pids:
        jcb, jcw = [], []
        for s in range(n_samples):
            v1, v2 = cb_grid[pid][s], cw_grid[pid][s]
            if v1 is not None and v2 is not None:
                jcb.append(v1); jcw.append(v2); joint_n += 1
            else:
                jcb.append(None); jcw.append(None)
        joint_cb[pid] = jcb
        joint_cw[pid] = jcw

    abs_roles: Dict[str, Any] = {}
    for rk in ("U", "B", "C_A", "C_B", "C", "W_A", "W_B", "W"):
        g_abs: Dict[str, List[Optional[float]]] = {}
        for pid in pids:
            row = []
            for s in range(n_samples):
                if rk in ("U", "B"):
                    row.append(extractor(slots_90[rk][s]))
                elif rk in ("C", "W"):
                    va = extractor(slots_90[f"{pid}__{rk}_A"][s])
                    vb = extractor(slots_90[f"{pid}__{rk}_B"][s])
                    row.append(None if (va is None or vb is None) else 0.5 * (float(va) + float(vb)))
                else:
                    row.append(extractor(slots_90[f"{pid}__{rk}"][s]))
            g_abs[pid] = row
        abs_roles[rk] = compute_hierarchical_contrast_stats(g_abs, pids, n_samples=n_samples)

    mirror_gaps: Dict[str, Any] = {}
    for rp in ("C", "W"):
        g_gap: Dict[str, List[Optional[float]]] = {}
        for pid in pids:
            row = []
            for s in range(n_samples):
                va = extractor(slots_90[f"{pid}__{rp}_A"][s])
                vb = extractor(slots_90[f"{pid}__{rp}_B"][s])
                row.append(None if (va is None or vb is None) else abs(float(va) - float(vb)))
            g_gap[pid] = row
        mirror_gaps[f"abs_{rp}_A_minus_{rp}_B"] = compute_hierarchical_contrast_stats(g_gap, pids, n_samples=n_samples)

    f_cb = [cb_grid[p][fixed_top1_idx_U] for p in pids]
    f_cw = [cw_grid[p][fixed_top1_idx_U] for p in pids]
    f_cu = [cu_grid[p][fixed_top1_idx_U] for p in pids]
    fixed_top1_summary = {
        "fixed_top1_idx_U": int(fixed_top1_idx_U),
        "C_minus_B_by_pkt": {p: v for p, v in zip(pids, f_cb)},
        "C_minus_B_complete_mean": (sum(f_cb) / len(f_cb)) if (f_cb and all(v is not None for v in f_cb)) else None,
        "C_minus_W_by_pkt": {p: v for p, v in zip(pids, f_cw)},
        "C_minus_W_complete_mean": (sum(f_cw) / len(f_cw)) if (f_cw and all(v is not None for v in f_cw)) else None,
        "C_minus_U_by_pkt": {p: v for p, v in zip(pids, f_cu)},
        "C_minus_U_complete_mean": (sum(f_cu) / len(f_cu)) if (f_cu and all(v is not None for v in f_cu)) else None,
    }

    cancel_audit = None
    if "pkt_01" in pids and "pkt_06" in pids:
        _, _, w_cw = _hierarchical_packet_equal_mean_exact(cw_grid, pids, use_fraction=False)
        def _mir(pid: str, rp: str) -> List[Optional[float]]:
            out_m = []
            for s in range(n_samples):
                va = extractor(slots_90[f"{pid}__{rp}_A"][s])
                vb = extractor(slots_90[f"{pid}__{rp}_B"][s])
                out_m.append(None if (va is None or vb is None) else 0.5 * (float(va) + float(vb)))
            return out_m
        cancel_audit = audit_cross_packet_cancellation_01_06(
            _mir("pkt_01", "C"), _mir("pkt_01", "W"),
            _mir("pkt_06", "C"), _mir("pkt_06", "W"),
            metric_is_packet_independent=metric_is_packet_independent,
            weights_01=[w_cw.get(("pkt_01", s)) for s in range(n_samples)],
            weights_06=[w_cw.get(("pkt_06", s)) for s in range(n_samples)],
        )

    return {
        "absolute_by_role": abs_roles,
        "mirror_gaps": mirror_gaps,
        "contrasts": {
            "C_minus_B": compute_hierarchical_contrast_stats(cb_grid, pids, n_samples=n_samples),
            "C_minus_W": compute_hierarchical_contrast_stats(cw_grid, pids, n_samples=n_samples),
            "C_minus_U": compute_hierarchical_contrast_stats(cu_grid, pids, n_samples=n_samples),
            "B_minus_U": compute_hierarchical_contrast_stats(bu_grid, pids, n_samples=n_samples),
            "W_minus_B": compute_hierarchical_contrast_stats(wb_grid, pids, n_samples=n_samples),
            "W_minus_U": compute_hierarchical_contrast_stats(wu_grid, pids, n_samples=n_samples),
            "C_A_minus_B": compute_hierarchical_contrast_stats(ca_b_grid, pids, n_samples=n_samples),
            "C_B_minus_B": compute_hierarchical_contrast_stats(cb_b_grid, pids, n_samples=n_samples),
            "W_A_minus_B": compute_hierarchical_contrast_stats(wa_b_grid, pids, n_samples=n_samples),
            "W_B_minus_B": compute_hierarchical_contrast_stats(wb_b_grid, pids, n_samples=n_samples),
        },
        "joint_effective_intersection": {
            "n_valid_joint_cells": joint_n,
            "n_expected_cells": len(pids) * n_samples,
            "C_minus_B_on_joint": compute_hierarchical_contrast_stats(joint_cb, pids, n_samples=n_samples),
            "C_minus_W_on_joint": compute_hierarchical_contrast_stats(joint_cw, pids, n_samples=n_samples),
        },
        "fixed_top1_U_secondary": fixed_top1_summary,
        "cross_packet_cancellation_01_06": cancel_audit,
    }


def _reverify_fixed_top1_idx_U(lock_s1: Mapping[str, Any], expected_multiplicity: int = 5) -> int:
    alogs = lock_s1.get("audit_logs")
    _require(isinstance(alogs, Mapping) and isinstance(alogs.get("confidence_runs"), list) and len(alogs["confidence_runs"]) > 0,
             "Missing audit_logs.confidence_runs[0] in Stage-1 blind lock")
    cr0 = alogs["confidence_runs"][0]
    sc = cr0.get("scalars", {}).get("confidence_score")
    _require(isinstance(sc, list) and len(sc) == expected_multiplicity, f"Malformed confidence_score in confidence_runs[0]: {sc!r}")
    re_idx = int(max(range(expected_multiplicity), key=lambda i: (float(sc[i]), -i)))
    stored = int(lock_s1["fixed_top1_idx_U"])
    _require(stored == re_idx, f"fixed_top1_idx_U mismatch vs confidence_runs[0]: stored={stored} != recomputed={re_idx}")
    if "top1_idx_first_max" in cr0:
        _require(int(cr0["top1_idx_first_max"]) == re_idx, "confidence_runs[0].top1_idx_first_max mismatch")
    csum_u = lock_s1.get("confidence_summary_by_run", {}).get("U", {}).get("conf_base_U_full_1", {}).get("confidence_score")
    if csum_u is not None:
        _require(len(csum_u) == expected_multiplicity and all(abs(float(a) - float(b)) <= 1e-12 for a, b in zip(sc, csum_u)),
                 "confidence_summary_by_run.U disagrees with audit_logs.confidence_runs[0]")
    return re_idx


def _extract_verified_entity_sequences_from_topo_and_manifest(
    topo: Mapping[str, Any],
    blind_inp: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Derive canonical entity sequences from Stage-1B topology tokens and verify against
    blind_inputs_manifest: EVERY entity MUST provide at least one verifiable sequence anchor
    (`seq_sha256` and/or `sequence`), and if BOTH are present BOTH are strictly verified (§148.4)!
    """
    tokens = topo.get("tokens")
    _require(isinstance(tokens, list) and len(tokens) > 0, "Missing tokens list in Stage-1B topology sidecar")
    by_asym: Dict[int, List[Mapping[str, Any]]] = {}
    for tk in tokens:
        by_asym.setdefault(int(tk["asym_id"]), []).append(tk)
    _require(set(by_asym.keys()) == {0, 1, 2}, f"Expected asym_ids {{0,1,2}} in topology, got {sorted(by_asym.keys())}")
    for aid in (0, 1, 2):
        by_asym[aid].sort(key=lambda t: int(t["res_idx_0b"]))
        idxs = [int(t["res_idx_0b"]) for t in by_asym[aid]]
        _require(idxs == list(range(len(idxs))), f"Non-contiguous res_idx_0b in topology asym_id={aid}")

    p0_seq = "".join(AA3_TO_1[str(t["res_name"]).upper()] for t in by_asym[0])
    p1_seq = "".join(AA3_TO_1[str(t["res_name"]).upper()] for t in by_asym[1])
    _require(p0_seq == p1_seq, "Homodimer protein copies asym_id 0 and 1 have differing sequences in topology!")
    rna_seq = "".join(RNA3_TO_1[str(t["res_name"]).upper()] for t in by_asym[2])

    m_seqs = blind_inp["targets"]["9N9C"]["sequences"] if "targets" in blind_inp else blind_inp["9N9C"]["sequences"]
    _require(len(m_seqs) == 2, f"Expected 2 entity entries in blind_inputs_manifest for 9N9C, got {len(m_seqs)}")
    m0, m1 = m_seqs[0], m_seqs[1]
    _require(m0["entity_type"] == "proteinChain" and int(m0["count"]) == 2 and int(m0["length"]) == len(p0_seq),
             f"Protein manifest mismatch vs topology len={len(p0_seq)}: {m0}")
    _require(m1["entity_type"] == "rnaSequence" and int(m1["count"]) == 1 and int(m1["length"]) == len(rna_seq),
             f"RNA manifest mismatch vs topology len={len(rna_seq)}: {m1}")

    p_sha = sha256_bytes(p0_seq.encode("utf-8"))
    r_sha = sha256_bytes(rna_seq.encode("utf-8"))

    for label_e, m_ent, seq_s, sha_s in (("protein", m0, p0_seq, p_sha), ("rna", m1, rna_seq, r_sha)):
        has_sha = ("seq_sha256" in m_ent and m_ent["seq_sha256"] is not None)
        has_raw = ("sequence" in m_ent and m_ent["sequence"] is not None)
        _require(has_sha or has_raw, f"Manifest {label_e} entry missing BOTH seq_sha256 and sequence (at least one mandatory)")
        if has_sha:
            _require(_is_hex64(m_ent["seq_sha256"]), f"Manifest {label_e} seq_sha256 invalid format: {m_ent['seq_sha256']!r}")
            _require(sha_s == str(m_ent["seq_sha256"]), f"Manifest {label_e} seq_sha256 mismatch: topo={sha_s} != manifest={m_ent['seq_sha256']}")
        if has_raw:
            _require(isinstance(m_ent["sequence"], str) and seq_s == m_ent["sequence"].upper(), f"Manifest {label_e} raw sequence mismatch")

    return [
        {"entity_type": "proteinChain", "sequence": p0_seq, "length": len(p0_seq), "count": 2, "seq_sha256": p_sha},
        {"entity_type": "rnaSequence", "sequence": rna_seq, "length": len(rna_seq), "count": 1, "seq_sha256": r_sha},
    ]


def _dockq_3terms(iface: Mapping[str, Any]) -> Dict[str, float]:
    fn = float(iface["fnat"])
    ir = float(iface["iRMSD"])
    lr = float(iface["LRMSD"])
    t_fn = fn / 3.0
    t_ir = (1.0 / (1.0 + (ir / 1.5) ** 2)) / 3.0
    t_lr = (1.0 / (1.0 + (lr / 8.5) ** 2)) / 3.0
    return {"fnat_term": t_fn, "irmsd_term": t_ir, "lrmsd_term": t_lr, "sum_q": t_fn + t_ir + t_lr}


def _compute_paired_window_deltas_bundle(
    slots_90: Mapping[str, Sequence[Mapping[str, Any]]],
    unique_80: Mapping[str, Mapping[str, Any]],
    expected_arm_keys: Sequence[str],
    expected_pids: Sequence[str],
    n_samples: int = 5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute paired same-start sliding-window deltas vs B and vs U across C3' & C1'
    and all 4 window lengths (L5, L9, L15, L25) on all 90 slots (§148.6 & Pre-Lock v2 P165/P221).
    """
    by_arm: Dict[str, Any] = {}
    for ak in expected_arm_keys:
        arm_list: List[Dict[str, Any]] = []
        for s in range(n_samples):
            u_cur = unique_80[slots_90[ak][s]["slot_tag"]]["internal_rna"]
            u_b = unique_80[slots_90["B"][s]["slot_tag"]]["internal_rna"]
            u_u = unique_80[slots_90["U"][s]["slot_tag"]]["internal_rna"]
            arm_list.append({
                "sample_idx": s,
                "c3p_vs_B": compute_paired_same_start_window_deltas(u_cur["contiguous_windows_c3p"], u_b["contiguous_windows_c3p"]),
                "c3p_vs_U": compute_paired_same_start_window_deltas(u_cur["contiguous_windows_c3p"], u_u["contiguous_windows_c3p"]),
                "c1p_vs_B": compute_paired_same_start_window_deltas(u_cur["contiguous_windows_c1p"], u_b["contiguous_windows_c1p"]),
                "c1p_vs_U": compute_paired_same_start_window_deltas(u_cur["contiguous_windows_c1p"], u_u["contiguous_windows_c1p"]),
            })
        by_arm[ak] = arm_list

    # Summary over 4 packets (mirror-averaged C_A/C_B median_delta_A vs B and vs U)
    summary: Dict[str, Any] = {}
    for atom_key in ("c3p_vs_B", "c3p_vs_U", "c1p_vs_B", "c1p_vs_U"):
        summary[atom_key] = {}
        for L in (5, 9, 15, 25):
            lk = f"L{L}"
            grid: Dict[str, List[Optional[float]]] = {}
            for pid in expected_pids:
                row: List[Optional[float]] = []
                for s in range(n_samples):
                    da = by_arm[f"{pid}__C_A"][s][atom_key][lk]["median_delta_A"]
                    db = by_arm[f"{pid}__C_B"][s][atom_key][lk]["median_delta_A"]
                    row.append(None if (da is None or db is None) else 0.5 * (float(da) + float(db)))
                grid[pid] = row
            summary[atom_key][lk] = compute_hierarchical_contrast_stats(grid, expected_pids, n_samples=n_samples)
    return by_arm, summary


def _validate_projection_path_pre_open(
    projection_path: Path,
    *,
    required_parent_container: Optional[Path] = None,
) -> Path:
    """Validate projection filename, optional authorized container dir, regular non-symlink
    file, exact `0444` modes, and exact sibling `PUBLISH_MANIFEST.json` BEFORE reading ANY byte (§150).
    """
    _require(projection_path.name == "9n9c_layer2_projection.json", f"Unexpected projection filename: {projection_path.name!r}")
    if required_parent_container is not None:
        _require(
            projection_path.resolve().parent.parent == required_parent_container.resolve(),
            f"Projection dir {projection_path.parent} is outside authorized container {required_parent_container}",
        )
    _require(projection_path.exists() and projection_path.is_file() and (not projection_path.is_symlink()),
             f"Projection file missing or not a regular file: {projection_path}")
    proj_man_p = projection_path.parent / "PUBLISH_MANIFEST.json"
    _require(proj_man_p.exists() and proj_man_p.is_file() and (not proj_man_p.is_symlink()),
             f"Missing regular 0444 projection PUBLISH_MANIFEST.json alongside {projection_path}")
    dir_entries = {p.name for p in projection_path.parent.iterdir()}
    _require(dir_entries == {"PUBLISH_MANIFEST.json", "9n9c_layer2_projection.json"},
             f"Unexpected extra entries in projection dir {projection_path.parent}: {sorted(dir_entries)}")
    for fp in (proj_man_p, projection_path):
        mode = stat.S_IMODE(fp.stat().st_mode)
        _require(mode == 0o444, f"Projection artifact {fp.name} mode={oct(mode)} != 0o444")
    return proj_man_p


def prevalidate_stage1c_upstream_zero_cif_open(
    *,
    stage1_dir: Path,
    stage1b_dir: Path,
    blind_packets_path: Path,
    blind_inputs_manifest_path: Path,
    native_cif_path: Optional[Path] = None,
    required_exact_cif_path: Optional[Path] = None,
    expected_cif_sha256: Optional[str] = None,
    projection_path: Optional[Path] = None,
    expected_projection_sha256: Optional[str] = None,
    expected_projection_auth_mode: Optional[str] = None,
    expected_source_sealed_manifest_sha256: Optional[str] = None,
    expected_public_summary_sha256: Optional[str] = None,
    required_projection_parent_container: Optional[Path] = None,
    expected_pids: Tuple[str, ...] = EXPECTED_SELECTED_OIDS,
    expected_stage1_shas: Optional[Mapping[str, str]] = None,
    expected_stage1b_shas: Optional[Mapping[str, str]] = None,
    expected_public_shas: Optional[Mapping[str, str]] = None,
    verify_prelock_shas: bool = False,
    verify_dockq_shas: bool = True,
    n_samples: int = 5,
    expected_n_unique_groups: int = 16,
    expected_duplicate_pairs: Tuple[Tuple[str, str], ...] = (("pkt_01__C_A", "pkt_06__W_A"), ("pkt_01__C_B", "pkt_06__W_B")),
) -> Dict[str, Any]:
    """Phase-1 Pre-Validation: checks ALL parameter contracts, upstream files, exact production
    tensor SHAs (`sha256_tensor`), sequences, `fixed_top1_idx_U`, R2 raw-file-byte SHA ONLY,
    prelock/param_set.h, pinned worker SHA, and pre-flight DockQ 2.1.3 module SHAs strictly
    BEFORE opening `native_cif_path` or `projection_path` (ZERO premature reference opens! §148.2/§150/§154).
    """
    _reject_optimized_mode()

    # 0. Pre-binding parameter & pure-path validation (ZERO files opened yet!)
    if required_exact_cif_path is not None:
        _require(native_cif_path is not None, "Explicit --native_cif_path is required (no fallback to sealed refs_asm1!)")
        _require(
            os.path.abspath(str(native_cif_path)) == os.path.abspath(str(required_exact_cif_path)),
            f"Refusing unauthorized native_cif_path {native_cif_path!s} != {required_exact_cif_path!s}",
        )
    if expected_cif_sha256 is not None:
        _require(_is_hex64(expected_cif_sha256), f"Invalid expected_cif_sha256 format: {expected_cif_sha256!r}")
    if projection_path is not None:
        # With projection, expected_cif_sha256 is MANDATORY (runtime_recorded_only allowed ONLY for no_projection! §150)
        _require(
            expected_cif_sha256 is not None and _is_hex64(expected_cif_sha256),
            "projection_path supplied without valid 64-hex expected_cif_sha256 (pre-bound CIF SHA required with projection!)",
        )
        _require(
            projection_path.name == "9n9c_layer2_projection.json",
            f"Unexpected projection filename: {projection_path.name!r} (must be '9n9c_layer2_projection.json')",
        )
        if required_projection_parent_container is not None:
            _require(
                projection_path.resolve().parent.parent == required_projection_parent_container.resolve(),
                f"Projection dir {projection_path.parent} is outside authorized container {required_projection_parent_container}",
            )
        _require(
            expected_projection_sha256 is not None and _is_hex64(expected_projection_sha256),
            "projection_path supplied without valid 64-hex expected_projection_sha256 (pre-binding required!)",
        )
        _require(
            expected_projection_auth_mode in VALID_AUTH_MODES,
            f"projection_path supplied without valid expected_projection_auth_mode in {VALID_AUTH_MODES}: {expected_projection_auth_mode!r}",
        )
        if expected_source_sealed_manifest_sha256 is not None:
            _require(_is_hex64(expected_source_sealed_manifest_sha256), "Invalid expected_source_sealed_manifest_sha256")
        if expected_public_summary_sha256 is not None:
            _require(_is_hex64(expected_public_summary_sha256), "Invalid expected_public_summary_sha256")
    else:
        _require(
            expected_projection_sha256 is None and expected_projection_auth_mode is None,
            "expected_projection_sha256 / expected_projection_auth_mode provided without projection_path",
        )

    # 1. Prelock & param_set.h verification (optional for synthetic, mandatory for real run)
    prelock_paths: List[Path] = []
    if verify_prelock_shas:
        p_v2 = C3_DIR / "PHASE5_CARD3_STAGE1C_REF_DIAGNOSTIC_PRELOCK_v2.md"
        p_add = C3_DIR / "PHASE5_CARD3_STAGE1C_PRELOCK_v2_STAT_ADDENDUM_v2.1.md"
        prelock_paths = [p_v2, p_add, PARAM_SET_H_PATH]
        psnap = _snapshot_files(prelock_paths)
        _require(psnap[str(p_v2)]["sha256"] == EXPECTED_PRELOCK_SHAS["prelock_s1c_v2_sha256"], "Pre-Lock v2 SHA mismatch")
        _require(psnap[str(p_add)]["sha256"] == EXPECTED_PRELOCK_SHAS["stat_addendum_v21_sha256"], "Addendum v2.1 SHA mismatch")
        _require(psnap[str(PARAM_SET_H_PATH)]["sha256"] == EXPECTED_PRELOCK_SHAS["param_set_h_sha256"], "param_set.h SHA mismatch")
    else:
        psnap = {}

    # 2. Snapshot ONLY upstream files (NOT native_cif_path, NOT projection_path!)
    s1_man_p = stage1_dir / "PUBLISH_MANIFEST.json"
    s1_lock_p = stage1_dir / "stage1_9N9C_u_boltz2_blind_lock.json"
    s1_coords_p = stage1_dir / "stage1_9N9C_u_boltz2_raw_coords.pt"
    s1_r2_p = stage1_dir / "r2_repeat_excluded_coords.pt"
    s1b_man_p = stage1b_dir / "PUBLISH_MANIFEST.json"
    s1b_topo_p = stage1b_dir / "boltz2_9n9c_8013_ref_free_topology.json"
    s1b_audit_p = stage1b_dir / "stage1b_9N9C_u_intrinsic_geom_audit.json"

    upstream_paths = [
        s1_man_p, s1_lock_p, s1_coords_p, s1_r2_p,
        s1b_man_p, s1b_topo_p, s1b_audit_p,
        blind_packets_path, blind_inputs_manifest_path,
    ]
    upstream_snap = _snapshot_files(upstream_paths)
    upstream_snap.update(psnap)

    # 3. Verify expected upstream SHAs & Stage-1/1B manifest SHAs (R2 raw-file-byte ONLY!)
    if expected_stage1_shas is not None:
        for fn, esha in expected_stage1_shas.items():
            got = upstream_snap[str(stage1_dir / fn)]["sha256"]
            _require(got == esha, f"Stage-1 SHA mismatch for {fn}: {got} != {esha}")
    if expected_stage1b_shas is not None:
        for fn, esha in expected_stage1b_shas.items():
            got = upstream_snap[str(stage1b_dir / fn)]["sha256"]
            _require(got == esha, f"Stage-1B SHA mismatch for {fn}: {got} != {esha}")
    if expected_public_shas is not None:
        _require(upstream_snap[str(blind_packets_path)]["sha256"] == expected_public_shas["blind_packets_sha256"], "blind_packets SHA mismatch")
        _require(upstream_snap[str(blind_inputs_manifest_path)]["sha256"] == expected_public_shas["blind_inputs_manifest_v2_sha256"], "blind_inputs_manifest SHA mismatch")

    s1_man = json.loads(s1_man_p.read_text(encoding="utf-8"))
    s1b_man = json.loads(s1b_man_p.read_text(encoding="utf-8"))
    for fn in ("stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt"):
        _require(s1_man["files"][fn]["sha256"] == upstream_snap[str(stage1_dir / fn)]["sha256"], f"Stage-1 manifest mismatch on {fn}")
    for fn in ("boltz2_9n9c_8013_ref_free_topology.json", "stage1b_9N9C_u_intrinsic_geom_audit.json"):
        _require(s1b_man["files"][fn]["sha256"] == upstream_snap[str(stage1b_dir / fn)]["sha256"], f"Stage-1B manifest mismatch on {fn}")

    lock_s1 = json.loads(s1_lock_p.read_text(encoding="utf-8"))
    topo = json.loads(s1b_topo_p.read_text(encoding="utf-8"))
    audit_s1b = json.loads(s1b_audit_p.read_text(encoding="utf-8"))
    blind_pkts = json.loads(blind_packets_path.read_text(encoding="utf-8"))
    blind_inp = json.loads(blind_inputs_manifest_path.read_text(encoding="utf-8"))

    # 4. Verify fixed_top1_idx_U, sequences, and canonical C restraints match Stage-1 lock
    fixed_top1_idx_U = _reverify_fixed_top1_idx_U(lock_s1, expected_multiplicity=n_samples)
    input_seqs = _extract_verified_entity_sequences_from_topo_and_manifest(topo, blind_inp)
    for pid in expected_pids:
        c_rows = blind_pkts["packets"][pid]["restraints"]
        _require(
            _canonical_restraint_tuples(c_rows) == _canonical_restraint_tuples(lock_s1["mismatch_w_audits"][pid]["c_sorted_restraints"]),
            f"Canonical C restraints mismatch for {pid} vs Stage-1 lock",
        )

    # 5. Load formal coords (NEVER R2!) and verify EXACT production `sha256_tensor` SHAs (rejecting raw-byte SHAs!)
    raw_coords = torch.load(s1_coords_p, map_location="cpu", weights_only=True)
    _require(isinstance(raw_coords, dict), "raw_coords must be dict")
    expected_arm_keys = ["U", "B"] + [f"{pid}__{role}" for pid in expected_pids for role in ("C_A", "C_B", "W_A", "W_B")]
    _require(set(raw_coords.keys()) == set(expected_arm_keys), f"Unexpected formal arm keys: {sorted(raw_coords.keys())}")
    _require(all("R2" not in k for k in raw_coords.keys()), "Quarantined R2 found inside formal raw_coords!")

    n_valid = int(topo["dimensions"]["n_valid_atoms"])
    a_pad = int(topo["dimensions"]["a_pad"])
    formal_shas_lock = lock_s1["coord_bundle_audit"]["formal_coord_shas"]
    arm_to_ug_s1b = audit_s1b["part_a_legacy_fp32_reverification"]["arm_to_unique_group"]
    ug_members_s1b = audit_s1b["part_a_legacy_fp32_reverification"]["unique_group_members"]

    arm_coord_shas: Dict[str, str] = {}
    sha_to_arms: Dict[str, List[str]] = {}
    for ak in expected_arm_keys:
        ten = raw_coords[ak]
        _require(isinstance(ten, torch.Tensor) and ten.dtype == torch.float32 and tuple(ten.shape) == (n_samples, a_pad, 3),
                 f"Bad tensor {ak}: shape={getattr(ten, 'shape', None)} dtype={getattr(ten, 'dtype', None)}")
        _require(bool(torch.isfinite(ten[:, :n_valid, :]).all().item()), f"Non-finite valid coords in {ak}")
        tsha = sha256_tensor(ten)  # EXACT production digest (2bc4a130 L382-390 / d26db3b8 L294-303)!
        _require(tsha == formal_shas_lock[ak], f"Coord SHA mismatch for {ak}: {tsha} != {formal_shas_lock[ak]}")
        arm_coord_shas[ak] = tsha
        sha_to_arms.setdefault(tsha, []).append(ak)

    _require(len(sha_to_arms) == expected_n_unique_groups, f"Expected {expected_n_unique_groups} unique tensor groups, got {len(sha_to_arms)}")
    for a1, a2 in expected_duplicate_pairs:
        _require(arm_coord_shas[a1] == arm_coord_shas[a2], f"Expected duplicate tensor pair ({a1}, {a2}) disagreed!")
    dup_sets = {tuple(sorted(v)) for v in sha_to_arms.values() if len(v) > 1}
    exp_dup_sets = {tuple(sorted(p)) for p in expected_duplicate_pairs}
    _require(dup_sets == exp_dup_sets, f"Unexpected duplicate tensor groups: {dup_sets} != {exp_dup_sets}")
    _require(len(ug_members_s1b) == expected_n_unique_groups, "Stage-1B unique_group_members count mismatch")
    for ak in expected_arm_keys:
        ug_id = arm_to_ug_s1b[ak]
        _require(ug_id in ug_members_s1b and ak in ug_members_s1b[ug_id], f"Stage-1B arm_to_unique_group inconsistent for {ak}")
    for ug_id, mems in ug_members_s1b.items():
        _require(len(mems) >= 1 and all(arm_coord_shas[m] == arm_coord_shas[mems[0]] for m in mems), f"Stage-1B group {ug_id} SHA mismatch")

    # 6. Pre-flight verify pinned DockQ worker source SHA & all 4 DockQ 2.1.3 module SHAs BEFORE opening CIF!
    preflight_dockq_prov = preflight_verify_dockq213_modules(verify_expected_shas=verify_dockq_shas)

    return {
        "upstream_snap": upstream_snap,
        "stage1_dir": stage1_dir,
        "stage1b_dir": stage1b_dir,
        "blind_packets_path": blind_packets_path,
        "blind_inputs_manifest_path": blind_inputs_manifest_path,
        "lock_s1": lock_s1,
        "topo": topo,
        "audit_s1b": audit_s1b,
        "blind_pkts": blind_pkts,
        "blind_inp": blind_inp,
        "raw_coords": raw_coords,
        "input_seqs": input_seqs,
        "arm_coord_shas": arm_coord_shas,
        "expected_arm_keys": expected_arm_keys,
        "expected_pids": expected_pids,
        "fixed_top1_idx_U": fixed_top1_idx_U,
        "preflight_dockq_prov": preflight_dockq_prov,
    }


# ---------------------------------------------------------------------------
# Layer-1 (Label-Independent Reference Scoring) & Layer-2 (Stratification)
# ---------------------------------------------------------------------------

def run_stage1c_layer1_from_validated(
    validated: Mapping[str, Any],
    *,
    native_cif_path: Path,
    expected_cif_sha256: Optional[str] = None,
    verify_dockq_shas: bool = True,
    rna_full_len: int = 93,
    n_samples: int = 5,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Open `native_cif_path` ONLY after Phase-1 upstream validation succeeded, score all 80
    deduplicated tensor-group slots with DockQ 2.1.3 + RNA/protein metrics + paired window deltas,
    and map back to 90 slots + packet-dependent own_pm2/pm4. ZERO projection reads!
    """
    _reject_optimized_mode()
    t0 = time.monotonic()

    cif_snap = _snapshot_files([native_cif_path])
    actual_cif_sha = cif_snap[str(native_cif_path)]["sha256"]
    if expected_cif_sha256 is not None:
        _require(actual_cif_sha == expected_cif_sha256, f"Native CIF SHA mismatch: {actual_cif_sha} != {expected_cif_sha256}")
        cif_sha_prov = "trusted_prebound_sha"
    else:
        cif_sha_prov = "runtime_recorded_only"

    upstream_snap = validated["upstream_snap"]
    stage1_dir: Path = validated["stage1_dir"]
    stage1b_dir: Path = validated["stage1b_dir"]
    blind_packets_path: Path = validated["blind_packets_path"]
    blind_inputs_manifest_path: Path = validated["blind_inputs_manifest_path"]
    lock_s1 = validated["lock_s1"]
    topo = validated["topo"]
    audit_s1b = validated["audit_s1b"]
    blind_pkts = validated["blind_pkts"]
    raw_coords = validated["raw_coords"]
    input_seqs = validated["input_seqs"]
    arm_coord_shas = validated["arm_coord_shas"]
    expected_arm_keys = validated["expected_arm_keys"]
    expected_pids = validated["expected_pids"]
    fixed_top1_idx_U = int(validated["fixed_top1_idx_U"])

    n_valid = int(topo["dimensions"]["n_valid_atoms"])
    arm_to_ug_s1b = audit_s1b["part_a_legacy_fp32_reverification"]["arm_to_unique_group"]
    ug_members_s1b = audit_s1b["part_a_legacy_fp32_reverification"]["unique_group_members"]

    native_parsed = parse_native_ba1_cif(native_cif_path, input_seqs)
    alias_to_label = native_parsed["alias_to_label"]
    n_p1, n_p2, n_r = alias_to_label["X"], alias_to_label["Y"], alias_to_label["Z"]
    pr1_label_key, pr2_label_key = f"{n_p1}:{n_r}", f"{n_p2}:{n_r}"
    pp_label_key = f"{n_p1}:{n_p2}"

    M0 = {"X": "A", "Y": "B", "Z": "C"}
    M1 = {"X": "B", "Y": "A", "Z": "C"}

    canon_arms_by_ug: List[Tuple[str, str]] = [(ug_id, ug_members_s1b[ug_id][0]) for ug_id in sorted(ug_members_s1b.keys())]
    nat_resnames_by_alias = {al: native_parsed["resname_by_chain_res"][lbl] for al, lbl in alias_to_label.items()}

    with tempfile.TemporaryDirectory(prefix="stage1c_dockq_cifs_") as td:
        tmp = Path(td)
        nat_clean_cif = tmp / "native_clean.cif"
        write_clean_cif_and_verify_fp64(native_parsed["clean_atoms_by_alias"], nat_clean_cif, entry_id="NATIVE")

        pred_items_for_worker: List[Dict[str, Any]] = []
        pred_geom_cache: Dict[str, Dict[str, Any]] = {}
        for ug_id, canon_arm in canon_arms_by_ug:
            ten_np = raw_coords[canon_arm][:, :n_valid, :].numpy().astype(np.float64)
            for s in range(n_samples):
                slot_tag = f"{ug_id}__s{s}"
                atoms_by_al, heavy_by_cid, ca_by_cid, c3p_by_cid, c1p_by_cid, resname_by_cid = build_pred_atoms_by_alias(ten_np[s], topo)
                pred_cif = tmp / f"pred_{slot_tag}.cif"
                write_clean_cif_and_verify_fp64(atoms_by_al, pred_cif, entry_id=f"P{slot_tag[:12]}")

                exp_inter: Dict[str, List[List[Any]]] = {}
                for nat_al, pred_cid in (("X", "A"), ("X", "B"), ("Y", "A"), ("Y", "B"), ("Z", "C")):
                    n_map = nat_resnames_by_alias[nat_al]
                    p_map = resname_by_cid[pred_cid]
                    common_r = sorted(set(n_map.keys()) & set(p_map.keys()))
                    for r1 in common_r:
                        _require(n_map[r1] == p_map[r1], f"Native/pred canonical resname conflict at {nat_al}->{pred_cid} res {r1}: {n_map[r1]} vs {p_map[r1]}")
                    exp_inter[f"{nat_al}->{pred_cid}"] = [[int(r1), n_map[r1]] for r1 in common_r]

                pred_items_for_worker.append({
                    "tag": slot_tag, "pred_cif": str(pred_cif),
                    "chain_maps": {"M0": dict(M0), "M1": dict(M1)}, "expected_intersections": exp_inter,
                })
                pred_geom_cache[slot_tag] = {
                    "ug_id": ug_id, "canon_arm": canon_arm, "sample_idx": s,
                    "coord_sha256": arm_coord_shas[canon_arm],
                    "heavy_by_cid": heavy_by_cid, "ca_by_cid": ca_by_cid,
                    "c3p_by_cid": c3p_by_cid, "c1p_by_cid": c1p_by_cid,
                }

        worker_out = run_dockq213_worker_batch(nat_clean_cif, pred_items_for_worker, verify_expected_shas=verify_dockq_shas)

    nat_rna_c3p = native_parsed["c3p_coords"][n_r]
    nat_rna_c1p = native_parsed["c1p_coords"][n_r]
    nat_prot_ca = {n_p1: native_parsed["ca_coords"][n_p1], n_p2: native_parsed["ca_coords"][n_p2]}
    n_nat_rna_c3p = len(nat_rna_c3p)
    n_nat_rna_c1p = len(nat_rna_c1p)

    unique_slot_records: Dict[str, Dict[str, Any]] = {}
    for slot_tag, ginfo in sorted(pred_geom_cache.items()):
        dq_slot = worker_out["results"][slot_tag]
        m0_res, nf_m0 = _sanitize_dockq_map_result(dq_slot["maps"]["M0"], "M0")
        m1_res, nf_m1 = _sanitize_dockq_map_result(dq_slot["maps"]["M1"], "M1")
        nf_slot_audit = nf_m0 + nf_m1
        sel = select_global_homomer_bijection(m0_res, m1_res, pr_alias_keys=("XZ", "YZ"), pp_alias_key="XY")

        p_c3p = ginfo["c3p_by_cid"]["C"]
        p_c1p = ginfo["c1p_by_cid"]["C"]
        c3_seq = sorted(set(p_c3p.keys()) & set(nat_rna_c3p.keys()))
        c1_seq = sorted(set(p_c1p.keys()) & set(nat_rna_c1p.keys()))
        P_c3 = np.asarray([p_c3p[r] for r in c3_seq], dtype=np.float64) if c3_seq else np.zeros((0, 3))
        Q_c3 = np.asarray([nat_rna_c3p[r] for r in c3_seq], dtype=np.float64) if c3_seq else np.zeros((0, 3))
        P_c1 = np.asarray([p_c1p[r] for r in c1_seq], dtype=np.float64) if c1_seq else np.zeros((0, 3))
        Q_c1 = np.asarray([nat_rna_c1p[r] for r in c1_seq], dtype=np.float64) if c1_seq else np.zeros((0, 3))

        rna_tm_c3_lnat = compute_rna_tm_score_fixed_corr(P_c3, Q_c3, c3_seq, L_norm=float(n_nat_rna_c3p))
        rna_tm_c3_lfull = compute_rna_tm_score_fixed_corr(P_c3, Q_c3, c3_seq, L_norm=float(rna_full_len))
        rna_tm_c1_lnat = compute_rna_tm_score_fixed_corr(P_c1, Q_c1, c1_seq, L_norm=float(n_nat_rna_c1p))
        rna_lddt_c1 = compute_lddt_exact(P_c1, Q_c1)
        rna_lddt_c3 = compute_lddt_exact(P_c3, Q_c3)
        rna_rmsd_c3 = kabsch_rmsd_fp64(P_c3, Q_c3)
        rna_rmsd_c1 = kabsch_rmsd_fp64(P_c1, Q_c1)
        rna_win_c3 = compute_contiguous_label_windows(p_c3p, nat_rna_c3p)
        rna_win_c1 = compute_contiguous_label_windows(p_c1p, nat_rna_c1p)
        rna_chiral_c1 = compute_chirality_mirror_diag(P_c1, Q_c1)

        def _copy_dep_for_map(map_name: str) -> Dict[str, Any]:
            cm = M0 if map_name == "M0" else M1
            m_res = m0_res if map_name == "M0" else m1_res
            msum = sel[f"{map_name}_summary"]
            p1_cid, p2_cid = cm["X"], cm["Y"]

            s1_seq = sorted(set(ginfo["ca_by_cid"][p1_cid].keys()) & set(nat_prot_ca[n_p1].keys()))
            s2_seq = sorted(set(ginfo["ca_by_cid"][p2_cid].keys()) & set(nat_prot_ca[n_p2].keys()))
            P_p1 = np.asarray([ginfo["ca_by_cid"][p1_cid][r] for r in s1_seq], dtype=np.float64) if s1_seq else np.zeros((0, 3))
            Q_p1 = np.asarray([nat_prot_ca[n_p1][r] for r in s1_seq], dtype=np.float64) if s1_seq else np.zeros((0, 3))
            P_p2 = np.asarray([ginfo["ca_by_cid"][p2_cid][r] for r in s2_seq], dtype=np.float64) if s2_seq else np.zeros((0, 3))
            Q_p2 = np.asarray([nat_prot_ca[n_p2][r] for r in s2_seq], dtype=np.float64) if s2_seq else np.zeros((0, 3))

            ld1 = compute_lddt_exact(P_p1, Q_p1)
            ld2 = compute_lddt_exact(P_p2, Q_p2)
            prot_lddt_eq = (0.5 * (ld1["lddt"] + ld2["lddt"])) if (ld1["defined"] and ld2["defined"]) else None
            rm1 = kabsch_rmsd_fp64(P_p1, Q_p1)
            rm2 = kabsch_rmsd_fp64(P_p2, Q_p2)
            P_dim = np.concatenate([P_p1, P_p2], axis=0) if (len(P_p1) and len(P_p2)) else np.zeros((0, 3))
            Q_dim = np.concatenate([Q_p1, Q_p2], axis=0) if (len(Q_p1) and len(Q_p2)) else np.zeros((0, 3))
            dim_rmsd = kabsch_rmsd_fp64(P_dim, Q_dim)
            ch1 = compute_chirality_mirror_diag(P_p1, Q_p1)
            ch2 = compute_chirality_mirror_diag(P_p2, Q_p2)

            frame_c3 = compute_protein_frame_rna_decomp(P_dim, Q_dim, P_c3, Q_c3)
            frame_c1 = compute_protein_frame_rna_decomp(P_dim, Q_dim, P_c1, Q_c1)

            pred_pr_fp64 = {
                pr1_label_key: extract_pred_pr_contacts_fp64(ginfo["heavy_by_cid"], p1_cid, "C", cutoff_A=5.0),
                pr2_label_key: extract_pred_pr_contacts_fp64(ginfo["heavy_by_cid"], p2_cid, "C", cutoff_A=5.0),
            }

            ifaces_by_label: Dict[str, Any] = {}
            for ak_i, l_i in (("XZ", pr1_label_key), ("YZ", pr2_label_key), ("XY", pp_label_key)):
                if ak_i in m_res["interfaces"]:
                    iv = dict(m_res["interfaces"][ak_i])
                    iv["dockq_alias_key"] = ak_i
                    # Guard 3-term decomposition against non-finite / sanitized-null interface metrics (§150.2)!
                    iv["dockq_3terms"] = _dockq_3terms(iv) if _iface_all_4_finite(iv) else None
                    ifaces_by_label[l_i] = iv

            return {
                "chain_map_alias": dict(cm),
                "chain_map_label_to_pred": {n_p1: p1_cid, n_p2: p2_cid, n_r: "C"},
                "pr_dockq_equal2": msum["pr_dockq_equal2"],
                "full_ba1_total_dockq": msum["full_ba1_total_dockq"],  # Strictly None when PP absent (§148.6)!
                "raw_dockq_total_dockq": msum["raw_total_dockq"],
                "interfaces_by_native_label": ifaces_by_label,
                "protein_fold": {
                    "prot_lddt_ca_equal2": prot_lddt_eq,
                    "per_chain": {
                        n_p1: {"lddt_ca": ld1["lddt"], "rmsd_ca_A": rm1, "n_matched": len(s1_seq), "chirality": ch1},
                        n_p2: {"lddt_ca": ld2["lddt"], "rmsd_ca_A": rm2, "n_matched": len(s2_seq), "chirality": ch2},
                    },
                    "homodimer_ca_rmsd_A": dim_rmsd,
                },
                "protein_frame_rna_c3p": frame_c3,
                "protein_frame_rna_c1p": frame_c1,
                "pred_pr_contacts_fp64": pred_pr_fp64,
            }

        m0_dep = _copy_dep_for_map("M0")
        m1_dep = _copy_dep_for_map("M1")
        prim_dep = (m0_dep if sel["primary_selected_map"] == "M0" else m1_dep) if sel["primary_valid"] else None
        s_map1_dep = (m0_dep if sel["s_map_1_selected_map"] == "M0" else m1_dep) if sel["s_map_1_full_ba1_defined"] else None

        unique_slot_records[slot_tag] = {
            "slot_tag": slot_tag,
            "unique_coord_group_id": ginfo["ug_id"],
            "canonical_arm_key": ginfo["canon_arm"],
            "sample_idx": ginfo["sample_idx"],
            "coord_sha256": ginfo["coord_sha256"],
            "M0_dockq_raw": {"total_dockq": m0_res["total_dockq"], "interfaces": m0_res["interfaces"]},
            "M1_dockq_raw": {"total_dockq": m1_res["total_dockq"], "interfaces": m1_res["interfaces"]},
            "nonfinite_score_sanitization_audit": nf_slot_audit,
            "mapping_selection": sel,
            "primary_valid": bool(sel["primary_valid"]),
            "primary": prim_dep,
            "sensitivity_s_map_1_pr_dockq_equal2": None if s_map1_dep is None else s_map1_dep["pr_dockq_equal2"],
            "sensitivity_fixed_M0_pr_dockq_equal2": m0_dep["pr_dockq_equal2"],
            "sensitivity_fixed_M1_pr_dockq_equal2": m1_dep["pr_dockq_equal2"],
            "internal_rna": {
                "n_nat_c3p": n_nat_rna_c3p, "n_nat_c1p": n_nat_rna_c1p,
                "n_matched_c3p": len(c3_seq), "n_matched_c1p": len(c1_seq),
                "tm_c3p_lnat": rna_tm_c3_lnat, "tm_c3p_lfull": rna_tm_c3_lfull, "tm_c1p_lnat": rna_tm_c1_lnat,
                "lddt_c1p": rna_lddt_c1, "lddt_c3p": rna_lddt_c3,
                "kabsch_rmsd_c3p_A": rna_rmsd_c3, "kabsch_rmsd_c1p_A": rna_rmsd_c1,
                "contiguous_windows_c3p": rna_win_c3, "contiguous_windows_c1p": rna_win_c1,
                "chirality_c1p": rna_chiral_c1,
            },
        }

    # Map 80 deduplicated tensor-group slots back to all 90 formal slots
    slots_90: Dict[str, List[Dict[str, Any]]] = {}
    for ak in expected_arm_keys:
        ug_id = arm_to_ug_s1b[ak]
        arr: List[Dict[str, Any]] = []
        for s in range(n_samples):
            urec = unique_slot_records[f"{ug_id}__s{s}"]
            pm = urec["mapping_selection"]["primary_selected_map"]
            pms = urec["mapping_selection"][f"{pm}_summary"] if urec["primary_valid"] else None
            arr.append({
                "arm_key": ak, "sample_idx": s,
                "unique_coord_group_id": ug_id, "coord_sha256": arm_coord_shas[ak],
                "slot_tag": urec["slot_tag"],
                "primary_valid": urec["primary_valid"],
                "primary_selected_map": pm,
                "pr_dockq_equal2": None if not urec["primary_valid"] else urec["primary"]["pr_dockq_equal2"],
                "s_map_1_pr_dockq_equal2": urec["sensitivity_s_map_1_pr_dockq_equal2"],
                "fixed_M0_pr_dockq_equal2": urec["sensitivity_fixed_M0_pr_dockq_equal2"],
                "fixed_M1_pr_dockq_equal2": urec["sensitivity_fixed_M1_pr_dockq_equal2"],
                "pr1_dockq": None if not urec["primary_valid"] else urec["primary"]["interfaces_by_native_label"][pr1_label_key]["DockQ"],
                "pr2_dockq": None if not urec["primary_valid"] else urec["primary"]["interfaces_by_native_label"][pr2_label_key]["DockQ"],
                "pr_fnat_equal2": None if pms is None else pms["pr_fnat_equal2"],
                "pr_irmsd_equal2": None if pms is None else pms["pr_irmsd_equal2"],
                "pr_lrmsd_equal2": None if pms is None else pms["pr_lrmsd_equal2"],
                "pp_dockq": (
                    urec["primary"]["interfaces_by_native_label"][pp_label_key]["DockQ"]
                    if (urec["primary_valid"] and _iface_all_4_finite(urec["primary"]["interfaces_by_native_label"].get(pp_label_key))) else None
                ),
                "rna_tm_c3p_lnat": urec["internal_rna"]["tm_c3p_lnat"]["tm_score"],
                "rna_tm_c3p_lfull": urec["internal_rna"]["tm_c3p_lfull"]["tm_score"],
                "rna_tm_c1p_lnat": urec["internal_rna"]["tm_c1p_lnat"]["tm_score"],
                "rna_lddt_c1p": urec["internal_rna"]["lddt_c1p"]["lddt"],
                "rna_lddt_c3p": urec["internal_rna"]["lddt_c3p"]["lddt"],
                "rna_rmsd_c3p_A": urec["internal_rna"]["kabsch_rmsd_c3p_A"],
                "rna_L9_med_rmsd_c3p_A": urec["internal_rna"]["contiguous_windows_c3p"]["L9"]["median_A"],
                "prot_lddt_ca_equal2": None if not urec["primary_valid"] else urec["primary"]["protein_fold"]["prot_lddt_ca_equal2"],
                "homodimer_ca_rmsd_A": None if not urec["primary_valid"] else urec["primary"]["protein_fold"]["homodimer_ca_rmsd_A"],
                "rna_frame_rmsd_c3p_A": None if not urec["primary_valid"] else urec["primary"]["protein_frame_rna_c3p"]["rna_frame_rmsd_A"],
                "rna_com_err_c3p_A": None if not urec["primary_valid"] else urec["primary"]["protein_frame_rna_c3p"]["rna_com_err_A"],
                "rna_frame_centered_rmsd_c3p_A": None if not urec["primary_valid"] else urec["primary"]["protein_frame_rna_c3p"]["rna_frame_centered_rmsd_A"],
            })
        slots_90[ak] = arr

    # Paired same-start sliding-window deltas vs B & U across C3'/C1' and L5/9/15/25 (§148.6)!
    paired_win_by_arm, paired_win_summary = _compute_paired_window_deltas_bundle(
        slots_90, unique_slot_records, expected_arm_keys, expected_pids, n_samples=n_samples
    )

    # Packet-dependent native restraint satisfaction & Layer-1 own_pm2/own_pm4 (AFTER 90-slot mapback!)
    packets_l1_restraints: Dict[str, Any] = {}
    own_mask_fnat_by_packet: Dict[str, Any] = {}
    for pid in expected_pids:
        c_rows = blind_pkts["packets"][pid]["restraints"]
        w_rows = lock_s1["mismatch_w_audits"][pid]["w_restraints"]
        packets_l1_restraints[pid] = {
            "C_native_satisfaction": compute_native_restraint_satisfaction(c_rows, native_parsed),
            "W_native_satisfaction": compute_native_restraint_satisfaction(w_rows, native_parsed),
        }
        own_prot_ep = sorted({int(r["res_a"]) for r in c_rows})
        own_rna_ep = sorted({int(r["res_b"]) for r in c_rows})
        pkt_own: Dict[str, Any] = {"own_endpoints": {"prot": own_prot_ep, "rna": own_rna_ep}}
        for rad, rlbl in ((2, "own_pm2"), (4, "own_pm4")):
            by_role: Dict[str, List[Dict[str, Any]]] = {}
            for role in ("U", "B", "C_A", "C_B", "W_A", "W_B"):
                ak = role if role in ("U", "B") else f"{pid}__{role}"
                by_role[role] = []
                for s in range(n_samples):
                    urec = unique_slot_records[slots_90[ak][s]["slot_tag"]]
                    pred_c = urec["primary"]["pred_pr_contacts_fp64"] if urec["primary_valid"] else None
                    by_role[role].append(
                        compute_masked_fnat_precision_dual_iface(
                            native_parsed["native_pr_contacts_fp64"], pred_c, own_prot_ep, own_rna_ep, rad, mask_name=rlbl
                        )
                    )
            pkt_own[rlbl] = by_role
        own_mask_fnat_by_packet[pid] = pkt_own

    own_fnat_summaries: Dict[str, Any] = {}
    for rlbl in ("own_pm2", "own_pm4"):
        own_fnat_summaries[rlbl] = {}
        for mode_k in ("pooled_contact_weighted_fnat_exact", "interface_equal_fnat_exact"):
            for cname, rL, rR in (("C_minus_B", "C", "B"), ("C_minus_W", "C", "W"), ("C_minus_U", "C", "U")):
                fgrid: Dict[str, List[Optional[Fraction]]] = {}
                for pid in expected_pids:
                    row_f: List[Optional[Fraction]] = []
                    for s in range(n_samples):
                        def _get_f(role_nm: str) -> Optional[Fraction]:
                            if role_nm in ("U", "B"):
                                st = own_mask_fnat_by_packet[pid][rlbl][role_nm][s][mode_k]
                                return None if st is None else Fraction(st)
                            sa = own_mask_fnat_by_packet[pid][rlbl][f"{role_nm}_A"][s][mode_k]
                            sb = own_mask_fnat_by_packet[pid][rlbl][f"{role_nm}_B"][s][mode_k]
                            return None if (sa is None or sb is None) else ((Fraction(sa) + Fraction(sb)) / Fraction(2, 1))
                        fl, fr = _get_f(rL), _get_f(rR)
                        row_f.append(None if (fl is None or fr is None) else (fl - fr))
                    fgrid[pid] = row_f
                own_fnat_summaries[rlbl][f"{mode_k}__{cname}"] = compute_exact_fraction_hierarchical_contrast(fgrid, expected_pids, n_samples=n_samples)

    metric_specs = [
        ("PR_DockQ_equal2", lambda x: x["pr_dockq_equal2"], True),
        ("S_MAP_1_PR_DockQ_equal2", lambda x: x["s_map_1_pr_dockq_equal2"], True),
        ("S_MAP_2_FixedM0_PR_DockQ_equal2", lambda x: x["fixed_M0_pr_dockq_equal2"], True),
        ("S_MAP_3_FixedM1_PR_DockQ_equal2", lambda x: x["fixed_M1_pr_dockq_equal2"], True),
        ("PR1_DockQ", lambda x: x["pr1_dockq"], True),
        ("PR2_DockQ", lambda x: x["pr2_dockq"], True),
        ("PR_fnat_equal2", lambda x: x["pr_fnat_equal2"], True),
        ("PR_iRMSD_equal2", lambda x: x["pr_irmsd_equal2"], True),
        ("PR_LRMSD_equal2", lambda x: x["pr_lrmsd_equal2"], True),
        ("PP_DockQ", lambda x: x["pp_dockq"], True),
        ("RNA_TM_C3p_Lnat", lambda x: x["rna_tm_c3p_lnat"], True),
        ("RNA_TM_C3p_Lfull", lambda x: x["rna_tm_c3p_lfull"], True),
        ("RNA_TM_C1p_Lnat", lambda x: x["rna_tm_c1p_lnat"], True),
        ("RNA_lDDT_C1p", lambda x: x["rna_lddt_c1p"], True),
        ("RNA_lDDT_C3p", lambda x: x["rna_lddt_c3p"], True),
        ("RNA_Kabsch_RMSD_C3p_A", lambda x: x["rna_rmsd_c3p_A"], True),
        ("RNA_L9_Med_RMSD_C3p_A", lambda x: x["rna_L9_med_rmsd_c3p_A"], True),
        ("Prot_lDDT_CA_equal2", lambda x: x["prot_lddt_ca_equal2"], True),
        ("Homodimer_CA_RMSD_A", lambda x: x["homodimer_ca_rmsd_A"], True),
        ("RNA_Frame_RMSD_C3p_A", lambda x: x["rna_frame_rmsd_c3p_A"], True),
        ("RNA_COM_Err_C3p_A", lambda x: x["rna_com_err_c3p_A"], True),
        ("RNA_Frame_Centered_RMSD_C3p_A", lambda x: x["rna_frame_centered_rmsd_c3p_A"], True),
    ]
    opaque_4pkt_summaries = {
        mname: _compute_contrast_bundle_for_metric(
            slots_90, expected_pids, ext_fn,
            metric_is_packet_independent=is_indep,
            fixed_top1_idx_U=fixed_top1_idx_U,
            n_samples=n_samples,
        )
        for mname, ext_fn, is_indep in metric_specs
    }

    # Safe string keys in primary_map_freq_by_arm (NEVER None key -> avoids json sort_keys TypeError! §148.6)
    n_smap1_disagree = sum(1 for r in unique_slot_records.values() if r["mapping_selection"]["s_map_1_disagrees_with_primary"] is True)
    n_smap1_defined = sum(1 for r in unique_slot_records.values() if r["mapping_selection"]["s_map_1_full_ba1_defined"] is True)
    n_primary_valid_80 = sum(1 for r in unique_slot_records.values() if r["primary_valid"])
    n_slots_nonfinite_sanitized = sum(1 for r in unique_slot_records.values() if len(r["nonfinite_score_sanitization_audit"]) > 0)
    map_freq_by_arm = {
        ak: dict(Counter(
            (INVALID_MAP_BUCKET if sl["primary_selected_map"] is None else str(sl["primary_selected_map"]))
            for sl in slots_90[ak]
        ))
        for ak in expected_arm_keys
    }

    capri_by_role: Dict[str, Dict[str, int]] = {}
    for role in ("U", "B", "C_A", "C_B", "W_A", "W_B"):
        vals = [sl["pr_dockq_equal2"] for sl in slots_90[role]] if role in ("U", "B") else [
            sl["pr_dockq_equal2"] for pid in expected_pids for sl in slots_90[f"{pid}__{role}"]
        ]
        capri_by_role[role] = {
            "n_total": len(vals),
            "n_valid": sum(1 for v in vals if v is not None),
            "ge_0p23": sum(1 for v in vals if v is not None and v >= 0.23),
            "ge_0p49": sum(1 for v in vals if v is not None and v >= 0.49),
            "ge_0p80": sum(1 for v in vals if v is not None and v >= 0.80),
        }

    layer1_report = {
        "schema": "phase5_card3_stage1c_layer1_opaque_v1",
        "evidentiary_scope": {
            "target_pdb": "9N9C", "n_exposed_targets": 1, "max_independent_units": 1, "n_unexposed_independent_targets": 0,
            "boltz2_training_cutoff": "UNKNOWN", "boltz2_template_cutoff": "UNKNOWN", "boltz2_training_inclusion": "UNVERIFIED",
            "stage1_preserved_verdict": "STOP_AT_BLIND_DIAGNOSTIC",
            "stage1b_preserved_verdict": "CONVERGED_PATTERN_C_MIXED",
            "r2_quarantine_status": "SHA_VERIFIED_ONLY_NEVER_DESERIALIZED",
            "dedup_unit_label": "deduplicated_tensor_group_sample_slots_80",
        },
        "provenance": {
            "runner_sha256": sha256_file(Path(__file__)),
            "param_set_h_path": str(PARAM_SET_H_PATH),
            "param_set_h_lines": "L32-48:parameter_set4final_C3prime",
            "param_set_h_sha256": sha256_file(PARAM_SET_H_PATH) if PARAM_SET_H_PATH.exists() else None,
            "cif_sha256": actual_cif_sha,
            "cif_sha_provenance": cif_sha_prov,
            "dockq213_worker_provenance": worker_out["provenance"],
            "dockq213_n_calls": int(worker_out["n_dockq_calls"]),
            "dockq213_fp32_readback_audit": worker_out["fp32_readback_audit"],
            "stage1_bundle_shas": {fn: upstream_snap[str(stage1_dir / fn)]["sha256"] for fn in ("PUBLISH_MANIFEST.json", "stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt")},
            "stage1b_bundle_shas": {fn: upstream_snap[str(stage1b_dir / fn)]["sha256"] for fn in ("PUBLISH_MANIFEST.json", "boltz2_9n9c_8013_ref_free_topology.json", "stage1b_9N9C_u_intrinsic_geom_audit.json")},
            "blind_packets_sha256": upstream_snap[str(blind_packets_path)]["sha256"],
            "blind_inputs_manifest_sha256": upstream_snap[str(blind_inputs_manifest_path)]["sha256"],
            "fixed_top1_idx_U_reverified": int(fixed_top1_idx_U),
            "wall_seconds": round(time.monotonic() - t0, 3),
        },
        "native_structure_audit": native_parsed["native_structure_audit"],
        "native_chain_bijection_table": {
            "alias_to_orig_label_asym": alias_to_label,
            "orig_label_to_orig_auth_asym": native_parsed["asym_to_auth"],
            "pr_iface_label_keys": [pr1_label_key, pr2_label_key],
            "pp_iface_label_key": pp_label_key,
            "native_pr_ifaces_meta": native_parsed["native_pr_ifaces_meta"],
            "native_pr_contacts_fp64": native_parsed["native_pr_contacts_fp64"],
        },
        "mapping_audit": {
            "n_unique_tensor_group_slots": len(unique_slot_records),
            "n_primary_valid_of_80": n_primary_valid_80,
            "n_s_map_1_defined_of_80": n_smap1_defined,
            "n_s_map_1_disagrees_with_primary": n_smap1_disagree,
            "n_slots_with_nonfinite_score_sanitized": n_slots_nonfinite_sanitized,
            "primary_map_freq_by_arm": map_freq_by_arm,
            "capri_descriptive_by_role": capri_by_role,
        },
        "packet_ids": list(expected_pids),
        "packets_native_restraint_satisfaction": packets_l1_restraints,
        "own_mask_fnat_summaries_exact": own_fnat_summaries,
        "own_mask_fnat_by_packet": own_mask_fnat_by_packet,
        "paired_window_deltas_summary": paired_win_summary,
        "paired_window_deltas_by_arm": paired_win_by_arm,
        "opaque_4packet_summaries": opaque_4pkt_summaries,
        "unique_slot_records_80": unique_slot_records,
        "slots_90_by_arm": slots_90,
    }
    return layer1_report, cif_snap


def run_stage1c_layer2_core(
    layer1_report: Mapping[str, Any],
    layer1_sha256: str,
    *,
    projection_path: Optional[Path] = None,
    expected_projection_sha256: Optional[str] = None,
    expected_projection_auth_mode: Optional[str] = None,
    expected_source_sealed_manifest_sha256: Optional[str] = None,
    expected_public_summary_sha256: Optional[str] = None,
    n_samples: int = 5,
) -> Dict[str, Any]:
    """Layer-2 Stratified Association consuming ONLY sealed Layer-1 + cryptographically pre-bound
    9N9C projection (`expected_projection_sha256` & `expected_projection_auth_mode` mandatory!).
    Single-buffer SHA verified BEFORE JSON parse; `0444` projection manifest verified; strict
    exact-key whitelist & nested schema enforced; denom/perm_acc discrepancies block & quarantine
    Card #2B repro claims without adjusting filters (§148.3). ZERO DockQ re-runs, ZERO CIF opens!
    """
    _reject_optimized_mode()
    _require(layer1_report.get("schema") == "phase5_card3_stage1c_layer1_opaque_v1", "Bad Layer-1 schema")
    pids = list(layer1_report["packet_ids"])
    slots_90 = layer1_report["slots_90_by_arm"]
    unique_80 = layer1_report["unique_slot_records_80"]
    fixed_top1_idx_U = int(layer1_report["provenance"]["fixed_top1_idx_U_reverified"])
    ov_pr = layer1_report["opaque_4packet_summaries"]["PR_DockQ_equal2"]
    ov_rna_tm = layer1_report["opaque_4packet_summaries"]["RNA_TM_C3p_Lnat"]["contrasts"]["C_minus_B"]["complete_mean"]
    ov_rna_ld = layer1_report["opaque_4packet_summaries"]["RNA_lDDT_C1p"]["contrasts"]["C_minus_B"]["complete_mean"]

    if projection_path is None:
        _require(expected_projection_sha256 is None and expected_projection_auth_mode is None, "expected_projection_* requires projection_path")
        dtree = classify_decision_tree_d0_to_d5(
            layer2_available=False,
            overall_cb=ov_pr["joint_effective_intersection"]["C_minus_B_on_joint"],
            overall_cw=ov_pr["joint_effective_intersection"]["C_minus_W_on_joint"],
            overall_joint_n_valid=ov_pr["joint_effective_intersection"]["n_valid_joint_cells"],
            clean_cb=None, clean_cw=None, clean_joint_n_valid=0,
            within_draw_clean_minus_perm=None,
            overall_rna_tm_cb=ov_rna_tm, overall_rna_lddt_cb=ov_rna_ld,
            clean_rna_tm_cb=None, clean_rna_lddt_cb=None,
        )
        return {
            "schema": "phase5_card3_stage1c_layer2_stratified_v1",
            "layer1_sha256": layer1_sha256,
            "layer2_mode": "no_projection",
            "projection_sha256": None,
            "decision_tree": dtree,
            "stratum_x_draw_table": None,
            "stratified_summaries": {},
            "within_draw_clean_minus_permnull": None,
            "card2b_repro_audit": None,
            "common_mask_fnat_summaries_exact": None,
            "common_mask_fnat_by_draw_arm": None,
            "quarantined_common_mask_diagnostics": None,
            "note": "No Layer-2 projection supplied; Layer-1 opaque outputs stand alone and decision bucket is locked to D0.",
        }

    # Explicit projection supplied -> MUST pass strict pre-open path/mode checks, pre-bound SHA, 0444 manifest, & schema binding!
    _require(expected_projection_sha256 is not None and _is_hex64(expected_projection_sha256), "Explicit valid expected_projection_sha256 required!")
    _require(expected_projection_auth_mode in VALID_AUTH_MODES, f"Explicit valid expected_projection_auth_mode required: {expected_projection_auth_mode!r}")
    proj_man_p = _validate_projection_path_pre_open(projection_path)

    # Single-buffer read & SHA verify BEFORE parsing JSON!
    proj_raw = projection_path.read_bytes()
    proj_sha = sha256_bytes(proj_raw)
    _require(proj_sha == expected_projection_sha256, f"Projection SHA mismatch vs pre-bound expected: {proj_sha} != {expected_projection_sha256}")

    proj_man = json.loads(proj_man_p.read_bytes().decode("utf-8"))
    _require(proj_man.get("schema") == "phase5_card3_stage1c_projection_manifest_v1", "Bad projection PUBLISH_MANIFEST schema")
    _require(proj_man.get("status") == "PUBLISHED_0444_VERIFIED", "Bad projection PUBLISH_MANIFEST status")
    _require(proj_man.get("auth_mode") == expected_projection_auth_mode, f"Projection manifest auth_mode {proj_man.get('auth_mode')!r} != {expected_projection_auth_mode!r}")
    _require(set(proj_man.get("files", {}).keys()) == {"9n9c_layer2_projection.json"}, "Unexpected files in projection manifest")
    p_ent = proj_man["files"]["9n9c_layer2_projection.json"]
    _require(p_ent.get("mode") == "0444" and int(p_ent["size_bytes"]) == len(proj_raw) and str(p_ent["sha256"]) == proj_sha,
             "Projection PUBLISH_MANIFEST entry mismatch vs single-buffer projection bytes")

    proj = json.loads(proj_raw.decode("utf-8"))
    validate_projection_schema_strict(
        proj,
        expected_auth_mode=expected_projection_auth_mode,
        expected_source_sha256=expected_source_sealed_manifest_sha256,
        expected_public_summary_sha256=expected_public_summary_sha256,
        expected_blind_packets_sha256=layer1_report["provenance"]["blind_packets_sha256"],
        expected_cif_sha256=layer1_report["provenance"]["cif_sha256"],
        expected_selected_oids=tuple(pids),
    )

    auth_mode = str(proj["auth_mode"])
    o2g = proj["opaque_to_grid"]
    by_arm_pids: Dict[str, List[str]] = {"Clean": [], "PermNull": [], "Contam20": []}
    by_draw_arm: Dict[Tuple[str, str], str] = {}
    for oid in pids:
        pid_d = str(o2g[oid]["packet_id"])
        arm_d = str(o2g[oid]["arm_name"])
        by_arm_pids[arm_d].append(oid)
        by_draw_arm[(pid_d, arm_d)] = oid

    # Separate C mirror completeness vs B/W joint completeness per cell (§148.6)!
    stratum_x_draw: Dict[str, Dict[str, Any]] = {}
    for arm_nm in ("Clean", "Contam20", "PermNull"):
        stratum_x_draw[arm_nm] = {}
        for draw in ("P1", "P2"):
            oid = by_draw_arm.get((draw, arm_nm))
            if oid is None:
                stratum_x_draw[arm_nm][draw] = {
                    "planned": 1, "selected": 0, "expected_cells": 0,
                    "c_mirror_valid_cells": 0, "cb_valid_cells": 0, "cw_valid_cells": 0, "joint_cb_cw_valid_cells": 0,
                    "opaque_id": None, "status": "structurally_unselected",
                }
            else:
                c_val = sum(1 for s in range(n_samples) if (slots_90[f"{oid}__C_A"][s]["primary_valid"] and slots_90[f"{oid}__C_B"][s]["primary_valid"]))
                cb_val = sum(1 for s in range(n_samples) if (slots_90[f"{oid}__C_A"][s]["primary_valid"] and slots_90[f"{oid}__C_B"][s]["primary_valid"] and slots_90["B"][s]["primary_valid"]))
                cw_val = sum(1 for s in range(n_samples) if (slots_90[f"{oid}__C_A"][s]["primary_valid"] and slots_90[f"{oid}__C_B"][s]["primary_valid"] and slots_90[f"{oid}__W_A"][s]["primary_valid"] and slots_90[f"{oid}__W_B"][s]["primary_valid"]))
                jt_val = sum(1 for s in range(n_samples) if (slots_90[f"{oid}__C_A"][s]["primary_valid"] and slots_90[f"{oid}__C_B"][s]["primary_valid"] and slots_90["B"][s]["primary_valid"] and slots_90[f"{oid}__W_A"][s]["primary_valid"] and slots_90[f"{oid}__W_B"][s]["primary_valid"]))
                if jt_val == n_samples:
                    st_lbl = "selected_joint_complete"
                elif c_val == n_samples:
                    st_lbl = "selected_c_complete_but_joint_missing"
                else:
                    st_lbl = "selected_c_missing"
                stratum_x_draw[arm_nm][draw] = {
                    "planned": 1, "selected": 1, "expected_cells": n_samples,
                    "c_mirror_valid_cells": c_val, "cb_valid_cells": cb_val, "cw_valid_cells": cw_val, "joint_cb_cw_valid_cells": jt_val,
                    "opaque_id": oid, "status": st_lbl,
                }

    strat_metrics = [
        ("PR_DockQ_equal2", lambda x: x["pr_dockq_equal2"]),
        ("S_MAP_1_PR_DockQ_equal2", lambda x: x["s_map_1_pr_dockq_equal2"]),
        ("S_MAP_2_FixedM0_PR_DockQ_equal2", lambda x: x["fixed_M0_pr_dockq_equal2"]),
        ("S_MAP_3_FixedM1_PR_DockQ_equal2", lambda x: x["fixed_M1_pr_dockq_equal2"]),
        ("PR_fnat_equal2", lambda x: x["pr_fnat_equal2"]),
        ("PR_iRMSD_equal2", lambda x: x["pr_irmsd_equal2"]),
        ("PR_LRMSD_equal2", lambda x: x["pr_lrmsd_equal2"]),
        ("RNA_TM_C3p_Lnat", lambda x: x["rna_tm_c3p_lnat"]),
        ("RNA_TM_C3p_Lfull", lambda x: x["rna_tm_c3p_lfull"]),
        ("RNA_TM_C1p_Lnat", lambda x: x["rna_tm_c1p_lnat"]),
        ("RNA_lDDT_C1p", lambda x: x["rna_lddt_c1p"]),
        ("RNA_lDDT_C3p", lambda x: x["rna_lddt_c3p"]),
        ("RNA_Frame_RMSD_C3p_A", lambda x: x["rna_frame_rmsd_c3p_A"]),
        ("RNA_COM_Err_C3p_A", lambda x: x["rna_com_err_c3p_A"]),
        ("Prot_lDDT_CA_equal2", lambda x: x["prot_lddt_ca_equal2"]),
        ("Homodimer_CA_RMSD_A", lambda x: x["homodimer_ca_rmsd_A"]),
    ]
    stratified: Dict[str, Any] = {"Contam20": {"status": "structurally_unselected_empty_stratum", "estimated": None}}
    for arm_nm in ("Clean", "PermNull"):
        a_pids = sorted(by_arm_pids[arm_nm])
        stratified[arm_nm] = {
            "opaque_ids": a_pids,
            "metrics": {
                mname: _compute_contrast_bundle_for_metric(
                    slots_90, a_pids, ext_fn,
                    metric_is_packet_independent=True,
                    fixed_top1_idx_U=fixed_top1_idx_U,
                    n_samples=n_samples,
                )
                for mname, ext_fn in strat_metrics
            },
        }

    within_draw: Dict[str, Any] = {}
    for mname, ext_fn in (
        ("PR_DockQ_equal2", lambda x: x["pr_dockq_equal2"]),
        ("RNA_TM_C3p_Lnat", lambda x: x["rna_tm_c3p_lnat"]),
        ("RNA_lDDT_C1p", lambda x: x["rna_lddt_c1p"]),
        ("RNA_Frame_RMSD_C3p_A", lambda x: x["rna_frame_rmsd_c3p_A"]),
    ):
        wd_grid: Dict[str, List[Optional[float]]] = {}
        for draw in ("P1", "P2"):
            oid_c = by_draw_arm[(draw, "Clean")]
            oid_p = by_draw_arm[(draw, "PermNull")]
            row_wd: List[Optional[float]] = []
            for s in range(n_samples):
                ca, cb = ext_fn(slots_90[f"{oid_c}__C_A"][s]), ext_fn(slots_90[f"{oid_c}__C_B"][s])
                pa, pb = ext_fn(slots_90[f"{oid_p}__C_A"][s]), ext_fn(slots_90[f"{oid_p}__C_B"][s])
                row_wd.append(None if None in (ca, cb, pa, pb) else (0.5 * (float(ca) + float(cb)) - 0.5 * (float(pa) + float(pb))))
            wd_grid[draw] = row_wd
        within_draw[mname] = compute_hierarchical_contrast_stats(wd_grid, ["P1", "P2"], n_samples=n_samples)

    common_summaries: Optional[Dict[str, Any]] = None
    common_by_draw_arm: Optional[Dict[str, Any]] = None
    quarantined_common_diag: Optional[Dict[str, Any]] = None
    perm_acc_crosscheck: Optional[Dict[str, Any]] = None
    card2b_repro_audit: Optional[Dict[str, Any]] = None

    if auth_mode == "full_9n9c_with_common":
        nat_contacts = layer1_report["native_chain_bijection_table"]["native_pr_contacts_fp64"]
        nat_iface_keys = set(nat_contacts.keys())
        cm_ep = proj["common_mask_endpoints_by_entity"]
        exp_denoms = proj["iface_denoms_precheck"]
        raw_common_by_draw: Dict[str, Any] = {}
        perm_acc_crosscheck = {}
        discrepancies: List[Dict[str, Any]] = []

        for draw in ("P1", "P2"):
            # Require exact case-sensitive native PR interface key set (NO silent missing interface key!)
            _require(set(exp_denoms[draw].keys()) == nat_iface_keys,
                     f"Projection iface_denoms_precheck[{draw}] keys {sorted(exp_denoms[draw].keys())} != native PR keys {sorted(nat_iface_keys)}")

            oid_perm = by_draw_arm[(draw, "PermNull")]
            l1_perm_sat = int(layer1_report["packets_native_restraint_satisfaction"][oid_perm]["C_native_satisfaction"]["n_satisfied_le_upper"])
            proj_perm_sat = int(proj["perm_accidental_sat_le_18A_count"][draw])
            perm_match = (l1_perm_sat == proj_perm_sat)
            perm_acc_crosscheck[draw] = {
                "opaque_id": oid_perm,
                "projected_accidental_sat_le_18A": proj_perm_sat,
                "layer1_computed_sat_le_18A": l1_perm_sat,
                "exact_match": perm_match,
            }
            if not perm_match:
                discrepancies.append({
                    "kind": "perm_accidental_sat_mismatch", "draw": draw, "opaque_id": oid_perm,
                    "computed": l1_perm_sat, "expected": proj_perm_sat,
                })

            # Strict direct access (NO silent .get("0", []) fallback! §148.3)
            cp = cm_ep[draw]["prot"]["0"]
            cr = cm_ep[draw]["rna"]["1"]
            draw_entry: Dict[str, Any] = {"common_endpoints": {"prot": cp, "rna": cr}}
            for rad, rlbl in ((2, "common_pm2"), (4, "common_pm4")):
                denom_check = compute_masked_fnat_precision_dual_iface(nat_contacts, None, cp, cr, rad, mask_name=rlbl)
                denom_audit = {}
                for ik, iv in sorted(denom_check["per_interface"].items()):
                    exp_tot = int(exp_denoms[draw][ik]["total"])
                    exp_kept = int(exp_denoms[draw][ik][rlbl])
                    tot_match = (int(iv["total_native"]) == exp_tot)
                    kept_match = (int(iv["kept_denominator"]) == exp_kept)
                    denom_audit[ik] = {
                        "total_computed": int(iv["total_native"]), "total_expected": exp_tot, "total_match": tot_match,
                        "kept_computed": int(iv["kept_denominator"]), "kept_expected": exp_kept, "kept_match": kept_match,
                    }
                    if rlbl == "common_pm2" and not tot_match:
                        discrepancies.append({
                            "kind": "iface_total_denom_mismatch", "draw": draw, "iface": ik,
                            "computed": int(iv["total_native"]), "expected": exp_tot,
                        })
                    if not kept_match:
                        discrepancies.append({
                            "kind": f"iface_{rlbl}_denom_mismatch", "draw": draw, "iface": ik,
                            "computed": int(iv["kept_denominator"]), "expected": exp_kept,
                        })

                by_role_draw: Dict[str, Any] = {"native_denom_audit": denom_audit}
                for arm_nm in ("Clean", "PermNull"):
                    oid = by_draw_arm[(draw, arm_nm)]
                    by_role_draw[arm_nm] = {}
                    for role in ("U", "B", "C_A", "C_B", "W_A", "W_B"):
                        ak = role if role in ("U", "B") else f"{oid}__{role}"
                        arr_c: List[Dict[str, Any]] = []
                        for s in range(n_samples):
                            urec = unique_80[slots_90[ak][s]["slot_tag"]]
                            pred_c = urec["primary"]["pred_pr_contacts_fp64"] if urec["primary_valid"] else None
                            arr_c.append(compute_masked_fnat_precision_dual_iface(nat_contacts, pred_c, cp, cr, rad, mask_name=rlbl))
                        by_role_draw[arm_nm][role] = arr_c
                draw_entry[rlbl] = by_role_draw
            raw_common_by_draw[draw] = draw_entry

        raw_common_summaries: Dict[str, Any] = {}
        for rlbl in ("common_pm2", "common_pm4"):
            raw_common_summaries[rlbl] = {}
            for mode_k in ("pooled_contact_weighted_fnat_exact", "interface_equal_fnat_exact"):
                for arm_nm in ("Clean", "PermNull"):
                    for cname, rL, rR in (("C_minus_B", "C", "B"), ("C_minus_W", "C", "W"), ("C_minus_U", "C", "U")):
                        fg: Dict[str, List[Optional[Fraction]]] = {}
                        for draw in ("P1", "P2"):
                            row_f: List[Optional[Fraction]] = []
                            for s in range(n_samples):
                                def _gf(rn: str) -> Optional[Fraction]:
                                    if rn in ("U", "B"):
                                        st = raw_common_by_draw[draw][rlbl][arm_nm][rn][s][mode_k]
                                        return None if st is None else Fraction(st)
                                    sa = raw_common_by_draw[draw][rlbl][arm_nm][f"{rn}_A"][s][mode_k]
                                    sb = raw_common_by_draw[draw][rlbl][arm_nm][f"{rn}_B"][s][mode_k]
                                    return None if (sa is None or sb is None) else ((Fraction(sa) + Fraction(sb)) / Fraction(2, 1))
                                fl, fr = _gf(rL), _gf(rR)
                                row_f.append(None if (fl is None or fr is None) else (fl - fr))
                            fg[draw] = row_f
                        raw_common_summaries[rlbl][f"{arm_nm}__{mode_k}__{cname}"] = compute_exact_fraction_hierarchical_contrast(fg, ["P1", "P2"], n_samples=n_samples)

                fg_wd: Dict[str, List[Optional[Fraction]]] = {}
                for draw in ("P1", "P2"):
                    row_wd_f: List[Optional[Fraction]] = []
                    for s in range(n_samples):
                        ca = raw_common_by_draw[draw][rlbl]["Clean"]["C_A"][s][mode_k]
                        cb = raw_common_by_draw[draw][rlbl]["Clean"]["C_B"][s][mode_k]
                        pa = raw_common_by_draw[draw][rlbl]["PermNull"]["C_A"][s][mode_k]
                        pb = raw_common_by_draw[draw][rlbl]["PermNull"]["C_B"][s][mode_k]
                        row_wd_f.append(None if None in (ca, cb, pa, pb) else (((Fraction(ca) + Fraction(cb)) - (Fraction(pa) + Fraction(pb))) / Fraction(2, 1)))
                    fg_wd[draw] = row_wd_f
                raw_common_summaries[rlbl][f"within_draw_Clean_minus_PermNull__{mode_k}"] = compute_exact_fraction_hierarchical_contrast(fg_wd, ["P1", "P2"], n_samples=n_samples)

        blocked = len(discrepancies) > 0
        card2b_repro_audit = {
            "card2b_repro_claim_blocked": blocked,
            "quarantine_status": "DISCREPANCY_BLOCKED_QUARANTINED_NO_FILTER_ADJUSTMENT" if blocked else "VERIFIED_MATCH",
            "n_discrepancies": len(discrepancies),
            "discrepancies": discrepancies,
            "all_total_denoms_match": all(d["kind"] != "iface_total_denom_mismatch" for d in discrepancies),
            "all_common_pm2_denoms_match": all(d["kind"] != "iface_common_pm2_denom_mismatch" for d in discrepancies),
            "all_common_pm4_denoms_match": all(d["kind"] != "iface_common_pm4_denom_mismatch" for d in discrepancies),
            "all_perm_acc_match": all(d["kind"] != "perm_accidental_sat_mismatch" for d in discrepancies),
        }
        if blocked:
            # Explicit block & quarantine on discrepancy — NEVER adjust filters to match (§148.3)!
            common_summaries = None
            common_by_draw_arm = None
            quarantined_common_diag = {
                "quarantine_reason": "Card #2B denom or PermNull accidental_sat discrepancy detected; reproduction claim strictly blocked and isolated without filter modification.",
                "summaries_exact": raw_common_summaries,
                "by_draw_arm": raw_common_by_draw,
            }
        else:
            common_summaries = raw_common_summaries
            common_by_draw_arm = raw_common_by_draw
            quarantined_common_diag = None

    cl_pr = stratified["Clean"]["metrics"]["PR_DockQ_equal2"]
    cl_rna_tm = stratified["Clean"]["metrics"]["RNA_TM_C3p_Lnat"]["contrasts"]["C_minus_B"]["complete_mean"]
    cl_rna_ld = stratified["Clean"]["metrics"]["RNA_lDDT_C1p"]["contrasts"]["C_minus_B"]["complete_mean"]
    dtree = classify_decision_tree_d0_to_d5(
        layer2_available=True,
        overall_cb=ov_pr["joint_effective_intersection"]["C_minus_B_on_joint"],
        overall_cw=ov_pr["joint_effective_intersection"]["C_minus_W_on_joint"],
        overall_joint_n_valid=ov_pr["joint_effective_intersection"]["n_valid_joint_cells"],
        clean_cb=cl_pr["joint_effective_intersection"]["C_minus_B_on_joint"],
        clean_cw=cl_pr["joint_effective_intersection"]["C_minus_W_on_joint"],
        clean_joint_n_valid=cl_pr["joint_effective_intersection"]["n_valid_joint_cells"],
        within_draw_clean_minus_perm=within_draw["PR_DockQ_equal2"],
        overall_rna_tm_cb=ov_rna_tm,
        overall_rna_lddt_cb=ov_rna_ld,
        clean_rna_tm_cb=cl_rna_tm,
        clean_rna_lddt_cb=cl_rna_ld,
    )

    return {
        "schema": "phase5_card3_stage1c_layer2_stratified_v1",
        "layer1_sha256": layer1_sha256,
        "layer2_mode": auth_mode,
        "projection_sha256": proj_sha,
        "source_sealed_manifest_sha256": proj["source_sealed_manifest_sha256"],
        "public_summary_sha256": proj["public_summary_sha256"],
        "opaque_to_grid": o2g,
        "stratum_x_draw_table": stratum_x_draw,
        "perm_accidental_sat_crosscheck": perm_acc_crosscheck,
        "card2b_repro_audit": card2b_repro_audit,
        "non_independence_notice": "Layer-2 reuses the exact same scored 80/90 observations from Layer-1; it is stratification, NOT independent validation.",
        "decision_tree": dtree,
        "stratified_summaries": stratified,
        "within_draw_clean_minus_permnull": within_draw,
        "common_mask_fnat_summaries_exact": common_summaries,
        "common_mask_fnat_by_draw_arm": common_by_draw_arm,
        "quarantined_common_mask_diagnostics": quarantined_common_diag,
    }


# ---------------------------------------------------------------------------
# Unified Atomic 0444 Pipeline (Pre-Check -> Stage -> Roundtrip -> Post-Read Snap -> Commit)
# & Ironclad Complete Semantic Roundtrip Verifier (ROUNDTRIP_TOL = 1e-13)
# ---------------------------------------------------------------------------

def _deep_close_equal(a: Any, b: Any, tol: float = ROUNDTRIP_TOL) -> bool:
    if type(a) is bool or type(b) is bool:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_deep_close_equal(a[k], b[k], tol=tol) for k in a.keys())
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_deep_close_equal(x, y, tol=tol) for x, y in zip(a, b))
    return a == b


def verify_published_stage1c_bundle_roundtrip(
    out_dir: Path,
    *,
    projection_path: Optional[Path] = None,
    expected_projection_sha256: Optional[str] = None,
    expected_projection_auth_mode: Optional[str] = None,
    expected_source_sealed_manifest_sha256: Optional[str] = None,
    expected_public_summary_sha256: Optional[str] = None,
    expected_duplicate_pairs: Tuple[Tuple[str, str], ...] = (("pkt_01__C_A", "pkt_06__W_A"), ("pkt_01__C_B", "pkt_06__W_B")),
    n_samples: int = 5,
) -> Dict[str, Any]:
    """Ironclad standalone read-back & full semantic re-aggregation verifier (§148.5):
      - Checks exact published file set & 0444 permissions + manifest SHA/sizes.
      - Re-runs `select_global_homomer_bijection` on every 80-slot M0/M1 raw DockQ dict & verifies
        `primary.pr_dockq_equal2`, `full_ba1_total_dockq`, `interfaces_by_native_label`, sensitivities.
      - Re-verifies EVERY 80 -> 90 slot field (`coord_sha256`, `unique_coord_group_id`, arm consistency,
        duplicate tensor pairs, and all 22 scalar fields).
      - Rebuilds COMPLETE `mapping_audit` (counts + `primary_map_freq_by_arm` for all 18 arms + `capri`).
      - Rebuilds `own_mask_fnat_by_packet` & `own_mask_fnat_summaries_exact` directly from raw native
        FP64 contacts, pred FP64 contacts, and `packets_native_restraint_satisfaction` endpoints!
      - Rebuilds `paired_window_deltas_by_arm` & `paired_window_deltas_summary` directly from raw windows!
      - Rebuilds ALL 22 `opaque_4packet_summaries` at `ROUNDTRIP_TOL = 1e-13` (< `1e-12` tie boundary!).
      - Feeds REBUILT Layer-1 summaries into rebuilt Layer-2 & `D0-D5` with strict projection binding!
    """
    _reject_optimized_mode()
    man_p = out_dir / "PUBLISH_MANIFEST.json"
    l1_p = out_dir / "stage1c_layer1_opaque_report.json"
    l2_p = out_dir / "stage1c_layer2_stratified_report.json"
    _require(man_p.exists() and l1_p.exists() and l2_p.exists(), "Missing published Stage-1C bundle files")
    dir_entries = {p.name for p in out_dir.iterdir()}
    _require(dir_entries == {"PUBLISH_MANIFEST.json", "stage1c_layer1_opaque_report.json", "stage1c_layer2_stratified_report.json"},
             f"Unexpected extra entries in Stage-1C bundle dir: {sorted(dir_entries)}")
    for fp in (man_p, l1_p, l2_p):
        mode = stat.S_IMODE(fp.stat().st_mode)
        _require(mode == 0o444, f"{fp.name} mode={oct(mode)} != 0o444")

    man = json.loads(man_p.read_text(encoding="utf-8"))
    _require(man.get("schema") == "phase5_card3_stage1c_publish_manifest_v1", "Bad manifest schema")
    _require(man.get("status") == "PUBLISHED_0444_VERIFIED", "Bad manifest status")
    _require(set(man.get("files", {}).keys()) == {"stage1c_layer1_opaque_report.json", "stage1c_layer2_stratified_report.json"}, "Bad manifest file keys")
    for fn, fp in (("stage1c_layer1_opaque_report.json", l1_p), ("stage1c_layer2_stratified_report.json", l2_p)):
        ent = man["files"][fn]
        raw = fp.read_bytes()
        _require(ent.get("mode") == "0444" and len(raw) == int(ent["size_bytes"]) and sha256_bytes(raw) == str(ent["sha256"]), f"{fn} manifest mismatch")

    l1 = json.loads(l1_p.read_text(encoding="utf-8"))
    l2 = json.loads(l2_p.read_text(encoding="utf-8"))
    l1_sha = man["files"]["stage1c_layer1_opaque_report.json"]["sha256"]
    _require(l2.get("layer1_sha256") == l1_sha, "Layer-2 layer1_sha256 mismatch vs sealed Layer-1")
    _require(man.get("layer2_mode") == l2.get("layer2_mode"), "Manifest layer2_mode mismatch")
    _require(man.get("decision_bucket") == l2["decision_tree"]["bucket"], "Manifest decision_bucket mismatch")

    if l2["layer2_mode"] == "no_projection":
        _require(projection_path is None, "projection_path passed when bundle is in no_projection mode")
    else:
        _require(projection_path is not None, f"projection_path required to roundtrip-verify bundle in mode {l2['layer2_mode']}")
        _require(expected_projection_sha256 is not None and expected_projection_auth_mode is not None,
                 "expected_projection_sha256 & expected_projection_auth_mode required to roundtrip-verify Layer-2 projection")

    pids = list(l1["packet_ids"])
    expected_arm_keys = ["U", "B"] + [f"{pid}__{role}" for pid in pids for role in ("C_A", "C_B", "W_A", "W_B")]
    slots_90 = l1["slots_90_by_arm"]
    unique_80 = l1["unique_slot_records_80"]
    ft1 = int(l1["provenance"]["fixed_top1_idx_U_reverified"])
    pr1_lk, pr2_lk = l1["native_chain_bijection_table"]["pr_iface_label_keys"]
    pp_lk = l1["native_chain_bijection_table"]["pp_iface_label_key"]
    nat_contacts = l1["native_chain_bijection_table"]["native_pr_contacts_fp64"]

    # (A) Full 80-slot raw DockQ -> selection -> primary / sensitivity re-verification!
    for stag, urec in unique_80.items():
        _require(urec["slot_tag"] == stag, f"80-slot tag mismatch {stag}")
        re_sel = select_global_homomer_bijection(urec["M0_dockq_raw"], urec["M1_dockq_raw"], pr_alias_keys=("XZ", "YZ"), pp_alias_key="XY")
        _require(_deep_close_equal(re_sel, urec["mapping_selection"], tol=ROUNDTRIP_TOL), f"80-slot mapping_selection tamper on {stag}")
        _require(bool(urec["primary_valid"]) == bool(re_sel["primary_valid"]), f"80-slot primary_valid tamper on {stag}")
        _require(_deep_close_equal(urec["sensitivity_fixed_M0_pr_dockq_equal2"], re_sel["M0_summary"]["pr_dockq_equal2"], tol=ROUNDTRIP_TOL), f"80-slot M0 sens tamper on {stag}")
        _require(_deep_close_equal(urec["sensitivity_fixed_M1_pr_dockq_equal2"], re_sel["M1_summary"]["pr_dockq_equal2"], tol=ROUNDTRIP_TOL), f"80-slot M1 sens tamper on {stag}")
        exp_s1_q = re_sel[f"{re_sel['s_map_1_selected_map']}_summary"]["pr_dockq_equal2"] if re_sel["s_map_1_full_ba1_defined"] else None
        _require(_deep_close_equal(urec["sensitivity_s_map_1_pr_dockq_equal2"], exp_s1_q, tol=ROUNDTRIP_TOL), f"80-slot S_MAP_1 tamper on {stag}")
        if re_sel["primary_valid"]:
            pm = re_sel["primary_selected_map"]
            pms = re_sel[f"{pm}_summary"]
            pm_raw = urec[f"{pm}_dockq_raw"]["interfaces"]
            prim = urec["primary"]
            _require(isinstance(prim, Mapping), f"80-slot missing primary on {stag}")
            _require(_deep_close_equal(prim["pr_dockq_equal2"], pms["pr_dockq_equal2"], tol=ROUNDTRIP_TOL), f"80-slot primary.pr_dockq_equal2 tamper on {stag}")
            _require(_deep_close_equal(prim["full_ba1_total_dockq"], pms["full_ba1_total_dockq"], tol=ROUNDTRIP_TOL), f"80-slot primary.full_ba1_total_dockq tamper on {stag}")
            for ak_i, l_i in (("XZ", pr1_lk), ("YZ", pr2_lk), ("XY", pp_lk)):
                if ak_i in pm_raw:
                    _require(l_i in prim["interfaces_by_native_label"], f"80-slot missing label iface {l_i} on {stag}")
                    for fk in ("DockQ", "fnat", "iRMSD", "LRMSD"):
                        _require(_deep_close_equal(prim["interfaces_by_native_label"][l_i][fk], pm_raw[ak_i][fk], tol=ROUNDTRIP_TOL), f"80-slot iface {l_i}.{fk} tamper on {stag}")
                    exp_3t = _dockq_3terms(pm_raw[ak_i]) if _iface_all_4_finite(pm_raw[ak_i]) else None
                    _require(_deep_close_equal(prim["interfaces_by_native_label"][l_i]["dockq_3terms"], exp_3t, tol=ROUNDTRIP_TOL), f"80-slot dockq_3terms tamper on {stag}")
        else:
            _require(urec["primary"] is None, f"80-slot invalid slot {stag} must have primary=None")

    # (B) Full 80 -> 90 slot consistency, coord_sha256, unique_coord_group_id, & duplicate pair checks!
    _require(set(slots_90.keys()) == set(expected_arm_keys), f"90-slot arm keys mismatch: {sorted(slots_90.keys())}")
    arm_ug_map: Dict[str, str] = {}
    arm_sha_map: Dict[str, str] = {}
    for ak in expected_arm_keys:
        arr = slots_90[ak]
        _require(isinstance(arr, list) and len(arr) == n_samples, f"90-slot len mismatch on {ak}")
        arm_ug = arr[0]["unique_coord_group_id"]
        arm_sha = arr[0]["coord_sha256"]
        arm_ug_map[ak] = arm_ug
        arm_sha_map[ak] = arm_sha
        for s, sl in enumerate(arr):
            _require(sl["arm_key"] == ak and int(sl["sample_idx"]) == s, f"90-slot key/idx tamper on {ak}[{s}]")
            _require(sl["unique_coord_group_id"] == arm_ug and sl["coord_sha256"] == arm_sha, f"90-slot intra-arm group/SHA mismatch on {ak}[{s}]")
            exp_tag = f"{arm_ug}__s{s}"
            _require(sl["slot_tag"] == exp_tag and exp_tag in unique_80, f"90-slot slot_tag tamper on {ak}[{s}]")
            urec = unique_80[exp_tag]
            _require(sl["unique_coord_group_id"] == urec["unique_coord_group_id"] and sl["coord_sha256"] == urec["coord_sha256"],
                     f"90-slot coord_sha256/group mismatch vs 80-slot on {ak}[{s}]")
            pm = urec["mapping_selection"]["primary_selected_map"]
            pms = urec["mapping_selection"][f"{pm}_summary"] if urec["primary_valid"] else None
            expected_sl_fields = {
                "primary_valid": urec["primary_valid"],
                "primary_selected_map": pm,
                "pr_dockq_equal2": None if not urec["primary_valid"] else urec["primary"]["pr_dockq_equal2"],
                "s_map_1_pr_dockq_equal2": urec["sensitivity_s_map_1_pr_dockq_equal2"],
                "fixed_M0_pr_dockq_equal2": urec["sensitivity_fixed_M0_pr_dockq_equal2"],
                "fixed_M1_pr_dockq_equal2": urec["sensitivity_fixed_M1_pr_dockq_equal2"],
                "pr1_dockq": None if not urec["primary_valid"] else urec["primary"]["interfaces_by_native_label"][pr1_lk]["DockQ"],
                "pr2_dockq": None if not urec["primary_valid"] else urec["primary"]["interfaces_by_native_label"][pr2_lk]["DockQ"],
                "pr_fnat_equal2": None if pms is None else pms["pr_fnat_equal2"],
                "pr_irmsd_equal2": None if pms is None else pms["pr_irmsd_equal2"],
                "pr_lrmsd_equal2": None if pms is None else pms["pr_lrmsd_equal2"],
                "pp_dockq": (urec["primary"]["interfaces_by_native_label"][pp_lk]["DockQ"] if (urec["primary_valid"] and _iface_all_4_finite(urec["primary"]["interfaces_by_native_label"].get(pp_lk))) else None),
                "rna_tm_c3p_lnat": urec["internal_rna"]["tm_c3p_lnat"]["tm_score"],
                "rna_tm_c3p_lfull": urec["internal_rna"]["tm_c3p_lfull"]["tm_score"],
                "rna_tm_c1p_lnat": urec["internal_rna"]["tm_c1p_lnat"]["tm_score"],
                "rna_lddt_c1p": urec["internal_rna"]["lddt_c1p"]["lddt"],
                "rna_lddt_c3p": urec["internal_rna"]["lddt_c3p"]["lddt"],
                "rna_rmsd_c3p_A": urec["internal_rna"]["kabsch_rmsd_c3p_A"],
                "rna_L9_med_rmsd_c3p_A": urec["internal_rna"]["contiguous_windows_c3p"]["L9"]["median_A"],
                "prot_lddt_ca_equal2": None if not urec["primary_valid"] else urec["primary"]["protein_fold"]["prot_lddt_ca_equal2"],
                "homodimer_ca_rmsd_A": None if not urec["primary_valid"] else urec["primary"]["protein_fold"]["homodimer_ca_rmsd_A"],
                "rna_frame_rmsd_c3p_A": None if not urec["primary_valid"] else urec["primary"]["protein_frame_rna_c3p"]["rna_frame_rmsd_A"],
                "rna_com_err_c3p_A": None if not urec["primary_valid"] else urec["primary"]["protein_frame_rna_c3p"]["rna_com_err_A"],
                "rna_frame_centered_rmsd_c3p_A": None if not urec["primary_valid"] else urec["primary"]["protein_frame_rna_c3p"]["rna_frame_centered_rmsd_A"],
            }
            for fk, fv in expected_sl_fields.items():
                _require(_deep_close_equal(sl.get(fk), fv, tol=ROUNDTRIP_TOL), f"80->90 field tamper on {ak}[{s}].{fk}")
    for a1, a2 in expected_duplicate_pairs:
        _require(arm_ug_map[a1] == arm_ug_map[a2] and arm_sha_map[a1] == arm_sha_map[a2], f"90-slot duplicate pair mismatch ({a1},{a2})")

    # (C) Complete mapping_audit rebuild (counts + primary_map_freq_by_arm + capri_descriptive_by_role)!
    rebuilt_map_freq = {
        ak: dict(Counter((INVALID_MAP_BUCKET if sl["primary_selected_map"] is None else str(sl["primary_selected_map"])) for sl in slots_90[ak]))
        for ak in expected_arm_keys
    }
    rebuilt_capri: Dict[str, Dict[str, int]] = {}
    for role in ("U", "B", "C_A", "C_B", "W_A", "W_B"):
        vals = [sl["pr_dockq_equal2"] for sl in slots_90[role]] if role in ("U", "B") else [
            sl["pr_dockq_equal2"] for pid in pids for sl in slots_90[f"{pid}__{role}"]
        ]
        rebuilt_capri[role] = {
            "n_total": len(vals), "n_valid": sum(1 for v in vals if v is not None),
            "ge_0p23": sum(1 for v in vals if v is not None and v >= 0.23),
            "ge_0p49": sum(1 for v in vals if v is not None and v >= 0.49),
            "ge_0p80": sum(1 for v in vals if v is not None and v >= 0.80),
        }
    rebuilt_mapping_audit = {
        "n_unique_tensor_group_slots": len(unique_80),
        "n_primary_valid_of_80": sum(1 for r in unique_80.values() if r["primary_valid"]),
        "n_s_map_1_defined_of_80": sum(1 for r in unique_80.values() if r["mapping_selection"]["s_map_1_full_ba1_defined"] is True),
        "n_s_map_1_disagrees_with_primary": sum(1 for r in unique_80.values() if r["mapping_selection"]["s_map_1_disagrees_with_primary"] is True),
        "n_slots_with_nonfinite_score_sanitized": sum(1 for r in unique_80.values() if len(r["nonfinite_score_sanitization_audit"]) > 0),
        "primary_map_freq_by_arm": rebuilt_map_freq,
        "capri_descriptive_by_role": rebuilt_capri,
    }
    _require(rebuilt_mapping_audit == l1["mapping_audit"], "Layer-1 mapping_audit semantic tamper detected!")

    # (D) Rebuild own_mask_fnat_by_packet & own_mask_fnat_summaries_exact from raw contacts & restraint endpoints!
    rebuilt_own_by_pkt: Dict[str, Any] = {}
    for pid in pids:
        c_items = l1["packets_native_restraint_satisfaction"][pid]["C_native_satisfaction"]["items"]
        exp_own_prot = sorted({int(it["res_a_1b"]) for it in c_items})
        exp_own_rna = sorted({int(it["res_b_1b"]) for it in c_items})
        pkt_own: Dict[str, Any] = {"own_endpoints": {"prot": exp_own_prot, "rna": exp_own_rna}}
        for rad, rlbl in ((2, "own_pm2"), (4, "own_pm4")):
            by_role: Dict[str, List[Dict[str, Any]]] = {}
            for role in ("U", "B", "C_A", "C_B", "W_A", "W_B"):
                ak = role if role in ("U", "B") else f"{pid}__{role}"
                by_role[role] = []
                for s in range(n_samples):
                    urec = unique_80[slots_90[ak][s]["slot_tag"]]
                    pred_c = urec["primary"]["pred_pr_contacts_fp64"] if urec["primary_valid"] else None
                    by_role[role].append(compute_masked_fnat_precision_dual_iface(nat_contacts, pred_c, exp_own_prot, exp_own_rna, rad, mask_name=rlbl))
            pkt_own[rlbl] = by_role
        rebuilt_own_by_pkt[pid] = pkt_own
    _require(_deep_close_equal(rebuilt_own_by_pkt, l1["own_mask_fnat_by_packet"], tol=ROUNDTRIP_TOL), "Layer-1 own_mask_fnat_by_packet raw-contact/endpoint tamper detected!")

    rebuilt_own_summaries: Dict[str, Any] = {}
    for rlbl in ("own_pm2", "own_pm4"):
        rebuilt_own_summaries[rlbl] = {}
        for mode_k in ("pooled_contact_weighted_fnat_exact", "interface_equal_fnat_exact"):
            for cname, rL, rR in (("C_minus_B", "C", "B"), ("C_minus_W", "C", "W"), ("C_minus_U", "C", "U")):
                fgrid: Dict[str, List[Optional[Fraction]]] = {}
                for pid in pids:
                    row_f: List[Optional[Fraction]] = []
                    for s in range(n_samples):
                        def _gf(rn: str) -> Optional[Fraction]:
                            if rn in ("U", "B"):
                                st = rebuilt_own_by_pkt[pid][rlbl][rn][s][mode_k]
                                return None if st is None else Fraction(st)
                            sa = rebuilt_own_by_pkt[pid][rlbl][f"{rn}_A"][s][mode_k]
                            sb = rebuilt_own_by_pkt[pid][rlbl][f"{rn}_B"][s][mode_k]
                            return None if (sa is None or sb is None) else ((Fraction(sa) + Fraction(sb)) / Fraction(2, 1))
                        fl, fr = _gf(rL), _gf(rR)
                        row_f.append(None if (fl is None or fr is None) else (fl - fr))
                    fgrid[pid] = row_f
                rebuilt_own_summaries[rlbl][f"{mode_k}__{cname}"] = compute_exact_fraction_hierarchical_contrast(fgrid, pids, n_samples=n_samples)
    _require(_deep_close_equal(rebuilt_own_summaries, l1["own_mask_fnat_summaries_exact"], tol=ROUNDTRIP_TOL), "Layer-1 own_mask_fnat_summaries_exact tamper detected!")

    # (E) Rebuild paired same-start sliding-window deltas directly from raw windows!
    rebuilt_pw_arm, rebuilt_pw_sum = _compute_paired_window_deltas_bundle(slots_90, unique_80, expected_arm_keys, pids, n_samples=n_samples)
    _require(_deep_close_equal(rebuilt_pw_arm, l1["paired_window_deltas_by_arm"], tol=ROUNDTRIP_TOL), "Layer-1 paired_window_deltas_by_arm tamper detected!")
    _require(_deep_close_equal(rebuilt_pw_sum, l1["paired_window_deltas_summary"], tol=ROUNDTRIP_TOL), "Layer-1 paired_window_deltas_summary tamper detected!")

    # (F) Rebuild ALL 22 opaque_4packet_summaries at ROUNDTRIP_TOL = 1e-13 AND feed REBUILT Layer-1 into Layer-2!
    all_22_specs = [
        ("PR_DockQ_equal2", lambda x: x["pr_dockq_equal2"]),
        ("S_MAP_1_PR_DockQ_equal2", lambda x: x["s_map_1_pr_dockq_equal2"]),
        ("S_MAP_2_FixedM0_PR_DockQ_equal2", lambda x: x["fixed_M0_pr_dockq_equal2"]),
        ("S_MAP_3_FixedM1_PR_DockQ_equal2", lambda x: x["fixed_M1_pr_dockq_equal2"]),
        ("PR1_DockQ", lambda x: x["pr1_dockq"]),
        ("PR2_DockQ", lambda x: x["pr2_dockq"]),
        ("PR_fnat_equal2", lambda x: x["pr_fnat_equal2"]),
        ("PR_iRMSD_equal2", lambda x: x["pr_irmsd_equal2"]),
        ("PR_LRMSD_equal2", lambda x: x["pr_lrmsd_equal2"]),
        ("PP_DockQ", lambda x: x["pp_dockq"]),
        ("RNA_TM_C3p_Lnat", lambda x: x["rna_tm_c3p_lnat"]),
        ("RNA_TM_C3p_Lfull", lambda x: x["rna_tm_c3p_lfull"]),
        ("RNA_TM_C1p_Lnat", lambda x: x["rna_tm_c1p_lnat"]),
        ("RNA_lDDT_C1p", lambda x: x["rna_lddt_c1p"]),
        ("RNA_lDDT_C3p", lambda x: x["rna_lddt_c3p"]),
        ("RNA_Kabsch_RMSD_C3p_A", lambda x: x["rna_rmsd_c3p_A"]),
        ("RNA_L9_Med_RMSD_C3p_A", lambda x: x["rna_L9_med_rmsd_c3p_A"]),
        ("Prot_lDDT_CA_equal2", lambda x: x["prot_lddt_ca_equal2"]),
        ("Homodimer_CA_RMSD_A", lambda x: x["homodimer_ca_rmsd_A"]),
        ("RNA_Frame_RMSD_C3p_A", lambda x: x["rna_frame_rmsd_c3p_A"]),
        ("RNA_COM_Err_C3p_A", lambda x: x["rna_com_err_c3p_A"]),
        ("RNA_Frame_Centered_RMSD_C3p_A", lambda x: x["rna_frame_centered_rmsd_c3p_A"]),
    ]
    rebuilt_summaries: Dict[str, Any] = {}
    for mname, ext_fn in all_22_specs:
        reb = _compute_contrast_bundle_for_metric(slots_90, pids, ext_fn, metric_is_packet_independent=True, fixed_top1_idx_U=ft1, n_samples=n_samples)
        _require(_deep_close_equal(reb, l1["opaque_4packet_summaries"][mname], tol=ROUNDTRIP_TOL), f"Layer-1 semantic re-aggregation mismatch on {mname}")
        rebuilt_summaries[mname] = reb

    # Feed REBUILT Layer-1 summaries into Layer-2 & D0-D5!
    l1_rebuilt_for_l2 = dict(l1)
    l1_rebuilt_for_l2["opaque_4packet_summaries"] = rebuilt_summaries
    l1_rebuilt_for_l2["mapping_audit"] = rebuilt_mapping_audit
    l1_rebuilt_for_l2["own_mask_fnat_by_packet"] = rebuilt_own_by_pkt
    l1_rebuilt_for_l2["own_mask_fnat_summaries_exact"] = rebuilt_own_summaries

    rebuilt_l2 = run_stage1c_layer2_core(
        l1_rebuilt_for_l2, l1_sha,
        projection_path=projection_path,
        expected_projection_sha256=expected_projection_sha256,
        expected_projection_auth_mode=expected_projection_auth_mode,
        expected_source_sealed_manifest_sha256=expected_source_sealed_manifest_sha256,
        expected_public_summary_sha256=expected_public_summary_sha256,
        n_samples=n_samples,
    )
    _require(_deep_close_equal(rebuilt_l2, l2, tol=ROUNDTRIP_TOL), "Layer-2 semantic re-aggregation mismatch vs published Layer-2 report!")

    return {
        "roundtrip_ok": True, "all_0444": True, "tol": ROUNDTRIP_TOL,
        "layer1_sha256": l1_sha,
        "layer2_sha256": man["files"]["stage1c_layer2_stratified_report.json"]["sha256"],
        "layer2_mode": l2["layer2_mode"],
        "decision_bucket": l2["decision_tree"]["bucket"],
    }


def execute_stage1c_pipeline_atomic_0444(
    *,
    out_dir: Path,
    stage1_dir: Path,
    stage1b_dir: Path,
    blind_packets_path: Path,
    blind_inputs_manifest_path: Path,
    native_cif_path: Path,
    expected_cif_sha256: Optional[str] = None,
    projection_path: Optional[Path] = None,
    expected_projection_sha256: Optional[str] = None,
    expected_projection_auth_mode: Optional[str] = None,
    expected_source_sealed_manifest_sha256: Optional[str] = None,
    expected_public_summary_sha256: Optional[str] = None,
    required_projection_parent_container: Optional[Path] = None,
    staged_ref_policy: Optional[Mapping[str, Any]] = None,
    expected_pids: Tuple[str, ...] = EXPECTED_SELECTED_OIDS,
    expected_stage1_shas: Optional[Mapping[str, str]] = None,
    expected_stage1b_shas: Optional[Mapping[str, str]] = None,
    expected_public_shas: Optional[Mapping[str, str]] = None,
    verify_prelock_shas: bool = False,
    verify_dockq_shas: bool = True,
    rna_full_len: int = 93,
    n_samples: int = 5,
    expected_n_unique_groups: int = 16,
    expected_duplicate_pairs: Tuple[Tuple[str, str], ...] = (("pkt_01__C_A", "pkt_06__W_A"), ("pkt_01__C_B", "pkt_06__W_B")),
    pre_commit_hook: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Unified Stage-1C Executor with strict access ordering & single rollback domain (§148.2):
      Phase 0: Reject `-O`, enforce `not out_dir.exists()` BEFORE opening ANY file (0 opens!).
      Phase 1: Validate ALL upstream files, production tensor SHAs, sequences, `fixed_top1_idx_U`,
               prelock/param_set.h, pinned worker SHA, pre-flight DockQ module SHAs, and pre-bound
               CIF/projection arguments BEFORE EVER opening `native_cif_path` or `projection_path`!
      Phase 2: Claim `out_dir` + private `.staging_stage1c` (0700) in ONE rollback domain:
                 - Open & verify `native_cif_path` -> run Layer-1 -> seal Layer-1 (`0444`) in staging;
                 - ONLY AFTER Layer-1 is sealed: snapshot & cryptographically verify `projection_path`
                   + its `0444` manifest -> run Layer-2 -> write `0444` Layer-2 & `PUBLISH_MANIFEST.json`;
                 - Run full ironclad `verify_published_stage1c_bundle_roundtrip` INSIDE staging;
                 - Run optional `pre_commit_hook` -> verify ALL read-only snapshots AFTER the very last read;
                 - Atomically `os.replace` into `out_dir` and remove staging;
                 - Any error after claiming `out_dir` wipes staging/partials leaving ONLY `0444 RUN_FAILED.json`!
    """
    _reject_optimized_mode()
    # Phase 0: Output exclusivity FIRST (zero files opened, zero mutation!)
    _require(not out_dir.exists(), f"Refusing to overwrite existing output directory: {out_dir}")

    # Phase 1: Upstream-only pre-validation (ZERO CIF opens, ZERO projection opens!)
    validated = prevalidate_stage1c_upstream_zero_cif_open(
        stage1_dir=stage1_dir,
        stage1b_dir=stage1b_dir,
        blind_packets_path=blind_packets_path,
        blind_inputs_manifest_path=blind_inputs_manifest_path,
        native_cif_path=native_cif_path,
        required_exact_cif_path=staged_ref_policy["exact_cif_path"] if staged_ref_policy is not None else None,
        expected_cif_sha256=expected_cif_sha256,
        projection_path=projection_path,
        expected_projection_sha256=expected_projection_sha256,
        expected_projection_auth_mode=expected_projection_auth_mode,
        expected_source_sealed_manifest_sha256=expected_source_sealed_manifest_sha256,
        expected_public_summary_sha256=expected_public_summary_sha256,
        required_projection_parent_container=required_projection_parent_container,
        expected_pids=expected_pids,
        expected_stage1_shas=expected_stage1_shas,
        expected_stage1b_shas=expected_stage1b_shas,
        expected_public_shas=expected_public_shas,
        verify_prelock_shas=verify_prelock_shas,
        verify_dockq_shas=verify_dockq_shas,
        n_samples=n_samples,
        expected_n_unique_groups=expected_n_unique_groups,
        expected_duplicate_pairs=expected_duplicate_pairs,
    )

    # Phase 2: Single rollback domain with private staging directory!
    out_dir.mkdir(parents=True, exist_ok=False)
    stage_dir = out_dir / ".staging_stage1c"
    committed = False
    full_snap = dict(validated["upstream_snap"])

    try:
        stage_dir.mkdir(mode=0o700, exist_ok=False)

        # Step 2A: If staged_ref_policy active, validate dir/entries/non-symlink/owner/mode & manifest BEFORE opening CIF! (§154.3)
        staged_ref_manifest_sha: Optional[str] = None
        if staged_ref_policy is not None:
            _require(expected_cif_sha256 is not None and _is_hex64(expected_cif_sha256), "staged_ref_policy requires valid expected_cif_sha256")
            _, ref_man_p = validate_staged_ref_dir_pre_open(
                native_cif_path.parent,
                expected_dir_modes=staged_ref_policy["expected_dir_modes"],
                expected_dir_uid=staged_ref_policy["expected_dir_uid"],
                expected_dir_gid=staged_ref_policy["expected_dir_gid"],
                expected_file_uid=staged_ref_policy["expected_file_uid"],
                expected_file_gid=staged_ref_policy["expected_file_gid"],
            )
            sref_rt = verify_staged_ref_only_dir(
                native_cif_path.parent,
                expected_cif_sha256=expected_cif_sha256,
                expected_projection_sha256=expected_projection_sha256,
                expected_dir_modes=staged_ref_policy["expected_dir_modes"],
                expected_dir_uid=staged_ref_policy["expected_dir_uid"],
                expected_dir_gid=staged_ref_policy["expected_dir_gid"],
                expected_file_uid=staged_ref_policy["expected_file_uid"],
                expected_file_gid=staged_ref_policy["expected_file_gid"],
                check_manifest_and_copy_bytes=True,
            )
            staged_ref_manifest_sha = sref_rt["manifest_sha256"]
            # Include staged PUBLISH_MANIFEST.json in full_snap for final P78 check alongside scored CIF copy!
            full_snap.update(_snapshot_files([ref_man_p]))

        # Open CIF ONLY NOW -> Layer-1 -> seal 0444 Layer-1 in staging
        layer1_report, cif_snap = run_stage1c_layer1_from_validated(
            validated,
            native_cif_path=native_cif_path,
            expected_cif_sha256=expected_cif_sha256,
            verify_dockq_shas=verify_dockq_shas,
            rna_full_len=rna_full_len,
            n_samples=n_samples,
        )
        if staged_ref_manifest_sha is not None:
            layer1_report["provenance"]["staged_ref_manifest_sha256"] = staged_ref_manifest_sha
        full_snap.update(cif_snap)

        l1_bytes = _canonical_json_bytes(layer1_report)
        l1_sha = sha256_bytes(l1_bytes)
        st_l1 = stage_dir / "stage1c_layer1_opaque_report.json"
        st_l1.write_bytes(l1_bytes)
        os.chmod(st_l1, 0o444)

        # Step 2B: ONLY AFTER Layer-1 is sealed -> pre-open path/mode/manifest check BEFORE snapshotting projection! (§150)
        l1_reloaded = json.loads(st_l1.read_bytes().decode("utf-8"))
        if projection_path is not None:
            proj_man_p = _validate_projection_path_pre_open(
                projection_path, required_parent_container=required_projection_parent_container
            )
            full_snap.update(_snapshot_files([projection_path, proj_man_p]))

        layer2_report = run_stage1c_layer2_core(
            l1_reloaded, l1_sha,
            projection_path=projection_path,
            expected_projection_sha256=expected_projection_sha256,
            expected_projection_auth_mode=expected_projection_auth_mode,
            expected_source_sealed_manifest_sha256=expected_source_sealed_manifest_sha256,
            expected_public_summary_sha256=expected_public_summary_sha256,
            n_samples=n_samples,
        )
        l2_bytes = _canonical_json_bytes(layer2_report)
        l2_sha = sha256_bytes(l2_bytes)
        st_l2 = stage_dir / "stage1c_layer2_stratified_report.json"
        st_l2.write_bytes(l2_bytes)
        os.chmod(st_l2, 0o444)

        manifest = {
            "schema": "phase5_card3_stage1c_publish_manifest_v1",
            "status": "PUBLISHED_0444_VERIFIED",
            "layer2_mode": layer2_report["layer2_mode"],
            "decision_bucket": layer2_report["decision_tree"]["bucket"],
            "files": {
                "stage1c_layer1_opaque_report.json": {"mode": "0444", "size_bytes": len(l1_bytes), "sha256": l1_sha},
                "stage1c_layer2_stratified_report.json": {"mode": "0444", "size_bytes": len(l2_bytes), "sha256": l2_sha},
            },
        }
        man_bytes = _canonical_json_bytes(manifest)
        st_man = stage_dir / "PUBLISH_MANIFEST.json"
        st_man.write_bytes(man_bytes)
        os.chmod(st_man, 0o444)

        # Step 2C: Ironclad semantic roundtrip INSIDE private staging BEFORE final read-only snapshot check!
        verify_published_stage1c_bundle_roundtrip(
            stage_dir,
            projection_path=projection_path,
            expected_projection_sha256=expected_projection_sha256,
            expected_projection_auth_mode=expected_projection_auth_mode,
            expected_source_sealed_manifest_sha256=expected_source_sealed_manifest_sha256,
            expected_public_summary_sha256=expected_public_summary_sha256,
            expected_duplicate_pairs=expected_duplicate_pairs,
            n_samples=n_samples,
        )
        if pre_commit_hook is not None:
            pre_commit_hook()

        # FINAL READ-ONLY CHECK STRICTLY AFTER THE VERY LAST READ (BEFORE publishing VERIFIED!)
        _verify_snapshot_unchanged(full_snap)

        # Step 2D: Atomic commit into out_dir (manifest published last!) & remove staging
        os.replace(st_l1, out_dir / "stage1c_layer1_opaque_report.json")
        os.replace(st_l2, out_dir / "stage1c_layer2_stratified_report.json")
        os.replace(st_man, out_dir / "PUBLISH_MANIFEST.json")
        stage_dir.rmdir()
        committed = True
        return manifest
    except Exception as exc:
        if not committed:
            if stage_dir.exists():
                for child in stage_dir.iterdir():
                    try:
                        os.chmod(child, 0o600)
                    except Exception:
                        pass
                shutil.rmtree(stage_dir, ignore_errors=True)
            for fn in ("stage1c_layer1_opaque_report.json", "stage1c_layer2_stratified_report.json", "PUBLISH_MANIFEST.json"):
                fp = out_dir / fn
                if fp.exists():
                    try:
                        os.chmod(fp, 0o600)
                        fp.unlink()
                    except Exception:
                        pass
            fail_p = out_dir / "RUN_FAILED.json"
            fail_p.write_bytes(_canonical_json_bytes({"status": "RUN_FAILED", "error": f"{type(exc).__name__}: {exc}"}))
            os.chmod(fail_p, 0o444)
        raise


# ---------------------------------------------------------------------------
# Zero-Reference Offline Pure-CPU Synthetic Verification Suite (S1-S12, N1-N12)
# ---------------------------------------------------------------------------

EXPECTED_UPSTREAM_SCRIPT_SHAS = {
    "run_phase5_card3_stage1_boltz2_contact_cond_v2.py": "2bc4a130ecfd68f72c225eec6ae78a4bdb9661bc9ddd1198b8ba78a493bef2a4",
    "audit_phase5_card3_stage1b_intrinsic_geom_v2.py": "d26db3b826ae198ee22f3a22a805641d5a661d9aaadc392d5c6b72cf22ea4751",
}
EXPECTED_ZEROS_5_8032_3_PROD_SHA256 = "f2eb094cba17930d314af2d08023362022fc70353fa5c14a247f43bd8658f763"
EXPECTED_ZEROS_5_8032_3_RAW_SHA256 = "b448be4267861425ab8f81bdb8f5d0d6913a8c514f0941344fb9e8e7785f6f71"


def _extract_upstream_sha256_tensor_fn(script_path: Path, expected_script_sha: str) -> Callable[[torch.Tensor], str]:
    """Extract ONLY `def sha256_tensor(t)` via AST from frozen upstream Stage-1 / Stage-1B
    scripts without executing module top-level code or opening any real data (§148.1).
    """
    import ast
    raw = script_path.read_bytes()
    _require(sha256_bytes(raw) == expected_script_sha, f"Upstream script SHA mismatch: {script_path.name}")
    tree = ast.parse(raw.decode("utf-8"), filename=str(script_path))
    fn_node = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "sha256_tensor":
            fn_node = node
            break
    _require(fn_node is not None, f"sha256_tensor not found in {script_path.name}")
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: Dict[str, Any] = {"hashlib": hashlib, "torch": torch}
    exec(compile(mod, filename=str(script_path), mode="exec"), ns)
    return ns["sha256_tensor"]


def _syn_residue_atoms_prot(r1: int, comp: str, ca: np.ndarray, *, alt: str = ".", include_ca: bool = True) -> List[Tuple[str, str, np.ndarray, str]]:
    out = [
        ("N", "N", ca + np.array([-1.2, 0.4, 0.0]), alt),
        ("C", "C", ca + np.array([1.2, 0.3, 0.1]), alt),
        ("O", "O", ca + np.array([1.8, 1.3, 0.2]), alt),
        ("CB", "C", ca + np.array([0.0, -1.2, 0.6]), alt),
    ]
    if include_ca:
        out.insert(1, ("CA", "C", ca.copy(), alt))
    return out


def _syn_residue_atoms_rna(r1: int, comp: str, c3: np.ndarray, *, alt: str = ".", include_c3: bool = True, include_c1: bool = True) -> List[Tuple[str, str, np.ndarray, str]]:
    out = [
        ("P", "P", c3 + np.array([-2.2, 1.1, -0.4]), alt),
        ("O5'", "O", c3 + np.array([-1.4, 0.8, 0.3]), alt),
        ("C5'", "C", c3 + np.array([-0.8, 0.5, 0.8]), alt),
        ("C4'", "C", c3 + np.array([-0.3, 0.1, 0.6]), alt),
        ("O3'", "O", c3 + np.array([0.9, -0.5, -0.2]), alt),
        ("N9" if comp in ("A", "G") else "N1", "N", c3 + np.array([0.4, -1.4, 1.3]), alt),
    ]
    if include_c3:
        out.append(("C3'", "C", c3.copy(), alt))
    if include_c1:
        out.append(("C1'", "C", c3 + np.array([0.2, -0.9, 1.0]), alt))
    return out


def _write_synthetic_native_mmcif(
    dst: Path,
    prot_seq: str,
    rna_seq: str,
    *,
    p1_res_ids: Sequence[int],
    p2_res_ids: Sequence[int],
    r_res_ids: Sequence[int],
    p1_ca: Mapping[int, np.ndarray],
    p2_ca: Mapping[int, np.ndarray],
    r_c3: Mapping[int, np.ndarray],
    extra_rows: Sequence[str] = (),
    prepend_rows: Sequence[str] = (),
    omit_ca_on_p1: Set[int] = frozenset(),
    omit_c3_on_r: Set[int] = frozenset(),
    label_asyms: Tuple[str, str, str] = ("A", "B", "C"),
    auth_asyms: Tuple[str, str, str] = ("A", "B", "C"),
    include_poly_seq_scheme: bool = False,
) -> None:
    aa1_to_3 = {v: k for k, v in AA3_TO_1.items()}
    la1, la2, lar = label_asyms
    aa1, aa2, aar = auth_asyms
    lines = [
        "data_SYN_NAT", "#",
        "loop_",
        "_entity_poly.entity_id",
        "_entity_poly.pdbx_seq_one_letter_code_can",
        f"1 {prot_seq}",
        f"2 {rna_seq}",
    ]
    if include_poly_seq_scheme:
        lines.extend([
            "#", "loop_",
            "_pdbx_poly_seq_scheme.asym_id",
            "_pdbx_poly_seq_scheme.entity_id",
            "_pdbx_poly_seq_scheme.seq_id",
            "_pdbx_poly_seq_scheme.mon_id",
        ])
        for la, eid, seq_s, is_r in ((la1, 1, prot_seq, False), (la2, 1, prot_seq, False), (lar, 2, rna_seq, True)):
            for i, ch in enumerate(seq_s, 1):
                mon = ch if is_r else aa1_to_3[ch]
                lines.append(f"{la} {eid} {i} {mon}")

    lines.extend([
        "#", "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol",
        "_atom_site.label_atom_id", "_atom_site.label_alt_id", "_atom_site.label_comp_id",
        "_atom_site.label_asym_id", "_atom_site.label_entity_id", "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code", "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z",
        "_atom_site.occupancy", "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id", "_atom_site.pdbx_PDB_model_num",
    ])
    sid = 0
    for row in prepend_rows:
        sid += 1
        lines.append(row.format(sid=sid))
    for ent, la, aa, rids, coord_map, is_rna in (
        (1, la1, aa1, p1_res_ids, p1_ca, False),
        (1, la2, aa2, p2_res_ids, p2_ca, False),
        (2, lar, aar, r_res_ids, r_c3, True),
    ):
        for r1 in rids:
            if not is_rna:
                comp = aa1_to_3[prot_seq[r1 - 1]]
                alist = _syn_residue_atoms_prot(r1, comp, coord_map[r1], include_ca=(not (la == la1 and r1 in omit_ca_on_p1)))
            else:
                comp = rna_seq[r1 - 1]
                alist = _syn_residue_atoms_rna(r1, comp, coord_map[r1], include_c3=(r1 not in omit_c3_on_r))
            for aname, el, xyz, alt in alist:
                sid += 1
                qa = _quote_cif_atom(aname)
                lines.append(
                    f"ATOM {sid} {el} {qa} {alt} {comp} {la} {ent} {r1} ? "
                    f"{xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} 1.00 20.00 {r1} {comp} {aa} {qa} 1"
                )
    for row in extra_rows:
        sid += 1
        lines.append(row.format(sid=sid))
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_synthetic_homodimer_coords(
    n_prot: int = 24,
    n_rna: int = 16,
    *,
    p2_rna_gap: float = 0.0,
    pp_gap: float = 0.0,
) -> Tuple[str, str, Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    aa_cycle = "ACDEFGHIKLMNPQRSTVWY"
    prot_seq = "".join(aa_cycle[i % len(aa_cycle)] for i in range(n_prot))
    rna_seq = "".join("ACGU"[i % 4] for i in range(n_rna))

    p1_ca: Dict[int, np.ndarray] = {}
    p2_ca: Dict[int, np.ndarray] = {}
    r_c3: Dict[int, np.ndarray] = {}

    for i in range(1, n_prot + 1):
        t = float(i - 1)
        p1_ca[i] = np.array([3.6 * t, 2.2 * math.sin(0.6 * t), 2.0 * math.cos(0.5 * t)], dtype=np.float64)
        p2_ca[i] = np.array([3.6 * t + 1.1, 4.3 + pp_gap + 2.0 * math.cos(0.55 * t), 2.8 + 1.8 * math.sin(0.45 * t)], dtype=np.float64)

    for j in range(1, n_rna + 1):
        t = float(j - 1)
        if j <= n_rna // 2:
            y_pos = 1.8 + 1.1 * math.sin(0.7 * t)
            z_pos = -2.2 + 1.0 * math.cos(0.6 * t)
            x_pos = 3.5 * t + 2.0
        else:
            y_pos = 6.3 + p2_rna_gap + 1.1 * math.sin(0.7 * t)
            z_pos = 3.2 + 1.2 * math.cos(0.6 * t)
            x_pos = 3.5 * t + 6.0
        r_c3[j] = np.array([x_pos, y_pos, z_pos], dtype=np.float64)
    return prot_seq, rna_seq, p1_ca, p2_ca, r_c3


def _build_synthetic_topology_and_coords_tensor(
    prot_seq: str,
    rna_seq: str,
    p1_ca: Mapping[int, np.ndarray],
    p2_ca: Mapping[int, np.ndarray],
    r_c3: Mapping[int, np.ndarray],
) -> Tuple[Dict[str, Any], np.ndarray]:
    aa1_to_3 = {v: k for k, v in AA3_TO_1.items()}
    elem_to_z = {v: k for k, v in Z_TO_ELEM.items()}
    atoms_meta: List[Dict[str, Any]] = []
    tokens_meta: List[Dict[str, Any]] = []
    coords_list: List[np.ndarray] = []
    tok_idx = 0
    for asym_id, ent_id, seq_s, cmap, is_rna in (
        (0, 0, prot_seq, p1_ca, False),
        (1, 0, prot_seq, p2_ca, False),
        (2, 1, rna_seq, r_c3, True),
    ):
        for r0 in range(len(seq_s)):
            r1 = r0 + 1
            comp = seq_s[r0] if is_rna else aa1_to_3[seq_s[r0]]
            tokens_meta.append({
                "token_idx": tok_idx, "asym_id": asym_id, "entity_id": ent_id,
                "sym_id": asym_id if ent_id == 0 else 0, "mol_type": 2 if is_rna else 0,
                "res_idx_0b": r0, "res_name": comp,
            })
            alist = _syn_residue_atoms_rna(r1, comp, cmap[r1]) if is_rna else _syn_residue_atoms_prot(r1, comp, cmap[r1])
            for aname, el, xyz, _ in alist:
                atoms_meta.append({
                    "atom_idx": len(atoms_meta), "asym_id": asym_id, "entity_id": ent_id,
                    "sym_id": asym_id if ent_id == 0 else 0, "mol_type": 2 if is_rna else 0,
                    "res_idx_0b": r0, "res_name": comp, "name": aname,
                    "elem_z": elem_to_z[el], "token_idx": tok_idx,
                })
                coords_list.append(xyz.copy())
            tok_idx += 1
    n_valid = len(atoms_meta)
    a_pad = ((n_valid + 31) // 32) * 32
    topo = {
        "schema": "phase5_card3_stage1b_ref_free_topology_sidecar_v2",
        "dimensions": {"n_valid_atoms": n_valid, "a_pad": a_pad, "n_valid_tokens": tok_idx, "t_pad": tok_idx},
        "tokens": tokens_meta,
        "atoms": atoms_meta,
    }
    arr = np.zeros((a_pad, 3), dtype=np.float32)
    arr[:n_valid] = np.asarray(coords_list, dtype=np.float32)
    return topo, arr


def _make_full_synthetic_stage1_stage1b_fixture(
    root_tmp: Path,
    *,
    tensor_hasher: Callable[[torch.Tensor], str] = sha256_tensor,
    p2_rna_gap: float = 0.0,
    pp_gap: float = 0.0,
) -> Dict[str, Any]:
    prot_seq, rna_seq, p1_ca, p2_ca, r_c3 = _build_synthetic_homodimer_coords(24, 16, p2_rna_gap=p2_rna_gap, pp_gap=pp_gap)
    topo, base_arr = _build_synthetic_topology_and_coords_tensor(prot_seq, rna_seq, p1_ca, p2_ca, r_c3)
    n_valid = topo["dimensions"]["n_valid_atoms"]
    a_pad = topo["dimensions"]["a_pad"]
    n_samples = 5

    nat_cif = root_tmp / "syn_9N9C_native.cif"
    _write_synthetic_native_mmcif(
        nat_cif, prot_seq, rna_seq,
        p1_res_ids=list(range(1, 25)), p2_res_ids=list(range(1, 25)), r_res_ids=list(range(1, 17)),
        p1_ca=p1_ca, p2_ca=p2_ca, r_c3=r_c3, include_poly_seq_scheme=True,
    )
    nat_cif_sha = sha256_file(nat_cif)

    rna_mask = np.array([a["asym_id"] == 2 for a in topo["atoms"]], dtype=bool)
    p0_mask = np.array([a["asym_id"] == 0 for a in topo["atoms"]], dtype=bool)
    p1_mask = np.array([a["asym_id"] == 1 for a in topo["atoms"]], dtype=bool)
    rng = np.random.default_rng(20261229)

    def _make_arm_tensor(rna_shift: np.ndarray, noise_sd: float, swap_copies: bool = False) -> torch.Tensor:
        out = np.zeros((n_samples, a_pad, 3), dtype=np.float32)
        for s in range(n_samples):
            c = base_arr[:n_valid].copy()
            if swap_copies:
                p0_old = c[p0_mask].copy()
                c[p0_mask] = c[p1_mask]
                c[p1_mask] = p0_old
            c[rna_mask] += rna_shift.astype(np.float32)[None, :]
            c += rng.normal(0.0, noise_sd, size=c.shape).astype(np.float32)
            out[s, :n_valid] = c
        return torch.from_numpy(out)

    raw_coords: Dict[str, torch.Tensor] = {}
    raw_coords["U"] = _make_arm_tensor(np.array([0.0, 0.0, -5.5]), 0.15)
    raw_coords["B"] = _make_arm_tensor(np.array([0.0, 0.0, -5.2]), 0.15)
    raw_coords["pkt_01__C_A"] = _make_arm_tensor(np.array([0.0, 0.0, -0.4]), 0.10, swap_copies=False)
    raw_coords["pkt_01__C_B"] = _make_arm_tensor(np.array([0.0, 0.0, -0.5]), 0.10, swap_copies=True)
    raw_coords["pkt_01__W_A"] = _make_arm_tensor(np.array([0.0, 0.0, -4.8]), 0.15)
    raw_coords["pkt_01__W_B"] = _make_arm_tensor(np.array([0.0, 0.0, -4.9]), 0.15, swap_copies=True)
    raw_coords["pkt_03__C_A"] = _make_arm_tensor(np.array([0.0, 0.0, -0.6]), 0.10)
    raw_coords["pkt_03__C_B"] = _make_arm_tensor(np.array([0.0, 0.0, -0.7]), 0.10, swap_copies=True)
    raw_coords["pkt_03__W_A"] = _make_arm_tensor(np.array([0.0, 0.0, -4.6]), 0.15)
    raw_coords["pkt_03__W_B"] = _make_arm_tensor(np.array([0.0, 0.0, -4.7]), 0.15, swap_copies=True)
    raw_coords["pkt_04__C_A"] = _make_arm_tensor(np.array([0.0, 0.0, -3.5]), 0.15)
    raw_coords["pkt_04__C_B"] = _make_arm_tensor(np.array([0.0, 0.0, -3.6]), 0.15, swap_copies=True)
    raw_coords["pkt_04__W_A"] = _make_arm_tensor(np.array([0.0, 0.0, -4.4]), 0.15)
    raw_coords["pkt_04__W_B"] = _make_arm_tensor(np.array([0.0, 0.0, -4.5]), 0.15, swap_copies=True)
    raw_coords["pkt_06__C_A"] = _make_arm_tensor(np.array([0.0, 0.0, -3.8]), 0.15)
    raw_coords["pkt_06__C_B"] = _make_arm_tensor(np.array([0.0, 0.0, -3.9]), 0.15, swap_copies=True)
    raw_coords["pkt_06__W_A"] = raw_coords["pkt_01__C_A"].clone()
    raw_coords["pkt_06__W_B"] = raw_coords["pkt_01__C_B"].clone()

    def _mk_restraints(pairs: List[Tuple[int, int]]) -> List[Dict[str, Any]]:
        return [{"entity_a": 0, "res_a": a, "atom_a": "CA", "entity_b": 1, "res_b": b, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0} for a, b in pairs]

    c01 = _mk_restraints([(2, 1), (4, 3), (6, 5), (12, 10), (16, 14)])
    w01 = _mk_restraints([(2, 3), (4, 5), (6, 10), (12, 14), (16, 1)])
    c06 = _mk_restraints([(2, 14), (4, 1), (6, 3), (12, 5), (16, 10)])
    w06 = list(c01)
    c03 = _mk_restraints([(3, 2), (5, 4), (7, 6), (13, 11), (17, 15)])
    w03 = _mk_restraints([(3, 4), (5, 6), (7, 11), (13, 15), (17, 2)])
    c04 = _mk_restraints([(3, 15), (5, 2), (7, 4), (13, 6), (17, 11)])
    w04 = _mk_restraints([(3, 6), (5, 11), (7, 15), (13, 2), (17, 4)])

    blind_pkts = {
        "pdb": "9N9C", "schema": "phase5_card2b_stage1_blind_packets_v2", "n_opaque_packets": 4,
        "packets": {
            "pkt_01": {"opaque_id": "pkt_01", "denom_k": 5.0, "restraints": c01},
            "pkt_03": {"opaque_id": "pkt_03", "denom_k": 5.0, "restraints": c03},
            "pkt_04": {"opaque_id": "pkt_04", "denom_k": 5.0, "restraints": c04},
            "pkt_06": {"opaque_id": "pkt_06", "denom_k": 5.0, "restraints": c06},
        },
    }
    bp_path = root_tmp / "syn_9N9C_blind_packets.json"
    bp_path.write_bytes(_canonical_json_bytes(blind_pkts))
    bp_sha = sha256_file(bp_path)

    blind_inp = {
        "targets": {
            "9N9C": {
                "sequences": [
                    {"entity_type": "proteinChain", "length": len(prot_seq), "count": 2, "seq_sha256": sha256_bytes(prot_seq.encode("utf-8"))},
                    {"entity_type": "rnaSequence", "length": len(rna_seq), "count": 1, "seq_sha256": sha256_bytes(rna_seq.encode("utf-8"))},
                ]
            }
        }
    }
    binp_path = root_tmp / "syn_blind_inputs_manifest.json"
    binp_path.write_bytes(_canonical_json_bytes(blind_inp))

    s1_dir = root_tmp / "syn_stage1"
    s1_dir.mkdir()
    coords_p = s1_dir / "stage1_9N9C_u_boltz2_raw_coords.pt"
    torch.save(raw_coords, coords_p)
    r2_p = s1_dir / "r2_repeat_excluded_coords.pt"
    torch.save({"pkt_01__C_A__R2_REPEAT": raw_coords["pkt_01__C_A"].clone()}, r2_p)

    # Use explicit upstream production `tensor_hasher` (2bc4a130 L382-390)!
    formal_shas = {k: tensor_hasher(v) for k, v in raw_coords.items()}
    sha_to_ug: Dict[str, str] = {}
    ug_members: Dict[str, List[str]] = {}
    arm_to_ug: Dict[str, str] = {}
    ug_idx = 0
    for ak in ["U", "B"] + [f"{pid}__{role}" for pid in EXPECTED_SELECTED_OIDS for role in ("C_A", "C_B", "W_A", "W_B")]:
        sh = formal_shas[ak]
        if sh not in sha_to_ug:
            ug_id = f"ug_{ug_idx:02d}__{ak}"
            ug_idx += 1
            sha_to_ug[sh] = ug_id
            ug_members[ug_id] = []
        ug_id = sha_to_ug[sh]
        ug_members[ug_id].append(ak)
        arm_to_ug[ak] = ug_id

    lock_s1 = {
        "schema": "phase5_card3_stage1_boltz2_blind_lock_v2",
        "fixed_top1_idx_U": 2,
        "audit_logs": {"confidence_runs": [{"top1_idx_first_max": 2, "scalars": {"confidence_score": [0.41, 0.52, 0.77, 0.77, 0.63]}}]},
        "confidence_summary_by_run": {"U": {"conf_base_U_full_1": {"confidence_score": [0.41, 0.52, 0.77, 0.77, 0.63]}}},
        "coord_bundle_audit": {"formal_coord_shas": formal_shas, "r2_repeat_coord_shas": {"pkt_01__C_A__R2_REPEAT": formal_shas["pkt_01__C_A"]}},
        "mismatch_w_audits": {
            "pkt_01": {"c_sorted_restraints": c01, "w_restraints": w01},
            "pkt_03": {"c_sorted_restraints": c03, "w_restraints": w03},
            "pkt_04": {"c_sorted_restraints": c04, "w_restraints": w04},
            "pkt_06": {"c_sorted_restraints": c06, "w_restraints": w06},
        },
    }
    (s1_dir / "stage1_9N9C_u_boltz2_blind_lock.json").write_bytes(_canonical_json_bytes(lock_s1))
    s1_man = {
        "schema": "phase5_card3_stage1_publish_manifest_v2", "status": "PUBLISHED_0444_VERIFIED",
        "files": {
            fn: {"mode": "0444", "size_bytes": (s1_dir / fn).stat().st_size, "sha256": sha256_file(s1_dir / fn)}
            for fn in ("stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt")
        },
    }
    (s1_dir / "PUBLISH_MANIFEST.json").write_bytes(_canonical_json_bytes(s1_man))

    s1b_dir = root_tmp / "syn_stage1b"
    s1b_dir.mkdir()
    (s1b_dir / "boltz2_9n9c_8013_ref_free_topology.json").write_bytes(_canonical_json_bytes(topo))
    audit_s1b = {
        "schema": "phase5_card3_stage1b_intrinsic_geom_audit_v2",
        "part_a_legacy_fp32_reverification": {"arm_to_unique_group": arm_to_ug, "unique_group_members": ug_members},
    }
    (s1b_dir / "stage1b_9N9C_u_intrinsic_geom_audit.json").write_bytes(_canonical_json_bytes(audit_s1b))
    s1b_man = {
        "schema": "phase5_card3_stage1b_publish_manifest_v2", "status": "PUBLISHED_0444_VERIFIED",
        "files": {
            fn: {"mode": "0444", "size_bytes": (s1b_dir / fn).stat().st_size, "sha256": sha256_file(s1b_dir / fn)}
            for fn in ("boltz2_9n9c_8013_ref_free_topology.json", "stage1b_9N9C_u_intrinsic_geom_audit.json")
        },
    }
    (s1b_dir / "PUBLISH_MANIFEST.json").write_bytes(_canonical_json_bytes(s1b_man))

    nat_parsed_tmp = parse_native_ba1_cif(nat_cif, _extract_verified_entity_sequences_from_topo_and_manifest(topo, blind_inp))
    p1_common_prot, p1_common_rna = sorted({2, 4, 6, 12, 16, 22}), sorted({1, 3, 5, 10, 14, 16})
    p2_common_prot, p2_common_rna = sorted({3, 5, 7, 13, 17, 23}), sorted({2, 4, 6, 11, 15, 8})
    p1_acc = compute_native_restraint_satisfaction(c06, nat_parsed_tmp)["n_satisfied_le_upper"]
    p2_acc = compute_native_restraint_satisfaction(c04, nat_parsed_tmp)["n_satisfied_le_upper"]

    def _denoms(cp: List[int], cr: List[int]) -> Dict[str, Dict[str, int]]:
        d2 = compute_masked_fnat_precision_dual_iface(nat_parsed_tmp["native_pr_contacts_fp64"], None, cp, cr, 2, mask_name="common_pm2")
        d4 = compute_masked_fnat_precision_dual_iface(nat_parsed_tmp["native_pr_contacts_fp64"], None, cp, cr, 4, mask_name="common_pm4")
        return {
            ik: {"total": d2["per_interface"][ik]["total_native"], "common_pm2": d2["per_interface"][ik]["kept_denominator"], "common_pm4": d4["per_interface"][ik]["kept_denominator"]}
            for ik in sorted(d2["per_interface"].keys())
        }

    p1_den, p2_den = _denoms(p1_common_prot, p1_common_rna), _denoms(p2_common_prot, p2_common_rna)
    syn_sealed = {
        "schema": "synthetic_sealed_manifest",
        "targets": {
            "9N9C": {
                "pdb": "9N9C", "cif_sha256": nat_cif_sha, "blind_packets_sha256": bp_sha,
                "opaque_to_arm": {
                    "pkt_01": {"packet_id": "P1", "arm_name": "Clean"}, "pkt_03": {"packet_id": "P2", "arm_name": "Clean"},
                    "pkt_04": {"packet_id": "P2", "arm_name": "PermNull"}, "pkt_06": {"packet_id": "P1", "arm_name": "PermNull"},
                    "pkt_07": {"packet_id": "P1", "arm_name": "Contam20"}, "pkt_11": {"packet_id": "P2", "arm_name": "Contam20"},
                },
                "packets": {
                    "P1": {
                        "arms": {"Clean": {"rows": [{"d_nat_min_A": 7.1}]}, "PermNull": {"rows": [{"d_nat_min_A": 25.0}], "accidental_sat_le_18A_count": p1_acc}, "Contam20": {"rows": []}},
                        "common_mask_endpoints_by_entity": {"prot": {"0": p1_common_prot}, "rna": {"1": p1_common_rna}},
                        "iface_denoms_precheck": p1_den,
                    },
                    "P2": {
                        "arms": {"Clean": {"rows": [{"d_nat_min_A": 7.5}]}, "PermNull": {"rows": [{"d_nat_min_A": 24.0}], "accidental_sat_le_18A_count": p2_acc}, "Contam20": {"rows": []}},
                        "common_mask_endpoints_by_entity": {"prot": {"0": p2_common_prot}, "rna": {"1": p2_common_rna}},
                        "iface_denoms_precheck": p2_den,
                    },
                },
            },
            "8ZQ9": {"pdb": "8ZQ9", "secret": "FORBIDDEN_8ZQ9", "d_nat_min_A": 5.5},
            "8CBO": {"pdb": "8CBO", "secret": "FORBIDDEN_8CBO", "d_nat_min_A": 6.6},
        },
    }
    sealed_p = root_tmp / "syn_sealed_manifest.json"
    sealed_p.write_bytes(_canonical_json_bytes(syn_sealed))
    syn_pub = {
        "targets": {
            "9N9C": {
                "blind_packets_sha256": bp_sha,
                "p1_iface_denoms": p1_den, "p2_iface_denoms": p2_den,
                "p1_perm_acc_le18": p1_acc, "p2_perm_acc_le18": p2_acc,
            }
        }
    }
    pub_p = root_tmp / "syn_public_summary.json"
    pub_p.write_bytes(_canonical_json_bytes(syn_pub))

    return {
        "stage1_dir": s1_dir, "stage1b_dir": s1b_dir,
        "blind_packets_path": bp_path, "blind_inputs_manifest_path": binp_path,
        "native_cif_path": nat_cif, "native_cif_sha256": nat_cif_sha,
        "sealed_manifest_path": sealed_p, "public_summary_path": pub_p,
        "blind_packets_sha256": bp_sha, "prot_seq": prot_seq, "rna_seq": rna_seq,
        "topo": topo, "raw_coords": raw_coords,
    }


def _publish_synthetic_tampered_proj_dir(dst_dir: Path, proj_obj: Mapping[str, Any], *, auth_mode_override: Optional[str] = None) -> Tuple[Path, str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    pb = _canonical_json_bytes(proj_obj)
    psha = sha256_bytes(pb)
    pp = dst_dir / "9n9c_layer2_projection.json"
    pp.write_bytes(pb)
    os.chmod(pp, 0o444)
    mb = _canonical_json_bytes({
        "schema": "phase5_card3_stage1c_projection_manifest_v1",
        "status": "PUBLISHED_0444_VERIFIED",
        "auth_mode": auth_mode_override if auth_mode_override is not None else proj_obj.get("auth_mode"),
        "files": {"9n9c_layer2_projection.json": {"mode": "0444", "size_bytes": len(pb), "sha256": psha}},
    })
    mp = dst_dir / "PUBLISH_MANIFEST.json"
    mp.write_bytes(mb)
    os.chmod(mp, 0o444)
    return pp, psha


def _publish_refreshed_stage1c_tamper_dir(
    dst_dir: Path,
    l1_obj: Mapping[str, Any],
    l2_obj: Mapping[str, Any],
) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    l1b = _canonical_json_bytes(l1_obj)
    l1s = sha256_bytes(l1b)
    l2c = dict(l2_obj)
    l2c["layer1_sha256"] = l1s
    l2b = _canonical_json_bytes(l2c)
    l2s = sha256_bytes(l2b)
    for fn, raw in (("stage1c_layer1_opaque_report.json", l1b), ("stage1c_layer2_stratified_report.json", l2b)):
        p = dst_dir / fn
        p.write_bytes(raw)
        os.chmod(p, 0o444)
    man = {
        "schema": "phase5_card3_stage1c_publish_manifest_v1",
        "status": "PUBLISHED_0444_VERIFIED",
        "layer2_mode": l2c["layer2_mode"],
        "decision_bucket": l2c["decision_tree"]["bucket"],
        "files": {
            "stage1c_layer1_opaque_report.json": {"mode": "0444", "size_bytes": len(l1b), "sha256": l1s},
            "stage1c_layer2_stratified_report.json": {"mode": "0444", "size_bytes": len(l2b), "sha256": l2s},
        },
    }
    mp = dst_dir / "PUBLISH_MANIFEST.json"
    mp.write_bytes(_canonical_json_bytes(man))
    os.chmod(mp, 0o444)


def run_smoke_test(out_json: Optional[Path] = None) -> Dict[str, Any]:
    """Complete zero-reference offline pure-CPU synthetic verification suite (v2):
    S1-S12 + expanded N1-N12 covering 100% of Pre-Lock v2, Addendum v2.1, & Codex #1 §148!
    """
    _reject_optimized_mode()
    _install_network_hard_block()
    pos: Dict[str, Any] = {}
    neg: Dict[str, Any] = {}

    # Extract LIVE upstream production sha256_tensor from 2bc4a130 & d26db3b8 (§148.1)!
    s1_prod_hash = _extract_upstream_sha256_tensor_fn(
        C3_DIR / "run_phase5_card3_stage1_boltz2_contact_cond_v2.py",
        EXPECTED_UPSTREAM_SCRIPT_SHAS["run_phase5_card3_stage1_boltz2_contact_cond_v2.py"],
    )
    s1b_prod_hash = _extract_upstream_sha256_tensor_fn(
        C3_DIR / "audit_phase5_card3_stage1b_intrinsic_geom_v2.py",
        EXPECTED_UPSTREAM_SCRIPT_SHAS["audit_phase5_card3_stage1b_intrinsic_geom_v2.py"],
    )
    z0 = torch.zeros((5, 8032, 3), dtype=torch.float32)
    h_our = sha256_tensor(z0)
    h_s1 = s1_prod_hash(z0)
    h_s1b = s1b_prod_hash(z0)
    h_raw = sha256_bytes(z0.contiguous().numpy().tobytes())
    _require(h_our == h_s1 == h_s1b == EXPECTED_ZEROS_5_8032_3_PROD_SHA256, f"Zero-tensor prod SHA mismatch: {h_our}, {h_s1}, {h_s1b}")
    _require(h_raw == EXPECTED_ZEROS_5_8032_3_RAW_SHA256 and h_raw != h_our, "Raw-byte SHA check failed")

    with tempfile.TemporaryDirectory(prefix="stage1c_eval_v2_smoke_") as td:
        tmp = Path(td)

        # ---- S1: Raw '.'/'?' vs 'A' altloc in BOTH orders, scheme inventory, canonical polymer HETATM, sequence evidence ----
        s1_dir = tmp / "s1"
        s1_dir.mkdir()
        p_seq, r_seq, p1_ca, p2_ca, r_c3 = _build_synthetic_homodimer_coords(12, 8)
        p1_ca_s1 = {k: v.copy() for k, v in p1_ca.items()}
        p1_ca_s1[1] = np.array([512.000020, 1.0, 2.0], dtype=np.float64)
        p1_ca_s1[2] = np.array([3.600000, 1.0, 2.0], dtype=np.float64)  # exact x=3.6 for '.' vs 'A' 99.1234 (§148.4)!
        p1_ca_s1[4] = np.array([4.200000, 1.0, 2.0], dtype=np.float64)  # exact x=4.2 for '?' vs 'A' 88.5000!
        aa1_to_3 = {v: k for k, v in AA3_TO_1.items()}
        comp2 = aa1_to_3[p_seq[1]]
        comp4 = aa1_to_3[p_seq[3]]
        comp5 = aa1_to_3[p_seq[4]]  # res 5 will be supplied as canonical polymer HETATM!

        # Build canonical polymer HETATM rows for res 5 (all 5 heavy atoms normalized to ATOM & audited vs Card #2B!)
        can_het_rows = []
        for aname, el, xyz, _ in _syn_residue_atoms_prot(5, comp5, p1_ca_s1[5]):
            can_het_rows.append(
                f"HETATM {{sid}} {el} {aname} . {comp5} A 1 5 ? {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} 1.00 20.00 5 {comp5} A {aname} 1"
            )
        # Order 1: '.' comes before 'A' on res 2; 'A' comes before '?' on res 4 (res 4 CA omitted from base loop & injected explicitly)
        inp_s1 = [
            {"entity_type": "proteinChain", "sequence": p_seq, "length": 12, "count": 2},
            {"entity_type": "rnaSequence", "sequence": r_seq, "length": 8, "count": 1},
        ]
        nat_s1_ord1 = s1_dir / "nat_s1_ord1.cif"
        _write_synthetic_native_mmcif(
            nat_s1_ord1, p_seq, r_seq,
            p1_res_ids=[1, 2, 3, 4, 7, 8, 9, 10, 11, 12],  # 5=canonical HETATM, 6=non-canonical HETATM MSE
            p2_res_ids=list(range(1, 13)), r_res_ids=list(range(1, 9)),
            p1_ca=p1_ca_s1, p2_ca=p2_ca, r_c3=r_c3,
            prepend_rows=[
                f"ATOM {{sid}} C CA A {comp4} A 1 4 ? 88.500000 1.000000 2.000000 0.50 20.00 4 {comp4} A CA 1",  # 'A' BEFORE '?'!
            ],
            extra_rows=[
                "ATOM {sid} H H . ALA A 1 1 ? 512.1 1.1 2.1 1.00 20.00 1 ALA A H 1",
                f"ATOM {{sid}} C CA A {comp2} A 1 2 ? 99.123400 1.000000 2.000000 0.50 20.00 2 {comp2} A CA 1",  # 'A' AFTER '.'!
                f"ATOM {{sid}} C CA . {comp2} A 1 2 ? 77.000000 1.000000 2.000000 1.00 20.00 2 {comp2} A CA 1",  # dup '.' conflict!
                f"ATOM {{sid}} C CA ? {comp4} A 1 4 ? 4.200000 1.000000 2.000000 1.00 20.00 4 {comp4} A CA 1",   # '?' AFTER 'A'!
                "HETATM {sid} C CA . MSE A 1 6 ? 18.0 1.0 1.0 1.00 20.00 6 MSE A CA 1",
                "HETATM {sid} O O . HOH W 3 . ? 0.0 0.0 0.0 1.00 20.00 1 HOH W O 1",
            ] + can_het_rows,
            omit_ca_on_p1={3, 4}, omit_c3_on_r={4},
            label_asyms=("A", "B", "c"), auth_asyms=("A", "B", "c"), include_poly_seq_scheme=True,
        )
        p_s1_1 = parse_native_ba1_cif(nat_s1_ord1, inp_s1)
        # Order 2: REVERSED — 'A' (99.1234) comes BEFORE '.' (3.6) on res 2, AND '?' (4.2) BEFORE 'A' (88.5) on res 4!
        nat_s1_ord2 = s1_dir / "nat_s1_ord2.cif"
        _write_synthetic_native_mmcif(
            nat_s1_ord2, p_seq, r_seq,
            p1_res_ids=[1, 2, 3, 4, 7, 8, 9, 10, 11, 12],
            p2_res_ids=list(range(1, 13)), r_res_ids=list(range(1, 9)),
            p1_ca=p1_ca_s1, p2_ca=p2_ca, r_c3=r_c3,
            prepend_rows=[
                f"ATOM {{sid}} C CA A {comp2} A 1 2 ? 99.123400 1.000000 2.000000 0.50 20.00 2 {comp2} A CA 1",  # 'A' BEFORE '.'!
                f"ATOM {{sid}} C CA ? {comp4} A 1 4 ? 4.200000 1.000000 2.000000 1.00 20.00 4 {comp4} A CA 1",   # '?' BEFORE 'A'!
            ],
            extra_rows=[
                f"ATOM {{sid}} C CA A {comp4} A 1 4 ? 88.500000 1.000000 2.000000 0.50 20.00 4 {comp4} A CA 1",  # 'A' AFTER '?'!
            ] + can_het_rows,
            omit_ca_on_p1={3, 4}, omit_c3_on_r={4},
            label_asyms=("A", "B", "c"), auth_asyms=("A", "B", "c"), include_poly_seq_scheme=False,
        )
        p_s1_2 = parse_native_ba1_cif(nat_s1_ord2, inp_s1)
        _require(abs(p_s1_1["ca_coords"]["A"][2][0] - 3.6) <= 1e-6 and abs(p_s1_2["ca_coords"]["A"][2][0] - 3.6) <= 1e-6,
                 f"S1 '.' vs 'A' order priority broken: ord1={p_s1_1['ca_coords']['A'][2][0]}, ord2={p_s1_2['ca_coords']['A'][2][0]}")
        _require(abs(p_s1_1["ca_coords"]["A"][4][0] - 4.2) <= 1e-6 and abs(p_s1_2["ca_coords"]["A"][4][0] - 4.2) <= 1e-6,
                 f"S1 '?' vs 'A' order priority broken: ord1={p_s1_1['ca_coords']['A'][4][0]}, ord2={p_s1_2['ca_coords']['A'][4][0]}")
        aud1 = p_s1_1["native_structure_audit"]
        _require(aud1["polymer_inventory_source"] == "pdbx_poly_seq_scheme" and p_s1_2["native_structure_audit"]["polymer_inventory_source"] == "entity_poly_default_1_to_L", "S1 scheme inventory wrong")
        _require(aud1["n_h_stripped"] == 1 and aud1["n_nonpoly_stripped"] == 1 and aud1["n_altloc_dropped"] == 2 and aud1["n_duplicate_atom_conflicts"] == 1, f"S1 audit counts wrong: {aud1}")
        _require(len(aud1["modified_polymer_residues"]) == 1 and aud1["modified_polymer_residues"][0]["label_seq_id"] == 6, "S1 MSE missing")
        _require(len(aud1["canonical_polymer_hetatm_normalized_to_atom"]) == 1 and aud1["canonical_polymer_hetatm_normalized_to_atom"][0]["label_seq_id"] == 5, "S1 canonical HETATM not logged")
        _require(5 in p_s1_1["ca_coords"]["A"] and aud1["filter_diff_vs_card2b_build_L97"]["only_stage1c"] == 5, f"S1 Card #2B filter diff wrong: {aud1['filter_diff_vs_card2b_build_L97']}")
        _require(3 not in p_s1_1["ca_coords"]["A"] and 3 in p_s1_1["heavy_by_chain_res"]["A"], "S1 heavy dropped without CA")
        _require(4 not in p_s1_1["c3p_coords"]["c"] and 4 in p_s1_1["c1p_coords"]["c"], "S1 C1'/C3' not separated")
        _require("A:c" in p_s1_1["native_pr_contacts_fp64"] and "B:c" in p_s1_1["native_pr_contacts_fp64"], "S1 case-sensitive A:c/B:c failed")
        exp_c_s1 = write_clean_cif_and_verify_fp64(p_s1_1["clean_atoms_by_alias"], s1_dir / "clean_s1.cif")
        _require(abs(exp_c_s1["X"]["1:CA"][0] - 512.000020) <= 1e-6, "S1 512.000020 FP64 text mismatch")

        # Verify sequence-evidence contract (§148.4): seq_sha256-only, sequence-only, both matching OK; both conflicting or neither -> ValueError!
        topo_s1, _ = _build_synthetic_topology_and_coords_tensor(p_seq, r_seq, p1_ca, p2_ca, r_c3)
        p_sha_s1, r_sha_s1 = sha256_bytes(p_seq.encode("utf-8")), sha256_bytes(r_seq.encode("utf-8"))
        _extract_verified_entity_sequences_from_topo_and_manifest(topo_s1, {"targets": {"9N9C": {"sequences": [
            {"entity_type": "proteinChain", "length": 12, "count": 2, "seq_sha256": p_sha_s1},
            {"entity_type": "rnaSequence", "length": 8, "count": 1, "sequence": r_seq},
        ]}}})
        _extract_verified_entity_sequences_from_topo_and_manifest(topo_s1, {"targets": {"9N9C": {"sequences": [
            {"entity_type": "proteinChain", "length": 12, "count": 2, "seq_sha256": p_sha_s1, "sequence": p_seq},
            {"entity_type": "rnaSequence", "length": 8, "count": 1, "seq_sha256": r_sha_s1, "sequence": r_seq},
        ]}}})
        for bad_seq_ent in (
            {"entity_type": "proteinChain", "length": 12, "count": 2},  # neither!
            {"entity_type": "proteinChain", "length": 12, "count": 2, "seq_sha256": p_sha_s1, "sequence": "G" * 12},  # conflict!
        ):
            try:
                _extract_verified_entity_sequences_from_topo_and_manifest(topo_s1, {"targets": {"9N9C": {"sequences": [
                    bad_seq_ent, {"entity_type": "rnaSequence", "length": 8, "count": 1, "seq_sha256": r_sha_s1},
                ]}}})
                raise AssertionError("S1 failed to reject bad sequence evidence")
            except ValueError:
                pass
        pos["S1_cif_raw_altloc_scheme_hetatm_seq"] = {
            "ok": True, "dot_vs_A_both_orders_x": [p_s1_1["ca_coords"]["A"][2][0], p_s1_2["ca_coords"]["A"][2][0]],
            "q_vs_A_both_orders_x": [p_s1_1["ca_coords"]["A"][4][0], p_s1_2["ca_coords"]["A"][4][0]],
            "canonical_hetatm_diff_vs_card2b": aud1["filter_diff_vs_card2b_build_L97"],
        }

        # ---- S2 & S3: Real DockQ 2.1.3 homodimer swap, one-side-only gap, exact <10 A iface/bb counts, exact 5.0 A FP32<5 vs FP64<=5, A->B->A ----
        s2_dir = tmp / "s2"
        s2_dir.mkdir()
        rep_p_seq = "AAAAA" * 73
        rep_r_seq = "AAAAA" * 4
        p_ids_nat = [1, 2, 3, 4, 5, 6, 7, 8, 358, 359, 360, 361, 362, 363, 364, 365]
        # ONE-SIDE-ONLY GAP: pred has EXTRA residues 9, 10 inside native's gap 9..357 (§148.6)!
        p_ids_pred_extra = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 358, 359, 360, 361, 362, 363, 364, 365]
        r_ids_hi = [1, 2, 3, 4, 5, 6, 15, 16, 17, 18, 19, 20]
        _, _, p1_24, p2_24, r_16 = _build_synthetic_homodimer_coords(18, 12)
        p1_hi = {rid: p1_24[i + 1].copy() for i, rid in enumerate(p_ids_nat)}
        p1_hi[p_ids_nat[-1]] = np.array([512.000020, 4.0, 2.0], dtype=np.float64)
        p2_hi = {rid: p2_24[i + 1].copy() for i, rid in enumerate(p_ids_nat)}
        r_hi = {rid: r_16[i + 1].copy() for i, rid in enumerate(r_ids_hi)}
        # Extra pred residues 9, 10 placed far away so they cannot affect aligned coords
        p1_pred_map = dict(p1_hi); p1_pred_map[9] = np.array([150.0, 0.0, 0.0]); p1_pred_map[10] = np.array([154.0, 0.0, 0.0])
        p2_pred_map = dict(p2_hi); p2_pred_map[9] = np.array([150.0, 10.0, 0.0]); p2_pred_map[10] = np.array([154.0, 10.0, 0.0])

        nat_s2 = s2_dir / "nat_s2.cif"
        _write_synthetic_native_mmcif(nat_s2, rep_p_seq, rep_r_seq, p1_res_ids=p_ids_nat, p2_res_ids=p_ids_nat, r_res_ids=r_ids_hi, p1_ca=p1_hi, p2_ca=p2_hi, r_c3=r_hi)
        parsed_s2 = parse_native_ba1_cif(nat_s2, [
            {"entity_type": "proteinChain", "sequence": rep_p_seq, "length": 365, "count": 2},
            {"entity_type": "rnaSequence", "sequence": rep_r_seq, "length": 20, "count": 1},
        ])
        nat_clean_s2 = s2_dir / "nat_clean_s2.cif"
        write_clean_cif_and_verify_fp64(parsed_s2["clean_atoms_by_alias"], nat_clean_s2)

        # Independently compute ground-truth <10 A native interface residue count & backbone atom count on XZ (A:C)!
        dq_bb = {"CA", "C", "N", "O", "C1'", "C2'", "C3'", "C4'", "C5'", "O2'", "O3'", "O4'", "O5'", "P", "OP1", "OP2"}
        gt_p_if: Set[int] = set()
        gt_r_if: Set[int] = set()
        for pr, p_pts in parsed_s2["heavy_by_chain_res"]["A"].items():
            for rr, r_pts in parsed_s2["heavy_by_chain_res"]["C"].items():
                dmin = min(float(np.linalg.norm(a - b)) for a in p_pts for b in r_pts)
                if dmin < 10.0:
                    gt_p_if.add(pr); gt_r_if.add(rr)
        gt_n_if_res = len(gt_p_if) + len(gt_r_if)
        gt_n_bb = sum(1 for at in parsed_s2["clean_atoms_by_alias"]["X"] if at["res_1b"] in gt_p_if and at["atom_name"] in dq_bb) + \
                  sum(1 for at in parsed_s2["clean_atoms_by_alias"]["Z"] if at["res_1b"] in gt_r_if and at["atom_name"] in dq_bb)

        def _write_pred_hi(dst: Path, p_ids_use: Sequence[int], ca_a: Mapping[int, np.ndarray], ca_b: Mapping[int, np.ndarray], c3_c: Mapping[int, np.ndarray]) -> None:
            aby: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": [], "C": []}
            for cid, ent, rids, cmap, is_r in (("A", 1, p_ids_use, ca_a, False), ("B", 1, p_ids_use, ca_b, False), ("C", 2, r_ids_hi, c3_c, True)):
                for r1 in rids:
                    comp = "A" if is_r else "ALA"
                    alist = _syn_residue_atoms_rna(r1, comp, cmap[r1]) if is_r else _syn_residue_atoms_prot(r1, comp, cmap[r1])
                    for aname, el, xyz, _ in alist:
                        aby[cid].append({"entity_id": ent, "alias": cid, "res_1b": r1, "comp": comp, "atom_name": aname, "elem": el, "xyz": xyz.tolist()})
            write_clean_cif_and_verify_fp64(aby, dst)

        pred_m0_cif = s2_dir / "pred_m0_onesidegap.cif"
        pred_m1_cif = s2_dir / "pred_m1_swapped.cif"
        pred_sh_cif = s2_dir / "pred_shifted.cif"
        _write_pred_hi(pred_m0_cif, p_ids_pred_extra, p1_pred_map, p2_pred_map, r_hi)  # one-side-only gap!
        _write_pred_hi(pred_m1_cif, p_ids_nat, p2_hi, p1_hi, r_hi)
        _write_pred_hi(pred_sh_cif, p_ids_nat, p1_hi, p2_hi, {k: v + np.array([0.0, 0.0, -6.0]) for k, v in r_hi.items()})

        exp_int_hi = {
            f"{na}->{pc}": [[int(r1), "A" if na == "Z" else "ALA"] for r1 in (r_ids_hi if na == "Z" else p_ids_nat)]
            for na, pc in (("X", "A"), ("X", "B"), ("Y", "A"), ("Y", "B"), ("Z", "C"))
        }
        M0 = {"X": "A", "Y": "B", "Z": "C"}
        M1 = {"X": "B", "Y": "A", "Z": "C"}
        w_s23 = run_dockq213_worker_batch(
            nat_clean_s2,
            [
                {"tag": "A_first", "pred_cif": str(pred_m0_cif), "chain_maps": {"M0": M0, "M1": M1}, "expected_intersections": exp_int_hi},
                {"tag": "B_swapped", "pred_cif": str(pred_m1_cif), "chain_maps": {"M0": M0, "M1": M1}, "expected_intersections": exp_int_hi},
                {"tag": "C_shifted", "pred_cif": str(pred_sh_cif), "chain_maps": {"M0": M0, "M1": M1}, "expected_intersections": exp_int_hi},
                {"tag": "A_second", "pred_cif": str(pred_m0_cif), "chain_maps": {"M0": M0, "M1": M1}, "expected_intersections": exp_int_hi},
            ],
            verify_expected_shas=True,
        )
        _require(w_s23["fp32_readback_audit"]["max_pred_fp32_round_err_A"] == 0.0 and w_s23["fp32_readback_audit"]["max_pred_vs_fp64_err_A"] >= 1.9e-5,
                 f"S2 512.000020 FP32 audit failed: {w_s23['fp32_readback_audit']}")
        xz_s2 = w_s23["results"]["A_first"]["maps"]["M0"]["interfaces"]["XZ"]
        _require(xz_s2["n_nat_iface_res_total"] == gt_n_if_res and xz_s2["n_nat_iface_res_aligned"] == gt_n_if_res and xz_s2["aligned_interface_coverage"] == 1.0,
                 f"S2 exact iface res count mismatch: got={xz_s2}, gt={gt_n_if_res}")
        _require(xz_s2["n_common_bb_atoms"] == gt_n_bb, f"S2 exact bb count mismatch: got={xz_s2['n_common_bb_atoms']}, gt={gt_n_bb}")
        sel_a1 = select_global_homomer_bijection(w_s23["results"]["A_first"]["maps"]["M0"], w_s23["results"]["A_first"]["maps"]["M1"])
        sel_b = select_global_homomer_bijection(w_s23["results"]["B_swapped"]["maps"]["M0"], w_s23["results"]["B_swapped"]["maps"]["M1"])
        sel_sh = select_global_homomer_bijection(w_s23["results"]["C_shifted"]["maps"]["M0"], w_s23["results"]["C_shifted"]["maps"]["M1"])
        _require(sel_a1["primary_valid"] and sel_a1["primary_selected_map"] == "M0" and abs(sel_a1["M0_summary"]["pr_dockq_equal2"] - 1.0) <= 1e-6, f"S2 M0 failed: {sel_a1}")
        _require(sel_b["primary_valid"] and sel_b["primary_selected_map"] == "M1" and abs(sel_b["M1_summary"]["pr_dockq_equal2"] - 1.0) <= 1e-6 and sel_b["M0_summary"]["pr_dockq_equal2"] < 0.5, f"S2 M1 failed: {sel_b}")

        # Exact 5.000000 A boundary coexistence: DockQ FP32 strict < 5.0 vs standalone FP64 <= 5.0 (§148.6)!
        b5_dir = s2_dir / "exact_5A"
        b5_dir.mkdir()
        # Construct 2 protein residues (1,2) & 2 RNA residues (1,2): res 1-1 min heavy dist = 4.500000 A; res 2-2 min heavy dist = EXACT 5.000000 A!
        b5_atoms = {
            "X": [
                {"entity_id": 1, "alias": "X", "res_1b": 1, "comp": "ALA", "atom_name": "CA", "elem": "C", "xyz": [0.0, 0.0, 0.0]},
                {"entity_id": 1, "alias": "X", "res_1b": 1, "comp": "ALA", "atom_name": "N",  "elem": "N", "xyz": [0.0, -2.0, 0.0]},
                {"entity_id": 1, "alias": "X", "res_1b": 1, "comp": "ALA", "atom_name": "C",  "elem": "C", "xyz": [0.0, -2.0, 2.0]},
                {"entity_id": 1, "alias": "X", "res_1b": 2, "comp": "ALA", "atom_name": "CA", "elem": "C", "xyz": [30.0, 0.0, 0.0]},
                {"entity_id": 1, "alias": "X", "res_1b": 2, "comp": "ALA", "atom_name": "N",  "elem": "N", "xyz": [30.0, -2.0, 0.0]},
                {"entity_id": 1, "alias": "X", "res_1b": 2, "comp": "ALA", "atom_name": "C",  "elem": "C", "xyz": [30.0, -2.0, 2.0]},
            ],
            "Z": [
                {"entity_id": 2, "alias": "Z", "res_1b": 1, "comp": "A", "atom_name": "C3'", "elem": "C", "xyz": [0.0, 4.5, 0.0]},   # exact 4.5 A (< 5)
                {"entity_id": 2, "alias": "Z", "res_1b": 1, "comp": "A", "atom_name": "P",   "elem": "P", "xyz": [0.0, 6.5, 0.0]},
                {"entity_id": 2, "alias": "Z", "res_1b": 1, "comp": "A", "atom_name": "C4'", "elem": "C", "xyz": [0.0, 6.5, 2.0]},
                {"entity_id": 2, "alias": "Z", "res_1b": 2, "comp": "A", "atom_name": "C3'", "elem": "C", "xyz": [30.0, 5.0, 0.0]},  # EXACT 5.000000 A!
                {"entity_id": 2, "alias": "Z", "res_1b": 2, "comp": "A", "atom_name": "P",   "elem": "P", "xyz": [30.0, 7.0, 0.0]},
                {"entity_id": 2, "alias": "Z", "res_1b": 2, "comp": "A", "atom_name": "C4'", "elem": "C", "xyz": [30.0, 7.0, 2.0]},
            ],
        }
        b5_nat_cif = b5_dir / "b5_nat.cif"
        write_clean_cif_and_verify_fp64(b5_atoms, b5_nat_cif, entry_id="B5")
        b5_heavy = {
            "X": {1: [np.array(a["xyz"]) for a in b5_atoms["X"] if a["res_1b"] == 1], 2: [np.array(a["xyz"]) for a in b5_atoms["X"] if a["res_1b"] == 2]},
            "Z": {1: [np.array(a["xyz"]) for a in b5_atoms["Z"] if a["res_1b"] == 1], 2: [np.array(a["xyz"]) for a in b5_atoms["Z"] if a["res_1b"] == 2]},
        }
        fp64_b5_contacts = extract_pred_pr_contacts_fp64(b5_heavy, "X", "Z", cutoff_A=5.0)
        w_b5 = run_dockq213_worker_batch(
            b5_nat_cif,
            [{"tag": "b5", "pred_cif": str(b5_nat_cif), "chain_maps": {"M0": {"X": "X", "Z": "Z"}},
              "expected_intersections": {"X->X": [[1, "ALA"], [2, "ALA"]], "Z->Z": [[1, "A"], [2, "A"]]}}],
            verify_expected_shas=True,
        )
        dq_b5_nat_total = int(w_b5["results"]["b5"]["maps"]["M0"]["interfaces"]["XZ"]["nat_total"])
        _require(dq_b5_nat_total == 1 and fp64_b5_contacts == [[1, 1], [2, 2]],
                 f"S2 exact 5.0 A coexistence failed: dockq_lt5={dq_b5_nat_total}, fp64_le5={fp64_b5_contacts}")

        pos["S2_real_dockq213_oneside_gap_5A_coexist"] = {
            "ok": True, "M0_pr_q": sel_a1["M0_summary"]["pr_dockq_equal2"], "swapped_selected": sel_b["primary_selected_map"],
            "gt_iface_res_and_bb": [gt_n_if_res, gt_n_bb],
            "exact_5A_dockq_lt5_vs_fp64_le5": [dq_b5_nat_total, len(fp64_b5_contacts)],
            "worker_module_shas": w_s23["provenance"]["module_shas"],
            "worker_source_sha256": w_s23["provenance"]["worker_source_sha256"],
        }

        # S3: A -> B -> A cache isolation
        _require(w_s23["results"]["A_first"] == w_s23["results"]["A_second"], "S3 cache bleed: A_second != A_first")
        _require(sel_sh["M0_summary"]["pr_dockq_equal2"] < sel_a1["M0_summary"]["pr_dockq_equal2"] - 0.1, "S3 shifted not distinct")
        pos["S3_dockq_cache_isolation_ABA"] = {"ok": True, "A_first_eq_A_second": True, "shifted_q": sel_sh["M0_summary"]["pr_dockq_equal2"]}

        # ---- S4: PR_mean vs full_BA1_total_DockQ divergence + 5-level tie-break cascade ----
        def _fake_map(pr1_q: float, pr2_q: float, pp_q: float, fn1: float = 0.5, ir1: float = 2.0) -> Dict[str, Any]:
            return {
                "total_dockq": pr1_q + pr2_q + pp_q,
                "interfaces": {
                    "XZ": {"DockQ": pr1_q, "fnat": fn1, "iRMSD": ir1, "LRMSD": 5.0},
                    "YZ": {"DockQ": pr2_q, "fnat": fn1, "iRMSD": ir1, "LRMSD": 5.0},
                    "XY": {"DockQ": pp_q, "fnat": 0.5, "iRMSD": 2.0, "LRMSD": 5.0},
                },
            }
        sel_div = select_global_homomer_bijection(_fake_map(0.6, 0.4, 0.1), _fake_map(0.25, 0.65, 0.5))
        _require(sel_div["primary_selected_map"] == "M0" and sel_div["s_map_1_selected_map"] == "M1" and sel_div["s_map_1_disagrees_with_primary"] is True, f"S4 div: {sel_div}")
        sel_t2 = select_global_homomer_bijection(_fake_map(0.5, 0.5, 0.2), _fake_map(0.5, 0.5, 0.4))
        sel_t3 = select_global_homomer_bijection(_fake_map(0.5, 0.5, 0.3, fn1=0.4), _fake_map(0.5, 0.5, 0.3, fn1=0.6))
        sel_t4 = select_global_homomer_bijection(_fake_map(0.5, 0.5, 0.3, fn1=0.5, ir1=3.0), _fake_map(0.5, 0.5, 0.3, fn1=0.5, ir1=1.5))
        sel_t5 = select_global_homomer_bijection(_fake_map(0.5, 0.5, 0.3, fn1=0.5, ir1=2.0), _fake_map(0.5, 0.5, 0.3, fn1=0.5, ir1=2.0))
        _require(sel_t2["primary_selected_map"] == "M1" and sel_t2["primary_tie_reason"] == "decided_by:full_ba1_total_dockq", "S4 t2")
        _require(sel_t3["primary_selected_map"] == "M1" and sel_t3["primary_tie_reason"] == "decided_by:pr_fnat_equal2", "S4 t3")
        _require(sel_t4["primary_selected_map"] == "M1" and sel_t4["primary_tie_reason"] == "decided_by:pr_irmsd_equal2", "S4 t4")
        _require(sel_t5["primary_selected_map"] == "M0" and sel_t5["primary_tie_reason"] == "lexicographic_tie_M0", "S4 t5")
        pos["S4_map_divergence_and_tiebreak"] = {"ok": True, "div_primary": sel_div["primary_selected_map"], "div_s_map_1": sel_div["s_map_1_selected_map"]}

        # ---- S5: RNA TM-score 6 d0 boundaries, 2-tetrahedra MM (-2 vs -1), 1e-14 MM tol, SO(3), mirror, hinge ----
        d0_checks = {L: rna_tm_d0_param_set_h(L) for L in (11, 12, 15, 16, 19, 20, 23, 24, 29, 30, 93)}
        _require(d0_checks[11] == 0.3 and d0_checks[12] == 0.4 and d0_checks[15] == 0.4 and d0_checks[16] == 0.5, "S5 d0 low")
        _require(d0_checks[19] == 0.5 and d0_checks[20] == 0.6 and d0_checks[23] == 0.6 and d0_checks[24] == 0.7 and d0_checks[29] == 0.7, "S5 d0 mid")
        _require(abs(d0_checks[30] - (0.6 * math.sqrt(29.5) - 2.5)) <= 1e-12 and abs(d0_checks[93] - (0.6 * math.sqrt(92.5) - 2.5)) <= 1e-12, "S5 d0 hi")
        _require(MM_MONOTONICITY_TOL == 1e-14, f"S5 MM_MONOTONICITY_TOL != 1e-14: {MM_MONOTONICITY_TOL}")

        d0_tet = rna_tm_d0_param_set_h(8.0)
        tet = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, math.sqrt(3)/2, 0.0], [0.5, math.sqrt(3)/6, math.sqrt(2/3)]], dtype=np.float64)
        P_tet = np.vstack([tet, tet + np.array([10.0, 0.0, 0.0])])
        Q_tet = np.vstack([tet, tet + np.array([10.0 + 4.0 * d0_tet, 0.0, 0.0])])
        s2_0 = np.sum((P_tet - Q_tet) ** 2, axis=-1)
        tm_0 = float(np.sum(1.0 / (1.0 + s2_0 / (d0_tet ** 2))) / 8.0)
        f_bad = weighted_kabsch_fit(P_tet, Q_tet, weights=1.0 / (1.0 + s2_0 / (d0_tet ** 2)))
        f_mm = weighted_kabsch_fit(P_tet, Q_tet, weights=1.0 / np.square(1.0 + s2_0 / (d0_tet ** 2)))
        tm_bad, _ = _eval_tm_objective(P_tet, Q_tet, f_bad[0], f_bad[1], d0_tet, 8.0)
        tm_mm, _ = _eval_tm_objective(P_tet, Q_tet, f_mm[0], f_mm[1], d0_tet, 8.0)
        _require(abs(tm_0 - 9.0 / 17.0) <= 1e-12 and tm_bad < tm_0 - 0.01 and tm_mm > tm_0 + 5e-5, "S5 tet MM")
        tm_tet_opt = compute_rna_tm_score_fixed_corr(P_tet, Q_tet, list(range(1, 9)), L_norm=8.0)
        _require(tm_tet_opt["defined"] and tm_tet_opt["tm_score"] >= tm_mm - 1e-12, "S5 tet opt")

        pts30 = np.array([[1.8 * i, 3.0 * math.sin(0.5 * i), 2.5 * math.cos(0.4 * i)] for i in range(30)], dtype=np.float64)
        seq30 = list(range(1, 31))
        _require(abs(compute_rna_tm_score_fixed_corr(pts30, pts30, seq30, L_norm=30.0)["tm_score"] - 1.0) <= 1e-12, "S5 id")
        q_rand, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
        if np.linalg.det(q_rand) < 0:
            q_rand[:, 2] *= -1.0
        pts30_rot = pts30 @ q_rand.T + np.array([17.3, -9.2, 4.1])
        _require(abs(compute_rna_tm_score_fixed_corr(pts30_rot, pts30, seq30, L_norm=30.0)["tm_score"] - 1.0) <= 1e-12, "S5 rot")
        pts30_mir = pts30.copy(); pts30_mir[:, 2] *= -1.0
        tm_mir = compute_rna_tm_score_fixed_corr(pts30_mir, pts30, seq30, L_norm=30.0)
        _require(tm_mir["tm_score"] < 0.90, "S5 mir")
        pts30_hinge = pts30.copy(); piv = pts30[19]
        R90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        pts30_hinge[20:] = (pts30[20:] - piv) @ R90.T + piv
        fit_glob = weighted_kabsch_fit(pts30_hinge, pts30)
        tm_glob, _ = _eval_tm_objective(pts30_hinge, pts30, fit_glob[0], fit_glob[1], rna_tm_d0_param_set_h(30.0), 30.0)
        tm_ms = compute_rna_tm_score_fixed_corr(pts30_hinge, pts30, seq30, L_norm=30.0)
        _require(tm_ms["tm_score"] > tm_glob + 0.15, "S5 hinge")
        pos["S5_rna_tm_regimes_and_mm_monotonicity"] = {
            "ok": True, "mm_monotonicity_tol": MM_MONOTONICITY_TOL,
            "tet_tm0": round(tm_0, 6), "tet_bad_m1": round(tm_bad, 6), "tet_mm_m2": round(tm_mm, 6),
            "mirror_tm": round(tm_mir["tm_score"], 6), "hinge_glob_vs_ms": [round(tm_glob, 6), round(tm_ms["tm_score"], 6)],
        }

        # ---- S6: Independent L_norm=N_nat vs L_norm=93 optimization ----
        pts60 = np.array([[1.6 * i, 2.8 * math.sin(0.4 * i), 2.1 * math.cos(0.35 * i)] for i in range(60)], dtype=np.float64)
        pts60_pert = pts60 + np.random.default_rng(11).normal(0.0, 2.2, size=pts60.shape)
        tm_lnat = compute_rna_tm_score_fixed_corr(pts60_pert, pts60, list(range(1, 61)), L_norm=60.0)
        tm_l93 = compute_rna_tm_score_fixed_corr(pts60_pert, pts60, list(range(1, 61)), L_norm=93.0)
        naive_scaled = tm_lnat["tm_score"] * (60.0 / 93.0)
        _require(abs(tm_l93["tm_score"] - naive_scaled) > 0.02, "S6 L_norm")
        pos["S6_rna_tm_independent_lnorm_opt"] = {"ok": True, "tm_lnat60": round(tm_lnat["tm_score"], 6), "tm_l93": round(tm_l93["tm_score"], 6), "naive_scaled": round(naive_scaled, 6)}

        # ---- S7: RNA lDDT, contiguous windows, chirality, AND paired same-start window delta misaligned-start counterexample (§148.6)! ----
        _require(abs(compute_lddt_exact(pts30_rot, pts30)["lddt"] - 1.0) <= 1e-12, "S7 lDDT rot")
        ld_empty = compute_lddt_exact(np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]]))
        _require((not ld_empty["defined"]) and ld_empty["lddt"] is None, "S7 empty lDDT")
        p_win = {s: pts30[s - 1] for s in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]}
        q_win = {s: pts30[s - 1] + np.array([0.0, 0.0, 0.2 * (s % 2)]) for s in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11]}
        w_res = compute_contiguous_label_windows(p_win, q_win, window_lens=(5, 9))
        _require(w_res["L5"]["defined"] and sorted(w_res["L5"]["per_start_rmsd_A"].keys()) == ["1", "7"] and (not w_res["L9"]["defined"]), "S7 windows")
        # Misaligned-start counterexample: diff of medians = 3.0 - 1.25 = +1.75 vs true paired same-start {1} delta = 1.0 - 2.0 = -1.0!
        syn_w_arm = {"L5": {"per_start_rmsd_A": {"1": 1.0, "7": 5.0}}, "L9": {"per_start_rmsd_A": {"1": 2.0}}}
        syn_w_ref = {"L5": {"per_start_rmsd_A": {"1": 2.0, "9": 0.5}}, "L9": {"per_start_rmsd_A": {"10": 1.5}}}
        pw_ce = compute_paired_same_start_window_deltas(syn_w_arm, syn_w_ref, window_lens=(5, 9))
        _require(pw_ce["L5"]["defined"] and pw_ce["L5"]["n_paired_windows"] == 1 and pw_ce["L5"]["paired_starts_label_seq"] == [1]
                 and pw_ce["L5"]["n_arm_only_starts"] == 1 and pw_ce["L5"]["n_ref_only_starts"] == 1
                 and abs(pw_ce["L5"]["median_delta_A"] - (-1.0)) <= 1e-12, f"S7 misaligned counterexample failed: {pw_ce['L5']}")
        _require((not pw_ce["L9"]["defined"]) and pw_ce["L9"]["reason"] == "no_common_window_starts", f"S7 empty common starts failed: {pw_ce['L9']}")
        planar_pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 2.0, 0.0], [3.0, 1.5, 0.0]])
        _require(compute_chirality_mirror_diag(planar_pts, planar_pts)["is_planar_ambiguous"] is True, "S7 planar")
        _require(compute_chirality_mirror_diag(pts30_mir, pts30)["mirror_preferred"] is True, "S7 nonplanar mirror")
        pos["S7_rna_lddt_windows_paired_delta_chirality"] = {
            "ok": True, "L5_starts": ["1", "7"],
            "misaligned_counterexample_paired_delta": pw_ce["L5"]["median_delta_A"],
            "empty_common_starts_reason": pw_ce["L9"]["reason"],
        }

        # ---- S8: Exact Pythagorean frame decomp ----
        prot_pts = np.vstack([np.array(list(p1_24.values())), np.array(list(p2_24.values()))])
        rna_pts = np.array(list(r_16.values()))
        dec_tr = compute_protein_frame_rna_decomp(prot_pts, prot_pts, rna_pts + np.array([25.0, 0.0, 0.0]), rna_pts)
        _require(abs(dec_tr["rna_com_err_A"] - 25.0) <= 1e-10 and dec_tr["rna_frame_centered_rmsd_A"] <= 1e-10 and dec_tr["rna_internal_opt_rmsd_A"] <= 1e-10, "S8 trans")
        dq_lrmsd25 = (1.0 / (1.0 + (25.0 / 8.5) ** 2)) / 3.0
        _require(dq_lrmsd25 >= 0.03454, "S8 25A DockQ floor")
        mu_r = rna_pts.mean(axis=0)
        dec_rot = compute_protein_frame_rna_decomp(prot_pts, prot_pts, (rna_pts - mu_r) @ R90.T + mu_r, rna_pts)
        _require(dec_rot["rna_com_err_A"] <= 1e-10 and dec_rot["rna_frame_rmsd_A"] > 1.0 and dec_rot["rna_internal_opt_rmsd_A"] <= 1e-10, "S8 pure rot")
        noise_zc = np.random.default_rng(19).normal(0.0, 2.0, size=rna_pts.shape); noise_zc -= noise_zc.mean(axis=0, keepdims=True)
        dec_int = compute_protein_frame_rna_decomp(prot_pts, prot_pts, rna_pts + noise_zc, rna_pts)
        _require(dec_int["rna_com_err_A"] <= 1e-10 and dec_int["rna_internal_opt_rmsd_A"] > 1.0 and dec_int["frame_ge_internal_opt"] is True, "S8 int dist")
        pos["S8_frame_pythagorean_and_pure_rot_trans"] = {"ok": True, "trans25_lrmsd_dockq_term": round(dq_lrmsd25, 6), "pure_rot_frame_rmsd": round(dec_rot["rna_frame_rmsd_A"], 6)}

        # ---- S9: Both LOCO counterexamples (9a & 9b) + zero-net-mean leverage null ----
        pids4 = ["p0", "p1", "p2", "p3"]
        g9a = {"p0": [0.100, -0.020, 0.0, 0.0, 0.0], "p1": [-0.020, 0.025, 0.0, 0.0, 0.0], "p2": [0.0]*5, "p3": [0.0]*5}
        r9a, r9a_2 = compute_hierarchical_contrast_stats(g9a, pids4), compute_hierarchical_contrast_stats(g9a, ["p0", "p1"])
        _require(abs(r9a["complete_mean"] - 17.0 / 4000.0) <= 1e-12 and abs(r9a["lono"]["min_mean"] - 1.0 / 3200.0) <= 1e-12 and abs(r9a["lopo"]["min_mean"] - 1.0 / 3000.0) <= 1e-12, "S9a")
        _require(abs(r9a["loco"]["min_mean"] - (-1.0 / 1000.0)) <= 1e-12 and abs(r9a_2["loco"]["min_mean"] - (-1.0 / 500.0)) <= 1e-12 and abs(r9a["single_cell_leverage"]["leverage_ratio"] - (20.0 / 17.0)) <= 1e-12, "S9a loco")
        g9b = {"p0": [0.100, -0.020, 0.0, 0.0, 0.0], "p1": [-0.020, 0.042, 0.0, 0.0, 0.0], "p2": [0.0]*5, "p3": [0.0]*5}
        r9b, r9b_2 = compute_hierarchical_contrast_stats(g9b, pids4), compute_hierarchical_contrast_stats(g9b, ["p0", "p1"])
        _require(abs(r9b["loco"]["descriptive_flat_pooled_mean_min_not_primary"] - 1.0 / 9500.0) <= 1e-12 and abs(r9b["loco"]["min_mean"] - (-3.0 / 20000.0)) <= 1e-12 and abs(r9b_2["loco"]["min_mean"] - (-3.0 / 10000.0)) <= 1e-12, "S9b")
        r_zero = compute_hierarchical_contrast_stats({p: [0.01, -0.01, 0.0, 0.0, 0.0] for p in pids4}, pids4)
        _require((not r_zero["single_cell_leverage"]["defined"]) and r_zero["single_cell_leverage"]["reason"] == "zero_net_mean" and r_zero["single_cell_leverage"]["leverage_ratio"] is None, "S9 zero")
        pos["S9_loco_counterexamples_and_zero_net_sum"] = {"ok": True, "9a_loco_min": r9a["loco"]["min_mean"], "9b_flat19_pos": r9b["loco"]["descriptive_flat_pooled_mean_min_not_primary"], "9b_hier_neg": r9b["loco"]["min_mean"]}

        # ---- S10: Exhaustive Decision Tree D0-D5 ----
        def _mk_st(mean_v: float, all_pos: bool = True, comp: bool = True) -> Dict[str, Any]:
            return {"is_complete": comp, "complete_mean": mean_v if comp else None, "lono": {"all_pos": all_pos}, "lopo": {"all_pos": all_pos}, "loco": {"all_pos": all_pos}}
        dt_d1 = classify_decision_tree_d0_to_d5(layer2_available=True, overall_cb=_mk_st(0.1), overall_cw=_mk_st(0.05), overall_joint_n_valid=20, clean_cb=_mk_st(0.15), clean_cw=_mk_st(0.08), clean_joint_n_valid=10, within_draw_clean_minus_perm=_mk_st(0.05), overall_rna_tm_cb=-0.05, overall_rna_lddt_cb=-0.05, clean_rna_tm_cb=-0.05, clean_rna_lddt_cb=-0.05)
        dt_d0 = classify_decision_tree_d0_to_d5(layer2_available=True, overall_cb=_mk_st(0.1), overall_cw=_mk_st(0.05), overall_joint_n_valid=20, clean_cb=_mk_st(0.15), clean_cw=_mk_st(0.08), clean_joint_n_valid=10, within_draw_clean_minus_perm=_mk_st(0.05), overall_rna_tm_cb=None, overall_rna_lddt_cb=0.0, clean_rna_tm_cb=0.0, clean_rna_lddt_cb=0.0)
        dt_d4 = classify_decision_tree_d0_to_d5(layer2_available=True, overall_cb=_mk_st(0.0, False), overall_cw=_mk_st(0.05), overall_joint_n_valid=20, clean_cb=_mk_st(-0.01, False), clean_cw=_mk_st(0.05), clean_joint_n_valid=10, within_draw_clean_minus_perm=_mk_st(0.01), overall_rna_tm_cb=0.0, overall_rna_lddt_cb=0.0, clean_rna_tm_cb=0.0, clean_rna_lddt_cb=0.0)
        dt_d2 = classify_decision_tree_d0_to_d5(layer2_available=True, overall_cb=_mk_st(0.05), overall_cw=_mk_st(-0.01, False), overall_joint_n_valid=20, clean_cb=_mk_st(0.08), clean_cw=_mk_st(0.0, False), clean_joint_n_valid=10, within_draw_clean_minus_perm=_mk_st(0.01), overall_rna_tm_cb=0.0, overall_rna_lddt_cb=0.0, clean_rna_tm_cb=0.0, clean_rna_lddt_cb=0.0)
        dt_d3 = classify_decision_tree_d0_to_d5(layer2_available=True, overall_cb=_mk_st(0.1), overall_cw=_mk_st(0.05), overall_joint_n_valid=20, clean_cb=_mk_st(0.15), clean_cw=_mk_st(0.08), clean_joint_n_valid=10, within_draw_clean_minus_perm=_mk_st(0.05), overall_rna_tm_cb=-0.0501, overall_rna_lddt_cb=0.0, clean_rna_tm_cb=0.0, clean_rna_lddt_cb=0.0)
        dt_d5 = classify_decision_tree_d0_to_d5(layer2_available=True, overall_cb=_mk_st(0.05), overall_cw=_mk_st(0.02), overall_joint_n_valid=20, clean_cb=_mk_st(-0.02, False), clean_cw=_mk_st(0.02), clean_joint_n_valid=10, within_draw_clean_minus_perm=_mk_st(-0.01, False), overall_rna_tm_cb=0.0, overall_rna_lddt_cb=0.0, clean_rna_tm_cb=0.0, clean_rna_lddt_cb=0.0)
        _require(dt_d1["bucket"].startswith("D1_") and dt_d0["bucket"].startswith("D0_") and dt_d4["bucket"].startswith("D4_") and dt_d2["bucket"].startswith("D2_") and dt_d3["bucket"].startswith("D3_") and dt_d5["bucket"].startswith("D5_"), "S10")
        pos["S10_decision_tree_exhaustive"] = {"ok": True, "buckets": [dt_d0["bucket"], dt_d1["bucket"], dt_d2["bucket"], dt_d3["bucket"], dt_d4["bucket"], dt_d5["bucket"]]}

        # ---- S11 & S12: Upstream production tensor-SHA fixture -> Projection v2 (full & 4-only) -> Unified atomic pipeline (all 3 modes) -> Ironclad roundtrip ----
        fix_dir = tmp / "full_syn"
        fix_dir.mkdir()
        # Generate Stage-1 lock formal_coord_shas directly via LIVE upstream 2bc4a130 `sha256_tensor`!
        fx = _make_full_synthetic_stage1_stage1b_fixture(fix_dir, tensor_hasher=s1_prod_hash)
        # Cross-verify 18/18 arms match across 2bc4a130, d26db3b8, and eval_v2!
        for ak, ten in fx["raw_coords"].items():
            _require(sha256_tensor(ten) == s1_prod_hash(ten) == s1b_prod_hash(ten), f"S12 prod tensor SHA mismatch on {ak}")

        sealed_sha = sha256_file(fx["sealed_manifest_path"])
        pub_sha = sha256_file(fx["public_summary_path"])

        proj_full_dir = tmp / "proj_full"
        pm_full = execute_projection_atomic_0444(
            proj_full_dir, fx["sealed_manifest_path"], fx["public_summary_path"],
            expected_source_sha256=sealed_sha, expected_public_summary_sha256=pub_sha,
            expected_blind_packets_sha256=fx["blind_packets_sha256"], auth_mode="full_9n9c_with_common",
        )
        proj_full_p = proj_full_dir / "9n9c_layer2_projection.json"
        proj_full_sha = pm_full["files"]["9n9c_layer2_projection.json"]["sha256"]

        proj_4_dir = tmp / "proj_4only"
        pm_4 = execute_projection_atomic_0444(
            proj_4_dir, fx["sealed_manifest_path"], fx["public_summary_path"],
            expected_source_sha256=sealed_sha, expected_public_summary_sha256=pub_sha,
            expected_blind_packets_sha256=fx["blind_packets_sha256"], auth_mode="four_labels_only",
        )
        proj_4_p = proj_4_dir / "9n9c_layer2_projection.json"
        proj_4_sha = pm_4["files"]["9n9c_layer2_projection.json"]["sha256"]
        verify_published_projection_roundtrip(proj_full_dir, expected_projection_sha256=proj_full_sha, expected_auth_mode="full_9n9c_with_common")
        verify_published_projection_roundtrip(proj_4_dir, expected_projection_sha256=proj_4_sha, expected_auth_mode="four_labels_only")
        pos["S11_projection_v2_isolation_all_modes"] = {"ok": True, "full_sha": proj_full_sha, "four_only_sha": proj_4_sha}

        # Run full unified execute_stage1c_pipeline_atomic_0444 with R2 torch.load trap across ALL 3 modes!
        # Also capture S12's real 160-call worker output so §150.2 single-slot NaN fault-injection tests
        # run the full pipeline + 1e-13 roundtrip cleanly without 3x extra 160-call DockQ runs!
        orig_torch_load = torch.load
        orig_dockq_worker = globals()["run_dockq213_worker_batch"]
        cached_s12_worker_out: Dict[str, Any] = {}

        def _r2_guarded_torch_load(f, *args, **kwargs):
            if "r2_repeat" in str(f):
                raise RuntimeError("FORBIDDEN_R2_DESERIALIZATION_ATTEMPT")
            return orig_torch_load(f, *args, **kwargs)

        def _capturing_dockq_worker(*args, **kwargs):
            res = orig_dockq_worker(*args, **kwargs)
            if not cached_s12_worker_out:
                cached_s12_worker_out["data"] = copy.deepcopy(res)
            return res

        torch.load = _r2_guarded_torch_load  # type: ignore[assignment]
        globals()["run_dockq213_worker_batch"] = _capturing_dockq_worker
        try:
            out_s12_full = tmp / "out_s12_full"
            out_s12_4 = tmp / "out_s12_4only"
            out_s12_none = tmp / "out_s12_none"
            man_full = execute_stage1c_pipeline_atomic_0444(
                out_dir=out_s12_full, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=fx["native_cif_path"], expected_cif_sha256=fx["native_cif_sha256"],
                projection_path=proj_full_p, expected_projection_sha256=proj_full_sha,
                expected_projection_auth_mode="full_9n9c_with_common",
                expected_source_sealed_manifest_sha256=sealed_sha, expected_public_summary_sha256=pub_sha,
                rna_full_len=len(fx["rna_seq"]),
            )
            man_4 = execute_stage1c_pipeline_atomic_0444(
                out_dir=out_s12_4, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=fx["native_cif_path"], expected_cif_sha256=fx["native_cif_sha256"],
                projection_path=proj_4_p, expected_projection_sha256=proj_4_sha,
                expected_projection_auth_mode="four_labels_only",
                expected_source_sealed_manifest_sha256=sealed_sha, expected_public_summary_sha256=pub_sha,
                rna_full_len=len(fx["rna_seq"]),
            )
            # Only no_projection mode permits expected_cif_sha256=None -> runtime_recorded_only (§150)!
            man_none = execute_stage1c_pipeline_atomic_0444(
                out_dir=out_s12_none, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=fx["native_cif_path"], expected_cif_sha256=None,
                projection_path=None, rna_full_len=len(fx["rna_seq"]),
            )
        finally:
            torch.load = orig_torch_load  # type: ignore[assignment]
            globals()["run_dockq213_worker_batch"] = orig_dockq_worker

        l1_none_chk = json.loads((out_s12_none / "stage1c_layer1_opaque_report.json").read_text(encoding="utf-8"))
        _require(l1_none_chk["provenance"]["cif_sha_provenance"] == "runtime_recorded_only", "S12 no_proj cif_sha_provenance")

        l1_rep = json.loads((out_s12_full / "stage1c_layer1_opaque_report.json").read_text(encoding="utf-8"))
        l2_full = json.loads((out_s12_full / "stage1c_layer2_stratified_report.json").read_text(encoding="utf-8"))
        l2_4 = json.loads((out_s12_4 / "stage1c_layer2_stratified_report.json").read_text(encoding="utf-8"))
        l2_none = json.loads((out_s12_none / "stage1c_layer2_stratified_report.json").read_text(encoding="utf-8"))
        l1_sha_s12 = man_full["files"]["stage1c_layer1_opaque_report.json"]["sha256"]

        _require(l1_rep["provenance"]["dockq213_n_calls"] == 160 and l1_rep["mapping_audit"]["n_primary_valid_of_80"] == 80, "S12 DockQ calls")
        _require(l1_rep["provenance"]["fixed_top1_idx_U_reverified"] == 2, "S12 fixed_top1_idx_U")
        _require(l1_rep["opaque_4packet_summaries"]["PR_DockQ_equal2"]["cross_packet_cancellation_01_06"]["all_indices_cancel_on_mean"] is True, "S12 cancel")
        _require(l2_full["card2b_repro_audit"]["card2b_repro_claim_blocked"] is False and l2_full["quarantined_common_mask_diagnostics"] is None, "S12 repro audit")
        _require(l2_full["stratum_x_draw_table"]["Clean"]["P1"]["c_mirror_valid_cells"] == 5 and l2_full["stratum_x_draw_table"]["Clean"]["P1"]["joint_cb_cw_valid_cells"] == 5, "S12 stratum counts")
        _require(l2_none["decision_tree"]["bucket"] == "D0_UNDETERMINED_OR_INCOMPLETE", "S12 no_proj D0")
        _require(l2_4["common_mask_fnat_summaries_exact"] is None and l2_full["common_mask_fnat_summaries_exact"] is not None, "S12 common sep")
        _require(l1_rep["own_mask_fnat_by_packet"]["pkt_01"]["own_endpoints"]["prot"] != l2_full["common_mask_fnat_by_draw_arm"]["P1"]["common_endpoints"]["prot"], "S12 common != own")
        _require(l1_rep["paired_window_deltas_summary"]["c3p_vs_B"]["L5"]["is_complete"] and l1_rep["paired_window_deltas_summary"]["c1p_vs_U"]["L9"]["is_complete"], "S12 paired windows")

        rt_full = verify_published_stage1c_bundle_roundtrip(out_s12_full, projection_path=proj_full_p, expected_projection_sha256=proj_full_sha, expected_projection_auth_mode="full_9n9c_with_common", expected_source_sealed_manifest_sha256=sealed_sha, expected_public_summary_sha256=pub_sha)
        rt_4 = verify_published_stage1c_bundle_roundtrip(out_s12_4, projection_path=proj_4_p, expected_projection_sha256=proj_4_sha, expected_projection_auth_mode="four_labels_only", expected_source_sealed_manifest_sha256=sealed_sha, expected_public_summary_sha256=pub_sha)
        rt_none = verify_published_stage1c_bundle_roundtrip(out_s12_none, projection_path=None)

        m_k0 = compute_masked_fnat_precision_dual_iface({"A:C": [[5, 5]]}, {"A:C": [[20, 20]]}, [5], [5], 2, mask_name="test_k0")
        m_p0 = compute_masked_fnat_precision_dual_iface({"A:C": [[20, 20]]}, {"A:C": []}, [5], [5], 2, mask_name="test_p0")
        _require(m_k0["per_interface"]["A:C"]["fnat_reason"] == "native_kept_denominator_zero" and m_p0["per_interface"]["A:C"]["precision_reason"] == "pred_tp_plus_fp_zero", "S12 k0/p0")

        pos["S12_end_to_end_prod_tensor_sha_all_3_modes"] = {
            "ok": True, "zeros_prod_sha_verified_3way": h_our, "n_arms_verified_vs_2bc4a130_d26db3b8": 18,
            "dockq_calls": 160, "bucket_full": l2_full["decision_tree"]["bucket"],
            "bucket_four_only": l2_4["decision_tree"]["bucket"], "bucket_no_proj": l2_none["decision_tree"]["bucket"],
            "clean_cb_dockq": round(l2_full["stratified_summaries"]["Clean"]["metrics"]["PR_DockQ_equal2"]["contrasts"]["C_minus_B"]["complete_mean"], 6),
            "within_draw_clean_minus_perm_dockq": round(l2_full["within_draw_clean_minus_permnull"]["PR_DockQ_equal2"]["complete_mean"], 6),
            "all_3_roundtrips_ok_1e13": bool(rt_full["roundtrip_ok"] and rt_4["roundtrip_ok"] and rt_none["roundtrip_ok"]),
        }

        # =====================================================================
        # EXPANDED FAIL-CLOSED NEGATIVE TESTS (N1-N12 + ALL §148 COUNTEREXAMPLES)
        # =====================================================================

        # N1: python -O rejected with zero writes
        n1_out = tmp / "n1_opt_should_not_exist.json"
        p_n1 = subprocess.run([sys.executable, "-O", str(Path(__file__)), "--smoke_test", "--out_json", str(n1_out)], capture_output=True, text=True)
        _require(p_n1.returncode != 0 and not n1_out.exists(), f"N1 failed: rc={p_n1.returncode}")
        neg["N1_python_O_rejected_zero_writes"] = {"ok": True, "rc": p_n1.returncode}

        # N2: Existing out_dir rejected BEFORE opening ANY file (0 CIF opens proved with nonexistent CIF + untouched sentinel!)
        sent_n2 = (out_s12_full / "PUBLISH_MANIFEST.json").read_bytes()
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=out_s12_full, stage1_dir=tmp / "NONEXISTENT_S1", stage1b_dir=tmp / "NONEXISTENT_S1B",
                blind_packets_path=tmp / "NONEXISTENT_BP", blind_inputs_manifest_path=tmp / "NONEXISTENT_BI",
                native_cif_path=tmp / "NONEXISTENT_CIF.cif",
            )
            raise AssertionError("N2 failed")
        except ValueError as exc:
            _require("Refusing to overwrite" in str(exc) and (out_s12_full / "PUBLISH_MANIFEST.json").read_bytes() == sent_n2, f"N2 wrong: {exc}")
            neg["N2_existing_dir_zero_file_opens_untouched"] = {"ok": True, "error": str(exc).replace(str(tmp), "<TMP>")[:100]}

        # N3a: Stage-1 SHA tamper rejected with ZERO CIF opens & NO out_dir created (proved with nonexistent CIF path!)
        out_n3a = tmp / "out_n3a_never_created"
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=out_n3a, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=tmp / "NEVER_OPENED_CIF.cif",
                expected_stage1_shas={"stage1_9N9C_u_boltz2_raw_coords.pt": "0" * 64},
            )
            raise AssertionError("N3a failed")
        except ValueError as exc:
            _require("Stage-1 SHA mismatch for stage1_9N9C_u_boltz2_raw_coords.pt" in str(exc) and not out_n3a.exists(), f"N3a wrong: {exc}")
            neg["N3a_stage1_sha_tamper_zero_cif_opens"] = {"ok": True, "cif_opens": 0, "out_dir_created": False}

        # N3b: Raw-byte tensor SHA (non-production format) rejected with ZERO CIF opens (§148.1)!
        raw_sha_dir = tmp / "n3b_raw_sha_s1"
        raw_sha_dir.mkdir()
        for fn in ("stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt"):
            (raw_sha_dir / fn).write_bytes((fx["stage1_dir"] / fn).read_bytes())
        lk_raw = json.loads((fx["stage1_dir"] / "stage1_9N9C_u_boltz2_blind_lock.json").read_text(encoding="utf-8"))
        lk_raw["coord_bundle_audit"]["formal_coord_shas"]["U"] = sha256_bytes(fx["raw_coords"]["U"].contiguous().numpy().tobytes())
        (raw_sha_dir / "stage1_9N9C_u_boltz2_blind_lock.json").write_bytes(_canonical_json_bytes(lk_raw))
        (raw_sha_dir / "PUBLISH_MANIFEST.json").write_bytes(_canonical_json_bytes({
            "schema": "phase5_card3_stage1_publish_manifest_v2", "status": "PUBLISHED_0444_VERIFIED",
            "files": {fn: {"mode": "0444", "size_bytes": (raw_sha_dir / fn).stat().st_size, "sha256": sha256_file(raw_sha_dir / fn)}
                      for fn in ("stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt")},
        }))
        out_n3b = tmp / "out_n3b_never_created"
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=out_n3b, stage1_dir=raw_sha_dir, stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=tmp / "NEVER_OPENED_CIF.cif",
            )
            raise AssertionError("N3b failed to reject raw-byte tensor SHA")
        except ValueError as exc:
            _require("Coord SHA mismatch for U" in str(exc) and not out_n3b.exists(), f"N3b wrong: {exc}")
            neg["N3b_raw_byte_tensor_sha_rejected_zero_cif_opens"] = {"ok": True, "cif_opens": 0, "error": str(exc)[:90]}

        # N4: R2 SHA tamper rejected WITHOUT torch.load & with ZERO CIF opens!
        r2_tamper_dir = tmp / "n4_s1"
        r2_tamper_dir.mkdir()
        for fn in ("PUBLISH_MANIFEST.json", "stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt"):
            (r2_tamper_dir / fn).write_bytes((fx["stage1_dir"] / fn).read_bytes())
        (r2_tamper_dir / "r2_repeat_excluded_coords.pt").write_bytes(b"CORRUPT_R2_NOT_A_PICKLE")
        torch.load = _r2_guarded_torch_load  # type: ignore[assignment]
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=tmp / "out_n4_never", stage1_dir=r2_tamper_dir, stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=tmp / "NEVER_OPENED_CIF.cif",
            )
            raise AssertionError("N4 failed")
        except ValueError as exc:
            _require("r2_repeat_excluded_coords.pt" in str(exc) and not (tmp / "out_n4_never").exists(), f"N4 wrong: {exc}")
            neg["N4_r2_sha_tamper_never_deserialized_zero_cif_opens"] = {"ok": True, "cif_opens": 0}
        finally:
            torch.load = orig_torch_load  # type: ignore[assignment]

        # N5: NaN coordinate rejected with ZERO CIF opens!
        nan_dir = tmp / "n5_s1"
        nan_dir.mkdir()
        rc_nan = torch.load(fx["stage1_dir"] / "stage1_9N9C_u_boltz2_raw_coords.pt", map_location="cpu", weights_only=True)
        rc_nan["U"][0, 0, 0] = float("nan")
        torch.save(rc_nan, nan_dir / "stage1_9N9C_u_boltz2_raw_coords.pt")
        (nan_dir / "r2_repeat_excluded_coords.pt").write_bytes((fx["stage1_dir"] / "r2_repeat_excluded_coords.pt").read_bytes())
        lk_nan = json.loads((fx["stage1_dir"] / "stage1_9N9C_u_boltz2_blind_lock.json").read_text(encoding="utf-8"))
        lk_nan["coord_bundle_audit"]["formal_coord_shas"]["U"] = sha256_tensor(rc_nan["U"])
        (nan_dir / "stage1_9N9C_u_boltz2_blind_lock.json").write_bytes(_canonical_json_bytes(lk_nan))
        (nan_dir / "PUBLISH_MANIFEST.json").write_bytes(_canonical_json_bytes({
            "schema": "phase5_card3_stage1_publish_manifest_v2", "status": "PUBLISHED_0444_VERIFIED",
            "files": {fn: {"mode": "0444", "size_bytes": (nan_dir / fn).stat().st_size, "sha256": sha256_file(nan_dir / fn)}
                      for fn in ("stage1_9N9C_u_boltz2_blind_lock.json", "stage1_9N9C_u_boltz2_raw_coords.pt", "r2_repeat_excluded_coords.pt")},
        }))
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=tmp / "out_n5_never", stage1_dir=nan_dir, stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=tmp / "NEVER_OPENED_CIF.cif",
            )
            raise AssertionError("N5 failed")
        except ValueError as exc:
            _require("Non-finite" in str(exc) and not (tmp / "out_n5_never").exists(), f"N5 wrong: {exc}")
            neg["N5_nan_coord_rejected_zero_cif_opens"] = {"ok": True, "cif_opens": 0}

        # N6a & N6b: Missing PR interface (unit no-fallback + END-TO-END missing PR2 serialization with INVALID_PRIMARY_MISSING -> D0! §148.6)
        m0_miss_pr = {"total_dockq": 0.9, "interfaces": {"XZ": {"DockQ": 0.9, "fnat": 0.9, "iRMSD": 1.0, "LRMSD": 2.0}}}
        m0_nan_pr = {"total_dockq": 0.9, "interfaces": {"XZ": {"DockQ": 0.9, "fnat": 0.9, "iRMSD": float("nan"), "LRMSD": 2.0}, "YZ": {"DockQ": 0.5, "fnat": 0.5, "iRMSD": 2.0, "LRMSD": 5.0}}}
        sel_n6a = select_global_homomer_bijection(m0_miss_pr, _fake_map(0.7, 0.6, 0.5))
        sel_n6a_nan = select_global_homomer_bijection(m0_nan_pr, _fake_map(0.7, 0.6, 0.5))
        _require((not sel_n6a["primary_valid"]) and (not sel_n6a_nan["primary_valid"]), "N6a failed")

        # End-to-end missing PR2 (pp_gap=40.0 -> p2 at y~44 A -> 0 contacts on B:C -> all 80 slots invalid -> INVALID_PRIMARY_MISSING, complete_mean=None, D0!)
        n6b_fix_dir = tmp / "n6b_fix"
        n6b_fix_dir.mkdir()
        fx_n6b = _make_full_synthetic_stage1_stage1b_fixture(n6b_fix_dir, tensor_hasher=s1_prod_hash, pp_gap=40.0)
        p_n6b_dir = tmp / "n6b_proj"
        pm_n6b = execute_projection_atomic_0444(
            p_n6b_dir, fx_n6b["sealed_manifest_path"], fx_n6b["public_summary_path"],
            expected_source_sha256=sha256_file(fx_n6b["sealed_manifest_path"]),
            expected_public_summary_sha256=sha256_file(fx_n6b["public_summary_path"]),
            expected_blind_packets_sha256=fx_n6b["blind_packets_sha256"], auth_mode="full_9n9c_with_common",
        )
        p_n6b_sha = pm_n6b["files"]["9n9c_layer2_projection.json"]["sha256"]
        out_n6b = tmp / "out_n6b_e2e_missing_pr"
        execute_stage1c_pipeline_atomic_0444(
            out_dir=out_n6b, stage1_dir=fx_n6b["stage1_dir"], stage1b_dir=fx_n6b["stage1b_dir"],
            blind_packets_path=fx_n6b["blind_packets_path"], blind_inputs_manifest_path=fx_n6b["blind_inputs_manifest_path"],
            native_cif_path=fx_n6b["native_cif_path"], expected_cif_sha256=fx_n6b["native_cif_sha256"],
            projection_path=p_n6b_dir / "9n9c_layer2_projection.json", expected_projection_sha256=p_n6b_sha,
            expected_projection_auth_mode="full_9n9c_with_common", rna_full_len=len(fx_n6b["rna_seq"]),
        )
        l1_n6b = json.loads((out_n6b / "stage1c_layer1_opaque_report.json").read_text(encoding="utf-8"))
        l2_n6b = json.loads((out_n6b / "stage1c_layer2_stratified_report.json").read_text(encoding="utf-8"))
        _require(l1_n6b["mapping_audit"]["n_primary_valid_of_80"] == 0 and INVALID_MAP_BUCKET in l1_n6b["mapping_audit"]["primary_map_freq_by_arm"]["U"], "N6b bucket")
        _require(l1_n6b["opaque_4packet_summaries"]["PR_DockQ_equal2"]["contrasts"]["C_minus_B"]["complete_mean"] is None, "N6b complete_mean")
        _require(l2_n6b["decision_tree"]["bucket"] == "D0_UNDETERMINED_OR_INCOMPLETE", "N6b D0")
        verify_published_stage1c_bundle_roundtrip(out_n6b, projection_path=p_n6b_dir / "9n9c_layer2_projection.json", expected_projection_sha256=p_n6b_sha, expected_projection_auth_mode="full_9n9c_with_common")
        neg["N6_missing_pr_e2e_invalid_bucket_D0"] = {"ok": True, "bucket": l2_n6b["decision_tree"]["bucket"], "map_bucket_U": l1_n6b["mapping_audit"]["primary_map_freq_by_arm"]["U"]}

        # N6c/N6d/N6e (§150.2): Single-slot non-finite PR iRMSD, PP iRMSD, & map total_dockq injected on cached S12 worker output
        # -> clean allow_nan=False publish, exact D0 / S_MAP_1 behavior, & full 1e-13 roundtrip!
        b0_tag = l1_rep["slots_90_by_arm"]["B"][0]["slot_tag"]

        def _run_fault_injected_worker_case(case_dir: Path, mut_worker: Callable[[Dict[str, Any]], None]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            w_copy = copy.deepcopy(cached_s12_worker_out["data"])
            mut_worker(w_copy)
            globals()["run_dockq213_worker_batch"] = lambda *a, **k: w_copy
            try:
                execute_stage1c_pipeline_atomic_0444(
                    out_dir=case_dir, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                    blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                    native_cif_path=fx["native_cif_path"], expected_cif_sha256=fx["native_cif_sha256"],
                    projection_path=proj_full_p, expected_projection_sha256=proj_full_sha,
                    expected_projection_auth_mode="full_9n9c_with_common",
                    expected_source_sealed_manifest_sha256=sealed_sha, expected_public_summary_sha256=pub_sha,
                    rna_full_len=len(fx["rna_seq"]),
                )
            finally:
                globals()["run_dockq213_worker_batch"] = orig_dockq_worker
            verify_published_stage1c_bundle_roundtrip(
                case_dir, projection_path=proj_full_p, expected_projection_sha256=proj_full_sha,
                expected_projection_auth_mode="full_9n9c_with_common",
                expected_source_sealed_manifest_sha256=sealed_sha, expected_public_summary_sha256=pub_sha,
            )
            return (
                json.loads((case_dir / "stage1c_layer1_opaque_report.json").read_text(encoding="utf-8")),
                json.loads((case_dir / "stage1c_layer2_stratified_report.json").read_text(encoding="utf-8")),
            )

        # N6c: Single-slot B[0]/M0/XZ.iRMSD = NaN -> 79/80 valid, INVALID_PRIMARY_MISSING=1, complete_mean=None, D0, roundtrip OK!
        l1_6c, l2_6c = _run_fault_injected_worker_case(
            tmp / "out_n6c_pr_nan",
            lambda w: w["results"][b0_tag]["maps"]["M0"]["interfaces"]["XZ"].__setitem__("iRMSD", float("nan")),
        )
        _require(l1_6c["mapping_audit"]["n_primary_valid_of_80"] == 79 and l1_6c["mapping_audit"]["n_slots_with_nonfinite_score_sanitized"] == 1, "N6c counts")
        _require(l1_6c["mapping_audit"]["primary_map_freq_by_arm"]["B"].get(INVALID_MAP_BUCKET) == 1, "N6c B bucket")
        _require(l1_6c["unique_slot_records_80"][b0_tag]["nonfinite_score_sanitization_audit"] == [
            {"map": "M0", "iface": "XZ", "field": "iRMSD", "reason": "nonfinite_float_sanitized_to_null"}
        ], "N6c audit")
        _require(l1_6c["opaque_4packet_summaries"]["PR_DockQ_equal2"]["contrasts"]["C_minus_B"]["complete_mean"] is None, "N6c null mean")
        _require(l2_6c["decision_tree"]["bucket"] == "D0_UNDETERMINED_OR_INCOMPLETE", "N6c D0")

        # N6d: Single-slot B[0]/M0/XY.iRMSD = NaN (PP only!) -> 80/80 primary PR STILL valid, 79/80 S_MAP_1, full_ba1_total_dockq=None, D1, roundtrip OK!
        l1_6d, l2_6d = _run_fault_injected_worker_case(
            tmp / "out_n6d_pp_nan",
            lambda w: w["results"][b0_tag]["maps"]["M0"]["interfaces"]["XY"].__setitem__("iRMSD", float("nan")),
        )
        _require(l1_6d["mapping_audit"]["n_primary_valid_of_80"] == 80 and l1_6d["mapping_audit"]["n_s_map_1_defined_of_80"] == 79, "N6d counts")
        _require(l1_6d["unique_slot_records_80"][b0_tag]["primary"]["full_ba1_total_dockq"] is None and l1_6d["slots_90_by_arm"]["B"][0]["pp_dockq"] is None, "N6d pp null")
        _require(l2_6d["decision_tree"]["bucket"] == "D1_DIRECTIONAL_POSITIVE_CANDIDATE_FOR_MULTITARGET", "N6d D1")

        # N6e: Single-slot B[0]/M0/total_dockq = NaN -> raw_total_dockq=None, 80/80 primary valid, audit logged, roundtrip OK!
        l1_6e, l2_6e = _run_fault_injected_worker_case(
            tmp / "out_n6e_tot_nan",
            lambda w: w["results"][b0_tag]["maps"]["M0"].__setitem__("total_dockq", float("nan")),
        )
        _require(l1_6e["mapping_audit"]["n_primary_valid_of_80"] == 80 and l1_6e["mapping_audit"]["n_slots_with_nonfinite_score_sanitized"] == 1, "N6e counts")
        _require(l1_6e["unique_slot_records_80"][b0_tag]["M0_dockq_raw"]["total_dockq"] is None, "N6e raw null")
        _require(l1_6e["unique_slot_records_80"][b0_tag]["mapping_selection"]["M0_summary"]["raw_total_dockq"] is None, "N6e sum null")

        neg["N6cde_single_slot_nonfinite_PR_PP_total_sanitized_roundtrip"] = {
            "ok": True,
            "pr_nan_valid_of_80": l1_6c["mapping_audit"]["n_primary_valid_of_80"],
            "pr_nan_bucket": l2_6c["decision_tree"]["bucket"],
            "pp_nan_pr_valid_and_smap1_of_80": [l1_6d["mapping_audit"]["n_primary_valid_of_80"], l1_6d["mapping_audit"]["n_s_map_1_defined_of_80"]],
            "total_nan_sanitized_ok": True,
        }

        # N7: Missing PP disables S_MAP_1 AND forces full_ba1_total_dockq=None (§148.6)!
        m0_no_pp = {"total_dockq": 1.1, "interfaces": {"XZ": {"DockQ": 0.6, "fnat": 0.6, "iRMSD": 1.5, "LRMSD": 3.0}, "YZ": {"DockQ": 0.5, "fnat": 0.5, "iRMSD": 1.8, "LRMSD": 4.0}}}
        m1_no_pp = {"total_dockq": 0.8, "interfaces": {"XZ": {"DockQ": 0.4, "fnat": 0.4, "iRMSD": 2.5, "LRMSD": 6.0}, "YZ": {"DockQ": 0.4, "fnat": 0.4, "iRMSD": 2.5, "LRMSD": 6.0}}}
        sel_n7 = select_global_homomer_bijection(m0_no_pp, m1_no_pp)
        _require(sel_n7["primary_valid"] and sel_n7["primary_selected_map"] == "M0" and (not sel_n7["s_map_1_full_ba1_defined"])
                 and sel_n7["M0_summary"]["full_ba1_total_dockq"] is None and sel_n7["M1_summary"]["full_ba1_total_dockq"] is None, f"N7 failed: {sel_n7}")
        neg["N7_missing_pp_nulls_full_ba1_and_smap1"] = {"ok": True, "full_ba1_total_dockq": sel_n7["M0_summary"]["full_ba1_total_dockq"], "s_map_1_reason": sel_n7["s_map_1_reason"]}

        # N8: Native CIF sequence mismatch rejected
        bad_cif = tmp / "n8_bad_seq.cif"
        bad_cif.write_text(fx["native_cif_path"].read_text(encoding="utf-8").replace(" ALA A 1 1 ", " GLY A 1 1 ", 1), encoding="utf-8")
        try:
            parse_native_ba1_cif(bad_cif, _extract_verified_entity_sequences_from_topo_and_manifest(fx["topo"], json.loads(fx["blind_inputs_manifest_path"].read_text(encoding="utf-8"))))
            raise AssertionError("N8 failed")
        except ValueError as exc:
            _require("sequence mismatch" in str(exc), f"N8 wrong: {exc}")
            neg["N8_native_seq_mismatch_rejected"] = {"ok": True}

        # N9a: Missing pre-bound projection SHA/mode, missing expected_cif_sha256 with projection, bad filename,
        # unauthorized parent container, OR non-0444 projection file ALL fail BEFORE opening CIF/projection (§150)!
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=tmp / "out_n9a_never", stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=tmp / "NEVER_OPENED_CIF.cif", expected_cif_sha256=fx["native_cif_sha256"],
                projection_path=proj_full_p, expected_projection_sha256=None, expected_projection_auth_mode=None,
            )
            raise AssertionError("N9a failed")
        except ValueError as exc:
            _require("expected_projection_sha256" in str(exc) and not (tmp / "out_n9a_never").exists(), f"N9a wrong: {exc}")

        # N9a2: projection_path supplied WITHOUT expected_cif_sha256 -> fails in Phase 0 with 0 CIF opens!
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=tmp / "out_n9a2_never", stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=tmp / "NEVER_OPENED_CIF.cif", expected_cif_sha256=None,
                projection_path=proj_full_p, expected_projection_sha256=proj_full_sha,
                expected_projection_auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N9a2 failed")
        except ValueError as exc:
            _require("expected_cif_sha256" in str(exc) and not (tmp / "out_n9a2_never").exists(), f"N9a2 wrong: {exc}")

        # N9a3: Wrong projection filename OR outside required_projection_parent_container -> fails in Phase 0 (0 opens!)
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=tmp / "out_n9a3_never", stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=tmp / "NEVER_OPENED_CIF.cif", expected_cif_sha256=fx["native_cif_sha256"],
                projection_path=tmp / "wrong_proj_name.json", expected_projection_sha256=proj_full_sha,
                expected_projection_auth_mode="full_9n9c_with_common",
            )
            raise AssertionError("N9a3 filename failed")
        except ValueError as exc:
            _require("Unexpected projection filename" in str(exc) and not (tmp / "out_n9a3_never").exists(), f"N9a3 wrong: {exc}")
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=tmp / "out_n9a3b_never", stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=tmp / "NEVER_OPENED_CIF.cif", expected_cif_sha256=fx["native_cif_sha256"],
                projection_path=proj_full_p, expected_projection_sha256=proj_full_sha,
                expected_projection_auth_mode="full_9n9c_with_common",
                required_projection_parent_container=tmp / "AUTHORIZED_ONLY_CONTAINER",
            )
            raise AssertionError("N9a3b container failed")
        except ValueError as exc:
            _require("outside authorized container" in str(exc) and not (tmp / "out_n9a3b_never").exists(), f"N9a3b wrong: {exc}")

        # N9a4: Writable (0644) projection rejected BEFORE reading any byte (verified via sys.addaudithook opens==0!) & rolls back to 0444 RUN_FAILED!
        bad_mode_dir = tmp / "n9a4_bad_mode_proj"
        bad_mode_dir.mkdir()
        bad_mode_proj = bad_mode_dir / "9n9c_layer2_projection.json"
        bad_mode_proj.write_bytes(proj_full_p.read_bytes())
        os.chmod(bad_mode_proj, 0o644)
        (bad_mode_dir / "PUBLISH_MANIFEST.json").write_bytes((proj_full_dir / "PUBLISH_MANIFEST.json").read_bytes())
        os.chmod(bad_mode_dir / "PUBLISH_MANIFEST.json", 0o444)
        proj_watch: Dict[str, Any] = {"target": str(bad_mode_proj), "opens": 0}
        def _proj_open_hook(event: str, args: Tuple[Any, ...]) -> None:
            if event == "open" and proj_watch["target"] is not None and len(args) >= 1:
                try:
                    if str(os.fspath(args[0])) == proj_watch["target"]:
                        proj_watch["opens"] += 1
                except TypeError:
                    pass
        sys.addaudithook(_proj_open_hook)
        out_n9a4 = tmp / "out_n9a4_bad_mode"
        globals()["run_dockq213_worker_batch"] = lambda *a, **k: copy.deepcopy(cached_s12_worker_out["data"])
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=out_n9a4, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=fx["native_cif_path"], expected_cif_sha256=fx["native_cif_sha256"],
                projection_path=bad_mode_proj, expected_projection_sha256=proj_full_sha,
                expected_projection_auth_mode="full_9n9c_with_common", rna_full_len=len(fx["rna_seq"]),
            )
            raise AssertionError("N9a4 failed")
        except ValueError as exc:
            rem_a4 = sorted(p.name for p in out_n9a4.iterdir())
            _require(proj_watch["opens"] == 0 and "0o444" in str(exc) and rem_a4 == ["RUN_FAILED.json"], f"N9a4 wrong: opens={proj_watch['opens']} rem={rem_a4} err={exc}")
        finally:
            proj_watch["target"] = None
            globals()["run_dockq213_worker_batch"] = orig_dockq_worker

        neg["N9a_prebound_cif_proj_path_and_mode_zero_premature_opens"] = {
            "ok": True, "cif_opens_on_missing_sha": 0, "proj_opens_on_bad_mode": proj_watch["opens"],
        }

        # N9b: Legal Clean<->PermNull swap within P1/P2 in BOTH full & four modes REJECTED BEFORE parse against pre-bound SHA (§148.3)!
        for mode_lbl, orig_p, orig_sha in (("full_9n9c_with_common", proj_full_p, proj_full_sha), ("four_labels_only", proj_4_p, proj_4_sha)):
            sw_obj = json.loads(orig_p.read_text(encoding="utf-8"))
            # Exact legal swap: pkt_01 <-> pkt_06 (P1), pkt_03 <-> pkt_04 (P2)!
            sw_obj["opaque_to_grid"]["pkt_01"], sw_obj["opaque_to_grid"]["pkt_06"] = sw_obj["opaque_to_grid"]["pkt_06"], sw_obj["opaque_to_grid"]["pkt_01"]
            sw_obj["opaque_to_grid"]["pkt_03"], sw_obj["opaque_to_grid"]["pkt_04"] = sw_obj["opaque_to_grid"]["pkt_04"], sw_obj["opaque_to_grid"]["pkt_03"]
            sw_p, _ = _publish_synthetic_tampered_proj_dir(tmp / f"n9b_swap_{mode_lbl}", sw_obj)
            try:
                run_stage1c_layer2_core(l1_rep, l1_sha_s12, projection_path=sw_p, expected_projection_sha256=orig_sha, expected_projection_auth_mode=mode_lbl)
                raise AssertionError(f"N9b failed to reject legal swap in {mode_lbl}")
            except ValueError as exc:
                _require("Projection SHA mismatch vs pre-bound expected" in str(exc), f"N9b wrong err ({mode_lbl}): {exc}")
        neg["N9b_legal_clean_permnull_swap_rejected_both_modes"] = {"ok": True, "modes_tested": ["full_9n9c_with_common", "four_labels_only"]}

        # N9c: Bad target / source SHA / public SHA (even if projection SHA refreshed!) rejected!
        for fld, bad_v, kw_chk in (
            ("target_pdb", "8ZQ9", {}),
            ("source_sealed_manifest_sha256", "0" * 64, {"expected_source_sealed_manifest_sha256": sealed_sha}),
            ("public_summary_sha256", "1" * 64, {"expected_public_summary_sha256": pub_sha}),
        ):
            t_obj = json.loads(proj_full_p.read_text(encoding="utf-8"))
            t_obj[fld] = bad_v
            tp, tsha = _publish_synthetic_tampered_proj_dir(tmp / f"n9c_{fld}", t_obj)
            try:
                run_stage1c_layer2_core(l1_rep, l1_sha_s12, projection_path=tp, expected_projection_sha256=tsha, expected_projection_auth_mode="full_9n9c_with_common", **kw_chk)
                raise AssertionError(f"N9c failed on {fld}")
            except ValueError:
                pass
        neg["N9c_bad_target_source_public_sha_rejected"] = {"ok": True}

        # N9d: Wrong auth_mode AND extra unauthorized key rejected!
        try:
            run_stage1c_layer2_core(l1_rep, l1_sha_s12, projection_path=proj_4_p, expected_projection_sha256=proj_4_sha, expected_projection_auth_mode="full_9n9c_with_common")
            raise AssertionError("N9d wrong mode failed")
        except ValueError:
            pass
        ex_obj = json.loads(proj_4_p.read_text(encoding="utf-8")); ex_obj["sneaky_extra_key"] = True
        ex_p, ex_sha = _publish_synthetic_tampered_proj_dir(tmp / "n9d_extra", ex_obj)
        try:
            run_stage1c_layer2_core(l1_rep, l1_sha_s12, projection_path=ex_p, expected_projection_sha256=ex_sha, expected_projection_auth_mode="four_labels_only")
            raise AssertionError("N9d extra key failed")
        except ValueError:
            pass
        neg["N9d_wrong_auth_mode_and_extra_key_rejected"] = {"ok": True}

        # N9e: Wrong entity key (prot["9"]) AND wrong interface key ("X:Z") rejected!
        ent_obj = json.loads(proj_full_p.read_text(encoding="utf-8"))
        ent_obj["common_mask_endpoints_by_entity"]["P1"]["prot"] = {"9": [2, 4]}
        ent_p, ent_sha = _publish_synthetic_tampered_proj_dir(tmp / "n9e_ent", ent_obj)
        try:
            run_stage1c_layer2_core(l1_rep, l1_sha_s12, projection_path=ent_p, expected_projection_sha256=ent_sha, expected_projection_auth_mode="full_9n9c_with_common")
            raise AssertionError("N9e wrong entity key failed")
        except ValueError:
            pass
        ik_obj = json.loads(proj_full_p.read_text(encoding="utf-8"))
        ik_obj["iface_denoms_precheck"]["P1"] = {"X:Z": {"total": 10, "common_pm2": 5, "common_pm4": 3}, "Y:Z": {"total": 10, "common_pm2": 5, "common_pm4": 3}}
        ik_p, ik_sha = _publish_synthetic_tampered_proj_dir(tmp / "n9e_ik", ik_obj)
        try:
            run_stage1c_layer2_core(l1_rep, l1_sha_s12, projection_path=ik_p, expected_projection_sha256=ik_sha, expected_projection_auth_mode="full_9n9c_with_common")
            raise AssertionError("N9e wrong iface key failed")
        except ValueError:
            pass
        neg["N9e_wrong_entity_and_iface_keys_rejected"] = {"ok": True}

        # N9f: Discordant P1 perm_acc AND common_pm2 denom -> explicitly blocks Card #2B repro claim & quarantines (§148.3)!
        disc_obj = json.loads(proj_full_p.read_text(encoding="utf-8"))
        disc_obj["perm_accidental_sat_le_18A_count"]["P1"] = (disc_obj["perm_accidental_sat_le_18A_count"]["P1"] + 1) % 6
        first_ik = sorted(disc_obj["iface_denoms_precheck"]["P1"].keys())[0]
        cur_pm2 = disc_obj["iface_denoms_precheck"]["P1"][first_ik]["common_pm2"]
        cur_pm4 = disc_obj["iface_denoms_precheck"]["P1"][first_ik]["common_pm4"]
        disc_obj["iface_denoms_precheck"]["P1"][first_ik]["common_pm2"] = cur_pm2 + 1 if (cur_pm2 + 1 <= disc_obj["iface_denoms_precheck"]["P1"][first_ik]["total"]) else max(cur_pm4, cur_pm2 - 1)
        disc_p, disc_sha = _publish_synthetic_tampered_proj_dir(tmp / "n9f_disc", disc_obj)
        l2_disc = run_stage1c_layer2_core(l1_rep, l1_sha_s12, projection_path=disc_p, expected_projection_sha256=disc_sha, expected_projection_auth_mode="full_9n9c_with_common")
        aud_d = l2_disc["card2b_repro_audit"]
        _require(aud_d["card2b_repro_claim_blocked"] is True and aud_d["quarantine_status"] == "DISCREPANCY_BLOCKED_QUARANTINED_NO_FILTER_ADJUSTMENT"
                 and (not aud_d["all_perm_acc_match"]) and (not aud_d["all_common_pm2_denoms_match"])
                 and l2_disc["common_mask_fnat_summaries_exact"] is None and l2_disc["quarantined_common_mask_diagnostics"] is not None, f"N9f failed: {aud_d}")
        neg["N9f_denom_and_perm_acc_discrepancy_blocked_quarantined"] = {"ok": True, "n_discrepancies": aud_d["n_discrepancies"], "quarantine_status": aud_d["quarantine_status"]}

        # N10: Absent projection locks D0
        _require(l2_none["layer2_mode"] == "no_projection" and l2_none["decision_tree"]["bucket"] == "D0_UNDETERMINED_OR_INCOMPLETE", "N10")
        neg["N10_absent_projection_locks_D0"] = {"ok": True, "bucket": l2_none["decision_tree"]["bucket"]}

        # N11a: Pre-commit post-read source mutation inside unified executor -> atomic rollback leaving ONLY 0444 RUN_FAILED.json!
        bp_n11 = tmp / "n11_bp.json"
        bp_n11.write_bytes(fx["blind_packets_path"].read_bytes())
        out_n11a = tmp / "out_n11a_rollback"
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=out_n11a, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=bp_n11, blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=fx["native_cif_path"], expected_cif_sha256=fx["native_cif_sha256"],
                projection_path=proj_full_p, expected_projection_sha256=proj_full_sha,
                expected_projection_auth_mode="full_9n9c_with_common", rna_full_len=len(fx["rna_seq"]),
                pre_commit_hook=lambda: bp_n11.write_bytes(b"MUTATED_AFTER_FINAL_READ"),
            )
            raise AssertionError("N11a failed")
        except ValueError:
            rem_a = sorted(p.name for p in out_n11a.iterdir())
            _require(rem_a == ["RUN_FAILED.json"] and stat.S_IMODE((out_n11a / "RUN_FAILED.json").stat().st_mode) == 0o444, f"N11a bad rollback: {rem_a}")
        # N11b: Missing projection file AFTER Phase-0 valid hex64 SHA -> fails INSIDE rollback domain leaving ONLY 0444 RUN_FAILED.json (NEVER empty dir! §148.2)!
        out_n11b = tmp / "out_n11b_missing_proj"
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=out_n11b, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=fx["native_cif_path"], expected_cif_sha256=fx["native_cif_sha256"],
                projection_path=tmp / "MISSING_PROJ_DIR" / "9n9c_layer2_projection.json",
                expected_projection_sha256=proj_full_sha, expected_projection_auth_mode="full_9n9c_with_common",
                rna_full_len=len(fx["rna_seq"]),
            )
            raise AssertionError("N11b failed")
        except ValueError:
            rem_b = sorted(p.name for p in out_n11b.iterdir())
            _require(rem_b == ["RUN_FAILED.json"] and stat.S_IMODE((out_n11b / "RUN_FAILED.json").stat().st_mode) == 0o444, f"N11b bad rollback: {rem_b}")
        neg["N11_postread_mutation_and_missing_proj_rollback_0444"] = {"ok": True, "rem_n11a": rem_a, "rem_n11b": rem_b}

        # N12a-N12e: ALL FIVE refreshed-manifest semantic tampers caught by ironclad roundtrip (§148.5)!
        first_ug_tag = sorted(l1_rep["unique_slot_records_80"].keys())[0]
        tamper_cases: List[Tuple[str, Callable[[Dict[str, Any]], None]]] = [
            ("N12a_sub_1e11_summary_5e12", lambda d: d["opaque_4packet_summaries"]["PR_DockQ_equal2"]["contrasts"]["C_minus_B"].__setitem__(
                "complete_mean", d["opaque_4packet_summaries"]["PR_DockQ_equal2"]["contrasts"]["C_minus_B"]["complete_mean"] + 5e-12)),
            ("N12b_80slot_primary_pr_dockq", lambda d: d["unique_slot_records_80"][first_ug_tag]["primary"].__setitem__(
                "pr_dockq_equal2", d["unique_slot_records_80"][first_ug_tag]["primary"]["pr_dockq_equal2"] + 0.01)),
            ("N12c_90slot_B0_coord_sha256", lambda d: d["slots_90_by_arm"]["B"][0].__setitem__("coord_sha256", "0" * 64)),
            ("N12d_mapping_audit_U_999", lambda d: d["mapping_audit"]["primary_map_freq_by_arm"]["U"].__setitem__("M0", 999)),
            ("N12e_own_endpoints_prot_999", lambda d: d["own_mask_fnat_by_packet"]["pkt_01"]["own_endpoints"].__setitem__("prot", [999])),
        ]
        n12_caught: List[str] = []
        for cname, mut_fn in tamper_cases:
            l1_t = copy.deepcopy(l1_rep)
            mut_fn(l1_t)
            tdir = tmp / f"out_{cname}"
            _publish_refreshed_stage1c_tamper_dir(tdir, l1_t, l2_full)
            try:
                verify_published_stage1c_bundle_roundtrip(
                    tdir, projection_path=proj_full_p, expected_projection_sha256=proj_full_sha,
                    expected_projection_auth_mode="full_9n9c_with_common",
                    expected_source_sealed_manifest_sha256=sealed_sha, expected_public_summary_sha256=pub_sha,
                )
                raise AssertionError(f"{cname} escaped ironclad roundtrip verifier!")
            except ValueError:
                n12_caught.append(cname)
        neg["N12_all_5_refreshed_manifest_semantic_tampers_caught"] = {"ok": True, "tol": ROUNDTRIP_TOL, "caught": n12_caught}

        # ---- S13 & N13 (§154): Staged gzip 9N9C-only ref -> prevalidate_only (0 opens) -> stage_9n9c_ref_only (1 open) -> v4 full run & tampers ----
        cur_uid, cur_gid = os.getuid(), os.getgid()
        s13_src_dir = tmp / "s13_syn_refs_asm1"
        s13_src_dir.mkdir(mode=0o700)
        s13_src_gz = s13_src_dir / TARGET_CIF_FILENAME
        s13_gz_bytes = gzip.compress(fx["native_cif_path"].read_bytes(), mtime=0)
        s13_src_gz.write_bytes(s13_gz_bytes)
        os.chmod(s13_src_gz, 0o644)
        s13_gz_sha = sha256_bytes(s13_gz_bytes)

        # Build synthetic projection bound to the compressed gzip CIF SHA!
        s13_sealed_obj = json.loads(fx["sealed_manifest_path"].read_text(encoding="utf-8"))
        s13_sealed_obj["targets"]["9N9C"]["cif_sha256"] = s13_gz_sha
        s13_sealed_p = tmp / "s13_sealed.json"
        s13_sealed_p.write_bytes(_canonical_json_bytes(s13_sealed_obj))
        s13_sealed_sha = sha256_file(s13_sealed_p)
        s13_proj_dir = tmp / "s13_proj"
        s13_pm = execute_projection_atomic_0444(
            s13_proj_dir, s13_sealed_p, fx["public_summary_path"],
            expected_source_sha256=s13_sealed_sha, expected_public_summary_sha256=pub_sha,
            expected_blind_packets_sha256=fx["blind_packets_sha256"], auth_mode="full_9n9c_with_common",
        )
        s13_proj_p = s13_proj_dir / "9n9c_layer2_projection.json"
        s13_proj_sha = s13_pm["files"]["9n9c_layer2_projection.json"]["sha256"]

        s13_staged_dir = tmp / "s13_stage1c_9N9C_ref_only_v1"
        s13_staged_cif = s13_staged_dir / TARGET_CIF_FILENAME
        s13_policy = {
            "exact_cif_path": s13_staged_cif,
            "expected_dir_modes": (0o750,),
            "expected_dir_uid": cur_uid,
            "expected_dir_gid": cur_gid,
            "expected_file_uid": cur_uid,
            "expected_file_gid": cur_gid,
        }

        # Step 13.1: Pre-validation-only BEFORE staging (staged CIF does NOT exist yet -> proves 0 opens of CIF/proj & no out_dir! P47)
        s13_watch: Dict[str, Any] = {"target": str(s13_src_gz), "opens": 0}
        def _s13_open_hook(event: str, args: Tuple[Any, ...]) -> None:
            if event == "open" and s13_watch["target"] is not None and len(args) >= 1:
                try:
                    if str(os.fspath(args[0])) == s13_watch["target"]:
                        s13_watch["opens"] += 1
                except TypeError:
                    pass
        sys.addaudithook(_s13_open_hook)

        prevalidate_stage1c_upstream_zero_cif_open(
            stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
            blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
            native_cif_path=s13_staged_cif, required_exact_cif_path=s13_staged_cif,
            expected_cif_sha256=s13_gz_sha, projection_path=s13_proj_p,
            expected_projection_sha256=s13_proj_sha, expected_projection_auth_mode="full_9n9c_with_common",
            expected_source_sealed_manifest_sha256=s13_sealed_sha, expected_public_summary_sha256=pub_sha,
            required_projection_parent_container=tmp,
        )
        _require(s13_watch["opens"] == 0 and (not s13_staged_dir.exists()), "S13 prevalidate opened source or created dir")

        # Step 13.2: Stage synthetic gzip 9N9C CIF strictly ONCE (src_opens == 1, 0750 dir, 0444 copy + manifest)
        execute_stage_ref_only_atomic(
            src_cif_path=s13_src_gz, out_dir=s13_staged_dir,
            expected_cif_sha256=s13_gz_sha, expected_projection_sha256=s13_proj_sha,
            required_uid=cur_uid, target_dir_mode=0o750,
            target_dir_uid=cur_uid, target_dir_gid=cur_gid,
            target_file_uid=cur_uid, target_file_gid=cur_gid,
            apply_chown=False,
        )
        s13_src_opens_after_stage = s13_watch["opens"]
        _require(s13_src_opens_after_stage == 1, f"S13 expected 1 src open during staging, got {s13_src_opens_after_stage}")

        # Step 13.3: Run FULL v4 pipeline on staged gzip CIF (REAL 160-call DockQ + 0 opens of raw s13_src_gz!) + 1e-13 roundtrip!
        out_s13 = tmp / "out_s13_v4_staged_gzip"
        execute_stage1c_pipeline_atomic_0444(
            out_dir=out_s13, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
            blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
            native_cif_path=s13_staged_cif, expected_cif_sha256=s13_gz_sha,
            projection_path=s13_proj_p, expected_projection_sha256=s13_proj_sha,
            expected_projection_auth_mode="full_9n9c_with_common",
            expected_source_sealed_manifest_sha256=s13_sealed_sha, expected_public_summary_sha256=pub_sha,
            required_projection_parent_container=tmp, staged_ref_policy=s13_policy,
            rna_full_len=len(fx["rna_seq"]),
        )
        s13_watch["target"] = None
        _require(s13_watch["opens"] == 1, f"S13 v4 evaluator must NEVER open raw source CIF (got {s13_watch['opens']})")
        l1_s13 = json.loads((out_s13 / "stage1c_layer1_opaque_report.json").read_text(encoding="utf-8"))
        l2_s13 = json.loads((out_s13 / "stage1c_layer2_stratified_report.json").read_text(encoding="utf-8"))
        _require(l1_s13["provenance"]["dockq213_n_calls"] == 160 and l1_s13["mapping_audit"]["n_primary_valid_of_80"] == 80, "S13 DockQ")
        _require(l1_s13["provenance"]["staged_ref_manifest_sha256"] == sha256_file(s13_staged_dir / "PUBLISH_MANIFEST.json"), "S13 staged manifest sha")
        _require(l2_s13["decision_tree"]["bucket"] == "D1_DIRECTIONAL_POSITIVE_CANDIDATE_FOR_MULTITARGET", "S13 bucket")
        verify_published_stage1c_bundle_roundtrip(
            out_s13, projection_path=s13_proj_p, expected_projection_sha256=s13_proj_sha,
            expected_projection_auth_mode="full_9n9c_with_common",
            expected_source_sealed_manifest_sha256=s13_sealed_sha, expected_public_summary_sha256=pub_sha,
        )
        pos["S13_staged_gzip_ref_to_v4_e2e"] = {
            "ok": True, "raw_src_opens_total": s13_watch["opens"],
            "dockq_calls": 160, "bucket": l2_s13["decision_tree"]["bucket"],
            "staged_cif_sha256": s13_gz_sha,
        }

        # N13: Staged-ref policy enforcement (wrong path / refs_asm1 fallback -> 0 opens; bad mode/extra/missing-man/mutated copy/pre-commit manifest mutation -> 0444 RUN_FAILED)
        n13_caught: List[str] = []
        try:
            execute_stage1c_pipeline_atomic_0444(
                out_dir=tmp / "out_n13a_never", stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                native_cif_path=s13_src_gz, expected_cif_sha256=s13_gz_sha,
                projection_path=s13_proj_p, expected_projection_sha256=s13_proj_sha,
                expected_projection_auth_mode="full_9n9c_with_common",
                staged_ref_policy=s13_policy,
            )
            raise AssertionError("N13a fallback allowed")
        except ValueError:
            _require(not (tmp / "out_n13a_never").exists(), "N13a created dir")
            n13_caught.append("raw_path_fallback_zero_opens")

        globals()["run_dockq213_worker_batch"] = lambda *a, **k: copy.deepcopy(cached_s12_worker_out["data"])
        try:
            for lbl_b, setup_fn in (
                ("bad_dir_0755", lambda d: os.chmod(d, 0o755)),
                ("extra_file", lambda d: (d / "sneaky.txt").write_text("x")),
                ("missing_manifest", lambda d: (os.chmod(d / "PUBLISH_MANIFEST.json", 0o600), (d / "PUBLISH_MANIFEST.json").unlink())),
                ("mutated_copy", lambda d: (os.chmod(d / TARGET_CIF_FILENAME, 0o600), (d / TARGET_CIF_FILENAME).write_bytes(s13_gz_bytes + b"Z"), os.chmod(d / TARGET_CIF_FILENAME, 0o444))),
            ):
                bd = tmp / f"n13b_ref_{lbl_b}"
                bd.mkdir(mode=0o750); os.chmod(bd, 0o750)
                for fn in (TARGET_CIF_FILENAME, "PUBLISH_MANIFEST.json"):
                    (bd / fn).write_bytes((s13_staged_dir / fn).read_bytes()); os.chmod(bd / fn, 0o444)
                setup_fn(bd)
                od = tmp / f"out_n13b_{lbl_b}"
                pol_b = dict(s13_policy); pol_b["exact_cif_path"] = bd / TARGET_CIF_FILENAME
                try:
                    execute_stage1c_pipeline_atomic_0444(
                        out_dir=od, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                        blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                        native_cif_path=bd / TARGET_CIF_FILENAME, expected_cif_sha256=s13_gz_sha,
                        projection_path=s13_proj_p, expected_projection_sha256=s13_proj_sha,
                        expected_projection_auth_mode="full_9n9c_with_common",
                        staged_ref_policy=pol_b, rna_full_len=len(fx["rna_seq"]),
                    )
                    raise AssertionError(f"N13b {lbl_b} not rejected")
                except ValueError:
                    rem_b = sorted(p.name for p in od.iterdir())
                    _require(rem_b == ["RUN_FAILED.json"] and stat.S_IMODE((od / "RUN_FAILED.json").stat().st_mode) == 0o444, f"N13b {lbl_b} bad rollback: {rem_b}")
                    n13_caught.append(lbl_b)

            d13c = tmp / "n13c_ref_mut_man"
            d13c.mkdir(mode=0o750); os.chmod(d13c, 0o750)
            for fn in (TARGET_CIF_FILENAME, "PUBLISH_MANIFEST.json"):
                (d13c / fn).write_bytes((s13_staged_dir / fn).read_bytes()); os.chmod(d13c / fn, 0o444)
            pol_c = dict(s13_policy); pol_c["exact_cif_path"] = d13c / TARGET_CIF_FILENAME
            od13c = tmp / "out_n13c_man_mut"
            def _mut_13c() -> None:
                os.chmod(d13c / "PUBLISH_MANIFEST.json", 0o600)
                (d13c / "PUBLISH_MANIFEST.json").write_bytes(b"MUTATED_MAN")
                os.chmod(d13c / "PUBLISH_MANIFEST.json", 0o444)
            try:
                execute_stage1c_pipeline_atomic_0444(
                    out_dir=od13c, stage1_dir=fx["stage1_dir"], stage1b_dir=fx["stage1b_dir"],
                    blind_packets_path=fx["blind_packets_path"], blind_inputs_manifest_path=fx["blind_inputs_manifest_path"],
                    native_cif_path=d13c / TARGET_CIF_FILENAME, expected_cif_sha256=s13_gz_sha,
                    projection_path=s13_proj_p, expected_projection_sha256=s13_proj_sha,
                    expected_projection_auth_mode="full_9n9c_with_common",
                    staged_ref_policy=pol_c, rna_full_len=len(fx["rna_seq"]),
                    pre_commit_hook=_mut_13c,
                )
                raise AssertionError("N13c manifest mutation escaped full_snap")
            except ValueError:
                rem_c = sorted(p.name for p in od13c.iterdir())
                _require(rem_c == ["RUN_FAILED.json"] and stat.S_IMODE((od13c / "RUN_FAILED.json").stat().st_mode) == 0o444, f"N13c bad rollback: {rem_c}")
                n13_caught.append("precommit_staged_manifest_mutation_rollback")
        finally:
            globals()["run_dockq213_worker_batch"] = orig_dockq_worker

        neg["N13_staged_ref_policy_and_p78_fullsnap_6_checks"] = {"ok": True, "caught": n13_caught}

    report = {
        "schema": "phase5_card3_stage1c_eval_cpu_smoke_v4",
        "script_sha256": sha256_file(Path(__file__)),
        "projector_v3_script_sha256": sha256_file(C3_DIR / "project_9n9c_layer2_manifest_v3.py"),
        "ref_stager_v1_script_sha256": sha256_file(C3_DIR / "stage_9n9c_ref_only_v1.py"),
        "param_set_h_path": str(PARAM_SET_H_PATH),
        "param_set_h_sha256": sha256_file(PARAM_SET_H_PATH) if PARAM_SET_H_PATH.exists() else None,
        "worker_source_sha256": DOCKQ213_WORKER_SOURCE_SHA256,
        "pinned_worker_source_sha256": PINNED_DOCKQ213_WORKER_SOURCE_SHA256,
        "uid": os.getuid(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "n_pos": len(pos),
        "n_neg": len(neg),
        "all_passed": True,
        "positive": pos,
        "negative": neg,
    }
    if out_json is not None:
        _require(not out_json.exists(), f"Refusing to overwrite {out_json}")
        out_json.write_bytes(_canonical_json_bytes(report))
        os.chmod(out_json, 0o444)
    return report


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Phase 5 Card #3 Stage-1C Controlled Reference Diagnostic Evaluator (v4)")
    ap.add_argument("--smoke_test", action="store_true", help="Run zero-reference offline pure-CPU synthetic verification suite (v4)")
    ap.add_argument("--out_json", type=Path, default=None, help="Optional immutable 0444 JSON output path for --smoke_test")
    ap.add_argument("--verify_bundle", type=Path, default=None, help="Standalone ironclad roundtrip verification on an existing published Stage-1C dir")
    ap.add_argument("--prevalidate_only", action="store_true", help="Run upstream/module/param pre-validation ONLY (0 CIF/proj opens, no out_dir, no scoring — P47)")
    ap.add_argument("--native_cif_path", type=Path, default=None, help="Mandatory isolated staged 9N9C CIF path (C3_DIR/stage1c_9N9C_ref_only_v1/9N9C-assembly1.cif.gz)")
    ap.add_argument("--projection_json", type=Path, default=None, help="Optional 9n9c_layer2_projection.json path")
    ap.add_argument("--expected_projection_sha256", type=str, default=None, help="Mandatory pre-bound 64-hex SHA-256 of 9n9c_layer2_projection.json whenever --projection_json is passed")
    ap.add_argument("--expected_projection_auth_mode", type=str, default=None, choices=list(VALID_AUTH_MODES), help="Mandatory pre-bound auth_mode whenever --projection_json is passed")
    ap.add_argument("--run_9n9c_stage1c", action="store_true", help="Authorized single-shot Stage-1C run on frozen 9N9C set u coordinates")
    ap.add_argument("--out_dir", type=Path, default=None, help="Fresh exclusive output directory for --run_9n9c_stage1c / --prevalidate_only")
    ap.add_argument("--expected_cif_sha256", type=str, default=None, help="Pre-bound expected 9N9C CIF SHA-256 (MANDATORY whenever --projection_json is passed or staged ref is used!)")
    args = ap.parse_args()

    if args.smoke_test:
        rep = run_smoke_test(args.out_json)
        print(f"STAGE1C_V4_SMOKE_PASS=TRUE pos={rep['n_pos']} neg={rep['n_neg']} script_sha={rep['script_sha256']}")
        return

    if args.verify_bundle is not None:
        rt = verify_published_stage1c_bundle_roundtrip(
            args.verify_bundle,
            projection_path=args.projection_json,
            expected_projection_sha256=args.expected_projection_sha256,
            expected_projection_auth_mode=args.expected_projection_auth_mode,
            expected_source_sealed_manifest_sha256=EXPECTED_SEALED_MANIFEST_SHA256 if args.projection_json is not None else None,
            expected_public_summary_sha256=EXPECTED_PUBLIC_SHAS["public_summary_sha256"] if args.projection_json is not None else None,
        )
        print(json.dumps(rt, indent=2, sort_keys=True))
        return

    if args.prevalidate_only:
        _install_network_hard_block()
        _require(args.out_dir is not None, "--out_dir required for --prevalidate_only")
        _require(not args.out_dir.exists(), f"Refusing to overwrite existing output directory: {args.out_dir}")
        _require(args.native_cif_path is not None, "--native_cif_path required for --prevalidate_only (no fallback to refs_asm1!)")
        prevalidate_stage1c_upstream_zero_cif_open(
            stage1_dir=C3_DIR / "stage1_9N9C_u_boltz2_blind_locked_v1",
            stage1b_dir=C3_DIR / "stage1b_9N9C_u_blind_intrinsic_geom_v1",
            blind_packets_path=C2B_DIR / "blind_packets" / "9N9C_blind_packets.json",
            blind_inputs_manifest_path=ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "blind_workspace" / "blind_inputs_manifest_v2.json",
            native_cif_path=args.native_cif_path,
            required_exact_cif_path=REAL_AUTHORIZED_STAGED_CIF,
            expected_cif_sha256=args.expected_cif_sha256,
            projection_path=args.projection_json,
            expected_projection_sha256=args.expected_projection_sha256,
            expected_projection_auth_mode=args.expected_projection_auth_mode,
            expected_source_sealed_manifest_sha256=EXPECTED_SEALED_MANIFEST_SHA256 if args.projection_json is not None else None,
            expected_public_summary_sha256=EXPECTED_PUBLIC_SHAS["public_summary_sha256"] if args.projection_json is not None else None,
            required_projection_parent_container=C3_DIR if args.projection_json is not None else None,
            expected_stage1_shas=EXPECTED_STAGE1_SHAS,
            expected_stage1b_shas=EXPECTED_STAGE1B_SHAS,
            expected_public_shas=EXPECTED_PUBLIC_SHAS,
            verify_prelock_shas=True,
            verify_dockq_shas=True,
        )
        print("STAGE1C_V4_PREVALIDATE_ONLY_PASS=TRUE cif_opens=0 proj_opens=0 out_dir_created=FALSE")
        return

    if args.run_9n9c_stage1c:
        _install_network_hard_block()
        _require(args.out_dir is not None, "--out_dir required for --run_9n9c_stage1c")
        _require(args.native_cif_path is not None, "--native_cif_path required for --run_9n9c_stage1c (must be isolated stage1c_9N9C_ref_only_v1/9N9C-assembly1.cif.gz!)")
        real_staged_policy = {
            "exact_cif_path": REAL_AUTHORIZED_STAGED_CIF,
            "expected_dir_modes": (REAL_STAGED_DIR_MODE,),
            "expected_dir_uid": REAL_STAGED_DIR_UID,
            "expected_dir_gid": REAL_STAGED_DIR_GID,
            "expected_file_uid": REAL_STAGED_FILE_UID,
            "expected_file_gid": REAL_STAGED_FILE_GID,
        }
        man = execute_stage1c_pipeline_atomic_0444(
            out_dir=args.out_dir,
            stage1_dir=C3_DIR / "stage1_9N9C_u_boltz2_blind_locked_v1",
            stage1b_dir=C3_DIR / "stage1b_9N9C_u_blind_intrinsic_geom_v1",
            blind_packets_path=C2B_DIR / "blind_packets" / "9N9C_blind_packets.json",
            blind_inputs_manifest_path=ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "blind_workspace" / "blind_inputs_manifest_v2.json",
            native_cif_path=args.native_cif_path,
            expected_cif_sha256=args.expected_cif_sha256,
            projection_path=args.projection_json,
            expected_projection_sha256=args.expected_projection_sha256,
            expected_projection_auth_mode=args.expected_projection_auth_mode,
            expected_source_sealed_manifest_sha256=EXPECTED_SEALED_MANIFEST_SHA256 if args.projection_json is not None else None,
            expected_public_summary_sha256=EXPECTED_PUBLIC_SHAS["public_summary_sha256"] if args.projection_json is not None else None,
            required_projection_parent_container=C3_DIR if args.projection_json is not None else None,
            staged_ref_policy=real_staged_policy,
            expected_stage1_shas=EXPECTED_STAGE1_SHAS,
            expected_stage1b_shas=EXPECTED_STAGE1B_SHAS,
            expected_public_shas=EXPECTED_PUBLIC_SHAS,
            verify_prelock_shas=True,
            verify_dockq_shas=True,
            rna_full_len=93,
        )
        print(f"STAGE1C_V4_REAL_PASS=TRUE mode={man['layer2_mode']} bucket={man['decision_bucket']} l1_sha={man['files']['stage1c_layer1_opaque_report.json']['sha256']}")
        return

    ap.error("Specify --smoke_test, --verify_bundle, --prevalidate_only, or --run_9n9c_stage1c")


if __name__ == "__main__":
    main()
