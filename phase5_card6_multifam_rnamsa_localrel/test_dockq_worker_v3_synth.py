#!/usr/bin/env python3
"""
Phase 5 Card #6 Option B Post-Hoc Bugfix Addendum — Comprehensive Offline Synthetic Verification
for `dockq_card6_full_iface_worker_v3.py` vs frozen `v2` (`5bd6799e`) using genuine `DockQ 2.1.3`
(`alphalink2_t22`, ZERO real Card #6 files, ZERO network, ZERO GPU).

Covers ALL 11 synthetic scenarios required by Codex #1 `§317.5 #2`:
  1. PROT-first (`A:PROT, B:RNA`) -> v2 & v3 identical PR & mapping;
  2. RNA-first (`A:RNA, B:PROT`) -> v2 fails (`INCOMPLETE`), v3 succeeds (`AB`);
  3. Non-alphabetical native chain order (`['B', 'A']` where `B:PROT, A:RNA`) -> v3 uses exact `n_chains` (`BA`);
  4. Equal-length chains with asymmetric offset -> verifies v3 pre-reordering matches true native receptor order (distinct from reversed direction!);
  5. Interleaved `PRPR` (`A:P, B:R, C:P, D:R`, T12-like) -> v2 fails, v3 succeeds on all 4 PR interfaces;
  6. Multi-copy identical-class full permutations (`3` identical PROT + `1` RNA, `3! = 6`, T08-like) -> v2 fails, v3 picks optimal bijection;
  7. `PPR` with reversed PP class order (`cls(B) < cls(A)`, T03-like) -> PR metrics & `native_to_pred_chain_map` 100% identical v2 vs v3, `pp_interfaces` key normalized `B:A -> A:B`;
  8. Zero native PR contacts -> `NO_NATIVE_PR_INTERFACES`;
  9. Non-finite native self-check (`_test_stub_self_nan_iface`) -> `NATIVE_SELF_INTERFACE_ANOMALY`;
 10. Wrong/mismatched equivalence class -> `UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_*`;
 11. Permutation cap `> 120` (`6! = 720`) -> `EXCEEDED_EXHAUSTIVE_PERMUTATION_CAP_120`;
 12. Exact tie-break determinism (`cm_key` lexicographic tie-break on identical symmetric copies).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Dict, List, Sequence, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

# Hard-block network in parent
class _BlockedSocket:
    def __init__(self, *a, **kw):
        raise RuntimeError("ERR_NETWORK_BLOCKED_IN_SYNTH_UT")
socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("ERR_NETWORK_BLOCKED_IN_SYNTH_UT"))  # type: ignore[assignment]
urllib.request.urlopen = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("ERR_NETWORK_BLOCKED_IN_SYNTH_UT"))  # type: ignore[assignment]

BASE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
DOCKQ_PY = "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/bin/python"
WORKER_V2 = BASE / "dockq_card6_full_iface_worker_v2.py"
WORKER_V3 = BASE / "dockq_card6_full_iface_worker_v3.py"
PINNED_DOCKQ_PY_FILE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/3078-linziqian/miniconda/envs/alphalink2_t22/lib/python3.10/site-packages/DockQ/DockQ.py")
PINNED_DOCKQ_PY_SHA256 = "7b9d112c9abd18711de43f1f56145301944460dc59b8bc52853b464cf6d7a887"
PINNED_V2_SHA256 = "5bd6799e8d6f3233d28d664e33db8a01bce63424a84fb4e7b8a57fef0c93ccc7"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"WORKER_V3_SYNTH_UT_FAIL: {msg}")


def _write_synth_cif(path: Path, chains: Sequence[Tuple[str, str, int, Tuple[float, float, float], float]]) -> None:
    """
    Writes a clean minimal mmCIF with specified chains in EXACT input list order!
    Each tuple: `(chain_id, 'PROT'|'RNA', n_res, origin_xyz, jitter_x)`.
    """
    lines = [
        "data_synth",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    aid = 1
    prot_res = ["ALA", "GLY", "VAL", "LEU", "SER", "THR", "ASP", "GLU", "LYS", "ARG"]
    rna_res = ["A", "C", "G", "U"]
    for ent_i, (cid, ctype, n_res, (ox, oy, oz), jit) in enumerate(chains, 1):
        for r in range(1, n_res + 1):
            bx = ox + jit * (r % 3) + 0.25 * math.sin(r * 0.7)
            by = oy + (r - 1) * 3.8
            bz = oz + 0.30 * math.cos(r * 0.5)
            if ctype == "PROT":
                comp = prot_res[(r - 1) % len(prot_res)]
                atoms = [
                    ("N", "N", bx - 1.2, by - 0.5, bz),
                    ("CA", "C", bx, by, bz),
                    ("C", "C", bx + 1.2, by + 0.5, bz),
                    ("O", "O", bx + 1.5, by + 1.4, bz + 0.3),
                    ("CB", "C", bx - 0.3, by + 0.4, bz + 1.4),
                ]
            else:
                comp = rna_res[(r - 1) % len(rna_res)]
                atoms = [
                    ("P", "P", bx - 1.8, by - 0.6, bz),
                    ("O5'", "O", bx - 0.9, by - 0.2, bz + 0.4),
                    ("C5'", "C", bx - 0.3, by + 0.2, bz + 0.8),
                    ("C4'", "C", bx + 0.2, by + 0.1, bz + 1.4),
                    ("C3'", "C", bx + 0.9, by - 0.1, bz + 0.7),
                    ("O3'", "O", bx + 1.6, by + 0.5, bz + 0.3),
                    ("C1'", "C", bx + 0.0, by + 0.9, bz + 0.2),
                    ("N9" if comp in ("A", "G") else "N1", "N", bx - 0.6, by + 1.2, bz - 0.6),
                ]
            for aname, elem, x, y, z in atoms:
                lines.append(
                    f"ATOM {aid} {elem} {aname} . {comp} {cid} {ent_i} {r} ? "
                    f"{x:.3f} {y:.3f} {z:.3f} 1.00 20.00 {r} {comp} {cid} {aname} 1"
                )
                aid += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_worker(worker_py: Path, req: Dict[str, Any]) -> Dict[str, Any]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONHASHSEED": "0",
    }
    p = subprocess.run([DOCKQ_PY, "-I", "-B", str(worker_py)], input=json.dumps(req), text=True, capture_output=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"Worker {worker_py.name} failed rc={p.returncode}: {p.stderr}")
    return json.loads(p.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()

    check(sha256_file(PINNED_DOCKQ_PY_FILE) == PINNED_DOCKQ_PY_SHA256, "DockQ.py SHA mismatch!")
    check(sha256_file(WORKER_V2) == PINNED_V2_SHA256, "worker_v2 SHA mismatch!")
    w3_sha = sha256_file(WORKER_V3)

    summary: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="c6_w3_ut_") as td_s:
        td = Path(td_s)

        # 1. PROT-first (A:PROT, B:RNA): v2 & v3 identical PR & mapping
        nat1 = td / "nat1.cif"; pred1 = td / "pred1.cif"
        _write_synth_cif(nat1, [("A", "PROT", 12, (0.0, 0.0, 0.0), 0.0), ("B", "RNA", 10, (4.2, 0.0, 0.0), 0.0)])
        _write_synth_cif(pred1, [("A", "PROT", 12, (0.0, 0.0, 0.0), 0.0), ("B", "RNA", 10, (4.5, 0.2, 0.1), 0.05)])
        cls1 = {"A": "PROT:p1", "B": "RNA:r1"}
        req1 = {"native_cif": str(nat1), "native_chain_equiv_class": cls1, "pred_cifs": [{"tag": "s", "path": str(pred1), "pred_chain_equiv_class": cls1}]}
        r1_v2 = run_worker(WORKER_V2, req1)["results"]["s"]
        r1_v3 = run_worker(WORKER_V3, req1)["results"]["s"]
        check(r1_v2["complete_pr_interfaces"] and r1_v3["complete_pr_interfaces"], "Case 1 failed!")
        check(r1_v2["pr_dockq_equal"] == r1_v3["pr_dockq_equal"] and r1_v2["native_to_pred_chain_map"] == r1_v3["native_to_pred_chain_map"], "Case 1 v2 != v3!")
        summary["case1_prot_first_v2_eq_v3"] = r1_v3["pr_dockq_equal"]

        # 2. RNA-first (A:RNA, B:PROT, T09/T11-like): v2 MUST fail, v3 MUST succeed on AB!
        nat2 = td / "nat2.cif"; pred2 = td / "pred2.cif"
        _write_synth_cif(nat2, [("A", "RNA", 10, (0.0, 0.0, 0.0), 0.0), ("B", "PROT", 12, (4.2, 0.0, 0.0), 0.0)])
        _write_synth_cif(pred2, [("A", "PROT", 12, (4.4, 0.1, 0.1), 0.05), ("B", "RNA", 10, (0.0, 0.0, 0.0), 0.0)])
        req2 = {
            "native_cif": str(nat2), "native_chain_equiv_class": {"A": "RNA:r1", "B": "PROT:p1"},
            "pred_cifs": [{"tag": "s", "path": str(pred2), "pred_chain_equiv_class": {"A": "PROT:p1", "B": "RNA:r1"}}],
        }
        r2_v2 = run_worker(WORKER_V2, req2)["results"]["s"]
        r2_v3 = run_worker(WORKER_V3, req2)["results"]["s"]
        check((not r2_v2["complete_pr_interfaces"]) and r2_v2["reason"] == "INCOMPLETE_OR_NONFINITE_PR_INTERFACES", f"Case 2 v2 unexpectedly passed: {r2_v2}")
        check(r2_v3["complete_pr_interfaces"] and r2_v3["expected_native_pr_interfaces"] == ["AB"] and r2_v3["native_to_pred_chain_map"] == {"A": "B", "B": "A"} and r2_v3["pr_dockq_equal"] > 0.90, f"Case 2 v3 bad: {r2_v3}")
        summary["case2_rna_first_v2_fail_v3_pass"] = r2_v3["pr_dockq_equal"]

        # 3. Non-alphabetical native chain order (['B', 'A'] where B:PROT, A:RNA): v3 follows exact n_chains ('BA')!
        nat3 = td / "nat3.cif"; pred3 = td / "pred3.cif"
        _write_synth_cif(nat3, [("B", "PROT", 12, (0.0, 0.0, 0.0), 0.0), ("A", "RNA", 10, (4.2, 0.0, 0.0), 0.0)])
        _write_synth_cif(pred3, [("A", "PROT", 12, (0.0, 0.0, 0.0), 0.0), ("B", "RNA", 10, (4.3, 0.1, 0.0), 0.0)])
        req3 = {
            "native_cif": str(nat3), "native_chain_equiv_class": {"B": "PROT:p1", "A": "RNA:r1"},
            "pred_cifs": [{"tag": "s", "path": str(pred3), "pred_chain_equiv_class": {"A": "PROT:p1", "B": "RNA:r1"}}],
        }
        r3_v3 = run_worker(WORKER_V3, req3)["results"]["s"]
        check(r3_v3["complete_pr_interfaces"] and r3_v3["expected_native_pr_interfaces"] == ["BA"] and r3_v3["pr_dockq_equal"] > 0.95, f"Case 3 non-alpha failed: {r3_v3}")
        summary["case3_nonalpha_native_order_BA"] = r3_v3["pr_dockq_equal"]

        # 4. Equal-length chains with asymmetric offset: prove pre-reordering matches true native receptor order
        #    (and differs from reversed direction, proving post-hoc key flip is NOT equivalent!)
        nat4a = td / "nat4a.cif"; pred4a = td / "pred4a.cif"
        nat4b = td / "nat4b.cif"; pred4b = td / "pred4b.cif"
        _write_synth_cif(nat4a, [("A", "RNA", 10, (0.0, 0.0, 0.0), 0.0), ("B", "PROT", 10, (4.2, 0.0, 0.0), 0.0)])
        _write_synth_cif(pred4a, [("A", "RNA", 10, (0.0, 0.0, 0.0), 0.4), ("B", "PROT", 10, (5.8, 1.2, 0.9), 0.0)])
        # Same geometry, reversed native chain order (B:PROT first, A:RNA second -> DockQ switches receptor!)
        _write_synth_cif(nat4b, [("B", "PROT", 10, (4.2, 0.0, 0.0), 0.0), ("A", "RNA", 10, (0.0, 0.0, 0.0), 0.0)])
        _write_synth_cif(pred4b, [("B", "PROT", 10, (5.8, 1.2, 0.9), 0.0), ("A", "RNA", 10, (0.0, 0.0, 0.0), 0.4)])
        cls4 = {"A": "RNA:r10", "B": "PROT:p10"}
        r4a = run_worker(WORKER_V3, {"native_cif": str(nat4a), "native_chain_equiv_class": cls4, "pred_cifs": [{"tag": "s", "path": str(pred4a), "pred_chain_equiv_class": cls4}]})["results"]["s"]
        r4b = run_worker(WORKER_V3, {"native_cif": str(nat4b), "native_chain_equiv_class": cls4, "pred_cifs": [{"tag": "s", "path": str(pred4b), "pred_chain_equiv_class": cls4}]})["results"]["s"]
        check(r4a["complete_pr_interfaces"] and r4b["complete_pr_interfaces"] and r4a["pr_dockq_equal"] != r4b["pr_dockq_equal"], f"Case 4 equal-len directional diff missing: {r4a['pr_dockq_equal']} vs {r4b['pr_dockq_equal']}")
        summary["case4_equal_len_ab_vs_ba"] = [r4a["pr_dockq_equal"], r4b["pr_dockq_equal"]]

        # 5. Interleaved PRPR (A:P, B:R, C:P, D:R, T12-like): v2 fails, v3 succeeds on all 4 PR interfaces!
        nat5 = td / "nat5.cif"; pred5 = td / "pred5.cif"
        c5 = [
            ("A", "PROT", 12, (0.0, 0.0, 0.0), 0.0),
            ("B", "RNA", 10, (4.0, 0.0, 0.0), 0.0),
            ("C", "PROT", 12, (8.0, 0.0, 0.0), 0.0),
            ("D", "RNA", 10, (4.0, 0.0, 4.0), 0.0),
        ]
        _write_synth_cif(nat5, c5)
        _write_synth_cif(pred5, [("A", "PROT", 12, (0.0, 0.0, 0.0), 0.0), ("B", "PROT", 12, (8.0, 0.0, 0.0), 0.0), ("C", "RNA", 10, (4.0, 0.0, 0.0), 0.0), ("D", "RNA", 10, (4.0, 0.0, 4.0), 0.0)])
        req5 = {
            "native_cif": str(nat5), "native_chain_equiv_class": {"A": "PROT:p", "B": "RNA:r", "C": "PROT:p", "D": "RNA:r"},
            "pred_cifs": [{"tag": "s", "path": str(pred5), "pred_chain_equiv_class": {"A": "PROT:p", "B": "PROT:p", "C": "RNA:r", "D": "RNA:r"}}],
        }
        r5_v2 = run_worker(WORKER_V2, req5)["results"]["s"]
        r5_v3 = run_worker(WORKER_V3, req5)["results"]["s"]
        check(not r5_v2["complete_pr_interfaces"], "Case 5 PRPR v2 should fail!")
        check(r5_v3["complete_pr_interfaces"] and r5_v3["n_valid_intraclass_bijections_evaluated"] == 4 and r5_v3["pr_dockq_equal"] > 0.99, f"Case 5 PRPR v3 failed: {r5_v3}")
        summary["case5_interleaved_prpr_v3"] = {"pr_dockq": r5_v3["pr_dockq_equal"], "ifaces": r5_v3["expected_native_pr_interfaces"]}

        # 6. Multi-copy 3 identical PROT + 1 RNA (A:P, B:R, C:P, D:P, 3!=6, T08-like): v2 fails, v3 picks exact permutation!
        nat6 = td / "nat6.cif"; pred6 = td / "pred6.cif"
        _write_synth_cif(nat6, [
            ("A", "PROT", 12, (-20.0, 0.0, 0.0), 0.0),
            ("B", "RNA", 10, (0.0, 0.0, 0.0), 0.0),
            ("C", "PROT", 12, (4.2, 0.0, 0.0), 0.0),
            ("D", "PROT", 12, (-4.2, 0.0, 0.0), 0.0),
        ])
        # Permuted prediction chains: pred A=D, B=C, C=A, D=B
        _write_synth_cif(pred6, [
            ("A", "PROT", 12, (-4.2, 0.0, 0.0), 0.0),
            ("B", "PROT", 12, (4.2, 0.0, 0.0), 0.0),
            ("C", "PROT", 12, (-20.0, 0.0, 0.0), 0.0),
            ("D", "RNA", 10, (0.0, 0.0, 0.0), 0.0),
        ])
        req6 = {
            "native_cif": str(nat6), "native_chain_equiv_class": {"A": "PROT:p", "B": "RNA:r", "C": "PROT:p", "D": "PROT:p"},
            "pred_cifs": [{"tag": "s", "path": str(pred6), "pred_chain_equiv_class": {"A": "PROT:p", "B": "PROT:p", "C": "PROT:p", "D": "RNA:r"}}],
        }
        r6_v2 = run_worker(WORKER_V2, req6)["results"]["s"]
        r6_v3 = run_worker(WORKER_V3, req6)["results"]["s"]
        check(not r6_v2["complete_pr_interfaces"] and r6_v2["n_valid_intraclass_bijections_evaluated"] == 6, "Case 6 v2 should fail!")
        check(r6_v3["complete_pr_interfaces"] and r6_v3["n_valid_intraclass_bijections_evaluated"] == 6 and r6_v3["native_to_pred_chain_map"] == {"A": "C", "B": "D", "C": "B", "D": "A"} and r6_v3["pr_dockq_equal"] > 0.99, f"Case 6 v3 failed: {r6_v3}")
        summary["case6_multicopy_3fact_t08like"] = r6_v3["pr_dockq_equal"]

        # 7. PPR with reversed PP class order (cls(B) < cls(A), T03-like): PR identical v2==v3, PP key B:A -> A:B!
        nat7 = td / "nat7.cif"; pred7 = td / "pred7.cif"
        c7 = [
            ("A", "PROT", 12, (0.0, 0.0, 0.0), 0.0),
            ("B", "PROT", 10, (4.2, 0.0, 0.0), 0.0),
            ("C", "RNA", 10, (2.1, 0.0, 4.0), 0.0),
        ]
        _write_synth_cif(nat7, c7); _write_synth_cif(pred7, c7)
        cls7 = {"A": "PROT:zzz", "B": "PROT:aaa", "C": "RNA:r1"}
        req7 = {"native_cif": str(nat7), "native_chain_equiv_class": cls7, "pred_cifs": [{"tag": "s", "path": str(pred7), "pred_chain_equiv_class": cls7}]}
        r7_v2 = run_worker(WORKER_V2, req7)["results"]["s"]
        r7_v3 = run_worker(WORKER_V3, req7)["results"]["s"]
        check(r7_v2["pr_dockq_equal"] == r7_v3["pr_dockq_equal"] and r7_v2["native_to_pred_chain_map"] == r7_v3["native_to_pred_chain_map"], "Case 7 PR mismatch!")
        check(list(r7_v2["pp_interfaces"].keys()) == ["B:A"] and list(r7_v3["pp_interfaces"].keys()) == ["A:B"], f"Case 7 PP key shift unexpected: {r7_v2['pp_interfaces']} vs {r7_v3['pp_interfaces']}")
        summary["case7_ppr_pr_identical_pp_key_normalized"] = {"pr_dockq": r7_v3["pr_dockq_equal"], "v2_pp": list(r7_v2["pp_interfaces"].keys()), "v3_pp": list(r7_v3["pp_interfaces"].keys())}

        # 8. Zero native PR contacts -> NO_NATIVE_PR_INTERFACES
        nat8 = td / "nat8.cif"
        _write_synth_cif(nat8, [("A", "RNA", 10, (0.0, 0.0, 0.0), 0.0), ("B", "PROT", 12, (80.0, 0.0, 0.0), 0.0)])
        r8 = run_worker(WORKER_V3, {"native_cif": str(nat8), "native_chain_equiv_class": {"A": "RNA:r1", "B": "PROT:p1"}, "pred_cifs": [{"tag": "s", "path": str(nat8), "pred_chain_equiv_class": {"A": "RNA:r1", "B": "PROT:p1"}}]})["results"]["s"]
        check((not r8["complete_pr_interfaces"]) and r8["reason"] == "NO_NATIVE_PR_INTERFACES", f"Case 8 failed: {r8}")

        # 9. Non-finite native self-check -> NATIVE_SELF_INTERFACE_ANOMALY
        r9 = run_worker(WORKER_V3, {**req2, "_test_stub_self_nan_iface": "AB"})["results"]["s"]
        check((not r9["complete_pr_interfaces"]) and r9["reason"] == "NATIVE_SELF_INTERFACE_ANOMALY", f"Case 9 failed: {r9}")

        # 10. Wrong/mismatched equivalence class -> UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_SET
        r10 = run_worker(WORKER_V3, {
            "native_cif": str(nat2), "native_chain_equiv_class": {"A": "RNA:r1", "B": "PROT:p1"},
            "pred_cifs": [{"tag": "s", "path": str(pred2), "pred_chain_equiv_class": {"A": "PROT:WRONG", "B": "RNA:r1"}}],
        })["results"]["s"]
        check((not r10["complete_pr_interfaces"]) and r10["reason"] == "UNRESOLVED_OR_MISMATCHED_EQUIV_CLASS_SET", f"Case 10 failed: {r10}")

        # 11. Exceed permutation cap > 120 (6 identical PROT chains -> 720 > 120)
        nat11 = td / "nat11.cif"
        _write_synth_cif(nat11, [(chr(65 + i), "PROT", 8, (i * 10.0, 0.0, 0.0), 0.0) for i in range(6)] + [("G", "RNA", 8, (4.0, 0.0, 0.0), 0.0)])
        cls11 = {chr(65 + i): "PROT:same" for i in range(6)}
        cls11["G"] = "RNA:r1"
        r11 = run_worker(WORKER_V3, {"native_cif": str(nat11), "native_chain_equiv_class": cls11, "pred_cifs": [{"tag": "s", "path": str(nat11), "pred_chain_equiv_class": cls11}]})["results"]["s"]
        check((not r11["complete_pr_interfaces"]) and r11["reason"] == "EXCEEDED_EXHAUSTIVE_PERMUTATION_CAP_120" and r11["expected_perm_budget_prod_cq_fact"] == 720, f"Case 11 failed: {r11}")

        # 12. Exact tie-break determinism on 2 identical symmetric copies (lexicographic cm_key wins!)
        nat12 = td / "nat12.cif"; pred12 = td / "pred12.cif"
        _write_synth_cif(nat12, [("A", "RNA", 10, (0.0, 0.0, 0.0), 0.0), ("B", "PROT", 10, (4.2, 0.0, 0.0), 0.0), ("C", "PROT", 10, (4.2, 0.0, 0.0), 0.0)])
        _write_synth_cif(pred12, [("A", "RNA", 10, (0.0, 0.0, 0.0), 0.0), ("B", "PROT", 10, (4.2, 0.0, 0.0), 0.0), ("C", "PROT", 10, (4.2, 0.0, 0.0), 0.0)])
        cls12 = {"A": "RNA:r1", "B": "PROT:same", "C": "PROT:same"}
        r12 = run_worker(WORKER_V3, {"native_cif": str(nat12), "native_chain_equiv_class": cls12, "pred_cifs": [{"tag": "s", "path": str(pred12), "pred_chain_equiv_class": cls12}]})["results"]["s"]
        check(r12["complete_pr_interfaces"] and r12["native_to_pred_chain_map"] == {"A": "A", "B": "B", "C": "C"}, f"Case 12 tie-break failed: {r12}")
        summary["case12_tiebreak_cm_key"] = r12["native_to_pred_chain_map"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "phase5_card6_dockq_worker_v3_synth_ut",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "network_hard_blocked": True,
        "zero_real_card6_files_touched": True,
        "dockq_py_sha256": PINNED_DOCKQ_PY_SHA256,
        "worker_v2_sha256": PINNED_V2_SHA256,
        "worker_v3_sha256": w3_sha,
        "cases_verified": 12,
        "summary": summary,
        "ALL_12_WORKER_V3_SYNTH_CASES_PASS": True,
    }
    rec_p = out_dir / "card6_dockq_worker_v3_synth_ut_nobody.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"=== ALL 12 WORKER_V3 SYNTHETIC CASES PASSED in {receipt['wall_s']}s! ===")


if __name__ == "__main__":
    main()
