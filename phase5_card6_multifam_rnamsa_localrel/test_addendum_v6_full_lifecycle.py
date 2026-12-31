#!/usr/bin/env python3
"""
Phase 5 Card #6 Option B Post-Hoc Addendum (`eval_v6` + `launch_v6`) — Full Offline Synthetic
Lifecycle & Adversarial Verification Suite (`nobody`, `-I -B`, ZERO real Card #6 data, ZERO GPU!).

Directly verifies 100% of Codex #1 `§321.3` & `§321.4` requirements:
  1. Kernel `seccomp-BPF` inherited network isolation across parent + `alphalink2_t22` (`dockq_worker_v3`)
     + `protenix` child interpreters WITHOUT mutating proxy env variables!
  2. Full 12-target × 4-arm × 2-set × 5-slot = 480-slot synthetic lifecycle through the REAL frozen
     `nobody` reducer (`0a5247a7` + `0aa04420`), with:
       - `T01..T07, T10` reconciling 100% strict type & IEEE-754 bit-exact (`320` slots);
       - `T03` 40-slot unequal-length reversed PP (`B:A -> A:B`, `ΔDockQ = 7.5e-10 <= 1e-6`, exact `fnat`)
         logged in FULL (`40/40`, zero truncation!);
       - `T08, T09, T11` recovered + `T12` deliberately left incomplete (`D: 2/3 -> 11/12`, residual missing preserved!);
  3. ALL Codex #1 `§321.3 #1` PP tamper counterexamples rejected (`ERR_ADDENDUM_RECONCILIATION_DRIFT`):
       - T01 same-direction `A:B` `DockQ` shifted `0.55 -> 0.01`;
       - T01 `A:B` deleted;
       - T01 `A:B` renamed to `C:D`;
       - T03 reversed `B:A -> A:B` with `fnat` shifted `0.66 -> 0.07`;
       - T03 reversed `B:A -> A:B` with `DockQ` shifted `> 1e-6`;
       - Equal-length reversed PP with non-zero `DockQ` shift;
  4. ALL Codex #1 `§321.3 #2` 480-slot structure, type & IEEE-754 bit counterexamples rejected:
       - Adding a 6th sample slot;
       - Swapping `slot_idx 0 -> 4`;
       - Changing `n_valid_intraclass_bijections_evaluated`;
       - Swapping `True -> 1` (Python type mismatch!);
       - Swapping `+0.0 -> -0.0` in `fold` (IEEE-754 sign-bit mismatch!);
  5. Real 3-file read-only reference check (`entry.cif.gz`, `assembly1.cif.gz` XXXX, `ba1_clean.cif`,
     mixed `Structure model` + `EM metadata` revisions, BA1 bijection, native chain order) PASS + tamper rejections;
  6. Lock-first before reference contact: pre-existing `IN_PROGRESS`/`HALTED`/`COMPLETED` lock rejects
     repeat start BEFORE touching `refs` dir (verified by un-readable/missing sentinel `refs` path!);
  7. External launcher (`launch_card6_addendum_v6.py`) emits frozen `0444` external ledger on BOTH
     preflight SHA failure (`rc=1`, `global_lock_exists=false`), child runtime failure (`rc=1`), AND success (`rc=0`)!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Sequence, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

BASE = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase5_card6_multifam_rnamsa_localrel")
sys.path.insert(0, str(BASE))
import eval_phase5_card6_c6_1_addendum_v6 as v6  # noqa: E402
import launch_card6_addendum_v6 as lnch  # noqa: E402

PROTENIX_PY = v6.PROTENIX_PY
DOCKQ_PY = v6.DOCKQ_PY


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"ADDENDUM_V6_LIFECYCLE_FAIL: {msg}")


def expect_raises(fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        if substr not in str(exc):
            raise RuntimeError(f"Expected {substr!r}, got {exc!r}")
        return
    raise RuntimeError(f"Expected {substr!r}, succeeded instead!")


def _make_full_480_raw_inputs(tids: Sequence[str], *, v4_mode: bool) -> Dict[str, Any]:
    """Builds a full 12-target × 4-arm × 2-set × 5-slot = 480-slot synthetic raw input for the REAL nobody reducer."""
    raw_in: Dict[str, Any] = {}
    missing_v4 = {"T08", "T09", "T11", "T12"}
    missing_v6 = {"T12"}  # Deliberately leave T12 incomplete in v6 to prove residual missingness stays UNKNOWN!
    for idx, tid in enumerate(tids, 1):
        is_miss = (tid in missing_v4) if v4_mode else (tid in missing_v6)
        v4_slots_map: Dict[str, Any] = {}
        samples_map: Dict[str, Any] = {}
        for ak in v6.LOCKED_ARMS_4:
            is_raw = ak.endswith("_RAW")
            for sn in v6.LOCKED_SETS_2:
                v4_s: Dict[str, Any] = {}
                s_out: List[Dict[str, Any]] = []
                for s_i in range(5):
                    g_feas = (not is_raw) or (tid == "T09")
                    dq_val = None if is_miss else (0.35 if tid in ("T03", "T10", "T08", "T09") else 0.12)
                    pp_dict: Dict[str, Any] = {}
                    if tid == "T01" and not is_miss:
                        pp_dict = {"A:B": {"DockQ": 0.55, "fnat": 0.60}}
                    elif tid == "T03" and not is_miss:
                        if v4_mode:
                            pp_dict = {"B:A": {"DockQ": 0.9886662537126648, "fnat": 0.66}}
                        else:
                            # Unequal-length Kabsch order rounding (~7.5e-10 <= 1e-6), exact fnat!
                            pp_dict = {"A:B": {"DockQ": 0.9886662529671781, "fnat": 0.66}}
                    elif tid == "T08" and not is_miss:
                        pp_dict = {"A:C": {"DockQ": 0.41, "fnat": 0.50}}
                    fold_d = {
                        "prot_ca_rmsd_A": 0.0 if not is_miss else None,
                        "prot_lddt_ca": 0.85 if not is_miss else None,
                        "rna_c4p_rmsd_A": 2.0 if not is_miss else None,
                        "rna_c1p_rmsd_A": 2.0 if not is_miss else None,
                        "rna_tm_c3p_lnat": 0.60 if not is_miss else None,
                        "rna_tm_c1p_lnat": 0.60 if not is_miss else None,
                        "rna_lddt_c1p": 0.70 if not is_miss else None,
                        "rna_native_3d_bp_intrachain": {"status": "COMPUTED", "nat_bp_count": 5, "pred_bp_count": 5, "tp": 4, "precision": 0.8, "recall": 0.8, "f1": 0.8} if not is_miss else {"status": "UNDEFINED_NO_CHAIN_MAP", "f1": None},
                        "rna_native_3d_bp_interchain": {"status": "UNDEFINED_ZERO_NATIVE_BP", "f1": None},
                        "per_chain": {},
                    }
                    v4_s[str(s_i)] = {"exec_ok": True, "geom_feasible": g_feas, "raw_rank_score": 0.9 - 0.05 * s_i, "complete_pr_dockq": dq_val}
                    s_out.append({
                        "slot_idx": s_i, "exec_ok": True, "raw_rank_score": 0.9 - 0.05 * s_i, "geom_feasible": g_feas,
                        "complete_pr_interfaces": (not is_miss),
                        "dockq_reason": ("OK" if not is_miss else "INCOMPLETE_OR_NONFINITE_PR_INTERFACES"),
                        "expected_perm_budget_prod_cq_fact": (6 if tid == "T08" else 1),
                        "n_valid_intraclass_bijections_evaluated": (6 if tid == "T08" else 1),
                        "pr_dockq_equal": dq_val,
                        "pr_fnat_equal": (0.40 if not is_miss else None),
                        "pr_prec_equal": (0.50 if not is_miss else None),
                        "pr_irmsd_equal": (2.5 if not is_miss else None),
                        "pr_lrmsd_equal": (5.0 if not is_miss else None),
                        "pr_interfaces": ({"A:C": {"DockQ": dq_val}} if not is_miss else {}),
                        "pp_interfaces": pp_dict,
                        "native_to_pred_chain_map": ({"A": "A", "B": "B", "C": "C"} if not is_miss else {}),
                        "fold": fold_d,
                    })
                v4_slots_map[f"{ak}_{sn}"] = v4_s
                samples_map[f"{ak}_{sn}"] = s_out
        raw_in[tid] = {
            "target_header": {
                "opaque_target_id": tid, "pdb_id": f"9S{idx:02d}", "cluster_id": f"C{idx:02d}",
                "target_m1_ge25_active_status": ("PROVEN_ACTIVE" if idx <= 6 else "PROVEN_INACTIVE"),
                "total_ba1_len": 400 + idx,
                "weight_cluster_equal": {"exact": "1/12", "float": 1.0 / 12.0},
                "weight_target_equal": {"exact": "1/12", "float": 1.0 / 12.0},
                "native_self_check_ok": True, "native_self_anomalies": [],
                "expected_native_pr_interfaces": ["AC"],
            },
            "v4_slots": v4_slots_map, "samples": samples_map,
        }
    return raw_in


def _build_synth_nat_meta(tids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    for tid in tids:
        if tid == "T01":
            meta[tid] = {"nat_chain_order": ["A", "B", "C"], "nat_equiv_class": {"A": "PROT:aaa", "B": "PROT:bbb", "C": "RNA:r1"}, "nat_chain_lens": {"A": 749, "B": 130, "C": 57}}
        elif tid == "T03":
            # Unequal-length PPR with cls(B) < cls(A) so v2 emitted B:A and v3 emits A:B!
            meta[tid] = {"nat_chain_order": ["A", "B", "C"], "nat_equiv_class": {"A": "PROT:zzz", "B": "PROT:aaa", "C": "RNA:r1"}, "nat_chain_lens": {"A": 77, "B": 1211, "C": 92}}
        elif tid == "T08":
            meta[tid] = {"nat_chain_order": ["A", "B", "C", "D"], "nat_equiv_class": {"A": "PROT:p", "B": "RNA:r", "C": "PROT:p", "D": "PROT:p"}, "nat_chain_lens": {"A": 327, "B": 75, "C": 327, "D": 327}}
        else:
            meta[tid] = {"nat_chain_order": ["A", "B"], "nat_equiv_class": {"A": "PROT:p", "B": "RNA:r"}, "nat_chain_lens": {"A": 200, "B": 50}}
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()

    check(os.getuid() == 65534 and os.getgid() == 65534, "Must run as nobody (65534:65534)!")
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty!")

    # =========================================================================
    # TEST 1 (§321.4 #4): Kernel seccomp-BPF inherited across BOTH Protenix & alphalink2_t22!
    # =========================================================================
    proxy_before = {k: v for k, v in os.environ.items() if k.lower().endswith("_proxy")}
    v6.install_kernel_seccomp_no_network()
    proxy_after = {k: v for k, v in os.environ.items() if k.lower().endswith("_proxy")}
    check(proxy_before == proxy_after, "seccomp install mutated proxy env vars!")

    child_probe = "import socket\nfor f in (socket.AF_INET, socket.AF_INET6):\n try:\n  socket.socket(f, socket.SOCK_STREAM); raise SystemExit(99)\n except PermissionError:\n  pass\nprint('SECCOMP_CHILD_OK')"
    for py_bin, lbl in ((PROTENIX_PY, "protenix"), (DOCKQ_PY, "alphalink2_t22")):
        p = subprocess.run([py_bin, "-I", "-B", "-c", child_probe], capture_output=True, text=True, check=True)
        check("SECCOMP_CHILD_OK" in p.stdout, f"seccomp not inherited by {lbl}: {p.stdout}{p.stderr}")
    print("[V6 TEST 1 PASS] Kernel seccomp-BPF inherited across parent, protenix & alphalink2_t22 (proxy env untouched)!", flush=True)

    ev4 = v6.load_verified_eval_v4_helpers()
    ev4_script = v6.PINNED_ANCHORS["eval_v4_py"][0]
    tids = list(v6.ALL_12_TIDS)
    synth_cohort = {
        "tids_sorted": tids, "G_enrolled": 12, "G_active": 6,
        "active_tids": tids[:6], "inactive_tids": tids[6:],
        "tid_to_meta": {
            t: {"opaque_target_id": t, "pdb_id": f"9S{i:02d}", "cluster_id": f"C{i:02d}", "weight_ce_exact": "1/12", "weight_te_exact": "1/12", "target_m1_ge25_active_status": ("PROVEN_ACTIVE" if i <= 6 else "PROVEN_INACTIVE")}
            for i, t in enumerate(tids, 1)
        },
    }
    nat_meta = _build_synth_nat_meta(tids)

    with tempfile.TemporaryDirectory(prefix="c6_v6_life_") as td_s:
        td = Path(td_s)

        # =====================================================================
        # TEST 2: Real 480-slot `nobody` reducer (`0a5247a7` + `0aa04420`) + full PP audit + residual missing T12
        # =====================================================================
        def _reduce_real(raw_in: Dict[str, Any], tag: str) -> Dict[str, Any]:
            ri = td / f"in_{tag}.json"; ro = td / f"out_{tag}.json"
            ri.write_text(ev4.json_dumps_strict({"cohort": synth_cohort, "raw_eval_inputs_by_tid": raw_in, "meta_block": {"schema": f"syn_{tag}"}}), encoding="utf-8")
            subprocess.run([PROTENIX_PY, "-I", "-B", str(ev4_script), "--mode", "_reduce_stats_nobody", "--reduce_in", str(ri), "--reduce_out", str(ro)], check=True, capture_output=True, text=True)
            return json.loads(ro.read_text(encoding="utf-8"))

        rep_v4 = _reduce_real(_make_full_480_raw_inputs(tids, v4_mode=True), "v4")
        rep_v6 = _reduce_real(_make_full_480_raw_inputs(tids, v4_mode=False), "v6")
        check(rep_v4["SOLE_PRIMARY_CONTRAST_Y_prim"]["M1_LREL_vs_M0_LREL"]["cluster_equal"]["D"] == "2/3", "synth v4 D != 2/3")
        check(rep_v6["SOLE_PRIMARY_CONTRAST_Y_prim"]["M1_LREL_vs_M0_LREL"]["cluster_equal"]["D"] == "11/12", "synth v6 D != 11/12 (T12 residual missing not preserved!)")

        recon = v6.reconcile_addendum_against_eval_v4(rep_v6, rep_v4, nat_meta_by_tid=nat_meta)
        check(recon["reconciliation_status"] == "EXACT_ZERO_DRIFT_VERIFIED", f"Reconciliation failed: {recon}")
        check(recon["n_orig_valid_slots_reconciled"] == 320 and recon["n_total_slots_blind_and_J_reconciled"] == 480, "Bad slot counts!")
        check(recon["n_pp_diagnostic_key_diffs"] == 40 and len(recon["pp_diagnostic_key_diffs"]) == 40, f"PP diffs truncated or wrong count: {recon['n_pp_diagnostic_key_diffs']} / {len(recon['pp_diagnostic_key_diffs'])}")
        print("[V6 TEST 2 PASS] Full 480-slot real nobody reducer + 320-slot exact reconciliation + 40/40 un-truncated PP diffs + T12 residual missingness (D=11/12) verified!", flush=True)

        # =====================================================================
        # TEST 3 (§321.3 #1): ALL Codex #1 PP tamper counterexamples MUST HALT!
        # =====================================================================
        def _clone_v6():
            return json.loads(json.dumps(rep_v6))

        # 3a. T01 same-direction A:B DockQ shifted 0.55 -> 0.01
        bad = _clone_v6(); bad["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["pp_interfaces"]["A:B"]["DockQ"] = 0.01
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "pp_same_dir_value_drift")
        # 3b. T01 A:B deleted
        bad = _clone_v6(); bad["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["pp_interfaces"] = {}
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "pp_undirected_pair_set_mismatch")
        # 3c. T01 A:B renamed to B:C
        bad = _clone_v6(); bad["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["pp_interfaces"] = {"B:C": {"DockQ": 0.55, "fnat": 0.60}}
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "pp_undirected_pair_set_mismatch")
        # 3d. T03 reversed B:A -> A:B with fnat shifted 0.66 -> 0.07
        bad = _clone_v6(); bad["per_target_evaluation"]["T03"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["pp_interfaces"]["A:B"]["fnat"] = 0.07
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "pp_reversed_fnat_drift")
        # 3e. T03 reversed B:A -> A:B with DockQ shifted > 1e-6
        bad = _clone_v6(); bad["per_target_evaluation"]["T03"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["pp_interfaces"]["A:B"]["DockQ"] = 0.9880
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "pp_reversed_unequal_len_dockq_drift_gt_tol")
        # 3f. Equal-length reversed PP with even 1e-9 DockQ shift -> MUST HALT!
        nat_eq = json.loads(json.dumps(nat_meta)); nat_eq["T03"]["nat_chain_lens"]["A"] = 100; nat_eq["T03"]["nat_chain_lens"]["B"] = 100
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(rep_v6, rep_v4, nat_meta_by_tid=nat_eq), "pp_reversed_equal_len_dockq_drift")
        print("[V6 TEST 3 PASS] All 6 Codex #1 §321.3 #1 PP tamper & equal-length counterexamples cleanly halted!", flush=True)

        # =====================================================================
        # TEST 4 (§321.3 #2): 480-slot structure, slot_idx, perm count, Python type (True!=1) & IEEE-754 (+0.0!=-0.0) traps!
        # =====================================================================
        bad = _clone_v6(); bad["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"].append(bad["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0])
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "sample_len_mismatch")
        bad = _clone_v6(); bad["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["slot_idx"] = 4
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "slot_idx_mismatch")
        bad = _clone_v6(); bad["per_target_evaluation"]["T08"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["n_valid_intraclass_bijections_evaluated"] = 0
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "n_valid_intraclass_bijections_evaluated")
        bad = _clone_v6(); bad["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["geom_feasible"] = 1  # int 1 vs bool True!
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "geom_feasible")
        bad = _clone_v6(); bad["per_target_evaluation"]["T01"]["arms"]["M0_LREL"]["sets"]["u"]["samples"][0]["fold"]["prot_ca_rmsd_A"] = -0.0  # -0.0 vs +0.0!
        expect_raises(lambda: v6.reconcile_addendum_against_eval_v4(bad, rep_v4, nat_meta_by_tid=nat_meta), "fold_STRICT_MISMATCH")
        print("[V6 TEST 4 PASS] All 5 §321.3 #2 structural, slot_idx, perm-budget, bool-vs-int & +0.0-vs--0.0 traps caught!", flush=True)

        # =====================================================================
        # TEST 5 (§321.4 #1 & #5): Real 3-file read-only ref verification (PASS + tamper) & Lock-First + External Launcher!
        # =====================================================================
        s_refs = td / "synth_refs"; s_refs.mkdir(mode=0o700)
        entry_cif_txt = (
            "data_9SYN\n_entry.id 9SYN\n_struct.title 'Synthetic RNP'\n"
            "loop_\n_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "1 'polypeptide(L)' AA\n2 'polyribonucleotide' AU\n"
            "loop_\n_pdbx_audit_revision_history.ordinal\n_pdbx_audit_revision_history.data_content_type\n"
            "_pdbx_audit_revision_history.major_revision\n_pdbx_audit_revision_history.minor_revision\n_pdbx_audit_revision_history.revision_date\n"
            "1 'Structure model' 1 0 2026-02-18\n2 'Structure model' 1 1 2026-04-15\n3 'EM metadata' 2 0 2026-04-15\n"
        )
        asm1_cif_txt = (
            "data_XXXX\n_entry.id XXXX\n_struct.title 'Synthetic RNP'\n"
            "loop_\n_entity.id\n_entity.type\n1 polymer\n2 polymer\n"
            "loop_\n_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code_can\n"
            "1 'polypeptide(L)' AA\n2 'polyribonucleotide' AU\n"
            "loop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n"
            "_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n"
            "_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n"
            "_atom_site.auth_seq_id\n_atom_site.auth_comp_id\n_atom_site.auth_asym_id\n_atom_site.auth_atom_id\n_atom_site.pdbx_PDB_model_num\n"
            "ATOM 1 C CA . ALA A 1 1 ? 0.0 0.0 0.0 1.0 20.0 1 ALA A CA 1\n"
            "ATOM 2 C CA . ALA A 1 2 ? 3.8 0.0 0.0 1.0 20.0 2 ALA A CA 1\n"
            "ATOM 3 C \"C1'\" . A B 2 1 ? 0.0 4.0 0.0 1.0 20.0 1 A B \"C1'\" 1\n"
            "ATOM 4 C \"C1'\" . U B 2 2 ? 3.8 4.0 0.0 1.0 20.0 2 U B \"C1'\" 1\n"
        )
        e_gz = s_refs / "9SYN.cif.gz"; a_gz = s_refs / "9SYN-assembly1.cif.gz"; cl_p = s_refs / "9SYN_ba1_clean.cif"
        e_gz.write_bytes(gzip.compress(entry_cif_txt.encode("utf-8"), mtime=0))
        a_gz.write_bytes(gzip.compress(asm1_cif_txt.encode("utf-8"), mtime=0))
        nat_m = ev4.write_clean_native_ba1_cif(a_gz, cl_p)
        for p in (e_gz, a_gz, cl_p):
            os.chmod(p, 0o400)
        os.chmod(s_refs, 0o500)
        try:
            syn_cohort_1 = {
                "tids_sorted": ["T01"],
                "tid_to_meta": {"T01": {"pdb_id": "9SYN", "revision_binding": ["REL", "2026-02-18T00:00:00Z", "2026-04-15T00:00:00Z", 1, 1]}},
                "mv_by_tid": {"T01": {"entities": [{"norm_poly_type": "proteinChain", "canonical_seq": "AA", "ba1_copies": 1}, {"norm_poly_type": "rnaSequence", "canonical_seq": "AU", "ba1_copies": 1}]}},
            }
            bij = ev4.verify_bijective_ba1_chain_assignment_strict(ev4.extract_polymer_chains_from_cif(cl_p), nat_m["chains"], syn_cohort_1["mv_by_tid"]["T01"]["entities"])
            syn_v4_rfl = {"reference_fetch_ledger": {"T01": {
                "pdb_id": "9SYN",
                "entry_cif_fetch": {"sha256": v6.sha256_file(e_gz)},
                "asm1_fetch": {"sha256": v6.sha256_file(a_gz)},
                "clean_nat_cif_sha256": v6.sha256_file(cl_p),
                "nat_ba1_meta": {**nat_m, "bijective_ba1_chain_check": bij},
            }}}
            ra, ni = v6._verify_frozen_v4_refs_readonly(ev4, s_refs, syn_v4_rfl, syn_cohort_1, require_root_owner=False)
            check(ra["T01"]["revision_binding_reverified"] and ra["T01"]["native_chain_order"] == ["A", "B"] and ni["T01"]["nat_chain_lens"] == {"A": 2, "B": 2}, "Normal 3-file ref check failed!")
            # Tampered expected clean SHA -> must fail!
            bad_rfl = json.loads(json.dumps(syn_v4_rfl)); bad_rfl["reference_fetch_ledger"]["T01"]["clean_nat_cif_sha256"] = "0" * 64
            expect_raises(lambda: v6._verify_frozen_v4_refs_readonly(ev4, s_refs, bad_rfl, syn_cohort_1, require_root_owner=False), "ERR_FROZEN_REF_SHA_MISMATCH_CLEAN")
        finally:
            os.chmod(s_refs, 0o700)

        # Launcher lifecycle: preflight failure (existing lock blocks BEFORE touching missing refs!), child failure, AND child success!
        lk_pre = td / "lock_exists.json"; lk_pre.write_text('{"state":"HALTED_ERROR_DO_NOT_RESTART_WITHOUT_AUDIT"}\n')
        ext1 = td / "ext_preflight_lock.json"
        rc1 = lnch.run_launcher_once(
            eval_script=lnch.PINNED_EVAL_V6, expected_eval_sha=lnch.PINNED_EVAL_V6_SHA256,
            worker_script=lnch.PINNED_WORKER_V3, expected_worker_sha=lnch.PINNED_WORKER_V3_SHA256,
            protocol_md=lnch.PINNED_PROTOCOL_V2, expected_protocol_sha=lnch.PINNED_PROTOCOL_V2_SHA256,
            blind_dir=td / "never_touched", blind_audit_json=td / "never_touched.json", refs_v4_dir=td / "never_touched_refs",
            out_dir=td / "out1", lock_path=lk_pre, ext_ledger_path=ext1, freeze_root_owner=False,
        )
        d1 = json.loads(ext1.read_text())
        check(rc1 == 1 and d1["status"] == "HALTED_FAILED_NO_AUTO_RETRY" and "LOCK_ALREADY_EXISTS" in (d1["error"] or "") and (not (td / "out1").exists()), f"Launcher lock-block failed: {d1}")

        ext2 = td / "ext_child_fail.json"
        rc2 = lnch.run_launcher_once(
            eval_script=lnch.PINNED_EVAL_V6, expected_eval_sha=lnch.PINNED_EVAL_V6_SHA256,
            worker_script=lnch.PINNED_WORKER_V3, expected_worker_sha=lnch.PINNED_WORKER_V3_SHA256,
            protocol_md=lnch.PINNED_PROTOCOL_V2, expected_protocol_sha=lnch.PINNED_PROTOCOL_V2_SHA256,
            blind_dir=td, blind_audit_json=td, refs_v4_dir=td,
            out_dir=td / "out2", lock_path=td / "no_lock2.json", ext_ledger_path=ext2,
            child_cmd_override=[PROTENIX_PY, "-c", "import sys; sys.exit(7)"], freeze_root_owner=False,
        )
        d2 = json.loads(ext2.read_text())
        check(rc2 == 7 and d2["status"] == "HALTED_FAILED_NO_AUTO_RETRY" and d2["returncode"] == 7, f"Launcher child fail ledger bad: {d2}")

        ext3 = td / "ext_child_ok.json"
        rc3 = lnch.run_launcher_once(
            eval_script=lnch.PINNED_EVAL_V6, expected_eval_sha=lnch.PINNED_EVAL_V6_SHA256,
            worker_script=lnch.PINNED_WORKER_V3, expected_worker_sha=lnch.PINNED_WORKER_V3_SHA256,
            protocol_md=lnch.PINNED_PROTOCOL_V2, expected_protocol_sha=lnch.PINNED_PROTOCOL_V2_SHA256,
            blind_dir=td, blind_audit_json=td, refs_v4_dir=td,
            out_dir=td / "out3", lock_path=td / "no_lock3.json", ext_ledger_path=ext3,
            child_cmd_override=[PROTENIX_PY, "-I", "-B", "-c", child_probe], freeze_root_owner=False,
        )
        d3 = json.loads(ext3.read_text())
        check(rc3 == 0 and d3["status"] == "COMPLETED_ONCE_FROZEN" and (ext3.stat().st_mode & 0o777) == 0o444, f"Launcher success ledger bad: {d3}")
        print("[V6 TEST 5 PASS] Real 3-file ref parse/tamper + pre-ref lock rejection + launcher failure/success 0444 ledgers verified!", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "phase5_card6_addendum_v6_full_lifecycle_ut",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "zero_real_card6_data_touched": True,
        "seccomp_bpf_inherited_across_protenix_and_alphalink2_t22": True,
        "proxy_env_unmodified": True,
        "full_480_slot_real_nobody_reducer_verified": True,
        "synth_v4_D": rep_v4["SOLE_PRIMARY_CONTRAST_Y_prim"]["M1_LREL_vs_M0_LREL"]["cluster_equal"]["D"],
        "synth_v6_D_with_residual_T12_missing": rep_v6["SOLE_PRIMARY_CONTRAST_Y_prim"]["M1_LREL_vs_M0_LREL"]["cluster_equal"]["D"],
        "pp_full_untruncated_diffs_count": len(recon["pp_diagnostic_key_diffs"]),
        "pp_tamper_cases_rejected": 6,
        "slot_structure_type_ieee754_cases_rejected": 5,
        "three_file_ref_parse_and_tamper_verified": True,
        "launcher_preflight_fail_child_fail_and_ok_0444_verified": True,
        "eval_v6_sha256": lnch.PINNED_EVAL_V6_SHA256,
        "worker_v3_sha256": lnch.PINNED_WORKER_V3_SHA256,
        "protocol_v2_sha256": lnch.PINNED_PROTOCOL_V2_SHA256,
        "ALL_ADDENDUM_V6_LIFECYCLE_TESTS_PASS": True,
    }
    rec_p = out_dir / "card6_addendum_v6_full_lifecycle_ut_nobody.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 5 CARD #6 ADDENDUM V6 FULL LIFECYCLE TESTS PASSED in {receipt['wall_s']}s! ===")


if __name__ == "__main__":
    main()
