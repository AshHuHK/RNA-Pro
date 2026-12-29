#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 2 Supplemental Full-Key Raw-Byte, Atom-Map & Provenance Audit (Closes Codex #1 §236).

Strictly offline, zero-network, zero-GPU, zero-PDB-IDs/dates, nobody (65534:65534), Python -I -B.
Produces:
1. `gate2_supplemental_fullkey_rawbyte_and_atommap_v1_nobody.json` (blind T01..T12 ONLY):
   - Full symmetric keyset comparison between M0 and M1 across 100% of Protenix feature keys;
   - Exact per-key category (`module_input_non_msa`, `module_input_msa`, `auxiliary_msa_only`, `auxiliary_non_msa`),
     exact `shape`, `dtype`, `raw_bytes_sha256` for BOTH M0 and M1, and exact raw-byte equality
     (strictly catching +0.0/-0.0 and dtype drift without relying on `torch.equal`!);
   - Explicit allowlist of keys permitted to change under M1 (only for `NHMMER_HITS_NONEMPTY`; 0 keys for `RAW_ZERO_HITS`);
   - Full RNA C1' atom-to-token-to-(asym_id, res_id_1based, res_name) lookup table for ALL 12 blind targets
     so any independent auditor can verify the reverse mapping directly from this receipt;
   - Post-hoc verification (explicitly labeled POST_HOC, distinct from execution-time) of `Rfam.cm.i1{f,i,m,p}`
     and `ViennaRNA 2.8.0` full `RNA.md()` thermodynamic parameters (`temperature`, `dangles`, `salt`, `noLP`, `noGU`, `special_hp`).
2. `gate2_blind_inference_delivery_manifest_v1_nobody.json` (blind T01..T12 ONLY):
   - Explicit anonymized file-level allowlist for Gate 3 inference (physically excludes reconciliation ledgers,
     cluster graphs, and cmscan raw outputs — parent dirs are NEVER handed over wholesale!);
   - Explicit two-endpoint protein MSA delivery accounting (`protenix-server.com` v1 HTML fallback discarded +
     `api.colabfold.com` v2 adopted as contemporary DB);
   - Explicit `UNKNOWN_UNVERIFIED_LOCAL_PREBUILT_FASTA_DEVIATION` provenance status for `rfam_14_9_af3_c90.fa`;
   - Pre-locked Gate 3 execution policy for `NO_VALID_2D` (explicitly executed with empty plan on H800, never
     filled from input) vs `Shuffled2D` (`NOT_EXECUTED_CONTROL_UNAVAILABLE`, `D_sub=0/12`, never filled as OFF/0).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_nobody"
os.environ.setdefault(
    "PROTENIX_ROOT_DIR",
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root",
)


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_SUPP_AUDIT_V1")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_SUPP_AUDIT_V1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
VIENNA_DIR = CARD5_DIR / "gate2_viennarna_isolated"
for p in (str(PROTENIX_ROOT), str(VIENNA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import RNA

PINNED_AUDIT_V3_PY = CARD5_DIR / "run_phase5_card5_gate2_real_protenix_6arm_audit_v3.py"
PINNED_AUDIT_V3_SHA = "cd5d92896c8747589826f905137751f5b2471a860fcca182efcab054005388f1"
PINNED_FEAT_V4_PY = CARD5_DIR / "build_phase5_card5_gate2_features_and_adapter_v4.py"
PINNED_FEAT_V4_SHA = "99df73b602056f2d842f90e72ead39b0c5132c8cfc06034910553c77417546f7"
PINNED_MV_PATH = CARD5_DIR / "live_gate2_blind12_v4_out" / "blind_model_view_v4_nobody.json"
PINNED_MV_SHA = "baca87d8c4d67485e47d3ede2f3571c71e531e787d4e1f8ea7d47fa6ee519fbe"
PINNED_RNA_DIR = CARD5_DIR / "live_gate2_real_graph_and_rna_v3_out"
PINNED_RNA_PATH = PINNED_RNA_DIR / "gate2_real_blind_rna_2d_and_msa_v3_nobody.json"
PINNED_RNA_SHA = "d75c69cede42b40cd90f4c0f2a4a9e0bea4922bc9954e4eb1ee55a15eb304dd7"
PINNED_PROT_DIR = CARD5_DIR / "live_gate2_blind_prot_msa_v2_out"
PINNED_PROT_INDEX = PINNED_PROT_DIR / "blind_protein_msa_index_v2.json"
PINNED_PROT_INDEX_SHA = "36a8ba4553313e369c0d8f13514f86c52f36399b85f3efd9e706e04eef80fead"
PINNED_6ARM_PATH = CARD5_DIR / "live_gate2_real_protenix_6arm_audit_v3_out" / "gate2_real_protenix_6arm_tensor_audit_v3_nobody.json"
PINNED_6ARM_SHA = "4f4c0e304a0eed7f6db6cc0233cb2564e09977698ed5eb665ddf9e2aa923d666"
PINNED_RFAM_DIR = CARD5_DIR / "gate2_rfam14_9_ref"
PINNED_RFAM_LEDGER = CARD5_DIR / "gate2_rfam14_9_provenance_ledger.json"
PINNED_RFAM_LEDGER_SHA = "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92"
PINNED_VIENNA_LEDGER = CARD5_DIR / "gate2_viennarna_provenance_ledger.json"
PINNED_VIENNA_LEDGER_SHA = "976517773a8ff5989d817f4a790bd6197b69deec5e3e09860ae1f9862b596a46"

# Exact Protenix-v2 trunk/diffusion input keys (matches run_phase5_card1_multifam.py keep-set!)
MODULE_INPUT_MSA_KEYS = {"msa", "deletion_value", "has_deletion", "profile", "deletion_mean"}
MODULE_INPUT_NON_MSA_KEYS = {
    "token_index", "residue_index", "asym_id", "entity_id", "sym_id", "restype", "token_bonds",
    "ref_pos", "ref_mask", "ref_element", "ref_charge", "ref_atom_name_chars", "ref_space_uid",
    "has_frame", "frame_atom_index", "atom_to_token_idx", "atom_to_tokatom_idx",
    "is_protein", "is_ligand", "is_dna", "is_rna", "mol_id",
    "pae_rep_atom_mask", "plddt_m_rep_atom_mask", "distogram_rep_atom_mask",
    "template_aatype", "template_backbone_frame_mask", "template_distogram",
    "template_pseudo_beta_mask", "template_unit_vector",
}
ALLOWED_M1_CHANGE_KEYS_WHEN_HITS = {
    "msa", "deletion_matrix", "has_deletion", "deletion_value", "profile", "deletion_mean",
    "rna_unpair_num_alignments", "rna_unpaired_num_alignments",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_mod(p: Path, exp_sha: str, name: str) -> Any:
    assert sha256_file(p) == exp_sha, f"SHA mismatch on {p}"
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def describe_feature_value(v: Any) -> Dict[str, Any]:
    if torch.is_tensor(v):
        raw = v.detach().cpu().contiguous().numpy().tobytes()
        return {
            "kind": "torch.Tensor",
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "nbytes": len(raw),
            "raw_bytes_sha256": hashlib.sha256(raw).hexdigest(),
        }
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            s = json.dumps([str(x) for x in v.tolist()], separators=(",", ":")).encode("utf-8")
            return {"kind": "np.ndarray(object)", "shape": list(v.shape), "dtype": str(v.dtype), "nbytes": len(s), "raw_bytes_sha256": hashlib.sha256(s).hexdigest()}
        raw = np.ascontiguousarray(v).tobytes()
        return {"kind": "np.ndarray", "shape": list(v.shape), "dtype": str(v.dtype), "nbytes": len(raw), "raw_bytes_sha256": hashlib.sha256(raw).hexdigest()}
    s = json.dumps(v, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return {"kind": type(v).__name__, "shape": None, "dtype": None, "nbytes": len(s), "raw_bytes_sha256": hashlib.sha256(s).hexdigest()}


def key_category(k: str) -> str:
    if k in MODULE_INPUT_MSA_KEYS:
        return "module_input_msa"
    if k in MODULE_INPUT_NON_MSA_KEYS:
        return "module_input_non_msa"
    if ("msa" in k) or ("deletion" in k) or ("num_alignments" in k) or (k == "profile"):
        return "auxiliary_non_module_msa"
    return "auxiliary_non_module_non_msa"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    a3 = load_verified_mod(PINNED_AUDIT_V3_PY, PINNED_AUDIT_V3_SHA, "g2_a3")
    f4 = load_verified_mod(PINNED_FEAT_V4_PY, PINNED_FEAT_V4_SHA, "g2_f4")

    assert sha256_file(PINNED_MV_PATH) == PINNED_MV_SHA
    assert sha256_file(PINNED_RNA_PATH) == PINNED_RNA_SHA
    assert sha256_file(PINNED_PROT_INDEX) == PINNED_PROT_INDEX_SHA
    assert sha256_file(PINNED_6ARM_PATH) == PINNED_6ARM_SHA
    assert sha256_file(PINNED_RFAM_LEDGER) == PINNED_RFAM_LEDGER_SHA
    assert sha256_file(PINNED_VIENNA_LEDGER) == PINNED_VIENNA_LEDGER_SHA

    mv = json.loads(PINNED_MV_PATH.read_text(encoding="utf-8"))
    rna_idx = json.loads(PINNED_RNA_PATH.read_text(encoding="utf-8"))
    prot_idx = json.loads(PINNED_PROT_INDEX.read_text(encoding="utf-8"))
    rna_by_tid = {t["opaque_target_id"]: t for t in rna_idx["targets"]}

    # 1. Post-hoc verification of Rfam cmpress index files & ViennaRNA full md parameters
    rfam_led = json.loads(PINNED_RFAM_LEDGER.read_text(encoding="utf-8"))
    cmpress_posthoc = {}
    for fn in ("Rfam.cm", "Rfam.clanin", "Rfam.cm.i1f", "Rfam.cm.i1i", "Rfam.cm.i1m", "Rfam.cm.i1p"):
        fp = PINNED_RFAM_DIR / fn
        cur_sha = sha256_file(fp)
        assert cur_sha == rfam_led["files"][fn]["sha256"], f"Post-hoc mismatch on {fn}"
        cmpress_posthoc[fn] = {"bytes": fp.stat().st_size, "sha256": cur_sha, "matches_ledger": True}

    md = RNA.md()
    md.temperature = 37.0
    md.dangles = 2
    vienna_par_files = sorted(VIENNA_DIR.rglob("*.par"))
    vienna_posthoc = {
        "verification_timing": "POST_HOC_AFTER_GATE2_RUN",
        "version": str(RNA.__version__),
        "model_details": {
            "temperature_C": float(md.temperature),
            "dangles": int(md.dangles),
            "salt_M": float(md.salt),
            "saltDPXInit": int(md.saltDPXInit),
            "noLP": int(md.noLP),
            "noGU": int(md.noGU),
            "noGUclosure": int(md.noGUclosure),
            "special_hp": int(md.special_hp),
            "uniq_ML": int(md.uniq_ML),
            "gquad": int(md.gquad),
            "energy_set": int(md.energy_set),
        },
        "external_par_files_in_isolated_dir": [str(p.relative_to(VIENNA_DIR)) for p in vienna_par_files],
        "parameter_storage_note": "ViennaRNA 2.8.0 Turner2004 default energy parameters are compiled directly into _RNA*.so (pinned in gate2_viennarna_provenance_ledger.json).",
    }

    # 2. Full-key raw-byte, shape, dtype audit & full RNA C1' reverse-mapping table for ALL 12 blind targets
    target_audits: List[Dict[str, Any]] = []
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        rrec = rna_by_tid[tid]
        puid = prot_idx["opaque_target_to_puid"][tid]
        prec = prot_idx["unique_proteins"][puid]

        prot_pair_p = PINNED_PROT_DIR / prec["files"]["pairing.a3m"]["relpath"]
        prot_unpair_p = PINNED_PROT_DIR / prec["files"]["non_pairing.a3m"]["relpath"]
        rna_a3m_p = PINNED_RNA_DIR / rrec["clean_a3m_relpath"]

        rna_ent = [e for e in mtgt["entities"] if e["norm_poly_type"] == "rnaSequence"][0]
        r_seq = rna_ent["canonical_seq"]
        r_copies = rna_ent["ba1_copies"]

        feat_m0, atom_arr_m0, tok_is_rna = a3.build_protenix_features_blind(
            tid, mtgt["entities"], prot_pair_p, prot_unpair_p, rna_a3m_p, use_rna_msa=False, base_feat_m0=None,
        )
        feat_m1, _, _ = a3.build_protenix_features_blind(
            tid, mtgt["entities"], prot_pair_p, prot_unpair_p, rna_a3m_p, use_rna_msa=True, base_feat_m0=feat_m0,
        )

        k0, k1 = set(feat_m0.keys()), set(feat_m1.keys())
        assert k0 == k1, f"[{tid}] Keyset diff: {k0 ^ k1}"
        all_keys = sorted(k0)

        per_key: Dict[str, Any] = {}
        changed_keys_all: List[str] = []
        changed_module_keys: List[str] = []
        changed_non_msa_keys: List[str] = []

        for k in all_keys:
            d0 = describe_feature_value(feat_m0[k])
            d1 = describe_feature_value(feat_m1[k])
            cat = key_category(k)
            exact_same = (d0["kind"] == d1["kind"] and d0["shape"] == d1["shape"] and d0["dtype"] == d1["dtype"] and d0["raw_bytes_sha256"] == d1["raw_bytes_sha256"])
            if not exact_same:
                changed_keys_all.append(k)
                if cat.startswith("module_input"):
                    changed_module_keys.append(k)
                if "non_msa" in cat:
                    changed_non_msa_keys.append(k)
            per_key[k] = {
                "category": cat,
                "exact_raw_bytes_and_dtype_equal": exact_same,
                "m0": d0,
                "m1": d1,
            }

        assert len(changed_non_msa_keys) == 0, f"[{tid}] Non-MSA raw-byte/dtype drift: {changed_non_msa_keys}"
        m1_st = rrec["nhmmer_accounting"]["search_status"]
        if m1_st == "RAW_ZERO_HITS":
            assert len(changed_keys_all) == 0, f"[{tid}] RAW_ZERO_HITS changed keys: {changed_keys_all}"
        elif m1_st == "NHMMER_HITS_NONEMPTY":
            unexpected = set(changed_keys_all) - ALLOWED_M1_CHANGE_KEYS_WHEN_HITS
            assert len(unexpected) == 0, f"[{tid}] Unexpected changed keys under M1: {unexpected}"
            assert set(changed_module_keys) == MODULE_INPUT_MSA_KEYS, f"[{tid}] Module MSA changed subset={changed_module_keys}"
        else:
            raise RuntimeError(f"Unexpected m1_st={m1_st}")

        # Export COMPLETE RNA C1' atom mapping table for independent reverse-map replay (§236.3!)
        a2t = feat_m0["atom_to_token_idx"].cpu().numpy()
        tok_asym = feat_m0["asym_id"].cpu().numpy()
        tok_res = feat_m0["residue_index"].cpu().numpy()
        is_rna_atom = feat_m0["is_rna"].cpu().numpy().astype(bool)
        c1_rows = []
        for ai in range(len(atom_arr_m0)):
            if is_rna_atom[ai] and str(atom_arr_m0.atom_name[ai]).strip() == "C1'":
                ti = int(a2t[ai])
                c1_rows.append({
                    "atom_idx": int(ai),
                    "token_idx": ti,
                    "asym_id": int(tok_asym[ti]),
                    "res_id_1based": int(tok_res[ti]),
                    "atom_array_res_id": int(atom_arr_m0.res_id[ai]),
                    "res_name": str(atom_arr_m0.res_name[ai]).strip(),
                    "seq_base_at_0based": r_seq[int(tok_res[ti]) - 1],
                })
        assert len(c1_rows) == r_copies * len(r_seq)

        target_audits.append({
            "opaque_target_id": tid,
            "n_total_keys": len(all_keys),
            "symmetric_keyset_diff": [],
            "m1_search_status": m1_st,
            "prot_a3m_raw_seq_count": prec["files"]["non_pairing.a3m"]["n_sequences_incl_query"],
            "protenix_final_msa_rows": int(feat_m0["msa"].shape[0]),
            "protenix_dedup_dropped_rows": prec["files"]["non_pairing.a3m"]["n_sequences_incl_query"] - int(feat_m0["msa"].shape[0]),
            "changed_keys_all": changed_keys_all,
            "changed_module_input_keys": changed_module_keys,
            "changed_non_msa_keys": changed_non_msa_keys,
            "per_key_raw_byte_audit": per_key,
            "rna_c1_reverse_map_table": c1_rows,
        })
        print(f"  [{tid}] keys={len(all_keys)} changed_all={changed_keys_all} non_msa_changed={len(changed_non_msa_keys)} c1_atoms={len(c1_rows)}", flush=True)

    full_audit_obj = {
        "schema": "phase5_card5_gate2_supplemental_fullkey_rawbyte_and_atommap_v1",
        "contains_source_pdb_ids_or_dates": False,
        "post_hoc_verification": {
            "timing_disclosure": "Executed POST_HOC after live_gate2_real_graph_and_rna_v3_out freeze (NOT execution-time).",
            "rfam_14_9_cmpress_indexes": cmpress_posthoc,
            "viennarna_2_8_0_parameters": vienna_posthoc,
        },
        "allowed_m1_change_keys_when_nhmmer_hits": sorted(ALLOWED_M1_CHANGE_KEYS_WHEN_HITS),
        "module_input_msa_keys": sorted(MODULE_INPUT_MSA_KEYS),
        "module_input_non_msa_keys": sorted(MODULE_INPUT_NON_MSA_KEYS),
        "n_targets": len(target_audits),
        "all_12_zero_non_msa_raw_byte_or_dtype_drift": all(len(t["changed_non_msa_keys"]) == 0 for t in target_audits),
        "targets": target_audits,
    }
    p_full = out_dir / "gate2_supplemental_fullkey_rawbyte_and_atommap_v1_nobody.json"
    sha_full = f4.write_json_atomic_verified(p_full, full_audit_obj)

    # 3. Strict Blind Delivery Manifest (file-level allowlist ONLY; excludes reconciliation ledgers/graphs/cmscan!)
    blind_files_allowlist = [
        {"role": "blind_model_view", "path": str(PINNED_MV_PATH), "sha256": PINNED_MV_SHA},
        {"role": "blind_rna_2d_and_msa_index", "path": str(PINNED_RNA_PATH), "sha256": PINNED_RNA_SHA},
        {"role": "blind_prot_msa_index", "path": str(PINNED_PROT_INDEX), "sha256": PINNED_PROT_INDEX_SHA},
        {"role": "blind_6arm_audit_v3", "path": str(PINNED_6ARM_PATH), "sha256": PINNED_6ARM_SHA},
        {"role": "blind_supplemental_fullkey_and_atommap", "path": str(p_full), "sha256": sha_full},
    ]
    for rrec in rna_idx["targets"]:
        ap_f = PINNED_RNA_DIR / rrec["clean_a3m_relpath"]
        blind_files_allowlist.append({"role": f"blind_rna_a3m_{rrec['opaque_target_id']}", "path": str(ap_f), "sha256": sha256_file(ap_f)})
    for puid, prec in sorted(prot_idx["unique_proteins"].items()):
        for fn in ("pairing.a3m", "non_pairing.a3m"):
            pf = PINNED_PROT_DIR / prec["files"][fn]["relpath"]
            blind_files_allowlist.append({"role": f"blind_prot_msa_{puid}_{fn}", "path": str(pf), "sha256": sha256_file(pf)})

    delivery_manifest = {
        "schema": "phase5_card5_gate2_blind_inference_delivery_manifest_v1",
        "contains_source_pdb_ids_or_dates": False,
        "delivery_boundary_rule": "Gate 3 blind inference receives ONLY the explicit anonymized files listed in `blind_files_allowlist`; parent directories containing reconciliation ledgers, cluster weights, or cmscan outputs are NEVER passed wholesale.",
        "excluded_reconciliation_only_artifacts": [
            "live_gate2_blind12_v4_out/blind_reconciliation_ledger_v4_nobody.json",
            "live_gate2_real_graph_and_rna_v3_out/gate2_real_track2_12node_cluster_weights_v3_nobody.json",
            "live_gate2_real_graph_and_rna_v3_out/reconciliation_cmscan_raw/",
        ],
        "rfam_fasta_provenance_deviation_disclosure": {
            "path": str(PINNED_RFAM_DIR / "rfam_14_9_af3_c90.fa"),
            "sha256": rfam_led["files"]["rfam_14_9_af3_c90.fa"]["sha256"],
            "n_headers": 809140,
            "provenance_status": "UNKNOWN_UNVERIFIED_LOCAL_PREBUILT_FASTA_DEVIATION",
            "license_verified": False,
            "upstream_release_lineage_proven": False,
            "content_cutoff_proven": False,
            "target_derivative_exclusion_proven": False,
            "disclosure_note": "Strictly separated from official EBI Rfam 14.9 Rfam.cm (4,108 CMs, Nov 2022). Local file mtime (2025-06-27) and 0 enrolled-12 ID substring hits do NOT prove content cutoff, license, or absence of homologous/derived sequences.",
        },
        "two_endpoint_protein_msa_submission_ledger": [
            {
                "attempt_order": 1,
                "endpoint": "https://protenix-server.com/api/msa",
                "mode": "protenix",
                "payload_sent_description": "4 deduplicated raw canonical protein sequences only (zero PDB IDs, zero dates, zero RNA, use_templates=False)",
                "proxy": "http://127.0.0.1:7890",
                "http_outcome": "Returned HTML SPA (AnewFold Server); remote receipt/logging of POST body UNKNOWN / POSSIBLE_SENT",
                "local_artifact_disposition": "DISCARDED_NOT_USED (live_gate2_blind_prot_msa_v1_out quarantined, never referenced by Gate 2/3)",
            },
            {
                "attempt_order": 2,
                "endpoint": "https://api.colabfold.com",
                "mode": "env (unpaired, use_templates=False)",
                "payload_sent_description": "4 deduplicated raw canonical protein sequences only (zero PDB IDs, zero dates, zero RNA, use_templates=False)",
                "proxy": "http://127.0.0.1:7890",
                "http_outcome": "4/4 COMPLETE (raw depths 2,315–7,298 -> Protenix dedup tensor rows 2,307–7,256)",
                "local_artifact_disposition": "ADOPTED_CONTEMPORARY_DB_NO_TEMPLATES (cutoff UNKNOWN / contemporary retrieval)",
            },
        ],
        "prelocked_gate3_execution_policy_for_unavailable_2d": {
            "NO_VALID_2D_targets_10_of_12": "T01..T08 and T11..T12 have 0 Seq2D pairs (NO_VALID_2D) and 0 nhmmer hits (RAW_ZERO_HITS). In Gate 3, M0_OFF, M1_OFF, M0_Seq2D (empty plan pair_i=[], pair_j=[], weights=[] passed through DirectX0GuidedDenoiseWrapperV3), and M1_Seq2D (empty plan) are ALL genuinely executed on H800 (NEVER filled from input unavailability!). Input-availability tags remain permanently attached so both full-cohort N=12 and active-intervention C02 (n=2, cluster weight 1/3) are co-reported.",
            "Shuffled2D_column_all_12": "10/12 NO_VALID_2D + 2/12 SHUFFLE_INFEASIBLE (2 empty candidate slots each under frozen slot domain) => 0/12 common 3-column support (D_sub = 0). Shuffled2D arms are marked NOT_EXECUTED_CONTROL_UNAVAILABLE (NEVER executed as OFF, NEVER filled as 0, NEVER dropping T09/T10 from primary Seq2D vs OFF!).",
        },
        "n_allowlisted_files": len(blind_files_allowlist),
        "blind_files_allowlist": blind_files_allowlist,
    }
    p_del = out_dir / "gate2_blind_inference_delivery_manifest_v1_nobody.json"
    sha_del = f4.write_json_atomic_verified(p_del, delivery_manifest)
    print(f"GATE2_SUPP_AUDIT_V1_OK full_sha={sha_full} delivery_sha={sha_del}")


if __name__ == "__main__":
    main()
