#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 2 Real Offline CPU Audit (Step 2C Part 2):
Builds exact deterministic Protenix-v2 M0 & M1 feature dicts for ALL 12 blind targets (T01..T12),
extracts explicit validated RNA C1' atom-index restraint plans (reverse-verified atom->token->(entity,asym,res)),
verifies DirectX0GuidedDenoiseWrapperV3 production initialization on every active Seq2D plan,
and runs Codex #1 §234 CONVERGED `audit_six_arm_single_switch_tensors` across ALL 12 targets!

Strictly offline, zero-network, zero-GPU, zero-PDB-IDs/dates, nobody (65534:65534), Python -I -B.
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
from typing import Any, Dict, List, Tuple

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
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_PROTENIX_6ARM_AUDIT_V1")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_PROTENIX_6ARM_AUDIT_V1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

from protenix.data.inference.json_to_feature import SampleDictToFeatures
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
from protenix.data.utils import data_type_transform, make_dummy_feature
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import dict_to_tensor

PINNED_FEAT_V4_PY = CARD5_DIR / "build_phase5_card5_gate2_features_and_adapter_v4.py"
PINNED_FEAT_V4_SHA = "99df73b602056f2d842f90e72ead39b0c5132c8cfc06034910553c77417546f7"
PINNED_ADAPTER_V2_PY = CARD5_DIR / "audit_phase5_card5_gate2_protenix_adapter_v2.py"
PINNED_ADAPTER_V2_SHA = "b3648dc9ffc9d31acb9c86857d9985e793f0df62bfb555c85836c15efb4d071c"

PINNED_MV_PATH = CARD5_DIR / "live_gate2_blind12_v4_out" / "blind_model_view_v4_nobody.json"
PINNED_MV_SHA = "baca87d8c4d67485e47d3ede2f3571c71e531e787d4e1f8ea7d47fa6ee519fbe"
PINNED_RNA_DIR = CARD5_DIR / "live_gate2_real_graph_and_rna_v3_out"
PINNED_RNA_PATH = PINNED_RNA_DIR / "gate2_real_blind_rna_2d_and_msa_v3_nobody.json"
PINNED_RNA_SHA = "d75c69cede42b40cd90f4c0f2a4a9e0bea4922bc9954e4eb1ee55a15eb304dd7"
PINNED_PROT_DIR = CARD5_DIR / "live_gate2_blind_prot_msa_v2_out"
PINNED_PROT_INDEX = PINNED_PROT_DIR / "blind_protein_msa_index_v2.json"
PINNED_PROT_INDEX_SHA = "36a8ba4553313e369c0d8f13514f86c52f36399b85f3efd9e706e04eef80fead"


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


def build_protenix_features_blind(
    tid: str,
    entities: List[Dict[str, Any]],
    prot_pair_path: Path,
    prot_unpair_path: Path,
    rna_a3m_path: Path,
    *,
    use_rna_msa: bool,
    base_feat_m0: Dict[str, torch.Tensor] | None = None,
) -> Tuple[Dict[str, torch.Tensor], Any, torch.Tensor]:
    seed_everything(42, deterministic=True)
    ptx_seqs = []
    for e in entities:
        if e["norm_poly_type"] == "proteinChain":
            ptx_seqs.append({
                "proteinChain": {
                    "sequence": e["canonical_seq"],
                    "count": e["ba1_copies"],
                    "pairedMsaPath": str(prot_pair_path),
                    "unpairedMsaPath": str(prot_unpair_path),
                }
            })
        elif e["norm_poly_type"] == "rnaSequence":
            rd: Dict[str, Any] = {"sequence": e["canonical_seq"], "count": e["ba1_copies"]}
            if use_rna_msa:
                rd["unpairedMsaPath"] = str(rna_a3m_path)
            ptx_seqs.append({"rnaSequence": rd})
        else:
            raise RuntimeError(f"Unexpected poly type: {e['norm_poly_type']}")

    sample_dict = {"name": f"{tid.lower()}_{'m1' if use_rna_msa else 'm0'}", "sequences": ptx_seqs}
    s2f = SampleDictToFeatures(sample_dict, extract_features_for_tfg=False)
    feat_dict, atom_array, _ = s2f.get_feature_dict()
    feat_dict["distogram_rep_atom_mask"] = torch.Tensor(atom_array.distogram_rep_atom_mask).long()

    msa_raw = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=sample_dict["sequences"],
        atom_array=atom_array,
        msa_pair_as_unpair=True,
        use_rna_msa=use_rna_msa,
    )
    msa_t = data_type_transform(dict_to_tensor(msa_raw))

    if base_feat_m0 is None:
        feat_dict.update(dict_to_tensor(msa_raw))
        feat_dict = make_dummy_feature(features_dict=feat_dict, dummy_feats=["template"])
        feat = data_type_transform(feat_or_label_dict=feat_dict)
    else:
        feat = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base_feat_m0.items()}
        for k, v in msa_t.items():
            feat[k] = v

    ca_mask = atom_array.centre_atom_mask.astype(bool)
    tok_is_rna = torch.tensor(np.isin(atom_array.res_name[ca_mask], ["A", "C", "G", "U"]), dtype=torch.bool)
    return feat, atom_array, tok_is_rna


def extract_explicit_rna_c1_restraint_plan(
    feat: Dict[str, torch.Tensor],
    atom_array: Any,
    rna_seq: str,
    rna_copies: int,
    pairs_0based: List[List[Any]],
) -> Dict[str, Any]:
    """Explicit RNA C1' atom-index extraction with strict reverse verification atom->token->(asym,res_idx)."""
    n_atoms = int(len(atom_array))
    a2t = feat["atom_to_token_idx"].cpu().numpy()
    tok_asym = feat["asym_id"].cpu().numpy()
    tok_res = feat["residue_index"].cpu().numpy()
    is_rna_atom = feat["is_rna"].cpu().numpy().astype(bool)

    # Identify all RNA asym chains and verify exact canonical residue count & C1' uniqueness
    rna_c1_by_asym: Dict[int, Dict[int, int]] = {}
    for ai in range(n_atoms):
        if not is_rna_atom[ai]:
            continue
        aname = str(atom_array.atom_name[ai]).strip()
        if aname != "C1'":
            continue
        ti = int(a2t[ai])
        asym = int(tok_asym[ti])
        res_1based = int(tok_res[ti])
        assert int(atom_array.res_id[ai]) == res_1based, f"atom_array.res_id={atom_array.res_id[ai]} != tok_res={res_1based}"
        ridx0 = res_1based - 1  # Protenix residue_index is 1-based (1..L), verified against atom_array.res_id & rna_seq[ridx0]!
        # Reverse verification: res_name matches canonical RNA base at ridx0
        rname = str(atom_array.res_name[ai]).strip()
        assert 0 <= ridx0 < len(rna_seq), f"Out-of-range RNA residue index {ridx0} vs L={len(rna_seq)}"
        assert rname == rna_seq[ridx0], f"RNA base mismatch at {ridx0}: atom={rname} seq={rna_seq[ridx0]}"
        rna_c1_by_asym.setdefault(asym, {})
        assert ridx0 not in rna_c1_by_asym[asym], f"Duplicate C1' at asym={asym} res={ridx0}"
        rna_c1_by_asym[asym][ridx0] = ai

    assert len(rna_c1_by_asym) == rna_copies, f"Expected {rna_copies} RNA chains, found {len(rna_c1_by_asym)}"
    for asym, rmap in rna_c1_by_asym.items():
        assert len(rmap) == len(rna_seq), f"Missing C1' atoms on asym={asym}: {len(rmap)}/{len(rna_seq)}"

    pair_i: List[int] = []
    pair_j: List[int] = []
    weights: List[float] = []
    for asym in sorted(rna_c1_by_asym.keys()):
        rmap = rna_c1_by_asym[asym]
        for i0, j0, w in pairs_0based:
            ai, aj = rmap[int(i0)], rmap[int(j0)]
            assert int(tok_asym[int(a2t[ai])]) == asym and int(tok_asym[int(a2t[aj])]) == asym
            pair_i.append(int(ai))
            pair_j.append(int(aj))
            weights.append(float(w))

    constrained = sorted(set(pair_i) | set(pair_j))
    assert len(constrained) == 2 * len(pair_i), "Non-disjoint C1' restraint atoms!"
    return {
        "n_rna_chains": len(rna_c1_by_asym),
        "rna_asym_ids": sorted(rna_c1_by_asym.keys()),
        "n_pairs_total": len(pair_i),
        "pair_i": pair_i,
        "pair_j": pair_j,
        "weights": weights,
        "constrained_atoms_sorted": constrained,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    f4 = load_verified_mod(PINNED_FEAT_V4_PY, PINNED_FEAT_V4_SHA, "g2_feat_v4")
    a2 = load_verified_mod(PINNED_ADAPTER_V2_PY, PINNED_ADAPTER_V2_SHA, "g2_adapter_v2")
    assert sha256_file(PINNED_MV_PATH) == PINNED_MV_SHA
    assert sha256_file(PINNED_RNA_PATH) == PINNED_RNA_SHA
    assert sha256_file(PINNED_PROT_INDEX) == PINNED_PROT_INDEX_SHA

    mv = json.loads(PINNED_MV_PATH.read_text(encoding="utf-8"))
    rna_idx = json.loads(PINNED_RNA_PATH.read_text(encoding="utf-8"))
    prot_idx = json.loads(PINNED_PROT_INDEX.read_text(encoding="utf-8"))
    rna_by_tid = {t["opaque_target_id"]: t for t in rna_idx["targets"]}

    per_target_results: List[Dict[str, Any]] = []
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        rrec = rna_by_tid[tid]
        puid = prot_idx["opaque_target_to_puid"][tid]
        prec = prot_idx["unique_proteins"][puid]

        prot_pair_p = PINNED_PROT_DIR / prec["files"]["pairing.a3m"]["relpath"]
        prot_unpair_p = PINNED_PROT_DIR / prec["files"]["non_pairing.a3m"]["relpath"]
        rna_a3m_p = PINNED_RNA_DIR / rrec["clean_a3m_relpath"]
        assert sha256_file(prot_pair_p) == prec["files"]["pairing.a3m"]["sha256"]
        assert sha256_file(prot_unpair_p) == prec["files"]["non_pairing.a3m"]["sha256"]
        assert sha256_file(rna_a3m_p) == rrec["nhmmer_accounting"]["clean_a3m_sha256"]

        rna_ent = [e for e in mtgt["entities"] if e["norm_poly_type"] == "rnaSequence"][0]
        r_seq = rna_ent["canonical_seq"]
        r_copies = rna_ent["ba1_copies"]

        feat_m0, atom_arr_m0, tok_is_rna = build_protenix_features_blind(
            tid, mtgt["entities"], prot_pair_p, prot_unpair_p, rna_a3m_p, use_rna_msa=False, base_feat_m0=None,
        )
        feat_m1, _, tok_is_rna_m1 = build_protenix_features_blind(
            tid, mtgt["entities"], prot_pair_p, prot_unpair_p, rna_a3m_p, use_rna_msa=True, base_feat_m0=feat_m0,
        )
        assert torch.equal(tok_is_rna, tok_is_rna_m1)
        assert feat_m0["msa"].shape == feat_m1["msa"].shape, f"[{tid}] MSA shape mismatch: {feat_m0['msa'].shape} vs {feat_m1['msa'].shape}"

        # Extract the exact 11 frozen keys audited by v4 `audit_six_arm_single_switch_tensors`
        def _slice11(fd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            return {k: fd[k].clone() for k in f4.FROZEN_ALL_TENSOR_KEYS}

        b2d = rrec["expected_2d_bundle"]
        s2_pairs = b2d["seq2d_pairs"] if b2d["seq2d_arm_status"] == "2D_ACTIVE_NONEMPTY" else None
        sh_pairs = b2d["shuffled2d_pairs"] if b2d["shuffled2d_arm_status"] == "2D_ACTIVE_NONEMPTY" else None
        arms = {
            "M0_OFF": {"feat": _slice11(feat_m0), "arm_2d_status": "2D_OFF", "pairs": None, "pair_table_sha256": None},
            "M0_Seq2D": {"feat": _slice11(feat_m0), "arm_2d_status": b2d["seq2d_arm_status"], "pairs": s2_pairs, "pair_table_sha256": b2d["seq2d_table_sha256"]},
            "M0_Shuffled2D": {"feat": _slice11(feat_m0), "arm_2d_status": b2d["shuffled2d_arm_status"], "pairs": sh_pairs, "pair_table_sha256": b2d["shuffled2d_table_sha256"]},
            "M1_OFF": {"feat": _slice11(feat_m1), "arm_2d_status": "2D_OFF", "pairs": None, "pair_table_sha256": None},
            "M1_Seq2D": {"feat": _slice11(feat_m1), "arm_2d_status": b2d["seq2d_arm_status"], "pairs": s2_pairs, "pair_table_sha256": b2d["seq2d_table_sha256"]},
            "M1_Shuffled2D": {"feat": _slice11(feat_m1), "arm_2d_status": b2d["shuffled2d_arm_status"], "pairs": sh_pairs, "pair_table_sha256": b2d["shuffled2d_table_sha256"]},
        }
        m1_st = rrec["nhmmer_accounting"]["search_status"]
        six_res = f4.audit_six_arm_single_switch_tensors(
            arms, tok_is_rna, m1_search_status=m1_st, expected_2d_bundle=b2d, expected_rna_seq=r_seq,
        )
        assert six_res["single_switch_verified"] is True

        # Also verify ALL other non-MSA keys (including ref_pos, token_bonds, template dummies) are bit-identical!
        msa_meta_keys = {k for k in feat_m0.keys() if ("msa" in k or "deletion" in k or k == "profile" or "num_alignments" in k)}
        extra_non_msa = sorted(set(feat_m0.keys()) - msa_meta_keys)
        for k in extra_non_msa:
            if torch.is_tensor(feat_m0[k]):
                assert torch.equal(feat_m0[k], feat_m1[k]), f"[{tid}] Extra non-MSA drift on {k}"

        # Explicit RNA C1' restraint plan extraction + DirectX0GuidedDenoiseWrapperV3 production validation
        plan = extract_explicit_rna_c1_restraint_plan(feat_m0, atom_arr_m0, r_seq, r_copies, b2d["seq2d_pairs"])
        # Validate wrapper init with dummy callable for both mu=0.0 and mu=0.1
        _ = f4.DirectX0GuidedDenoiseWrapperV3(a2, lambda **kw: kw["x_noisy"], plan, mu=0.0)
        _ = f4.DirectX0GuidedDenoiseWrapperV3(a2, lambda **kw: kw["x_noisy"], plan, mu=0.1)

        per_target_results.append({
            "opaque_target_id": tid,
            "puid": puid,
            "n_tokens": int(len(tok_is_rna)),
            "n_atoms": int(len(atom_arr_m0)),
            "n_rna_tokens": int(tok_is_rna.sum().item()),
            "msa_shape": list(feat_m0["msa"].shape),
            "n_extra_non_msa_keys_bit_identical": len(extra_non_msa),
            "six_arm_audit": six_res,
            "c1_restraint_plan": plan,
            "adapter_v3_init_verified": True,
        })
        print(
            f"  [{tid}] tok={len(tok_is_rna):3d} atoms={len(atom_arr_m0):5d} msa={list(feat_m0['msa'].shape)} "
            f"m1={six_res['m1_perturbation_status']} prof_diff={six_res['m1_rna_profile_max_abs_diff']} "
            f"c1_pairs={plan['n_pairs_total']} seq2d={b2d['seq2d_arm_status']} shuf2d={b2d['shuffled2d_arm_status']}",
            flush=True,
        )

    out_obj = {
        "schema": "phase5_card5_gate2_real_protenix_6arm_tensor_audit_v3",
        "contains_source_pdb_ids_or_dates": False,
        "pinned_inputs": {
            "blind_model_view_sha256": PINNED_MV_SHA,
            "blind_rna_2d_msa_sha256": PINNED_RNA_SHA,
            "blind_prot_msa_index_sha256": PINNED_PROT_INDEX_SHA,
            "gate2_feat_v4_sha256": PINNED_FEAT_V4_SHA,
            "gate2_adapter_v2_sha256": PINNED_ADAPTER_V2_SHA,
        },
        "n_targets_audited": len(per_target_results),
        "all_12_single_switch_verified": all(r["six_arm_audit"]["single_switch_verified"] for r in per_target_results),
        "targets": per_target_results,
    }
    out_p = out_dir / "gate2_real_protenix_6arm_tensor_audit_v3_nobody.json"
    sha_out = f4.write_json_atomic_verified(out_p, out_obj)
    print(f"GATE2_REAL_PROTENIX_6ARM_AUDIT_V3_OK sha256={sha_out}")


if __name__ == "__main__":
    main()
