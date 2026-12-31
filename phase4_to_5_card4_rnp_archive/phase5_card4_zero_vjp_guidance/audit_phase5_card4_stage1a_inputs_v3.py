#!/usr/bin/env python3
"""Phase 5 Card #4 Stage-1 Sub-Stage 1A-Inputs:
Isolated 12-File Public Blind Input Verification & Offline Protenix Feature Rebuild Audit
(9ZIF OFF vs ON_U + 9N9C; ZERO GPU, ZERO weights, ZERO refs_asm1, ZERO trunk cache, ZERO DB search).

Governing Documents:
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md (a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md (185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7)
- PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md (2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473)

Strict Boundaries (Codex #1 §172.5):
- Enforces UID/GID 65534 (nobody), CUDA_VISIBLE_DEVICES=='', HF_HUB_OFFLINE=='1', and hard network block BEFORE importing torch/protenix.
- Layer 1 verifies ALL 12 closed-whitelist files (exact paths, resolved symlink targets for CCD, regular file, mode 0o644, uid/gid 0:0, exact sizes summing to 556,055,761 B, full 64-char SHA-256) BEFORE any Layer 2 parsing or deserialization.
- Stops immediately on any mismatch or unlisted path; ZERO arbitrary manifest dereferencing; ZERO raw sequence text or non-target records emitted.
- Reports Layer 1 (file byte parity), Layer 2 (offline feature rebuild & 9ZIF OFF vs ON_U diff), and Layer 3 (MSA draw-sampling diagnostics) strictly separately; NEVER claims trunk verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import stat
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

# === PRE-IMPORT HARD GUARDS ===
if not __debug__:
    raise RuntimeError("STAGE1A_INPUTS_ASSERTION_FAILED: Running with python -O is forbidden")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"STAGE1A_INPUTS_ASSERTION_FAILED: Must run as 65534:65534, got {os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("STAGE1A_INPUTS_ASSERTION_FAILED: CUDA_VISIBLE_DEVICES must be empty string ''")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE1A_INPUTS")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_STAGE1A_INPUTS")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C4_DIR = ROOT / "RFM_rnp_exec" / "phase5_card4_zero_vjp_guidance"
PROTENIX_ROOT = ROOT / "Protenix"
CCD_ALIAS_ROOT = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab" / "protenix_ccd_root"

STAGE1_PRELOCK_V1_SHA = "a7c9d5c0f269c897b236e49a22e1ea90fc45e25b2aabf549d29802544c060bc2"
STAGE1_ADDENDUM_V11_SHA = "185a50462eb88109404765caebd653c6e15fee06e054610e0bf6de6af41cd7b7"
STAGE1_ERRATA_V12_SHA = "2d07f51734bb636323814c0e7a4723b3fd2c359f84fa9bd58921443501546473"

# Closed 12-file public metadata whitelist (Addendum v1.1 §4, total 556,055,761 B)
WHITELIST_12: List[Dict[str, Any]] = [
    {
        "id": "01_blind_manifest",
        "path": ROOT / "RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json",
        "alias_path": None,
        "size": 18636, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "1b53fb469bd88d72f01243857a98ccd2ba63ddc2ecd61a4a20937ee2b8a4f4ac",
        "read_layer": "byte_verify_plus_9ZIF_9N9C_metadata_only",
    },
    {
        "id": "02_9n9c_prot_unpaired_a3m",
        "path": ROOT / "RFM_rnp_exec/day0_gate_20261227/track_0a_msa/colabfold_env_20261227/9n9c_6fdc57ce/non_pairing.a3m",
        "alias_path": None,
        "size": 528450, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "fba454ed9de89fad6e1c79b8b9c25da5f855948ceb793a704054d2f467f464c5",
        "read_layer": "byte_verify_plus_offline_featurize",
    },
    {
        "id": "03_9n9c_prot_paired_a3m",
        "path": ROOT / "RFM_rnp_exec/day0_gate_20261227/track_0a_msa/colabfold_env_20261227/9n9c_6fdc57ce/pairing.a3m",
        "alias_path": None,
        "size": 373, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "9ae5c5ce41d37c7465d4ee1cd2d0dcf70166b8cd160f7696ab975ef170da23c7",
        "read_layer": "byte_verify_plus_offline_featurize",
    },
    {
        "id": "04_9zif_prot_unpaired_a3m",
        "path": ROOT / "RFM_rnp_exec/day0_gate_20261227/track_0a_msa/colabfold_env_20261227/9zif_26cfeb4e/non_pairing.a3m",
        "alias_path": None,
        "size": 1519208, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "a2241a607f6d57921fdb36a46ebcc44f4591182cf50377bd74af3382d10a454d",
        "read_layer": "byte_verify_plus_offline_featurize",
    },
    {
        "id": "05_9zif_prot_paired_a3m",
        "path": ROOT / "RFM_rnp_exec/day0_gate_20261227/track_0a_msa/colabfold_env_20261227/9zif_26cfeb4e/pairing.a3m",
        "alias_path": None,
        "size": 124, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "dae3bd9ea0465b0598d49bdb0c8ad1b4e3f347f846c8bff170ff36e6c499da23",
        "read_layer": "byte_verify_plus_offline_featurize",
    },
    {
        "id": "06_9zif_rna_rfam_unpaired_a3m",
        "path": ROOT / "RFM_rnp_exec/phase4_pan_rnp_audit/cond4c_rna_msa/9zif_rna_rfam_unpaired.a3m",
        "alias_path": None,
        "size": 278521, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "7c7fd2f5dc2356e1eb231883cef1626021e6c50e4bfbf31f3b32192c6cd25a3f",
        "read_layer": "byte_verify_plus_offline_featurize",
    },
    {
        "id": "07_ccd_components_cif",
        "path": ROOT / "3078-linziqian/datas/af3-dev/release_data/components.v20240608.cif",
        "alias_path": CCD_ALIAS_ROOT / "common" / "components.cif",
        "size": 427767290, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "7240b17369ccfbbcc86e2d02dc8c9db59f46c32e0420f58889c6c121c60bfef0",
        "read_layer": "offline_dictionary_dependency",
    },
    {
        "id": "08_ccd_components_rdkit_pkl",
        "path": ROOT / "3078-linziqian/datas/af3-dev/release_data/components.v20240608.cif.rdkit_mol.pkl",
        "alias_path": CCD_ALIAS_ROOT / "common" / "components.cif.rdkit_mol.pkl",
        "size": 125903802, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "2d6caced2d26c62015115a1d0a50f4106755a300e0c2a2d2b5c101c9038dcbcd",
        "read_layer": "offline_dictionary_dependency_verified_before_unpickle",
    },
    {
        "id": "09_protenix_configs_base",
        "path": PROTENIX_ROOT / "configs/configs_base.py",
        "alias_path": None,
        "size": 15851, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "36c298136de4c72229aa00a13bd31552dd6995ba4a69d8e11c5372410101e566",
        "read_layer": "config_provenance_only",
    },
    {
        "id": "10_protenix_configs_data",
        "path": PROTENIX_ROOT / "configs/configs_data.py",
        "alias_path": None,
        "size": 11514, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "6726361b80bcf74286a9c3b7937b2d889ded241d4a2f39ff893fb6abe9889806",
        "read_layer": "config_provenance_only",
    },
    {
        "id": "11_protenix_configs_inference",
        "path": PROTENIX_ROOT / "configs/configs_inference.py",
        "alias_path": None,
        "size": 1420, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "0a1b8f79f6b770af74d3e27f3b60b21f05848aa3477bc33ca9b16abcd7755bab",
        "read_layer": "config_provenance_only",
    },
    {
        "id": "12_protenix_configs_model_type",
        "path": PROTENIX_ROOT / "configs/configs_model_type.py",
        "alias_path": None,
        "size": 10572, "mode": "0o644", "uid": 0, "gid": 0,
        "sha256": "b3d3c3ca64e8030e6469143831dd246d26a73c687a998ec3beb5faf98f1fe377",
        "read_layer": "config_provenance_only",
    },
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"STAGE1A_INPUTS_ASSERTION_FAILED: {msg}")


def _sha256_file_stream(path: Path) -> Tuple[str, int, os.stat_result]:
    st_l = os.lstat(path)
    _require(stat.S_ISREG(st_l.st_mode), f"Not a regular file: {path}")
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    h = hashlib.sha256()
    total = 0
    try:
        st_f = os.fstat(fd)
        _require((st_l.st_dev, st_l.st_ino) == (st_f.st_dev, st_f.st_ino), f"Path race on {path}")
        while True:
            b = os.read(fd, 1 << 22)
            if not b:
                break
            h.update(b)
            total += len(b)
        st_after = os.fstat(fd)
        _require(st_f.st_mtime_ns == st_after.st_mtime_ns and st_f.st_size == st_after.st_size, f"Mid-read mutation on {path}")
    finally:
        os.close(fd)
    return h.hexdigest(), total, st_f


def verify_layer1_12files() -> Tuple[Dict[str, Any], bytes]:
    """Verify all 12 whitelisted files BEFORE any Layer-2 import/deserialization."""
    results = []
    total_bytes = 0
    manifest_raw: bytes = b""
    for spec in WHITELIST_12:
        target_p: Path = spec["path"]
        alias_p = spec["alias_path"]
        if alias_p is not None:
            _require(alias_p.is_symlink(), f"Expected symlink alias at {alias_p}")
            resolved = alias_p.resolve()
            _require(resolved == target_p.resolve(), f"Symlink {alias_p} resolved to {resolved} != {target_p}")
        got_sha, got_size, st_f = _sha256_file_stream(target_p)
        got_mode = oct(stat.S_IMODE(st_f.st_mode))
        _require(got_size == spec["size"], f"{spec['id']} size {got_size} != {spec['size']}")
        _require(got_sha == spec["sha256"], f"{spec['id']} sha {got_sha} != {spec['sha256']}")
        _require(got_mode == spec["mode"] and st_f.st_uid == spec["uid"] and st_f.st_gid == spec["gid"], f"{spec['id']} perm/owner mismatch")
        total_bytes += got_size
        if spec["id"] == "01_blind_manifest":
            manifest_raw = target_p.read_bytes()
            _require(hashlib.sha256(manifest_raw).hexdigest() == spec["sha256"], "Manifest re-read SHA mismatch")
        results.append({
            "id": spec["id"],
            "real_path": str(target_p.resolve()),
            "alias_path": str(alias_p) if alias_p is not None else None,
            "mode": got_mode, "uid": int(st_f.st_uid), "gid": int(st_f.st_gid),
            "size_bytes": got_size, "sha256": got_sha, "read_layer": spec["read_layer"],
            "verified": True,
        })
    _require(len(results) == 12 and total_bytes == 556055761, f"Total bytes {total_bytes} != 556055761")
    return {
        "n_whitelisted_files_verified": 12,
        "total_bytes_verified": total_bytes,
        "all_12_pass": True,
        "files": results,
    }, manifest_raw


def _tensor_sha256(t: Any) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _feat_dict_sha256(feat: Dict[str, Any], torch_mod: Any) -> str:
    h = hashlib.sha256()
    for k in sorted(feat.keys()):
        v = feat[k]
        if torch_mod.is_tensor(v):
            h.update(k.encode())
            h.update(str(tuple(v.shape)).encode())
            h.update(str(v.dtype).encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _count_a3m_stats(a3m_path: Path, expected_query_sha: str) -> Dict[str, Any]:
    """Count A3M rows and verify row-0 query digest matches expected_query_sha WITHOUT outputting raw sequence text."""
    seqs: List[str] = []
    cur: List[str] = []
    with a3m_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if cur:
                    seqs.append("".join(cur))
                    cur = []
            else:
                cur.append(s)
        if cur:
            seqs.append("".join(cur))
    _require(len(seqs) >= 1, f"Empty A3M: {a3m_path}")
    # Strip lowercase insertions from row 0 (query)
    q_clean = "".join(ch for ch in seqs[0] if not ch.islower()).replace("T", "U") if "rna" in a3m_path.name.lower() else "".join(ch for ch in seqs[0] if not ch.islower())
    q_raw = "".join(ch for ch in seqs[0] if not ch.islower())
    q_sha_exact = hashlib.sha256(q_raw.encode("utf-8")).hexdigest()
    q_sha_rna_u = hashlib.sha256(q_clean.encode("utf-8")).hexdigest()
    q_match = (q_sha_exact == expected_query_sha) or (q_sha_rna_u == expected_query_sha)
    non_row0 = seqs[1:]
    distinct_non_row0 = sum(1 for r in non_row0 if r != seqs[0])
    return {
        "total_a3m_rows": len(seqs),
        "non_row0_rows": len(non_row0),
        "distinct_from_row0_rows": distinct_non_row0,
        "row0_query_len": len(q_raw),
        "row0_query_sha_matches_manifest": q_match,
    }


def run_layer2_and_layer3_offline_featurize(manifest_raw: bytes) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    # Point PROTENIX_ROOT_DIR to verified CCD alias root ONLY after Layer 1 passed!
    os.environ["PROTENIX_ROOT_DIR"] = str(CCD_ALIAS_ROOT)
    if str(PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(PROTENIX_ROOT))

    import logging
    logging.getLogger().setLevel(logging.ERROR)
    import numpy as np
    import scipy
    import torch
    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
    from protenix.data.utils import data_type_transform, make_dummy_feature
    from protenix.utils.seed import seed_everything
    from protenix.utils.torch_utils import dict_to_tensor

    # Extract ONLY 9N9C and 9ZIF from verified manifest bytes; verify embedded MSA paths match exact whitelist #2-#5!
    bm = json.loads(manifest_raw.decode("utf-8"))
    targets_raw = bm.get("targets", bm)
    recs: Dict[str, Dict[str, Any]] = {}
    for rec in (targets_raw.values() if isinstance(targets_raw, dict) else targets_raw):
        if isinstance(rec, dict) and rec.get("pdb", "").upper() in ("9N9C", "9ZIF"):
            recs[rec["pdb"].upper()] = rec
    _require(set(recs.keys()) == {"9N9C", "9ZIF"}, f"Expected 9N9C & 9ZIF in manifest, got {sorted(recs.keys())}")

    allowed_paths = {str(s["path"].resolve()) for s in WHITELIST_12}
    rna_a3m_9zif = WHITELIST_12[5]["path"]

    def _check_rec_paths_strict(rec: Dict[str, Any]) -> None:
        for ent in rec["sequences"]:
            for k in ("unpairedMsaPath", "pairedMsaPath"):
                if ent.get(k):
                    rp = str(Path(ent[k]).resolve())
                    _require(rp in allowed_paths, f"Unlisted manifest path blocked: {rp}")

    _check_rec_paths_strict(recs["9N9C"])
    _check_rec_paths_strict(recs["9ZIF"])

    def _build_offline_feat(rec: Dict[str, Any], rna_unpaired_a3m: Path | None) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
        seed_everything(42, deterministic=True)
        seqs = []
        a3m_checks = []
        for ent in rec["sequences"]:
            if ent["entity_type"] == "proteinChain":
                up = Path(ent["unpairedMsaPath"])
                pp = Path(ent["pairedMsaPath"])
                a3m_checks.append({"entity_type": "proteinChain", "length": int(ent["length"]), "count": int(ent["count"]), "unpaired_stats": _count_a3m_stats(up, ent["seq_sha256"]), "paired_stats": _count_a3m_stats(pp, ent["seq_sha256"])})
                seqs.append({"proteinChain": {"sequence": ent["sequence"], "count": ent["count"], "unpairedMsaPath": str(up), "pairedMsaPath": str(pp)}})
            else:
                d_rna: Dict[str, Any] = {"sequence": ent["sequence"], "count": ent["count"]}
                if rna_unpaired_a3m is not None:
                    d_rna["unpairedMsaPath"] = str(rna_unpaired_a3m)
                    a3m_checks.append({"entity_type": "rnaSequence", "length": int(ent["length"]), "count": int(ent["count"]), "rna_unpaired_stats": _count_a3m_stats(rna_unpaired_a3m, ent["seq_sha256"])})
                else:
                    a3m_checks.append({"entity_type": "rnaSequence", "length": int(ent["length"]), "count": int(ent["count"]), "rna_unpaired_stats": "single_seq_only"})
                seqs.append({"rnaSequence": d_rna})

        sample_dict = {"name": f"{rec['query_name']}_{'ON' if rna_unpaired_a3m else 'OFF'}", "sequences": seqs}
        s2f = SampleDictToFeatures(sample_dict, extract_features_for_tfg=False)
        feat_dict, atom_array, _ = s2f.get_feature_dict()
        feat_dict["distogram_rep_atom_mask"] = torch.Tensor(atom_array.distogram_rep_atom_mask).long()
        msa_feat = InferenceMSAFeaturizer.make_msa_feature(
            bioassembly=sample_dict["sequences"], atom_array=atom_array,
            msa_pair_as_unpair=True, use_rna_msa=(rna_unpaired_a3m is not None),
        )
        feat_dict.update(dict_to_tensor(msa_feat))
        feat_dict = make_dummy_feature(features_dict=feat_dict, dummy_feats=["template"])
        feat = data_type_transform(feat_or_label_dict=feat_dict)
        meta = {
            "pdb": rec["pdb"],
            "n_entities": len(rec["sequences"]),
            "expanded_chain_count": int(rec["expanded_chain_count"]),
            "entity_lengths_and_counts": [{"entity_type": e["entity_type"], "length": int(e["length"]), "count": int(e["count"])} for e in rec["sequences"]],
            "a3m_query_alignment_checks": a3m_checks,
            "n_tokens": int(feat["token_index"].shape[0]),
            "n_atoms": int(feat["atom_to_token_idx"].shape[0]),
            "msa_shape": list(feat["msa"].shape),
            "prot_unpaired_num_alignments": int(msa_feat["prot_unpaired_num_alignments"]),
            "prot_paired_num_alignments": int(msa_feat["prot_paired_num_alignments"]),
            "rna_unpaired_num_alignments": int(msa_feat["rna_unpaired_num_alignments"]),
            "msa_tensor_sha256": _tensor_sha256(feat["msa"]),
            "unified_feature_sha256": _feat_dict_sha256(feat, torch),
        }
        return feat, meta

    feat_9n9c, meta_9n9c = _build_offline_feat(recs["9N9C"], rna_unpaired_a3m=None)
    feat_9zif_off, meta_9zif_off = _build_offline_feat(recs["9ZIF"], rna_unpaired_a3m=None)
    feat_9zif_on, meta_9zif_on = _build_offline_feat(recs["9ZIF"], rna_unpaired_a3m=rna_a3m_9zif)

    # Verify exact token & atom counts (9N9C: 730+93=823; 9ZIF: 417+116=533)
    _require(meta_9n9c["n_tokens"] == 823 and meta_9zif_off["n_tokens"] == 533 and meta_9zif_on["n_tokens"] == 533, "Token count mismatch")
    _require(meta_9zif_off["n_atoms"] == meta_9zif_on["n_atoms"], "9ZIF OFF vs ON atom count mismatch")

    # Compare 9ZIF OFF vs ON_U non-MSA tensors, protein columns, and RNA effective feature diffs!
    msa_key_set = {
        "msa", "has_deletion", "deletion_value", "deletion_mean", "profile", "deletion_matrix", "msa_mask",
        "prot_pair_num_alignments", "prot_paired_num_alignments", "prot_unpair_num_alignments", "prot_unpaired_num_alignments",
        "rna_pair_num_alignments", "rna_unpair_num_alignments", "rna_unpaired_num_alignments",
    }
    non_msa_identical = []
    non_msa_diff = []
    for k in sorted(set(feat_9zif_off.keys()) & set(feat_9zif_on.keys())):
        if k in msa_key_set:
            continue
        vo, vn = feat_9zif_off[k], feat_9zif_on[k]
        if torch.is_tensor(vo) and torch.is_tensor(vn):
            eq = (vo.shape == vn.shape and vo.dtype == vn.dtype and vo.detach().cpu().contiguous().numpy().tobytes() == vn.detach().cpu().contiguous().numpy().tobytes())
            if eq:
                non_msa_identical.append(k)
            else:
                non_msa_diff.append(k)

    # Identify protein vs RNA token columns on 9ZIF from atom_to_token_idx & is_rna/is_protein
    n_tok_z = 533
    rna_tok = torch.zeros(n_tok_z, dtype=torch.bool)
    prot_tok = torch.zeros(n_tok_z, dtype=torch.bool)
    rna_tok[feat_9zif_off["atom_to_token_idx"][feat_9zif_off["is_rna"].bool()]] = True
    prot_tok[feat_9zif_off["atom_to_token_idx"][feat_9zif_off["is_protein"].bool()]] = True
    _require(int(rna_tok.sum().item()) == 417 and int(prot_tok.sum().item()) == 116 and not (rna_tok & prot_tok).any().item(), "9ZIF token mask mismatch")

    prot_prof_diff = float((feat_9zif_on["profile"][prot_tok] - feat_9zif_off["profile"][prot_tok]).abs().max().item())
    prot_delm_diff = float((feat_9zif_on["deletion_mean"][prot_tok] - feat_9zif_off["deletion_mean"][prot_tok]).abs().max().item())
    rna_prof_diff = float((feat_9zif_on["profile"][rna_tok] - feat_9zif_off["profile"][rna_tok]).abs().max().item())
    rna_delm_diff = float((feat_9zif_on["deletion_mean"][rna_tok] - feat_9zif_off["deletion_mean"][rna_tok]).abs().max().item())
    min_rows = min(int(feat_9zif_off["msa"].shape[0]), int(feat_9zif_on["msa"].shape[0]))
    prot_msa_shared_eq = bool(torch.equal(feat_9zif_off["msa"][:min_rows, prot_tok], feat_9zif_on["msa"][:min_rows, prot_tok]))
    rna_row0_eq = bool(torch.equal(feat_9zif_off["msa"][0, rna_tok], feat_9zif_on["msa"][0, rna_tok]))
    # Layer-2 RNA row composition check (accounting for msa_featurizer.py:343-346 row-0 query-repeat fill on all-gap RNA rows)
    from configs.configs_data import data_configs
    from protenix.data.msa.msa_utils import MSA_GAP_IDX
    from protenix.model.utils import sample_msa_feature_dict_random_without_replacement

    off_q0 = feat_9zif_off["msa"][0:1, rna_tok]
    off_non_row0_all_equal_q0 = bool((feat_9zif_off["msa"][1:, rna_tok] == off_q0).all().item())
    off_non_row0_all_gap = int((feat_9zif_off["msa"][1:, rna_tok] == MSA_GAP_IDX).all(dim=1).sum().item())
    off_non_row0_distinct_q0 = int(((feat_9zif_off["msa"][1:, rna_tok] != off_q0).any(dim=1)).sum().item())

    on_q0 = feat_9zif_on["msa"][0:1, rna_tok]
    on_non_row0_all_gap = int((feat_9zif_on["msa"][1:, rna_tok] == MSA_GAP_IDX).all(dim=1).sum().item())
    on_non_row0_q0_repeat = int((feat_9zif_on["msa"][1:, rna_tok] == on_q0).all(dim=1).sum().item())
    on_non_row0_distinct_q0 = int(((feat_9zif_on["msa"][1:, rna_tok] != on_q0).any(dim=1) & (~(feat_9zif_on["msa"][1:, rna_tok] == MSA_GAP_IDX).all(dim=1))).sum().item())

    _require(prot_prof_diff == 0.0 and prot_delm_diff == 0.0 and prot_msa_shared_eq and rna_row0_eq, "9ZIF protein-side invariance or row0 query failed")
    _require(off_non_row0_all_equal_q0 and off_non_row0_all_gap == 0 and off_non_row0_distinct_q0 == 0, "9ZIF OFF RNA padding baseline mismatch")
    _require(rna_prof_diff > 0.5 and on_non_row0_distinct_q0 == 508 and on_non_row0_all_gap == 0, f"9ZIF RNA effective feature diff mismatch: prof={rna_prof_diff}, distinct={on_non_row0_distinct_q0}")

    # Layer 3: Real Protenix inference MSA draw-sampling diagnostic (sample_msa_feature_dict_random_without_replacement)
    # Uses exact whitelisted configs_data.py settings: test_cutoff=16384, test_lowerb=1, strategy="random" (N_cycle=10).
    # NOTE: Protenix draws k ~ Uniform{lower_bound, ..., n_rows} and randperm(n_rows)[:k][:cutoff] on EVERY cycle even when n_rows <= test_cutoff!
    msa_cfg_data = data_configs["msa"]
    test_cutoff = int(msa_cfg_data["sample_cutoff"]["test"])
    test_lowerb = int(msa_cfg_data["min_size"]["test"])
    _require(test_cutoff == 16384 and test_lowerb == 1, f"Unexpected configs_data MSA sampling defaults: cutoff={test_cutoff}, lowerb={test_lowerb}")

    def _sampling_diag(feat_d: Dict[str, torch.Tensor], rna_col_mask: torch.Tensor, label: str, n_cycles: int = 10, diag_seed: int = 20261227) -> Dict[str, Any]:
        n_rows = int(feat_d["msa"].shape[0])
        full_rna = feat_d["msa"][:, rna_col_mask]
        q0 = full_rna[0:1]
        full_is_all_gap = (full_rna[1:] == MSA_GAP_IDX).all(dim=1)
        full_is_q_repeat = (full_rna[1:] == q0).all(dim=1)
        full_is_distinct = (~full_is_all_gap) & (~full_is_q_repeat)

        # Exercise REAL protenix.model.utils.sample_msa_feature_dict_random_without_replacement across 10 cycles on CPU
        torch.manual_seed(diag_seed)
        dim_dict = {"msa": -2, "has_deletion": -2, "deletion_value": -2}
        per_cycle: List[Dict[str, Any]] = []
        distinct_counts: List[int] = []
        for cyc in range(n_cycles):
            sampled = sample_msa_feature_dict_random_without_replacement(
                feat_dict=feat_d,
                dim_dict=dim_dict,
                cutoff=test_cutoff,
                lower_bound=test_lowerb,
                strategy="random",
            )
            s_msa_rna = sampled["msa"][:, rna_col_mask]
            k_samp = int(s_msa_rna.shape[0])
            s_all_gap = (s_msa_rna == MSA_GAP_IDX).all(dim=1)
            s_q_equiv = (s_msa_rna == q0).all(dim=1)
            s_distinct = (~s_all_gap) & (~s_q_equiv)
            n_dist = int(s_distinct.sum().item())
            n_qeq = int(s_q_equiv.sum().item())
            n_gap = int(s_all_gap.sum().item())
            distinct_counts.append(n_dist)
            per_cycle.append({
                "cycle": cyc,
                "k_sampled_rows": k_samp,
                "sampled_distinct_from_query_rna_rows": n_dist,
                "sampled_query_or_repeat_rna_rows": n_qeq,
                "sampled_all_gap_rna_rows": n_gap,
                "sampled_msa_sha256": hashlib.sha256(sampled["msa"].detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
            })

        return {
            "label": label,
            "n_msa_rows_total": n_rows,
            "configs_data_test_cutoff": test_cutoff,
            "configs_data_test_lower_bound": test_lowerb,
            "configs_data_strategy": "random",
            "upper_cutoff_truncation_triggered": bool(n_rows > test_cutoff),
            "random_rowcount_subsampling_always_active_per_cycle": True,
            "protenix_rna_allgap_fill_rule": "msa_featurizer.py:343-346 fills all-gap non-protein rows with row0 query copy (NOT MSA_GAP_IDX=31)",
            "pre_sampling_full_matrix_non_row0": {
                "distinct_from_query_rna_rows": int(full_is_distinct.sum().item()),
                "query_repeat_filled_rna_rows": int(full_is_q_repeat.sum().item()),
                "all_gap_rna_rows": int(full_is_all_gap.sum().item()),
            },
            "post_sampling_10cycle_real_protenix_sampler_cpu_seed_20261227": {
                "diag_cpu_seed": diag_seed,
                "n_cycles": n_cycles,
                "min_distinct_from_query_rna_rows": int(min(distinct_counts)),
                "max_distinct_from_query_rna_rows": int(max(distinct_counts)),
                "total_distinct_from_query_rna_rows_across_10cycles": int(sum(distinct_counts)),
                "cycles_with_nonzero_distinct_rna_rows": int(sum(1 for c in distinct_counts if c > 0)),
                "per_cycle": per_cycle,
            },
        }

    n_tok_9n9c = 823
    rna_tok_9n9c = torch.zeros(n_tok_9n9c, dtype=torch.bool)
    rna_tok_9n9c[feat_9n9c["atom_to_token_idx"][feat_9n9c["is_rna"].bool()]] = True
    _require(int(rna_tok_9n9c.sum().item()) == 93, "9N9C RNA token count mismatch")

    layer2 = {
        "9N9C_single_seq_rna": meta_9n9c,
        "9ZIF_OFF_single_seq_rna": meta_9zif_off,
        "9ZIF_ON_U_rfam_rna_msa": meta_9zif_on,
        "9ZIF_OFF_vs_ON_U_comparison": {
            "n_non_msa_tensors_bit_identical": len(non_msa_identical),
            "non_msa_tensors_differing": non_msa_diff,
            "non_msa_diff_note": "In production single-switch cloning (Phase 4C pattern), non-MSA tensors including ref_pos are cloned directly from OFF so only MSA keys change.",
            "prot_profile_max_abs_diff": prot_prof_diff,
            "prot_deletion_mean_max_abs_diff": prot_delm_diff,
            "prot_msa_shared_rows_exact_equal": prot_msa_shared_eq,
            "rna_row0_query_exact_equal": rna_row0_eq,
            "rna_profile_max_abs_diff_fresh": rna_prof_diff,
            "rna_deletion_mean_max_abs_diff_fresh": rna_delm_diff,
            "off_non_row0_all_equal_to_row0_query_fill": off_non_row0_all_equal_q0,
            "off_non_row0_all_gap_rna_rows": off_non_row0_all_gap,
            "off_non_row0_distinct_from_query_rna_rows": off_non_row0_distinct_q0,
            "on_non_row0_distinct_from_query_rna_rows": on_non_row0_distinct_q0,
            "on_non_row0_query_repeat_filled_rna_rows": on_non_row0_q0_repeat,
            "on_non_row0_all_gap_rna_rows": on_non_row0_all_gap,
            "historical_anchor_note": "Freshly rebuilt from verified whitelisted files; historical Phase 4C anchor (0.998035 / 0) is NOT used as proof.",
        },
        "trunk_verified": False,
    }
    d_9n9c = _sampling_diag(feat_9n9c, rna_tok_9n9c, "9N9C")
    d_9z_off = _sampling_diag(feat_9zif_off, rna_tok, "9ZIF_OFF")
    d_9z_on = _sampling_diag(feat_9zif_on, rna_tok, "9ZIF_ON_U")
    _require(d_9n9c["pre_sampling_full_matrix_non_row0"]["distinct_from_query_rna_rows"] == 0, "9N9C pre-sampling distinct RNA != 0")
    _require(d_9z_off["pre_sampling_full_matrix_non_row0"]["distinct_from_query_rna_rows"] == 0, "9ZIF_OFF pre-sampling distinct RNA != 0")
    _require(d_9z_on["pre_sampling_full_matrix_non_row0"]["distinct_from_query_rna_rows"] == 508, "9ZIF_ON pre-sampling distinct RNA != 508")
    _require(d_9n9c["post_sampling_10cycle_real_protenix_sampler_cpu_seed_20261227"]["total_distinct_from_query_rna_rows_across_10cycles"] == 0, "9N9C post-sampling distinct != 0")
    _require(d_9z_off["post_sampling_10cycle_real_protenix_sampler_cpu_seed_20261227"]["total_distinct_from_query_rna_rows_across_10cycles"] == 0, "9ZIF_OFF post-sampling distinct != 0")
    _require(d_9z_on["post_sampling_10cycle_real_protenix_sampler_cpu_seed_20261227"]["total_distinct_from_query_rna_rows_across_10cycles"] > 0, "9ZIF_ON post-sampling distinct == 0")
    layer3 = {
        "9N9C_msa_sampling_diag": d_9n9c,
        "9ZIF_OFF_msa_sampling_diag": d_9z_off,
        "9ZIF_ON_U_msa_sampling_diag": d_9z_on,
        "profile_and_deletion_mean_note": "profile and deletion_mean enter InputFeatureEmbedder un-subsampled across all 509 Rfam RNA rows on 9ZIF_ON_U.",
        "scope_note": "Exercises REAL protenix.model.utils.sample_msa_feature_dict_random_without_replacement on CPU features under deterministic seed 20261227 (test_cutoff=16384, test_lowerb=1, strategy='random'); neural trunk forward pass on H800 is NOT executed or verified here.",
    }

    # Capture imported local Protenix modules + library versions
    ptx_dir = PROTENIX_ROOT.resolve()
    deps = {}
    for mname in sorted(sys.modules.keys()):
        mod = sys.modules.get(mname)
        mf = getattr(mod, "__file__", None)
        if not mf:
            continue
        p = Path(mf).resolve()
        if (p == ptx_dir or ptx_dir in p.parents) and p.is_file():
            deps[mname] = {"path": str(p), "size_bytes": int(p.stat().st_size), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

    env_meta = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "n_imported_local_protenix_modules": len(deps),
        "imported_local_protenix_modules": deps,
    }
    return layer2, layer3, env_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5 Card #4 Stage-1 Sub-Stage 1A-Inputs (12-File Offline Public Input Audit)")
    ap.add_argument("--out_json", type=str, required=True, help="Output deterministic JSON path")
    args = ap.parse_args()

    # Verify governing pre-lock documents
    p1_sha = hashlib.sha256((C4_DIR / "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_v1.md").read_bytes()).hexdigest()
    a11_sha = hashlib.sha256((C4_DIR / "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ADDENDUM_v1.1.md").read_bytes()).hexdigest()
    e12_sha = hashlib.sha256((C4_DIR / "PHASE5_CARD4_STAGE1_MINIMAL_B_PRELOCK_ERRATA_v1.2.md").read_bytes()).hexdigest()
    _require(p1_sha == STAGE1_PRELOCK_V1_SHA and a11_sha == STAGE1_ADDENDUM_V11_SHA and e12_sha == STAGE1_ERRATA_V12_SHA, "Governing SHA mismatch")

    net_blocked = False
    try:
        socket.create_connection(("127.0.0.1", 80), timeout=0.1)
    except RuntimeError as exc:
        net_blocked = "NETWORK_HARD_BLOCKED_IN_STAGE1A_INPUTS" in str(exc)
    _require(net_blocked, "Network block self-check failed")

    # Layer 1 MUST pass 12/12 BEFORE Layer 2 imports/deserialization!
    layer1, manifest_raw = verify_layer1_12files()
    layer2, layer3, env_meta = run_layer2_and_layer3_offline_featurize(manifest_raw)

    report = {
        "schema": "phase5_card4_stage1a_inputs_audit_v3",
        "governing_documents": {
            "stage1_prelock_v1_sha256": p1_sha,
            "stage1_addendum_v1_1_sha256": a11_sha,
            "stage1_errata_v1_2_sha256": e12_sha,
            "precedence": "errata_v1.2 > addendum_v1.1 > prelock_v1",
        },
        "execution_context": {
            "script_path": str(Path(__file__).resolve()),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "uid": os.getuid(), "gid": os.getgid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
            "network_hard_blocked_before_import": net_blocked,
            "gpu_used": False,
            "weights_or_refs_or_trunk_or_db_touched": False,
            "raw_sequences_or_non_target_entries_emitted": False,
            "external_wallclock_note": "External whole-process wallclock is recorded separately in stage1a_inputs_v3_external_timing.json.",
        },
        "environment_and_code_dependencies": env_meta,
        "layer1_12file_byte_verification": layer1,
        "layer2_offline_feature_rebuild": layer2,
        "layer3_msa_sampling_diagnostics": layer3,
        "STAGE1A_INPUTS_V3_PASS": True,
    }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    out_p.write_text(payload, encoding="utf-8")
    out_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    print(f"STAGE1A_INPUTS_V3_PASS=TRUE uid={os.getuid()} files=12/12 out_sha={out_sha}")


if __name__ == "__main__":
    main()
