#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 2 (Step 2B Part 2) — Strictly Offline Blind Multi-Entity RNA MSA (`nhmmer` on
pinned `rfam_14_9_af3_c90.fa`) + Real Multi-Entity Protenix `M0 / M1` Full-Key Raw-Byte Single-Switch
Audit + Frozen `LocalRel v3 v3` Canonical Topology Compatibility Audit + File-Level Gate 3 Delivery Manifest.

Strictly OFFLINE (socket hard-blocked), zero-GPU (`CUDA_VISIBLE_DEVICES=""`), `nobody (65534:65534)`, `-I -B`.
Zero PDB IDs, zero release dates, zero cluster labels ever enter this blind model-view stage!

Modes:
  - `--mock_self_test --out_dir <dir>` (synthetic 2P+2R multi-entity complex covering BOTH `N_m1 == N_m0`
    and `N_m1 > N_m0` row expansion, `RAW_ZERO_HITS`, `NHMMER_HITS_NONEMPTY`, IUPAC lowercase insertion
    parity, and `LocalRel v3 v3` `build_canonical_topology_v3` verification!)
  - `--run_live_step2b --commit_json <path> --prot_msa_index <path> --out_dir <dir>`
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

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
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_GATE2_STEP2B_V1")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_CARD6_GATE2_STEP2B_V1")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"
if str(PROTENIX_ROOT) not in sys.path:
    sys.path.insert(0, str(PROTENIX_ROOT))

import numpy as np
import torch
from protenix.data.constants import RNA_CHAIN
from protenix.data.inference.json_to_feature import SampleDictToFeatures
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
from protenix.data.msa.msa_utils import MSACore
from protenix.data.tools.search import Nhmmer
from protenix.data.utils import data_type_transform, make_dummy_feature
from protenix.utils.seed import seed_everything
from protenix.utils.torch_utils import dict_to_tensor

PINNED_FEAT_V4_PY = CARD5_DIR / "build_phase5_card5_gate2_features_and_adapter_v4.py"
PINNED_FEAT_V4_SHA = "99df73b602056f2d842f90e72ead39b0c5132c8cfc06034910553c77417546f7"
PINNED_LOCALREL_V3_PY = CARD6_DIR / "localrel_v3_card6_v3.py"
PINNED_LOCALREL_V3_SHA = "26fdef6bec7e67c91976630842c5c94f925d1c46b9f4fb61054baf1a812908ce"

PINNED_RFAM_LEDGER = CARD5_DIR / "gate2_rfam14_9_provenance_ledger.json"
PINNED_RFAM_LEDGER_SHA = "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92"
PINNED_NHMMER_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "nhmmer"
PINNED_NHMMER_SHA = "4671e35172e2f57b7f84678794d31c6902769c7b262c4cd3c4ac4f7260b74965"
PINNED_HMMBUILD_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "hmmbuild"
PINNED_HMMBUILD_SHA = "4a7b56052ca14d6c72cbf107031d1aaf7e9209070d336c669e3fe50fc5dddb8f"
PINNED_HMMALIGN_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "hmmalign"
PINNED_HMMALIGN_SHA = "532f1ed4c21dc03a12007b31c2dc0568e82cab659b0d75c20efd20e6374f53e2"

IUPAC_UPPER_AMBIG = set("NRYSWKMBDHV")
IUPAC_LOWER_INS = set("nryswkmbdhv")
ALLOWED_A3M_MATCH_CARD6 = set("ACGUT-NRYSWKMBDHV")
ALLOWED_A3M_INS_CARD6 = set("acgutnryswkmbdhv")
MSA_GAP_TOKEN_ID = 31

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
    "msa", "msa_mask", "deletion_matrix", "has_deletion", "deletion_value", "profile", "deletion_mean",
    "rna_unpair_num_alignments", "rna_unpaired_num_alignments",
}
_AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
_RE_ISO_DATE = re.compile(r"\b20[0-9]{2}-[0-9]{2}-[0-9]{2}\b")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_mod(p: Path, exp_sha: str, name: str) -> Any:
    if _sha256_file(p) != exp_sha.lower():
        raise RuntimeError(f"ERR_PINNED_MOD_SHA_MISMATCH_{name}")
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"ERR_PINNED_MOD_LOAD_{name}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json_atomic_verified(path: Path, obj: Any) -> str:
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"ERR_OUTPUT_ALREADY_EXISTS_{path.name}")
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    exp = _sha256_bytes(data)
    fd, tmp_s = tempfile.mkstemp(prefix=".tmp_c6g2b_", dir=str(path.parent))
    tmp_p = Path(tmp_s)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp_p, path)
    finally:
        tmp_p.unlink(missing_ok=True)
    if _sha256_file(path) != exp:
        raise RuntimeError("ERR_ATOMIC_VERIFY_MISMATCH")
    return exp


def parse_and_account_rna_a3m_card6(
    query_seq: str,
    raw_a3m: Optional[str],
    *,
    search_completed_ok: bool,
    max_rows_to_model: int = 16384,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Card #6 IUPAC-faithful RNA A3M parser & accountant:
    - Accepts standard + IUPAC ambiguous uppercase match codes (`NRYSWKMBDHV`, mapped to canonical `N`
      which maps identically to Protenix `RNA_UNKNOWN = 25`!) and IUPAC lowercase insertions
      (`nryswkmbdhv`, mapped to `a` which increments deletion count identically!);
    - Verifies 100% bit-identical Protenix `MSACore.sequences_to_array` (`m_raw == m_norm` AND
      `d_raw == d_norm`) BEFORE deduplication so zero tensor semantics are ever altered;
    - Rejects any character outside IUPAC RNA match/insertion alphabets;
    - Preserves exact row-0 query match, drops all-gap rows, deduplicates by aligned match string,
      caps at `max_rows_to_model`, and computes exact `neff_80` cleanly."""
    if not query_seq or not set(query_seq).issubset({"A", "C", "G", "U"}):
        raise RuntimeError("ERR_A3M_INVALID_QUERY_SEQ")
    if not search_completed_ok or raw_a3m is None:
        qt = f">query\n{query_seq}\n"
        return (
            {
                "search_status": "SEARCH_FAILED_UNKNOWN", "raw_nonquery_hits": None,
                "all_gap_rows_dropped": None, "dedup_nonquery_valid_rows": None,
                "rows_entering_protenix": 1, "neff_80": None, "low_coverage_stratum_lt10": None,
                "clean_a3m_text": qt, "clean_a3m_sha256": _sha256_bytes(qt.encode("utf-8")),
            },
            {"raw_nhmmer_a3m_sha256": None, "iupac_upper_match_counts": {}, "iupac_lowercase_ins_counts": {}, "protenix_msacore_tensor_parity_verified": False},
        )

    upper_counts: Dict[str, int] = {}
    lower_counts: Dict[str, int] = {}
    norm_lines: List[str] = []
    for ln in raw_a3m.splitlines():
        s = ln.strip()
        if not s or s.startswith(">"):
            norm_lines.append(s)
            continue
        out_c: List[str] = []
        for ch in s:
            if ch in IUPAC_UPPER_AMBIG:
                upper_counts[ch] = upper_counts.get(ch, 0) + 1
                out_c.append("N")
            elif ch in IUPAC_LOWER_INS:
                lower_counts[ch] = lower_counts.get(ch, 0) + 1
                out_c.append("a")
            else:
                out_c.append(ch)
        norm_lines.append("".join(out_c))
    norm_a3m = "\n".join(norm_lines) + "\n"

    # Mandatory bit-identical Protenix MSACore tensor parity check between raw nhmmer A3M & IUPAC-normalized A3M!
    raw_seqs, _ = MSACore.parse_fasta(raw_a3m)
    norm_seqs, _ = MSACore.parse_fasta(norm_a3m)
    m_raw, d_raw = MSACore.sequences_to_array(raw_seqs, RNA_CHAIN)
    m_norm, d_norm = MSACore.sequences_to_array(norm_seqs, RNA_CHAIN)
    if not (np.array_equal(m_raw, m_norm) and np.array_equal(d_raw, d_norm)):
        raise RuntimeError("ERR_IUPAC_NORMALIZATION_CHANGED_PROTENIX_TENSORS")

    records: List[Tuple[str, str]] = []
    cur_h: Optional[str] = None
    cur_s: List[str] = []
    for raw_line in norm_a3m.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_h is not None:
                records.append((cur_h, "".join(cur_s)))
            cur_h = line[1:].strip()
            if not cur_h:
                raise RuntimeError("ERR_A3M_EMPTY_HEADER")
            cur_s = []
        else:
            if cur_h is None:
                raise RuntimeError("ERR_A3M_SEQ_BEFORE_HEADER")
            cur_s.append(line)
    if cur_h is not None:
        records.append((cur_h, "".join(cur_s)))
    if not records:
        raise RuntimeError("ERR_A3M_EMPTY_NO_QUERY")

    def _norm_row(raw_s: str, is_q: bool) -> Tuple[str, str]:
        nf: List[str] = []
        mc: List[str] = []
        for ch in raw_s:
            if ch in ALLOWED_A3M_MATCH_CARD6:
                cu = "U" if ch == "T" else ch
                nf.append(cu)
                mc.append(cu)
            elif ch in ALLOWED_A3M_INS_CARD6:
                if is_q:
                    raise RuntimeError("ERR_A3M_QUERY_HAS_INSERTION")
                nf.append("u" if ch == "t" else ch)
            else:
                raise RuntimeError(f"ERR_A3M_INVALID_CHAR_{ord(ch)}")
        return "".join(nf), "".join(mc)

    qn, qm = _norm_row(records[0][1], True)
    if qm != query_seq or "-" in qm:
        raise RuntimeError("ERR_A3M_ROW0_QUERY_MISMATCH")

    L = len(query_seq)
    seen = {query_seq}
    kept: List[Tuple[str, str, str]] = [(records[0][0], qn, query_seq)]
    raw_nq = all_gap = 0
    for hdr, sr in records[1:]:
        raw_nq += 1
        nf, aln = _norm_row(sr, False)
        if len(aln) != L:
            raise RuntimeError("ERR_A3M_ROW_LEN_MISMATCH")
        if all(c == "-" for c in aln):
            all_gap += 1
            continue
        if aln in seen:
            continue
        seen.add(aln)
        kept.append((hdr, nf, aln))

    dedup_nq = len(kept) - 1
    capped = kept[:max_rows_to_model]
    # Exact vectorized neff_80 (chunked int8 comparison — identical to np.mean(arr == arr[i], axis=1) >= 0.8!)
    n_c = len(capped)
    arr_u8 = np.frombuffer("".join(r[2] for r in capped).encode("ascii"), dtype=np.uint8).reshape(n_c, L)
    neff = 0.0
    blk = 256
    for i0 in range(0, n_c, blk):
        sub = arr_u8[i0 : min(i0 + blk, n_c)]  # [B, L]
        # [B, n_c] fraction equal
        eq_frac = (sub[:, None, :] == arr_u8[None, :, :]).mean(axis=2)
        nbrs = np.maximum(1, (eq_frac >= 0.80).sum(axis=1))
        neff += float(np.sum(1.0 / nbrs))

    status = "RAW_ZERO_HITS" if raw_nq == 0 else ("DEDUP_ZERO_HITS_NONEMPTY_RAW" if dedup_nq == 0 else "NHMMER_HITS_NONEMPTY")
    ct = "".join(f">{h}\n{s}\n" for h, s, _ in capped)
    acct = {
        "search_status": status,
        "raw_nonquery_hits": raw_nq,
        "all_gap_rows_dropped": all_gap,
        "dedup_nonquery_valid_rows": dedup_nq,
        "rows_entering_protenix": n_c,
        "neff_80": round(float(neff), 6),
        "low_coverage_stratum_lt10": (dedup_nq < 10),
        "clean_a3m_text": ct,
        "clean_a3m_sha256": _sha256_bytes(ct.encode("utf-8")),
    }
    iupac_info = {
        "raw_nhmmer_a3m_sha256": _sha256_bytes(raw_a3m.encode("utf-8")),
        "iupac_upper_match_counts": upper_counts,
        "iupac_lowercase_ins_counts": lower_counts,
        "protenix_msacore_tensor_parity_verified": True,
    }
    return acct, iupac_info


def describe_feature_value(v: Any) -> Dict[str, Any]:
    if torch.is_tensor(v):
        raw = v.detach().cpu().contiguous().numpy().tobytes()
        return {"kind": "torch.Tensor", "shape": list(v.shape), "dtype": str(v.dtype), "nbytes": len(raw), "raw_bytes_sha256": _sha256_bytes(raw)}
    if isinstance(v, np.ndarray):
        if v.dtype == object:
            s = json.dumps([str(x) for x in v.tolist()], separators=(",", ":")).encode("utf-8")
            return {"kind": "np.ndarray(object)", "shape": list(v.shape), "dtype": str(v.dtype), "nbytes": len(s), "raw_bytes_sha256": _sha256_bytes(s)}
        raw = np.ascontiguousarray(v).tobytes()
        return {"kind": "np.ndarray", "shape": list(v.shape), "dtype": str(v.dtype), "nbytes": len(raw), "raw_bytes_sha256": _sha256_bytes(raw)}
    s = json.dumps(v, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return {"kind": type(v).__name__, "shape": None, "dtype": None, "nbytes": len(s), "raw_bytes_sha256": _sha256_bytes(s)}


def key_category(k: str) -> str:
    if k in MODULE_INPUT_MSA_KEYS:
        return "module_input_msa"
    if k in MODULE_INPUT_NON_MSA_KEYS:
        return "module_input_non_msa"
    if ("msa" in k) or ("deletion" in k) or ("num_alignments" in k) or (k == "profile"):
        return "auxiliary_non_module_msa"
    return "auxiliary_non_module_non_msa"


def build_multi_entity_protenix_features_blind(
    tid: str,
    entities: List[Dict[str, Any]],
    prot_paths_by_local_idx: Dict[int, Tuple[Path, Path]],
    rna_a3m_by_local_idx: Dict[int, Path],
    *,
    use_rna_msa: bool,
    base_feat_m0: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, torch.Tensor], Any, torch.Tensor, List[Tuple[str, int, int]]]:
    """Builds exact multi-entity Protenix features (1..4 protein entities × 1..2 RNA entities)
    and returns `(feat, atom_array, tok_is_rna, entity_token_spans)` for per-entity reverse verification."""
    seed_everything(42, deterministic=True)
    ptx_seqs: List[Dict[str, Any]] = []
    for e in sorted(entities, key=lambda x: int(x["local_entity_idx"])):
        lidx = int(e["local_entity_idx"])
        if e["norm_poly_type"] == "proteinChain":
            p_pair, p_unp = prot_paths_by_local_idx[lidx]
            ptx_seqs.append({
                "proteinChain": {
                    "sequence": e["canonical_seq"],
                    "count": int(e["ba1_copies"]),
                    "pairedMsaPath": str(p_pair),
                    "unpairedMsaPath": str(p_unp),
                }
            })
        elif e["norm_poly_type"] == "rnaSequence":
            rd: Dict[str, Any] = {"sequence": e["canonical_seq"], "count": int(e["ba1_copies"])}
            if use_rna_msa:
                rd["unpairedMsaPath"] = str(rna_a3m_by_local_idx[lidx])
            ptx_seqs.append({"rnaSequence": rd})
        else:
            raise RuntimeError(f"ERR_UNEXPECTED_POLY_TYPE_{e['norm_poly_type']}")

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
    # Verify exact token ordering by entity_id (Protenix assigns 1-based entity_id in `sequences` order!)
    spans: List[Tuple[str, int, int]] = []
    cur = 0
    for e in sorted(entities, key=lambda x: int(x["local_entity_idx"])):
        n_tok_e = int(e["ba1_copies"]) * int(e["seq_len"])
        spans.append((f"L{int(e['local_entity_idx'])}:{e['norm_poly_type']}", cur, cur + n_tok_e))
        cur += n_tok_e
    if cur != int(len(tok_is_rna)):
        raise RuntimeError(f"ERR_TOKEN_SPAN_LEN_MISMATCH_{tid}_{cur}_vs_{len(tok_is_rna)}")
    return feat, atom_array, tok_is_rna, spans


def audit_single_target_m0_m1_and_localrel_topo(
    *,
    tid: str,
    mtgt: Dict[str, Any],
    feat_m0: Dict[str, torch.Tensor],
    feat_m1: Dict[str, torch.Tensor],
    atom_array: Any,
    tok_is_rna: torch.Tensor,
    rna_entity_accts_by_lidx: Dict[int, Dict[str, Any]],
    lr_mod: Any,
) -> Dict[str, Any]:
    """Audits:
      1. `n_tokens == total_ba1_len <= 2000` (hard user mega-complex cap!);
      2. Full symmetric keyset + raw-byte/dtype invariance across 100% of non-MSA keys;
      3. Strict protein-column MSA invariance (handling BOTH `N_m1 == N_m0` and `N_m1 > N_m0` gap-31 padding!);
      4. Per-RNA-entity & per-target `PROVEN_ACTIVE` / `PROVEN_INACTIVE` / `INPUT_UNKNOWN` classification
         (with `>= 25 nt` qualifying active criterion per Pre-Lock v1.0 §1.3 / Errata v1.1 E2!);
      5. Frozen `localrel_v3_card6_v3.build_canonical_topology_v3` full CCD bond & sequence parity!"""
    n_tokens = int(len(tok_is_rna))
    if n_tokens != int(mtgt["total_ba1_len"]) or n_tokens > 2000:
        raise RuntimeError(f"ERR_TOKEN_CAP_OR_LEN_MISMATCH_{tid}_{n_tokens}_vs_{mtgt['total_ba1_len']}")

    k0, k1 = set(feat_m0.keys()), set(feat_m1.keys())
    if k0 != k1:
        raise RuntimeError(f"ERR_KEYSET_DIFF_{tid}_{k0 ^ k1}")
    all_keys = sorted(k0)

    per_key: Dict[str, Any] = {}
    changed_all: List[str] = []
    changed_non_msa: List[str] = []
    for k in all_keys:
        d0 = describe_feature_value(feat_m0[k])
        d1 = describe_feature_value(feat_m1[k])
        cat = key_category(k)
        same = (d0["kind"] == d1["kind"] and d0["shape"] == d1["shape"] and d0["dtype"] == d1["dtype"] and d0["raw_bytes_sha256"] == d1["raw_bytes_sha256"])
        if not same:
            changed_all.append(k)
            if "non_msa" in cat:
                changed_non_msa.append(k)
        per_key[k] = {"category": cat, "exact_raw_bytes_and_dtype_equal": same, "m0": d0, "m1": d1}
    if changed_non_msa:
        raise RuntimeError(f"ERR_NON_MSA_DRIFT_{tid}_{changed_non_msa}")

    # Strict protein-column MSA invariance (handles BOTH equal rows AND expanded rows when N_rna > N_prot!)
    prot_mask = ~tok_is_rna
    n_m0 = int(feat_m0["msa"].shape[0])
    n_m1 = int(feat_m1["msa"].shape[0])
    if n_m1 < n_m0:
        raise RuntimeError(f"ERR_M1_MSA_SHRUNK_{tid}_{n_m1}_lt_{n_m0}")
    if not torch.equal(feat_m0["profile"][prot_mask], feat_m1["profile"][prot_mask]):
        raise RuntimeError(f"ERR_PROT_PROFILE_DRIFT_{tid}")
    if not torch.equal(feat_m0["deletion_mean"][prot_mask], feat_m1["deletion_mean"][prot_mask]):
        raise RuntimeError(f"ERR_PROT_DELMEAN_DRIFT_{tid}")
    for mk in ("msa", "has_deletion", "deletion_value"):
        if not torch.equal(feat_m0[mk][:, prot_mask], feat_m1[mk][:n_m0, prot_mask]):
            raise RuntimeError(f"ERR_PROT_MSA_COL_DRIFT_{tid}_{mk}")
    extra_rows_pure_gap_ok = True
    if n_m1 > n_m0:
        pad_msa_ok = bool(torch.all(feat_m1["msa"][n_m0:, prot_mask] == MSA_GAP_TOKEN_ID).item())
        pad_hd_ok = bool(torch.all(feat_m1["has_deletion"][n_m0:, prot_mask] == 0).item())
        pad_dv_ok = bool(torch.all(feat_m1["deletion_value"][n_m0:, prot_mask] == 0).item())
        extra_rows_pure_gap_ok = pad_msa_ok and pad_hd_ok and pad_dv_ok
        if not extra_rows_pure_gap_ok:
            raise RuntimeError(f"ERR_PROT_EXTRA_ROWS_NOT_PURE_GAP_{tid}")

    # Per-RNA-entity active perturbation check (strictly separates >=25nt qualifying RNA entities!)
    ent_ids_tok = feat_m0["entity_id"].cpu().numpy()
    rna_entity_checks: List[Dict[str, Any]] = []
    any_rna_hits = False
    any_rna_ge25_proven_active = False
    any_rna_unknown = False
    for e in sorted(mtgt["entities"], key=lambda x: int(x["local_entity_idx"])):
        if e["norm_poly_type"] != "rnaSequence":
            continue
        lidx = int(e["local_entity_idx"])
        r_acct = rna_entity_accts_by_lidx[lidx]
        st = r_acct["search_status"]
        e_mask = torch.tensor((ent_ids_tok == (lidx - 1)), dtype=torch.bool)
        assert int(e_mask.sum().item()) == int(e["ba1_copies"]) * int(e["seq_len"])
        assert bool(torch.all(tok_is_rna[e_mask]).item())
        prof_diff = float(torch.max(torch.abs(feat_m1["profile"][e_mask] - feat_m0["profile"][e_mask])).item())
        # Protenix tiles row 0 across all N_msa rows for single-seq RNAs; check genuine non-query/non-gap diversity!
        q0_row = feat_m0["msa"][0:1, e_mask]
        m1_e = feat_m1["msa"][:, e_mask]
        has_nonquery_or_gap_diversity = bool(torch.any(m1_e != q0_row).item())
        del_changed = not torch.equal(feat_m0["deletion_mean"][e_mask], feat_m1["deletion_mean"][e_mask])
        msa_cols_changed = has_nonquery_or_gap_diversity or del_changed
        if st == "NHMMER_HITS_NONEMPTY":
            any_rna_hits = True
            if not (msa_cols_changed and prof_diff > 0.0):
                raise RuntimeError(f"ERR_NHMMER_HITS_NO_TENSOR_PERTURBATION_{tid}_L{lidx}")
            e_active_status = "PROVEN_ACTIVE"
            if int(e["seq_len"]) >= 25:
                any_rna_ge25_proven_active = True
        elif st in ("RAW_ZERO_HITS", "DEDUP_ZERO_HITS_NONEMPTY_RAW"):
            if msa_cols_changed or prof_diff != 0.0:
                raise RuntimeError(f"ERR_ZERO_HITS_PERTURBED_TENSOR_{tid}_L{lidx}")
            e_active_status = "PROVEN_INACTIVE"
        else:
            any_rna_unknown = True
            e_active_status = "INPUT_UNKNOWN"
        rna_entity_checks.append({
            "local_entity_idx": lidx,
            "seq_len": int(e["seq_len"]),
            "ba1_copies": int(e["ba1_copies"]),
            "ge_25nt": bool(int(e["seq_len"]) >= 25),
            "nhmmer_search_status": st,
            "raw_nonquery_hits": r_acct["raw_nonquery_hits"],
            "dedup_nonquery_valid_rows": r_acct["dedup_nonquery_valid_rows"],
            "rows_entering_protenix": int(r_acct["rows_entering_protenix"]),
            "neff_80": r_acct["neff_80"],
            "rna_profile_max_abs_diff": round(prof_diff, 8),
            "rna_msa_cols_changed": bool(msa_cols_changed),
            "entity_m1_status": e_active_status,
        })

    if not any_rna_hits:
        if changed_all:
            raise RuntimeError(f"ERR_ALL_ZERO_HITS_YET_KEYS_CHANGED_{tid}_{changed_all}")
    else:
        unexp = set(changed_all) - ALLOWED_M1_CHANGE_KEYS_WHEN_HITS
        if unexp:
            raise RuntimeError(f"ERR_UNEXPECTED_M1_CHANGED_KEYS_{tid}_{sorted(unexp)}")

    if any_rna_ge25_proven_active:
        target_m1_status = "PROVEN_ACTIVE"
    elif any_rna_unknown:
        target_m1_status = "INPUT_UNKNOWN"
    else:
        target_m1_status = "PROVEN_INACTIVE"

    # Verify frozen LocalRel v3 v3 (`26fdef6b`) canonical topology compatibility on real Protenix atom_array!
    a2t_np = feat_m0["atom_to_token_idx"].cpu().numpy()
    tok_asym_np = feat_m0["asym_id"].cpu().numpy()
    atom_asym_np = tok_asym_np[a2t_np]
    asym_to_cid: Dict[int, str] = {}
    for ai_idx in range(len(atom_array)):
        ay = int(atom_asym_np[ai_idx])
        cid_s = str(atom_array.chain_id[ai_idx]).strip()
        if ay in asym_to_cid:
            if asym_to_cid[ay] != cid_s:
                raise RuntimeError(f"ERR_ASYM_TO_CHAIN_INCONSISTENT_{tid}_{ay}")
        else:
            asym_to_cid[ay] = cid_s

    exp_specs: Dict[str, Tuple[str, int]] = {}
    exp_seqs: Dict[str, Tuple[str, List[str]]] = {}
    ay_cursor = 0
    for e in sorted(mtgt["entities"], key=lambda x: int(x["local_entity_idx"])):
        ctype = "PROT" if e["norm_poly_type"] == "proteinChain" else "RNA"
        rlist = [_AA1_TO_AA3[ch] for ch in e["canonical_seq"]] if ctype == "PROT" else list(e["canonical_seq"])
        for _ in range(int(e["ba1_copies"])):
            cid_s = asym_to_cid[ay_cursor]
            exp_specs[cid_s] = (ctype, int(e["seq_len"]))
            exp_seqs[cid_s] = (ctype, rlist)
            ay_cursor += 1
    if ay_cursor != len(asym_to_cid):
        raise RuntimeError(f"ERR_ASYM_COUNT_MISMATCH_{tid}_{ay_cursor}_vs_{len(asym_to_cid)}")

    is_p_atom = [bool(x) for x in feat_m0["is_protein"].cpu().numpy().tolist()]
    is_r_atom = [bool(x) for x in feat_m0["is_rna"].cpu().numpy().tolist()]
    topo = lr_mod.build_canonical_topology_v3(
        chain_ids=[str(c).strip() for c in atom_array.chain_id],
        res_ids=[int(r) for r in atom_array.res_id],
        res_names=[str(r).strip().upper() for r in atom_array.res_name],
        atom_names=[str(a).strip() for a in atom_array.atom_name],
        is_prot_atom=is_p_atom,
        is_rna_atom=is_r_atom,
        ccd_bonds_array=atom_array.bonds.as_array().tolist(),
        require_terminal_caps=True,
        expected_chain_specs=exp_specs,
        expected_chain_sequences=exp_seqs,
    )
    if topo["n_atoms"] != len(atom_array) or len(topo["bond_i"]) == 0:
        raise RuntimeError(f"ERR_LOCALREL_TOPO_BAD_{tid}")

    return {
        "opaque_target_id": tid,
        "n_tokens": n_tokens,
        "n_atoms": int(len(atom_array)),
        "n_prot_tokens": int(prot_mask.sum().item()),
        "n_rna_tokens": int(tok_is_rna.sum().item()),
        "m0_msa_shape": list(feat_m0["msa"].shape),
        "m1_msa_shape": list(feat_m1["msa"].shape),
        "n_total_keys": len(all_keys),
        "changed_keys_all": changed_all,
        "changed_non_msa_keys": changed_non_msa,
        "prot_columns_bit_identical": True,
        "prot_extra_rows_pure_gap_ok": extra_rows_pure_gap_ok,
        "target_m1_ge25_active_status": target_m1_status,
        "rna_entity_checks": rna_entity_checks,
        "localrel_v3_topology_verified": {
            "n_atoms": int(topo["n_atoms"]),
            "n_bonds": int(len(topo["bond_i"])),
            "n_pairs_13": int(len(topo["p13_i"])),
            "n_prot_chirals": int(len(topo["prot_chirals"])),
            "n_rna_chirals": int(len(topo["rna_chirals"])),
            "n_rings": int(len(topo["rings"])),
            "n_planar_rings": int(len(topo["planar_rings"])),
            "topology_sha256": topo["topology_sha256"],
            "expected_chain_specs": {k: [v[0], v[1]] for k, v in sorted(exp_specs.items())},
        },
        "per_key_raw_byte_audit": per_key,
    }


def run_mock_self_test(out_dir: Path, f4: Any, lr_mod: Any) -> Dict[str, Any]:
    td = Path(tempfile.mkdtemp(prefix="c6_g2b_mock_"))
    try:
        p1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLI"
        p2 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
        r1 = "GCGAUUCGGACCUUAGCUAGGCUAAUCGGA"  # 30 nt (>= 25)
        r2 = "AACCGGUUAACCGGUUAACC"            # 20 nt (< 25 companion)
        (td / "p1_p.a3m").write_text(f">q\n{p1}\n")
        (td / "p1_u.a3m").write_text(f">q\n{p1}\n>h1\nMKTAYIAKQRQISFVKSHFSRQLEERLGLV\n>h2\nMKTAYIAKQRQISFVKSHFSRQLEERLGLL\n")
        (td / "p2_p.a3m").write_text(f">q\n{p2}\n")
        (td / "p2_u.a3m").write_text(f">q\n{p2}\n>h1\nACDEFGHIKLMNPQRSTVWYACDEFGHIKM\n")

        # Test BOTH uppercase IUPAC ambiguous match codes (N/R/Y) AND lowercase IUPAC insertions ('n')!
        raw_r1_a3m = (
            f">query\n{r1}\n"
            f">h1\nGCGAUUCGGACCUUAGCUAGGCUAAUCGGU\n"
            f">h2\nGCGAUUCGGACCUUAGCUAnGGCUAAUCGRC\n"  # lowercase 'n' insertion + uppercase 'R' IUPAC match!
            f">h3\nGCGAUUCGGACCUUAGCUAGGCUAAUCGNG\n"  # uppercase 'N' match!
            f">h4\nGCGAUUCGGACCUUAGCUAGGCUAAUCGAA\n"  # 5 rows > 3 prot rows -> tests N_m1 > N_m0!
        )
        acct_r1, iupac_info = parse_and_account_rna_a3m_card6(r1, raw_r1_a3m, search_completed_ok=True, max_rows_to_model=16384)
        assert iupac_info["iupac_lowercase_ins_counts"] == {"n": 1}
        assert iupac_info["iupac_upper_match_counts"] == {"R": 1, "N": 1}
        (td / "r1.a3m").write_text(acct_r1["clean_a3m_text"])
        acct_r2_zero, _ = parse_and_account_rna_a3m_card6(r2, f">query\n{r2}\n", search_completed_ok=True, max_rows_to_model=16384)
        (td / "r2.a3m").write_text(acct_r2_zero["clean_a3m_text"])

        mtgt_active = {
            "opaque_target_id": "T01", "ba1_total_instances": 5,
            "total_ba1_len": 2 * len(p1) + len(p2) + len(r1) + len(r2), "max_rna_len": len(r1),
            "entities": [
                {"local_entity_idx": 1, "norm_poly_type": "proteinChain", "ba1_copies": 2, "seq_len": len(p1), "canonical_seq": p1},
                {"local_entity_idx": 2, "norm_poly_type": "proteinChain", "ba1_copies": 1, "seq_len": len(p2), "canonical_seq": p2},
                {"local_entity_idx": 3, "norm_poly_type": "rnaSequence",  "ba1_copies": 1, "seq_len": len(r1), "canonical_seq": r1},
                {"local_entity_idx": 4, "norm_poly_type": "rnaSequence",  "ba1_copies": 1, "seq_len": len(r2), "canonical_seq": r2},
            ],
        }
        pmap = {1: (td / "p1_p.a3m", td / "p1_u.a3m"), 2: (td / "p2_p.a3m", td / "p2_u.a3m")}
        f0, aa0, tok_rna, _ = build_multi_entity_protenix_features_blind("T01", mtgt_active["entities"], pmap, {3: td / "r1.a3m", 4: td / "r2.a3m"}, use_rna_msa=False)
        f1, _, _, _ = build_multi_entity_protenix_features_blind("T01", mtgt_active["entities"], pmap, {3: td / "r1.a3m", 4: td / "r2.a3m"}, use_rna_msa=True, base_feat_m0=f0)
        res_act = audit_single_target_m0_m1_and_localrel_topo(
            tid="T01", mtgt=mtgt_active, feat_m0=f0, feat_m1=f1, atom_array=aa0, tok_is_rna=tok_rna,
            rna_entity_accts_by_lidx={3: acct_r1, 4: acct_r2_zero}, lr_mod=lr_mod,
        )
        assert res_act["target_m1_ge25_active_status"] == "PROVEN_ACTIVE"
        assert res_act["m0_msa_shape"] == [3, 140] and res_act["m1_msa_shape"] == [5, 140]
        assert res_act["prot_columns_bit_identical"] is True and res_act["prot_extra_rows_pure_gap_ok"] is True

        # Also test RAW_ZERO_HITS target (0 keys changed, PROVEN_INACTIVE)
        acct_r1_zero, _ = parse_and_account_rna_a3m_card6(r1, f">query\n{r1}\n", search_completed_ok=True, max_rows_to_model=16384)
        (td / "r1_z.a3m").write_text(acct_r1_zero["clean_a3m_text"])
        f1_z, _, _, _ = build_multi_entity_protenix_features_blind("T02", mtgt_active["entities"], pmap, {3: td / "r1_z.a3m", 4: td / "r2.a3m"}, use_rna_msa=True, base_feat_m0=f0)
        res_inact = audit_single_target_m0_m1_and_localrel_topo(
            tid="T02", mtgt=mtgt_active, feat_m0=f0, feat_m1=f1_z, atom_array=aa0, tok_is_rna=tok_rna,
            rna_entity_accts_by_lidx={3: acct_r1_zero, 4: acct_r2_zero}, lr_mod=lr_mod,
        )
        assert res_inact["target_m1_ge25_active_status"] == "PROVEN_INACTIVE" and res_inact["changed_keys_all"] == []

        mock_obj = {
            "schema": "phase5_card6_gate2_step2b_mock_v2",
            "evaluation_state": "NOT_YET_EXECUTED",
            "real_card6_data_touched": False,
            "active_multi_entity_test": {
                "m0_msa_shape": res_act["m0_msa_shape"], "m1_msa_shape": res_act["m1_msa_shape"],
                "target_m1_ge25_active_status": res_act["target_m1_ge25_active_status"],
                "prot_columns_bit_identical": res_act["prot_columns_bit_identical"],
                "prot_extra_rows_pure_gap_ok": res_act["prot_extra_rows_pure_gap_ok"],
                "localrel_v3_n_bonds": res_act["localrel_v3_topology_verified"]["n_bonds"],
            },
            "inactive_zero_hits_test": {
                "target_m1_ge25_active_status": res_inact["target_m1_ge25_active_status"],
                "changed_keys_all": res_inact["changed_keys_all"],
            },
            "iupac_upper_and_lowercase_parity_verified": True,
            "ALL_CARD6_GATE2_STEP2B_V2_MOCK_PASS": True,
        }
        out_p = out_dir / "card6_gate2_step2b_mock_v2_nobody.json"
        sha = _write_json_atomic_verified(out_p, mock_obj)
        return {"PASS": True, "out_path": str(out_p), "sha256": sha}
    finally:
        shutil.rmtree(td, ignore_errors=True)


def run_live_step2b(commit_json: Path, prot_msa_index_json: Path, out_dir: Path, f4: Any, lr_mod: Any) -> Dict[str, Any]:
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")
    for p, sh, nm in [
        (PINNED_RFAM_LEDGER, PINNED_RFAM_LEDGER_SHA, "rfam_ledger"),
        (PINNED_NHMMER_BIN, PINNED_NHMMER_SHA, "nhmmer"),
        (PINNED_HMMBUILD_BIN, PINNED_HMMBUILD_SHA, "hmmbuild"),
        (PINNED_HMMALIGN_BIN, PINNED_HMMALIGN_SHA, "hmmalign"),
    ]:
        if _sha256_file(p) != sh:
            raise RuntimeError(f"ERR_PINNED_DEP_SHA_MISMATCH_{nm}")

    rfam_led = json.loads(PINNED_RFAM_LEDGER.read_text(encoding="utf-8"))
    rfam_fa = Path(rfam_led["frozen_dir"]) / "rfam_14_9_af3_c90.fa"
    rfam_fa_sha = _sha256_file(rfam_fa)
    if rfam_fa_sha != rfam_led["files"]["rfam_14_9_af3_c90.fa"]["sha256"]:
        raise RuntimeError("ERR_RFAM_FASTA_SHA_MISMATCH")

    commit_sha = _sha256_file(commit_json)
    commit = json.loads(commit_json.read_text(encoding="utf-8"))
    if commit.get("schema") != "phase5_card6_gate2_step2a_commit_v2":
        raise RuntimeError("ERR_BAD_STEP2A_COMMIT_SCHEMA")
    rec_path = commit_json.parent / commit["reconciliation_file"]
    if (not rec_path.is_file()) or _sha256_file(rec_path) != commit["reconciliation_sha256"]:
        raise RuntimeError("ERR_RECONCILIATION_SHA_MISMATCH_VS_COMMIT")
    mv_path = commit_json.parent / commit["blind_model_view_file"]
    mv_sha = _sha256_file(mv_path)
    if mv_sha != commit["blind_model_view_sha256"]:
        raise RuntimeError("ERR_BLIND_MV_SHA_MISMATCH")
    mv = json.loads(mv_path.read_text(encoding="utf-8"))
    if int(mv.get("n_targets", -1)) != int(commit["N_enrolled"]):
        raise RuntimeError("ERR_BLIND_MV_NTARGETS_MISMATCH_VS_COMMIT")

    prot_idx_sha = _sha256_file(prot_msa_index_json)
    prot_idx = json.loads(prot_msa_index_json.read_text(encoding="utf-8"))
    if prot_idx.get("blind_model_view_sha256") != mv_sha:
        raise RuntimeError("ERR_PROT_INDEX_MV_SHA_MISMATCH")
    prot_dir = prot_msa_index_json.parent

    # 1. Deduplicate unique canonical RNA sequences across all enrolled targets and run deterministic Nhmmer
    unique_rna_seq: Dict[str, str] = {}
    unique_rna_sha: Dict[str, str] = {}
    target_lidx_to_ruid: Dict[str, str] = {}
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        for e in mtgt["entities"]:
            if e["norm_poly_type"] != "rnaSequence":
                continue
            seq = e["canonical_seq"]
            sh = _sha256_bytes(seq.encode("utf-8"))
            ruid = "RSEQ_" + sh[:16]
            unique_rna_seq[ruid] = seq
            unique_rna_sha[ruid] = sh
            target_lidx_to_ruid[f"{tid}|L{int(e['local_entity_idx'])}"] = ruid

    nhmmer_tool = Nhmmer(
        binary_path=str(PINNED_NHMMER_BIN),
        hmmalign_binary_path=str(PINNED_HMMALIGN_BIN),
        hmmbuild_binary_path=str(PINNED_HMMBUILD_BIN),
        database_path=str(rfam_fa),
        n_cpu=1, e_value=1e-3, alphabet="rna", strand="watson", max_sequences=16384,
    )
    a3m_dir = out_dir / "blind_rna_a3m"
    a3m_dir.mkdir()
    rna_records_by_ruid: Dict[str, Dict[str, Any]] = {}
    rna_acct_by_ruid: Dict[str, Dict[str, Any]] = {}
    for r_i, ruid in enumerate(sorted(unique_rna_seq.keys()), start=1):
        r_seq = unique_rna_seq[ruid]
        print(f"  [RNA {r_i}/{len(unique_rna_seq)}] Running deterministic nhmmer on {ruid} (L={len(r_seq)})...", flush=True)
        nh_res = nhmmer_tool.query(r_seq)
        acct, iupac_info = parse_and_account_rna_a3m_card6(r_seq, nh_res.a3m, search_completed_ok=True, max_rows_to_model=16384)
        a3m_p = a3m_dir / f"{ruid}_rfam14_9_nhmmer_clean.a3m"
        a3m_p.write_text(acct["clean_a3m_text"], encoding="utf-8")
        if _sha256_file(a3m_p) != acct["clean_a3m_sha256"]:
            raise RuntimeError(f"ERR_RNA_A3M_SHA_VERIFY_{ruid}")
        rna_acct_by_ruid[ruid] = acct
        rna_records_by_ruid[ruid] = {
            "ruid": ruid,
            "seq_len": len(r_seq),
            "seq_sha256": unique_rna_sha[ruid],
            "clean_a3m_relpath": f"blind_rna_a3m/{ruid}_rfam14_9_nhmmer_clean.a3m",
            "nhmmer_accounting": {k: v for k, v in acct.items() if k != "clean_a3m_text"},
            "nhmmer_iupac_ins_projection": iupac_info,
        }
        print(f"    -> {ruid}: status={acct['search_status']} raw_hits={acct['raw_nonquery_hits']} dedup={acct['dedup_nonquery_valid_rows']} model_rows={acct['rows_entering_protenix']} neff80={acct['neff_80']}", flush=True)

    # 2. Build real multi-entity Protenix M0 & M1 feature dicts & run full-key + LocalRel v3 topology audit!
    target_audits: List[Dict[str, Any]] = []
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        prot_paths: Dict[int, Tuple[Path, Path]] = {}
        rna_paths: Dict[int, Path] = {}
        rna_accts: Dict[int, Dict[str, Any]] = {}
        for e in mtgt["entities"]:
            lidx = int(e["local_entity_idx"])
            key = f"{tid}|L{lidx}"
            if e["norm_poly_type"] == "proteinChain":
                puid = prot_idx["target_local_entity_to_puid"][key]
                prec = prot_idx["unique_proteins"][puid]
                p_pair = prot_dir / prec["files"]["pairing.a3m"]["relpath"]
                p_unp = prot_dir / prec["files"]["non_pairing.a3m"]["relpath"]
                if _sha256_file(p_pair) != prec["files"]["pairing.a3m"]["sha256"] or _sha256_file(p_unp) != prec["files"]["non_pairing.a3m"]["sha256"]:
                    raise RuntimeError(f"ERR_PROT_MSA_SHA_MISMATCH_{key}")
                prot_paths[lidx] = (p_pair, p_unp)
            else:
                ruid = target_lidx_to_ruid[key]
                rna_paths[lidx] = out_dir / rna_records_by_ruid[ruid]["clean_a3m_relpath"]
                rna_accts[lidx] = rna_acct_by_ruid[ruid]

        f0, aa0, tok_rna, _ = build_multi_entity_protenix_features_blind(tid, mtgt["entities"], prot_paths, rna_paths, use_rna_msa=False)
        f1, _, tok_rna1, _ = build_multi_entity_protenix_features_blind(tid, mtgt["entities"], prot_paths, rna_paths, use_rna_msa=True, base_feat_m0=f0)
        if not torch.equal(tok_rna, tok_rna1):
            raise RuntimeError(f"ERR_TOK_IS_RNA_DIFF_{tid}")

        res = audit_single_target_m0_m1_and_localrel_topo(
            tid=tid, mtgt=mtgt, feat_m0=f0, feat_m1=f1, atom_array=aa0, tok_is_rna=tok_rna,
            rna_entity_accts_by_lidx=rna_accts, lr_mod=lr_mod,
        )
        target_audits.append(res)
        print(
            f"  [{tid}] tok={res['n_tokens']:4d} atoms={res['n_atoms']:5d} m0={res['m0_msa_shape']} m1={res['m1_msa_shape']} "
            f"active={res['target_m1_ge25_active_status']} bonds={res['localrel_v3_topology_verified']['n_bonds']}",
            flush=True,
        )

    audit_obj = {
        "schema": "phase5_card6_gate2_step2b_blind_rna_msa_and_tensor_audit_v1",
        "evaluation_state": "NOT_YET_EXECUTED",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "pinned_inputs": {
            "step2a_commit_sha256": commit_sha,
            "blind_model_view_sha256": mv_sha,
            "blind_prot_msa_index_sha256": prot_idx_sha,
            "rfam_ledger_sha256": PINNED_RFAM_LEDGER_SHA,
            "rfam_fasta_sha256": rfam_fa_sha,
            "nhmmer_sha256": PINNED_NHMMER_SHA,
            "hmmbuild_sha256": PINNED_HMMBUILD_SHA,
            "hmmalign_sha256": PINNED_HMMALIGN_SHA,
            "localrel_v3_sha256": PINNED_LOCALREL_V3_SHA,
        },
        "n_unique_rnas": len(unique_rna_seq),
        "target_local_entity_to_ruid": target_lidx_to_ruid,
        "unique_rnas": rna_records_by_ruid,
        "n_targets_audited": len(target_audits),
        "n_targets_proven_active_ge25": sum(1 for r in target_audits if r["target_m1_ge25_active_status"] == "PROVEN_ACTIVE"),
        "n_targets_proven_inactive_ge25": sum(1 for r in target_audits if r["target_m1_ge25_active_status"] == "PROVEN_INACTIVE"),
        "n_targets_input_unknown": sum(1 for r in target_audits if r["target_m1_ge25_active_status"] == "INPUT_UNKNOWN"),
        "all_targets_zero_non_msa_drift": all(len(r["changed_non_msa_keys"]) == 0 for r in target_audits),
        "all_targets_prot_cols_bit_identical": all(r["prot_columns_bit_identical"] and r["prot_extra_rows_pure_gap_ok"] for r in target_audits),
        "all_targets_le_2000_tokens": all(r["n_tokens"] <= 2000 for r in target_audits),
        "targets": target_audits,
    }
    if _RE_ISO_DATE.search(json.dumps(audit_obj, sort_keys=True)) is not None:
        raise RuntimeError("ERR_ISO_DATE_LEAK_IN_STEP2B_AUDIT")
    p_aud = out_dir / "card6_gate2_step2b_blind_rna_msa_and_tensor_audit_v1_nobody.json"
    sha_aud = _write_json_atomic_verified(p_aud, audit_obj)

    # 3. Strict File-Level Blind Inference Delivery Manifest for Gate 3 (zero reconciliation/cluster/PDB leakage!)
    allowlist: List[Dict[str, Any]] = [
        {"role": "blind_model_view", "path": str(mv_path), "sha256": mv_sha},
        {"role": "blind_prot_msa_index", "path": str(prot_msa_index_json), "sha256": prot_idx_sha},
        {"role": "blind_step2b_rna_msa_and_tensor_audit", "path": str(p_aud), "sha256": sha_aud},
    ]
    for ruid, rrec in sorted(rna_records_by_ruid.items()):
        ap = out_dir / rrec["clean_a3m_relpath"]
        allowlist.append({"role": f"blind_rna_a3m_{ruid}", "path": str(ap), "sha256": _sha256_file(ap)})
    for puid, prec in sorted(prot_idx["unique_proteins"].items()):
        for fn in ("pairing.a3m", "non_pairing.a3m"):
            pf = prot_dir / prec["files"][fn]["relpath"]
            allowlist.append({"role": f"blind_prot_msa_{puid}_{fn}", "path": str(pf), "sha256": _sha256_file(pf)})

    delivery_obj = {
        "schema": "phase5_card6_gate2_blind_inference_delivery_manifest_v1",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "delivery_boundary_rule": (
            "Gate 3 blind inference receives ONLY the explicit anonymized files listed in `blind_files_allowlist`; "
            "reconciliation ledgers, cluster graphs, and cmscan outputs are NEVER passed to Gate 3."
        ),
        "rfam_fasta_provenance_deviation_disclosure": {
            "path": str(rfam_fa),
            "sha256": rfam_fa_sha,
            "n_headers": 809140,
            "provenance_status": "UNKNOWN_UNVERIFIED_LOCAL_PREBUILT_FASTA_DEVIATION",
            "license_verified": False,
            "upstream_release_lineage_proven": False,
            "content_cutoff_proven": False,
            "target_derivative_exclusion_proven": False,
        },
        "protein_msa_contemporary_db_disclosure": prot_idx["third_party_submission_disclosure"],
        "n_allowlisted_files": len(allowlist),
        "blind_files_allowlist": allowlist,
    }
    p_del = out_dir / "card6_gate2_blind_inference_delivery_manifest_v1_nobody.json"
    sha_del = _write_json_atomic_verified(p_del, delivery_obj)
    return {
        "CARD6_GATE2_STEP2B_V1_OK": True,
        "n_targets": len(target_audits),
        "n_proven_active_ge25": audit_obj["n_targets_proven_active_ge25"],
        "n_proven_inactive_ge25": audit_obj["n_targets_proven_inactive_ge25"],
        "audit_sha256": sha_aud,
        "delivery_manifest_sha256": sha_del,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock_self_test", action="store_true")
    ap.add_argument("--run_live_step2b", action="store_true")
    ap.add_argument("--commit_json", type=str, default=None)
    ap.add_argument("--prot_msa_index", type=str, default=None)
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()
    if bool(args.mock_self_test) == bool(args.run_live_step2b):
        raise RuntimeError("ERR_EXACTLY_ONE_MODE_REQUIRED")

    f4 = _load_verified_mod(PINNED_FEAT_V4_PY, PINNED_FEAT_V4_SHA, "c5_feat_v4")
    lr_mod = _load_verified_mod(PINNED_LOCALREL_V3_PY, PINNED_LOCALREL_V3_SHA, "c6_localrel_v3")
    out_dir = Path(args.out_dir)
    if args.mock_self_test:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(json.dumps(run_mock_self_test(out_dir, f4, lr_mod), indent=2))
        return
    if not (args.commit_json and args.prot_msa_index):
        raise RuntimeError("ERR_LIVE_STEP2B_ARGS_REQUIRED")
    print(json.dumps(run_live_step2b(Path(args.commit_json), Path(args.prot_msa_index), out_dir, f4, lr_mod), indent=2))


if __name__ == "__main__":
    main()
