"""Dual Input Adapters (`interface305` S10/S5 Bank + `eval_f0_v3` Bank) & Inference-Only BioTopology.

CRITICAL ZERO-LEAKAGE DESIGN:
  1. `load_target_inference(...)` NEVER reads `labels/` or `<tag>_eval.json`.
  2. `load_inference_topology(bioassembly_pkl)` reads ONLY input sequence, token/atom types,
     atom names, residue numbering, and covalent input bond topology — it NEVER touches
     `atom_array.coord` (GT coordinates) or `atom_array.is_resolved` (GT resolution mask)!
  3. `load_target_labels(...)` is strictly separate and invoked ONLY during training folds
     and post-freeze evaluation!
"""
from __future__ import annotations
import os

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts import (
    DEFAULT_OOF_MANIFEST,
    GROUP_KEY,
    LABEL_Y_COLUMNS,
    LEGACY_ROOT,
    PRIMARY_COLUMNS,
    assert_not_forbidden_path,
    assert_pre_cutoff_date,
    sha256_file,
)

PROTENIX_V3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
V2_CORE = str(LEGACY_ROOT / "work_protenix_v1_0630_20261226/v2_clean/core")
P2_DATA = str(LEGACY_ROOT / "work_phase2_20261225/p2_data")

_PURINE_RESNAMES = frozenset({"A", "G", "RA", "RG", "ADE", "GUA", "DA", "DG"})
_PYRIMIDINE_RESNAMES = frozenset({"C", "U", "RC", "RU", "CYT", "URA", "T", "DT"})
_BACKBONE_ATOMS = frozenset({
    "P", "OP1", "OP2", "OP3", "O1P", "O2P", "O3P",
    "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'",
    "O5*", "C5*", "C4*", "O4*", "C3*", "O3*", "C2*", "O2*", "C1*",
})


@dataclass
class InferenceTopology:
    """Strictly inference-only atom & token topology (ZERO GT coords, ZERO GT masks)."""

    pdb_id: str
    n_tokens: int
    n_atoms: int
    atom_to_token: np.ndarray          # int64 [A]
    token_asym_id: np.ndarray          # int64 [L]
    token_type: np.ndarray             # int64 [L]  (0=prot, 1=rna, 2=dna, 3=lig, 4=other)
    token_is_rna: np.ndarray           # bool [L]
    token_is_prot: np.ndarray          # bool [L]
    token_orig_res_pos: np.ndarray     # int64 [L]  0-based entity position
    token_entity_seq_sha: List[Optional[str]]  # len L
    orig_n_rna_chains: int
    c1p_atom_idx: np.ndarray           # int64 [L_rna] atom index of C1' per RNA token (-1 if absent)
    rna_token_indices: np.ndarray      # int64 [L_rna]
    base_anchor_idx: np.ndarray        # int64 [L_rna] atom index of N9/N1 per RNA token (-1 if absent)
    base_heavy_atoms: List[np.ndarray] # len L_rna: nucleobase non-backbone heavy atom indices
    covalent_o3p_pairs: np.ndarray     # int64 [M, 2] inference-only (O3', P) atom index pairs
    prot_ca_atom_idx: np.ndarray       # int64 [L_prot] CA atom index per protein token (-1 if absent)
    has_exact_atom_names: bool = True


@dataclass
class TargetInferenceRecord:
    """Strictly label-free candidate pool for a single target."""

    target_uid: str
    split: str
    domain: str
    comp_id: str
    xyz: np.ndarray                    # float32 [S_total, A, 3]
    atom_to_token: np.ndarray          # int64 [A]
    chain_id: np.ndarray               # int64 [L]
    token_type: np.ndarray             # int64 [L]
    draw_id: np.ndarray                # int64 [S_total]
    score: np.ndarray                  # float64 [S_total, F]
    present: np.ndarray                # bool [S_total, F]
    column_order: List[str]
    key_without_draw: Dict[str, Any]
    draw_coord_sha: List[str]
    atom_identity_sha256: str
    bioassembly_pkl: Optional[str] = None
    topology: Optional[InferenceTopology] = None


@dataclass
class TargetLabelRecord:
    """Strictly isolated ground-truth labels for a single target."""

    target_uid: str
    draw_id: np.ndarray                # int64 [S_total]
    draw_coord_sha: List[str]
    y: np.ndarray                      # float64 [S_total, 3] = [rna_lddt, iface_lddt, prot_lddt]
    valid: np.ndarray                  # bool [S_total, 3]
    extra_per_draw: Dict[str, np.ndarray] = field(default_factory=dict)


def _ensure_protenix_paths() -> None:
    if PROTENIX_V3 not in sys.path:
        sys.path.insert(0, PROTENIX_V3)
    for p in (V2_CORE, P2_DATA):
        if p not in sys.path:
            sys.path.append(p)


def load_inference_topology_from_bioassembly(bioassembly_pkl: Path, pdb_id: str) -> InferenceTopology:
    """Extract strictly inference-only topology from `bioassembly_pkl`.

    NEVER reads `atom_array.coord` or `atom_array.is_resolved`!
    """
    _ensure_protenix_paths()
    from v2_dataset import V2BioassemblyFeaturizer

    bio = V2BioassemblyFeaturizer.load_bioassembly(Path(bioassembly_pkl))
    ta, aa = bio["token_array"], bio["atom_array"]
    n_tok = len(ta)
    n_atom = len(aa)

    # Atom-to-token mapping directly from token_array atom_indices (zero GT!)
    atom_to_token = np.full(n_atom, -1, dtype=np.int64)
    tok_atom_lists = ta.get_annotation("atom_indices")
    for t_i, a_idxs in enumerate(tok_atom_lists):
        for a_i in a_idxs:
            atom_to_token[int(a_i)] = t_i

    cent_idx = np.asarray(ta.get_annotation("centre_atom_index"), dtype=np.int64)
    ca = aa[cent_idx]

    tok_is_rna = np.asarray(ca.is_rna, dtype=bool)
    tok_is_prot = np.asarray(ca.is_protein, dtype=bool)
    tok_is_dna = np.asarray(ca.is_dna, dtype=bool)
    tok_is_lig = np.asarray(ca.is_ligand, dtype=bool)
    tok_type = np.full(n_tok, 4, dtype=np.int64)
    tok_type[tok_is_prot] = 0
    tok_type[tok_is_rna] = 1
    tok_type[tok_is_dna] = 2
    tok_type[tok_is_lig] = 3

    token_asym_id = np.asarray(ca.asym_id_int, dtype=np.int64)
    # 0-based entity residue index matching `extract_gap_free_o3p_and_rna_geom` (`label_seq_id` first, then `res_id`, ZERO GT!)
    lseq = getattr(ca, "label_seq_id", None)
    seq_id_tok = np.full(n_tok, -1, dtype=np.int64)
    if lseq is not None:
        for t_i, val in enumerate(lseq):
            sv = str(val).strip()
            if sv.isdigit():
                seq_id_tok[t_i] = int(sv)
            else:
                try:
                    iv = int(ca.res_id[t_i])
                    if iv > 0:
                        seq_id_tok[t_i] = iv
                except Exception:
                    pass
    else:
        seq_id_tok = np.asarray(ca.res_id, dtype=np.int64)
    token_orig_res_pos = np.where(seq_id_tok > 0, seq_id_tok - 1, -1).astype(np.int64)
    tok_shas = list(V2BioassemblyFeaturizer._entity_rna_seq_shas(bio, ta, aa))
    orig_n_rna_chains = len({int(token_asym_id[t]) for t in range(n_tok) if tok_is_rna[t]})

    atom_names = [str(x).strip() for x in aa.atom_name]
    atom_resnames = [str(x).strip().upper() for x in aa.res_name]
    atom_elements = [str(x).strip().upper() for x in aa.element]
    atom_is_rna = np.asarray(aa.is_rna, dtype=bool)

    rna_toks = np.flatnonzero(tok_is_rna).astype(np.int64)
    c1p_list: List[int] = []
    anchor_list: List[int] = []
    base_heavy: List[np.ndarray] = []

    for t_i in rna_toks:
        a_idxs = [int(a) for a in tok_atom_lists[int(t_i)]]
        c1p = -1
        n9 = -1
        n1 = -1
        rn = ""
        b_atoms: List[int] = []
        for a in a_idxs:
            an = atom_names[a]
            if not rn:
                rn = atom_resnames[a]
            if an in ("C1'", "C1*"):
                c1p = a
            elif an == "N9":
                n9 = a
            elif an == "N1":
                n1 = a
            if an not in _BACKBONE_ATOMS and atom_elements[a] != "H":
                b_atoms.append(a)
        c1p_list.append(c1p)
        if rn in _PURINE_RESNAMES:
            anchor = n9 if n9 >= 0 else n1
        elif rn in _PYRIMIDINE_RESNAMES:
            anchor = n1 if n1 >= 0 else n9
        else:
            anchor = n9 if n9 >= 0 else n1
        anchor_list.append(anchor)
        base_heavy.append(np.asarray(b_atoms, dtype=np.int64))

    prot_toks = np.flatnonzero(tok_is_prot).astype(np.int64)
    prot_ca_list: List[int] = []
    for t_i in prot_toks:
        a_idxs = [int(a) for a in tok_atom_lists[int(t_i)]]
        ca_idx = -1
        for a in a_idxs:
            if atom_names[a] == "CA":
                ca_idx = a
                break
        if ca_idx < 0:
            ca_idx = int(cent_idx[int(t_i)])
        prot_ca_list.append(ca_idx)

    # Inference-only covalent O3'-P pairs: ONLY from input topology (NO `is_resolved`, NO `coord`!)
    cov_set = set()
    if getattr(aa, "bonds", None) is not None:
        raw_bonds = aa.bonds.as_array()
        if raw_bonds.size > 0:
            for a_raw, b_raw in raw_bonds[:, :2]:
                i, j = int(a_raw), int(b_raw)
                ni, nj = atom_names[i], atom_names[j]
                if nj == "O3'" and ni == "P":
                    i, j = j, i
                    ni, nj = nj, ni
                if ni == "O3'" and nj == "P" and atom_is_rna[i] and atom_is_rna[j]:
                    cov_set.add((i, j))
    else:
        # Fallback from consecutive residue numbers on same RNA asym_id (strictly input topology)
        o3_by_tok: Dict[int, int] = {}
        p_by_tok: Dict[int, int] = {}
        for t_i in rna_toks:
            for a in tok_atom_lists[int(t_i)]:
                a_int = int(a)
                if atom_names[a_int] == "O3'":
                    o3_by_tok[int(t_i)] = a_int
                elif atom_names[a_int] == "P":
                    p_by_tok[int(t_i)] = a_int
        for k in range(len(rna_toks) - 1):
            t1, t2 = int(rna_toks[k]), int(rna_toks[k + 1])
            if (
                token_asym_id[t1] == token_asym_id[t2]
                and token_orig_res_pos[t2] == token_orig_res_pos[t1] + 1
                and t1 in o3_by_tok
                and t2 in p_by_tok
            ):
                cov_set.add((o3_by_tok[t1], p_by_tok[t2]))

    cov_arr = (
        np.asarray(sorted(cov_set), dtype=np.int64).reshape(-1, 2)
        if cov_set
        else np.zeros((0, 2), dtype=np.int64)
    )

    return InferenceTopology(
        pdb_id=pdb_id.lower(),
        n_tokens=n_tok,
        n_atoms=n_atom,
        atom_to_token=atom_to_token,
        token_asym_id=token_asym_id,
        token_type=tok_type,
        token_is_rna=tok_is_rna,
        token_is_prot=tok_is_prot,
        token_orig_res_pos=token_orig_res_pos,
        token_entity_seq_sha=tok_shas,
        orig_n_rna_chains=orig_n_rna_chains,
        c1p_atom_idx=np.asarray(c1p_list, dtype=np.int64),
        rna_token_indices=rna_toks,
        base_anchor_idx=np.asarray(anchor_list, dtype=np.int64),
        base_heavy_atoms=base_heavy,
        covalent_o3p_pairs=cov_arr,
        prot_ca_atom_idx=np.asarray(prot_ca_list, dtype=np.int64),
        has_exact_atom_names=True,
    )


def build_fallback_topology(
    pdb_id: str,
    atom_to_token: np.ndarray,
    chain_id: np.ndarray,
    token_type: np.ndarray,
) -> InferenceTopology:
    """Fallback inference-only topology when `bioassembly_pkl` is unavailable (e.g. synthetic tests)."""
    n_tok = int(len(token_type))
    n_atom = int(len(atom_to_token))
    tok_is_rna = token_type == 1
    tok_is_prot = token_type == 0
    rna_toks = np.flatnonzero(tok_is_rna).astype(np.int64)
    prot_toks = np.flatnonzero(tok_is_prot).astype(np.int64)

    first_atom_by_tok = np.full(n_tok, -1, dtype=np.int64)
    for a_i, t_i in enumerate(atom_to_token):
        if 0 <= int(t_i) < n_tok and first_atom_by_tok[int(t_i)] < 0:
            first_atom_by_tok[int(t_i)] = a_i

    c1p = first_atom_by_tok[rna_toks]
    base_heavy = [np.flatnonzero(atom_to_token == int(t)).astype(np.int64) for t in rna_toks]
    prot_ca = first_atom_by_tok[prot_toks]

    return InferenceTopology(
        pdb_id=pdb_id.lower(),
        n_tokens=n_tok,
        n_atoms=n_atom,
        atom_to_token=atom_to_token.astype(np.int64),
        token_asym_id=chain_id.astype(np.int64),
        token_type=token_type.astype(np.int64),
        token_is_rna=tok_is_rna,
        token_is_prot=tok_is_prot,
        token_orig_res_pos=np.arange(n_tok, dtype=np.int64),
        token_entity_seq_sha=[None] * n_tok,
        orig_n_rna_chains=len(set(int(chain_id[t]) for t in rna_toks)),
        c1p_atom_idx=c1p,
        rna_token_indices=rna_toks,
        base_anchor_idx=c1p.copy(),
        base_heavy_atoms=base_heavy,
        covalent_o3p_pairs=np.zeros((0, 2), dtype=np.int64),
        prot_ca_atom_idx=prot_ca,
        has_exact_atom_names=False,
    )


def detect_bank_format(bank_dir: Path) -> str:
    bank_dir = Path(bank_dir)
    if (bank_dir / "targets").is_dir() and (bank_dir / "sidecars").is_dir():
        return "interface305"
    if list(bank_dir.glob("*.meta.json")) or (bank_dir / "predictions").is_dir():
        return "eval_f0_v3"
    raise ValueError(f"Cannot auto-detect bank format in {bank_dir}")


def load_inference_bank(
    bank_dir: Path,
    *,
    panel_rows: Optional[List[Dict[str, Any]]] = None,
    bank_format: str = "auto",
    load_bio_topology: bool = True,
    target_uids: Optional[Sequence[str]] = None,
    verify_npz_sha: bool = True,
) -> List[TargetInferenceRecord]:
    """Load strictly label-free target candidate pools from `interface305` or `eval_f0_v3` banks."""
    bank_dir = Path(bank_dir)
    assert_not_forbidden_path(bank_dir, context="bank_dir")
    fmt = detect_bank_format(bank_dir) if bank_format == "auto" else bank_format

    panel_by_pdb: Dict[str, Dict[str, Any]] = {}
    if panel_rows is not None:
        for r in panel_rows:
            p = str(r["pdb_id"]).lower()
            assert_pre_cutoff_date(r.get("release_date"), p)
            panel_by_pdb[p] = r

    wanted = {str(u).lower() for u in target_uids} if target_uids is not None else None
    records: List[TargetInferenceRecord] = []

    if fmt == "interface305":
        sidecar_dir = bank_dir / "sidecars"
        target_dir = bank_dir / "targets"
        for sc_p in sorted(sidecar_dir.glob("*.json")):
            uid = sc_p.stem.lower()
            if wanted is not None and uid not in wanted:
                continue
            sc = json.loads(sc_p.read_text(encoding="utf-8"))
            kw = sc["key_without_draw"]
            assert_not_forbidden_path(kw.get("split", ""), context="sidecar.split")
            if "source_meta" in sc:
                assert_pre_cutoff_date(sc["source_meta"].get("release_date"), uid)
            npz_p = target_dir / f"{uid}.npz"
            if not npz_p.is_file():
                raise FileNotFoundError(f"Missing target NPZ for {uid}: {npz_p}")
            if verify_npz_sha and sc.get("npz_sha"):
                actual = sha256_file(npz_p)
                if actual != sc["npz_sha"]:
                    raise RuntimeError(f"Target NPZ SHA mismatch on {uid}: {actual} != {sc['npz_sha']}")
            with np.load(npz_p, allow_pickle=False) as z:
                xyz = z["xyz"].astype(np.float32)
                a2t = z["atom_to_token"].astype(np.int64)
                cid = z["chain_id"].astype(np.int64)
                ttype = z["token_type"].astype(np.int64)
                did = z["draw_id"].astype(np.int64)
                score = z["score"].astype(np.float64)
                present = z["present"].astype(bool)
                atom_id_sha = str(z["atom_identity_sha256"].item())
            if sc.get("atom_identity_sha256") and atom_id_sha != sc["atom_identity_sha256"]:
                raise RuntimeError(f"atom_identity_sha256 mismatch between NPZ and sidecar on {uid}")
            assert xyz.ndim == 3 and xyz.shape[1] == len(a2t) and xyz.shape[2] == 3
            assert np.isfinite(xyz).all(), f"Non-finite predicted coords on {uid}"

            pkl_path: Optional[str] = None
            topo: Optional[InferenceTopology] = None
            if uid in panel_by_pdb and panel_by_pdb[uid].get("bioassembly_pkl"):
                pkl_path = str(panel_by_pdb[uid]["bioassembly_pkl"])
                if load_bio_topology and Path(pkl_path).is_file():
                    topo = load_inference_topology_from_bioassembly(Path(pkl_path), uid)
                    assert topo.n_atoms == xyz.shape[1] and topo.n_tokens == len(ttype), (
                        f"Bioassembly topology shape mismatch vs NPZ on {uid}: "
                        f"bio=({topo.n_tokens},{topo.n_atoms}) vs npz=({len(ttype)},{xyz.shape[1]})"
                    )
            if topo is None:
                topo = build_fallback_topology(uid, a2t, cid, ttype)

            records.append(
                TargetInferenceRecord(
                    target_uid=uid,
                    split=str(kw["split"]),
                    domain=str(sc["domain"]),
                    comp_id=str(sc[GROUP_KEY]),
                    xyz=xyz,
                    atom_to_token=a2t,
                    chain_id=cid,
                    token_type=ttype,
                    draw_id=did,
                    score=score,
                    present=present,
                    column_order=list(sc.get("column_order", PRIMARY_COLUMNS)),
                    key_without_draw=dict(kw),
                    draw_coord_sha=list(sc["draw_coord_sha"]),
                    atom_identity_sha256=atom_id_sha,
                    bioassembly_pkl=pkl_path,
                    topology=topo,
                )
            )
    elif fmt == "eval_f0_v3":
        pred_dir = bank_dir
        if not list(pred_dir.glob("*.meta.json")):
            # Allow passing parent out_dir containing predictions/<tag>/
            subdirs = [p for p in (bank_dir / "predictions").iterdir() if p.is_dir()]
            if len(subdirs) != 1:
                raise ValueError(f"Expected 1 tag subdir in {bank_dir / 'predictions'}, got {subdirs}")
            pred_dir = subdirs[0]
        for mp in sorted(pred_dir.glob("*.meta.json")):
            uid = mp.name.replace(".meta.json", "").lower()
            if wanted is not None and uid not in wanted:
                continue
            meta = json.loads(mp.read_text(encoding="utf-8"))
            npz_p = Path(meta.get("pred_npz", pred_dir / f"{uid}.npz"))
            if not npz_p.is_file():
                npz_p = pred_dir / f"{uid}.npz"
            if verify_npz_sha and meta.get("pred_npz_sha256"):
                actual = sha256_file(npz_p)
                if actual != meta["pred_npz_sha256"]:
                    raise RuntimeError(f"pred_npz SHA mismatch on {uid}")
            with np.load(npz_p, allow_pickle=False) as z:
                xyz = z["pred_coords"].astype(np.float32)
                rk = z["ranking_scores"].astype(np.float64)
            S = xyz.shape[0]
            # Build 5-column score matrix with explicit presence bitmap (only ranking_score guaranteed in eval_f0_v3)
            score = np.zeros((S, len(PRIMARY_COLUMNS)), dtype=np.float64)
            present = np.zeros((S, len(PRIMARY_COLUMNS)), dtype=bool)
            score[:, 0] = rk
            present[:, 0] = np.isfinite(rk)
            for col_i, col_name in enumerate(PRIMARY_COLUMNS[1:], start=1):
                if col_name in meta and len(meta[col_name]) == S:
                    arr = np.asarray(meta[col_name], dtype=np.float64)
                    score[:, col_i] = np.where(np.isfinite(arr), arr, 0.0)
                    present[:, col_i] = np.isfinite(arr)

            pr = panel_by_pdb.get(uid, {})
            pkl_path = pr.get("bioassembly_pkl")
            if not pkl_path or not Path(pkl_path).is_file():
                raise FileNotFoundError(
                    f"`eval_f0_v3` format requires `panel_rows` with valid `bioassembly_pkl` for `{uid}`"
                )
            topo = load_inference_topology_from_bioassembly(Path(pkl_path), uid)
            assert topo.n_atoms == xyz.shape[1], f"Atom count mismatch on {uid}"

            draw_shas = [
                np.ascontiguousarray(xyz[s], dtype=np.float32).tobytes()
                for s in range(S)
            ]
            import hashlib
            draw_coord_sha = [hashlib.sha256(b).hexdigest() for b in draw_shas]
            comp_id = str(meta.get("comp_id") or pr.get(GROUP_KEY) or "")
            assert comp_id, f"Missing comp_id on {uid}"

            records.append(
                TargetInferenceRecord(
                    target_uid=uid,
                    split=str(pr.get("inner_val_v3_split", "f0_dev_screen")),
                    domain=str(meta.get("domain", pr.get("domain", "RNA"))),
                    comp_id=comp_id,
                    xyz=xyz,
                    atom_to_token=topo.atom_to_token,
                    chain_id=topo.token_asym_id,
                    token_type=topo.token_type,
                    draw_id=np.arange(S, dtype=np.int64),
                    score=score,
                    present=present,
                    column_order=list(PRIMARY_COLUMNS),
                    key_without_draw={
                        "run_config_sha256": str(meta.get("input_sha256", "")),
                        "split": str(pr.get("inner_val_v3_split", "f0_dev_screen")),
                        "target_uid": uid,
                        "seed": 0,
                    },
                    draw_coord_sha=draw_coord_sha,
                    atom_identity_sha256=str(meta.get("input_sha256", "")),
                    bioassembly_pkl=str(pkl_path),
                    topology=topo,
                )
            )
    else:
        raise ValueError(f"Unsupported bank_format: {fmt}")

    return records


def load_isolated_labels(
    bank_dir: Path,
    target_uids: Sequence[str],
    *,
    bank_format: str = "auto",
    eval_json_path: Optional[Path] = None,
    expected_draw_coord_shas: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, TargetLabelRecord]:
    """Load strictly isolated ground-truth labels (ONLY for training folds or post-freeze evaluation)."""
    bank_dir = Path(bank_dir)
    assert_not_forbidden_path(bank_dir, context="labels_bank_dir")
    fmt = detect_bank_format(bank_dir) if bank_format == "auto" else bank_format
    labels: Dict[str, TargetLabelRecord] = {}

    if fmt == "interface305":
        lbl_dir = bank_dir / "labels"
        for uid_raw in target_uids:
            uid = str(uid_raw).lower()
            npz_p = lbl_dir / f"{uid}.labels.npz"
            js_p = lbl_dir / f"{uid}.labels.json"
            if not npz_p.is_file():
                raise FileNotFoundError(f"Missing label NPZ for {uid}: {npz_p}")
            with np.load(npz_p, allow_pickle=False) as z:
                did = z["draw_id"].astype(np.int64)
                dsha = [str(x) for x in z["draw_coord_sha256"].tolist()]
                y = z["y"].astype(np.float64)
                valid = z["valid"].astype(bool)
            if expected_draw_coord_shas is not None and uid in expected_draw_coord_shas:
                exp = expected_draw_coord_shas[uid]
                assert dsha[: len(exp)] == exp[: len(dsha)], f"draw_coord_sha mismatch between target & labels on {uid}!"
            extra: Dict[str, np.ndarray] = {}
            if js_p.is_file():
                lj = json.loads(js_p.read_text(encoding="utf-8"))
                # Optional per-draw diagnostic fields if present
                if isinstance(lj.get("draws"), list):
                    for key in ("clash_lt2_per_atom", "o3p_covalent_bad_frac", "rna_c1_rmsd"):
                        if all(key in d for d in lj["draws"]):
                            extra[key] = np.asarray(
                                [np.nan if d[key] is None else float(d[key]) for d in lj["draws"]],
                                dtype=np.float64,
                            )
            labels[uid] = TargetLabelRecord(
                target_uid=uid,
                draw_id=did,
                draw_coord_sha=dsha,
                y=y,
                valid=valid,
                extra_per_draw=extra,
            )
    elif fmt == "eval_f0_v3":
        if eval_json_path is None:
            cands = sorted(bank_dir.glob("*_eval.json"))
            if not cands:
                cands = sorted(bank_dir.parent.parent.glob("*_eval.json"))
            if len(cands) != 1:
                raise ValueError(f"Specify `eval_json_path` explicitly; candidates={cands}")
            eval_json_path = cands[0]
        assert_not_forbidden_path(eval_json_path, context="eval_json_path")
        ev = json.loads(Path(eval_json_path).read_text(encoding="utf-8"))
        by_pdb = {str(r["pdb_id"]).lower(): r for r in ev["records"]}
        for uid_raw in target_uids:
            uid = str(uid_raw).lower()
            r = by_pdb[uid]
            samps = r["samples"]
            S = len(samps)
            y = np.zeros((S, 3), dtype=np.float64)
            valid = np.zeros((S, 3), dtype=bool)
            for s_i, sm in enumerate(samps):
                for c_i, ck in enumerate(LABEL_Y_COLUMNS):
                    val = sm.get(ck)
                    if val is not None and np.isfinite(val):
                        y[s_i, c_i] = float(val)
                        valid[s_i, c_i] = True
            extra = {}
            for key in ("clash_lt2_per_atom", "o3p_covalent_bad_frac", "rna_c1_rmsd", "complex_lddt"):
                extra[key] = np.asarray(
                    [np.nan if sm.get(key) is None else float(sm[key]) for sm in samps],
                    dtype=np.float64,
                )
            dsha = expected_draw_coord_shas[uid] if (expected_draw_coord_shas and uid in expected_draw_coord_shas) else [""] * S
            labels[uid] = TargetLabelRecord(
                target_uid=uid,
                draw_id=np.arange(S, dtype=np.int64),
                draw_coord_sha=list(dsha),
                y=y,
                valid=valid,
                extra_per_draw=extra,
            )
    else:
        raise ValueError(f"Unsupported bank_format: {fmt}")

    return labels
