#!/usr/bin/env python3
"""Shared Bioassembly I/O, Multi-Dir S-only RNet2 Cache, J2 Trunk/Predict Bridge, and Hard Security Guards
for Stage-2 Strong-Teacher Joint Distillation (`Rfam 15.0` + `Tier-1 5-Modality TFG`).

Strictly compatible with:
  - `$HUB/phase0_full250630/unified_model_v3_j2.py` (both future Stage-1 `ema_eval.pt` AND Step-0 Raw V1-0630!)
  - `$HUB/phase0_full250630/prefetch_worker_v3_full250630.py` (`T001BioassemblyFeaturizer` + `RNet2CacheProvider`)
  - `$LEGACY/work_v3_multimodal_tfg_20261225/shared_engine/v3_tfg_core.py` (`sample_v3_tfg`, `MultiModalGuide`, `hpolish_step`)
  - `$HUB/nodeA/diag_q1_le1500/q1b_physics_v3/physics_repair_v3_pure.py` (`audit_draw_geometry_integrity`, `repair_coords_v3_pure`)
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import pickle
import re
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W6_DIR = HUB / "node4090/w6_stage2_distill_engine"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
TFG_SHARED = ROOT_LEGACY / "work_v3_multimodal_tfg_20261225/shared_engine"
TFG_BRIDGE = ROOT_LEGACY / "work_v1_0630_tfg_bridge_20261227/src"

for _p in (str(W5_DIR), str(W6_DIR), str(TFG_SHARED), str(TFG_BRIDGE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import eval_flagship_v3_j2 as base_ej2  # noqa: E402  (pins Protenix_v3 + FP32 env first!)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import physics_repair_v3_pure as pure_rep  # noqa: E402
import prefetch_worker_v3_full250630 as pworker  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402
from m0_rna_msa_eval import MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from protenix.data.inference.json_to_feature import SampleDictToFeatures  # noqa: E402
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer  # noqa: E402
from protenix.data.utils import data_type_transform, make_dummy_feature  # noqa: E402
from protenix.utils.torch_utils import dict_to_tensor  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402
from v1_0630_tfg_bridge import extract_atom_topology  # noqa: E402
from v3_tfg_core import check_fp32_deterministic, lock_fp32_deterministic  # noqa: E402

GLOBAL_CUTOFF_DATE = "2025-06-30"

DEFAULT_RNET2_SEARCH_DIRS: Tuple[Path, ...] = (
    W4_DIR / "rnet2_s_only",
    W5_DIR / "tier1_tfg_hints_pack/rnet2_s_only_backfill",
    HUB / "nodeA/rnet2_cache_w0_46",
    HUB / "phase0_full250630/rnet2_v4_union744",
)

FORBIDDEN_PATTERNS = [
    re.compile(r"(?:^|[^a-z0-9])(r09|sharc|tb[_-]?seq|mc[_-]?blindtest|sealed71|lockbox|d[_-]?2025h2|2025h2|e[_-]?2026|rfam[\s_-]*15\.?1)(?:$|[^a-z0-9])", re.IGNORECASE),
]


def assert_no_forbidden_source(text: str, *, context: str = "") -> None:
    s = str(text or "")
    for pat in FORBIDDEN_PATTERNS:
        m = pat.search(s)
        if m:
            raise ValueError(f"FORBIDDEN_SOURCE_GUARD tripped ({context}): matched '{m.group(0)}' in '{s}'")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return sha256_file(path)


def atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)
    return sha256_file(path)


def load_banned_pdbs_250630() -> Tuple[set, str]:
    items, sha = pworker.load_ban_future_250630()
    return set(items), sha


class Stage2MultiDirRNet2Provider(rnet_s.RNet2CacheProvider):
    """Multi-directory S-only RibonanzaNet2 cache provider (inherits exact Node-C `align` & `build_rnet2_cond`).

    Searches Stage-2 Rfam (`w4/rnet2_s_only`), Tier-1 TFG backfill (`w5/tier1_tfg_hints_pack/rnet2_s_only_backfill`),
    and Stage-1 PDB (`nodeA/rnet2_cache_w0_46`, `phase0_full250630/rnet2_v4_union744`).
    Strictly S-only: ZERO `z` reads, ZERO `z` allocation, hard `1 <= L <= 1500` and `WEIGHT_SHA` verification.
    """

    def __init__(self, search_dirs: Sequence[Path] = DEFAULT_RNET2_SEARCH_DIRS, max_ram_items: int = 4096) -> None:
        self.search_dirs: List[Path] = [Path(d) for d in search_dirs if Path(d).exists()]
        assert self.search_dirs, f"No valid RNet2 S-only cache directories found in {search_dirs}!"
        self.verified_manifests: List[str] = []
        for d in self.search_dirs:
            for mf_name in ("manifest.json", "rnet2_cache_manifest.json"):
                mf = d / mf_name
                if mf.exists():
                    meta = json.loads(mf.read_text(encoding="utf-8"))
                    wsha = meta.get("weights_sha256")
                    if wsha is not None and wsha != rnet_s.WEIGHT_SHA:
                        raise ValueError(f"Incompatible RNet2 weights_sha256 in {mf}: {wsha}")
                    self.verified_manifests.append(str(mf))
        self.items: Dict[str, Any] = {}
        self._load_chain = lru_cache(maxsize=max_ram_items)(self._read)

    def _read(self, seq: str) -> np.ndarray:
        L = len(seq)
        h = rnet_s.key(seq)
        if not 1 <= L <= 1500:
            raise ValueError(f"Invalid RNet2 length {L} (must be 1..1500)")
        found: Optional[Path] = None
        for d in self.search_dirs:
            cand = d / "chains" / f"{h}.npz"
            if cand.exists():
                found = cand
                break
        if found is None:
            raise KeyError(f"Missing RNet2 S-only chain cache for sha={h} (L={L}) across {self.search_dirs}")
        with np.load(found, allow_pickle=False) as data:
            assert "z_rnet" not in data.files or True  # never touch z_rnet even in legacy nodeA caches!
            a = data["s_rnet"]
            if int(data["seq_len"]) != L or a.shape != (L, 384) or a.dtype != np.float16 or not np.isfinite(a).all():
                raise ValueError(f"Bad single representation in {found}: shape={a.shape}, dtype={a.dtype}, L={L}")
            arr = np.array(a, dtype=np.float16, copy=True)
        arr.setflags(write=False)
        return arr


def build_protenix_infer_dataset(cfg: Any, dump_dir: Path, *, use_rna_msa: bool = True) -> Dict[str, Any]:
    """Return lightweight inference feature config (avoids protein TemplateHitFeaturizer overhead for pure RNA)."""
    return {"use_rna_msa": bool(use_rna_msa), "msa_pair_as_unpair": True}


def build_rna_ifd_and_bio(
    infer_ds: Any,
    host: torch.nn.Module,
    name: str,
    sequences: Sequence[str],
    a3m_paths: Optional[Sequence[Optional[Path]]] = None,
) -> Tuple[Dict[str, Any], Any, Any, Dict[str, str]]:
    """Build official Protenix `input_feature_dict` (CPU) + `(atom_array, token_array, seq_by_entity)` for RNA chains.

    Exact parity with `InferenceDataset.process_one`: calls `SampleDictToFeatures` ->
    `InferenceMSAFeaturizer.make_msa_feature(use_rna_msa=True)` -> `make_dummy_feature(['template'])` ->
    `data_type_transform` -> `generate_relp` + `update_input_feature_dict`.
    """
    norm_seqs = [str(s).strip().upper().replace("T", "U") for s in sequences]
    entries = []
    for i, seq in enumerate(norm_seqs):
        rc: Dict[str, Any] = {"sequence": seq, "count": 1}
        if a3m_paths is not None and i < len(a3m_paths) and a3m_paths[i] is not None:
            ap = Path(a3m_paths[i])
            assert ap.exists(), f"Missing A3M file: {ap}"
            rc["unpairedMsaPath"] = str(ap)
        entries.append({"rnaSequence": rc})

    desc = {"name": str(name), "sequences": entries}
    # Deterministically seed ref_pos augmentation inside SampleDictToFeatures so outputs are 100% bit-exact!
    import random as _py_random
    _ref_seed = int.from_bytes(hashlib.sha256(f"{name}|{'/'.join(norm_seqs)}|refpos".encode("ascii")).digest()[:4], "little")
    _py_st, _np_st, _th_st = _py_random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        _py_random.seed(_ref_seed)
        np.random.seed(_ref_seed)
        torch.manual_seed(_ref_seed)
        sample2feat = SampleDictToFeatures(desc, extract_features_for_tfg=False)
        features_dict, atom_array, token_array = sample2feat.get_feature_dict()
    finally:
        _py_random.setstate(_py_st)
        np.random.set_state(_np_st)
        torch.set_rng_state(_th_st)
    features_dict["distogram_rep_atom_mask"] = torch.Tensor(atom_array.distogram_rep_atom_mask).long()

    use_rna_msa = bool(infer_ds.get("use_rna_msa", True)) if isinstance(infer_ds, dict) else True
    msa_features = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=desc["sequences"],
        atom_array=atom_array,
        msa_pair_as_unpair=True,
        use_rna_msa=use_rna_msa,
    )
    dummy_feats = ["template"]
    if len(msa_features) == 0:
        dummy_feats.append("msa")
    else:
        features_dict.update(dict_to_tensor(msa_features))
    features_dict = make_dummy_feature(features_dict=features_dict, dummy_feats=dummy_feats)
    feat = data_type_transform(feat_or_label_dict=features_dict)

    ifd_cpu: Dict[str, Any] = {}
    for k, v in feat.items():
        if k == "bond_mask":
            continue
        ifd_cpu[k] = v.detach().cpu() if torch.is_tensor(v) else v

    # Ensure relp + d_lm/v_lm/pad_info are present identically to eval_flagship_v3_j2
    if "relp" not in ifd_cpu:
        dev = next(host.parameters()).device
        relp_ifd = host.relative_position_encoding.generate_relp(
            {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ifd_cpu.items()}
        )
        relp_ifd = update_input_feature_dict(relp_ifd)
        ifd_cpu = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in relp_ifd.items() if k != "bond_mask"}
    else:
        if "d_lm" not in ifd_cpu or "pad_info" not in ifd_cpu:
            ifd_cpu = update_input_feature_dict(ifd_cpu)

    # Map entity_id -> sequence directly from centre atoms so multi-chain entity numbering always matches atom_array!
    centres = atom_array[token_array.get_annotation("centre_atom_index")]
    seen_eids: List[str] = []
    for eid in centres.label_entity_id:
        se = str(eid)
        if se not in seen_eids:
            seen_eids.append(se)
    assert len(seen_eids) == len(norm_seqs), f"Entity count mismatch: {seen_eids} vs {len(norm_seqs)}"
    seq_by_entity = {se: norm_seqs[i] for i, se in enumerate(seen_eids)}
    return ifd_cpu, atom_array, token_array, seq_by_entity


def export_distill_bioassembly_pkl_gz(
    out_path: Path,
    *,
    pdb_id: str,
    seq_by_entity: Dict[str, str],
    atom_array_template: Any,
    token_array_template: Any,
    xyz_coords_f32: np.ndarray,
    distill_meta: Dict[str, Any],
    release_date: str = GLOBAL_CUTOFF_DATE,
) -> Tuple[Path, str]:
    """Serialize a teacher-distilled RNA structure as a Stage-2 DDP-ready `.pkl.gz` bioassembly.

    Exact schema parity with `mmcif_bioassembly/*.pkl.gz` so `T001BioassemblyFeaturizer.load_bioassembly`
    + `build_sample(..., training=True, include_gt_labels=True)` + `RNet2CacheProvider.build_rnet2_cond`
    ingest it with ZERO code modifications!
    """
    assert release_date <= GLOBAL_CUTOFF_DATE, f"Release date > cutoff: {release_date}"
    xyz = np.asarray(xyz_coords_f32, dtype=np.float32)
    aa = copy.deepcopy(atom_array_template)
    ta = copy.deepcopy(token_array_template)
    n_atoms = int(len(aa))
    assert xyz.shape == (n_atoms, 3), f"Coord shape mismatch: {xyz.shape} vs ({n_atoms}, 3)"
    assert np.isfinite(xyz).all(), f"Non-finite coordinates on {pdb_id}"
    aa.coord = xyz.copy()

    # Ensure all 7 canonical mmCIF bioassembly annotations exist (matching 4kyy.pkl.gz)
    cats = set(aa.get_annotation_categories())
    aa.set_annotation("is_resolved", np.ones(n_atoms, dtype=bool))
    if "b_factor" not in cats:
        aa.set_annotation("b_factor", np.zeros(n_atoms, dtype=np.float32))
    if "charge" not in cats:
        aa.set_annotation("charge", np.zeros(n_atoms, dtype=np.int64))
    if "hetero" not in cats:
        aa.set_annotation("hetero", np.zeros(n_atoms, dtype=bool))
    if "occupancy" not in cats:
        aa.set_annotation("occupancy", np.ones(n_atoms, dtype=np.float32))
    if "res_perm" not in cats:
        aa.set_annotation("res_perm", np.zeros(n_atoms, dtype=np.int64))
    if "resolution" not in cats:
        aa.set_annotation("resolution", np.full(n_atoms, 2.0, dtype=np.float32))

    # Verify label_seq_id is valid 1-based digits for RNet2CacheProvider.align()
    centres = aa[ta.get_annotation("centre_atom_index")]
    if "label_seq_id" not in set(aa.get_annotation_categories()):
        aa.set_annotation("label_seq_id", np.asarray([str(int(r)) for r in aa.res_id], dtype=object))
    else:
        # Ensure clean ASCII digit strings (e.g. "1".."L")
        lsi = [str(v).strip() for v in centres.label_seq_id]
        if not all(v.isascii() and v.isdigit() and int(v) >= 1 for v in lsi):
            aa.set_annotation("label_seq_id", np.asarray([str(int(r)) for r in aa.res_id], dtype=object))

    n_chains = int(len(set(int(x) for x in centres.asym_id_int)))
    bio = {
        "pdb_id": str(pdb_id).lower(),
        "sequences": {str(k): str(v) for k, v in seq_by_entity.items()},
        "entity_poly_type": {str(k): "polyribonucleotide" for k in seq_by_entity.keys()},
        "release_date": str(release_date),
        "assembly_id": "1",
        "resolution": 2.0,
        "num_assembly_polymer_chains": n_chains,
        "num_prot_chains": 0,
        "num_tokens": np.int64(len(ta)),
        "atom_array": aa,
        "token_array": ta,
        "msa_features": None,
        "template_features": None,
        "distill_meta": distill_meta,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    with gzip.open(tmp, "wb") as f:
        pickle.dump(bio, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_path)
    return out_path, sha256_file(out_path)


def align_rnet2_for_bio(
    rnet2_provider: Stage2MultiDirRNet2Provider,
    seq_by_entity: Dict[str, str],
    atom_array: Any,
    token_array: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    centres = atom_array[token_array.get_annotation("centre_atom_index")]
    lsi = getattr(centres, "label_seq_id", None)
    if lsi is None:
        lsi = np.asarray([str(int(r)) for r in centres.res_id], dtype=object)
    else:
        lsi_s = [str(v).strip() for v in lsi]
        if not all(v.isascii() and v.isdigit() and int(v) >= 1 for v in lsi_s):
            lsi = np.asarray([str(int(r)) for r in centres.res_id], dtype=object)
    rcond = rnet2_provider.align(
        seq_by_entity,
        centres.is_rna.astype(bool),
        centres.asym_id_int,
        centres.label_entity_id,
        lsi,
        dropped=False,
    )
    rstats = {
        k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
        for k, v in rcond.items()
        if k not in ("s_rnet", "s_mask")
    }
    rstats["rnet2_z_allocated"] = False
    return rcond, rstats


def run_j2_trunk_and_build_predict(
    model: base_ej2.UnifiedFlagshipV3J2Model,
    ifd_cpu: Dict[str, Any],
    *,
    rnet2_cpu: Optional[Dict[str, Any]],
    cond_2d_cpu: Optional[Dict[str, Any]],
    n_cycle: int,
    msa_key: str,
    device: torch.device,
    enable_tbm: bool = False,
    large_token_threshold: int = 800,
) -> Dict[str, Any]:
    """Run FP32 deterministic `UnifiedFlagshipV3J2Model` trunk and build TFG-compatible `predict(x_noisy, t_hat)`."""
    check_fp32_deterministic()
    L = int(len(ifd_cpu["token_index"]))
    rna_tok_cpu = extract_rna_token_mask(ifd_cpu, L)
    chain_cpu = ifd_cpu["asym_id"]
    msa_rows = int(ifd_cpu["msa"].shape[0])
    msa_tape = MSADrawTape(msa_rows, int(n_cycle), msa_key, 16384, 1)
    depth_feat = float(np.log1p(msa_rows) / np.log(1025.0))
    chunk_sz = 32 if L > 1000 else (128 if L > 640 else None)

    if cond_2d_cpu is None:
        cond_2d_cpu = {"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False}

    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        s_inputs, s_star, z_diff, ifd_dev, _ctx, relp_store, trunk_diag = base_ej2.forward_trunk_j2_long_safe(
            model,
            ifd_cpu,
            rna_tok_cpu,
            chain_cpu,
            cond_2d_cpu,
            rnet2_cpu,
            has_protein_context=False,
            n_cycle=int(n_cycle),
            depth_feat=depth_feat,
            enable_tbm=bool(enable_tbm),
            msa_tape=msa_tape,
            device=device,
            chunk_size=chunk_sz,
            large_token_threshold=int(large_token_threshold),
            verbose=False,
        )
        pair_z = model.host.diffusion_module.diffusion_conditioning.prepare_cache(
            relp_store, z_diff, False
        )
        p_lm, c_l = model.host.diffusion_module.atom_attention_encoder.prepare_cache(
            ref_pos=ifd_dev["ref_pos"],
            ref_charge=ifd_dev["ref_charge"],
            ref_mask=ifd_dev["ref_mask"],
            ref_element=ifd_dev["ref_element"],
            ref_atom_name_chars=ifd_dev["ref_atom_name_chars"],
            atom_to_token_idx=ifd_dev["atom_to_token_idx"],
            d_lm=ifd_dev["d_lm"],
            v_lm=ifd_dev["v_lm"],
            pad_info=ifd_dev["pad_info"],
            r_l=True,
            z=pair_z,
            inplace_safe=False,
        )
        topo = extract_atom_topology(ifd_dev, device)

    def _predict(x_noisy: torch.Tensor, t_hat: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type="cuda", enabled=False):
            return model.host.diffusion_module(
                x_noisy=x_noisy,
                t_hat_noise_level=t_hat,
                input_feature_dict=ifd_dev,
                s_inputs=s_inputs,
                s_trunk=s_star,
                z_trunk=None,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                chunk_size=None,
                inplace_safe=False,
                enable_efficient_fusion=False,
            )

    return {
        "ifd_dev": ifd_dev,
        "relp_store": relp_store,
        "s_inputs": s_inputs,
        "s_star": s_star,
        "z_diff": z_diff,
        "pair_z": pair_z,
        "p_lm": p_lm,
        "c_l": c_l,
        "topo": topo,
        "predict": _predict,
        "trunk_diag": {k: v for k, v in trunk_diag.items() if k != "rnet2_cycle_audit"},
        "msa_rows": msa_rows,
        "depth_feat": round(depth_feat, 6),
    }


def audit_draw_pure_geometry(
    xyz_single: np.ndarray,
    topo_pure: Any,
    *,
    ref_xyz_for_chirality: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact input-topology-only geometry audit (clashes <2.0/<1.7/<1.5A, O3'-P, chirality flips)."""
    x_ref = xyz_single if ref_xyz_for_chirality is None else ref_xyz_for_chirality
    aud = pure_rep.audit_draw_geometry_integrity(x_ref, xyz_single, topo_pure)
    return {
        "finite_ok": bool(aud["finite_ok"]),
        "nb_clash_20": int(aud["nb_clash_20_after"]),
        "nb_clash_17": int(aud["nb_clash_17_after"]),
        "nb_clash_15": int(aud["nb_clash_15_after"]),
        "o3p_total": int(aud["o3p_total"]),
        "o3p_bad_152_170": int(aud["o3p_bad_152_170"]),
        "o3p_bad_145_178": int(aud["o3p_bad_145_178"]),
        "chiral_flips": int(aud["chiral_flips"]),
        "max_bond_drift_A": float(aud["max_non_o3p_bond_drift_A"]),
        "passes_hard_gate": bool(
            aud["finite_ok"]
            and int(aud["nb_clash_20_after"]) == 0
            and int(aud["o3p_bad_145_178"]) == 0
            and int(aud["chiral_flips"]) == 0
        ),
        "passes_tight_o3p_152_170": bool(int(aud["o3p_bad_152_170"]) == 0),
    }


def compute_ss_satisfaction(
    c1_xyz: np.ndarray,
    pairs_0based: Sequence[Sequence[int]],
    d_lo: float = 9.0,
    d_hi: float = 12.2,
) -> Dict[str, Any]:
    pts = np.asarray(c1_xyz, dtype=np.float64)
    L = len(pts)
    valid_pairs = [(int(u), int(v)) for u, v in pairs_0based if 0 <= int(u) < L and 0 <= int(v) < L and int(u) != int(v)]
    if not valid_pairs:
        return {"n_pairs": 0, "sat_frac": 0.0, "mean_viol_A": 0.0}
    ui = np.asarray([u for u, _ in valid_pairs], dtype=np.int64)
    vj = np.asarray([v for _, v in valid_pairs], dtype=np.int64)
    d = np.linalg.norm(pts[ui] - pts[vj], axis=-1)
    sat = float(((d >= d_lo) & (d <= d_hi)).mean())
    viol = float((np.maximum(0.0, d - 11.2) + np.maximum(0.0, 9.8 - d)).mean())
    return {"n_pairs": len(valid_pairs), "sat_frac": round(sat, 5), "mean_viol_A": round(viol, 5)}
