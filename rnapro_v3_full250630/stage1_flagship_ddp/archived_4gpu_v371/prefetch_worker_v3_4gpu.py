#!/usr/bin/env python3
"""Isolated CPU Spawn Prefetch Worker for Stage 1 Flagship V3 J2 (Full <=2025-06-30).

Contracts enforced:
  - Hides CUDA devices BEFORE importing torch (zero accidental GPU context in workers).
  - Pins Protenix_v3 FIRST on sys.path and installs bitwise-exact `fast_msa_v3.install()`.
  - Protein template ban list: ONLY post-2025-06-30 future blind sets (`banned_template_pdbs_250630.json`,
    1,399 PDBs, ZERO overlap with 8,515 main pool or 1,873 1-Hop pool!) + Q-60d + global cutoff 2025-06-30.
  - RNA MSA: ON via unified `rna_msa_index_v3_8515.json` (`99.25%` coverage, `drop=0.50`, independent RNG).
  - RFMcoFold-v4 OOF 2D Prior: `RFMv4PriorProvider(mode="train_oof")` (<=1024 full + 1025..1500 right-aligned
    1024/512 masked window + >1500 OFF, `drop=0.25`, `corrupt=0.20`).
  - S-only RibonanzaNet2 (`w0..46`): Node C accepted `rnet2_s_only_branch.RNet2CacheProvider` using
    `nodeA/rnet2_cache_w0_46` (3,805) + `nodeC_stage0/rnet2_v4_union743` (743) = 4,548/4,548 (100% <=1,500),
    ZERO `z` allocation anywhere, `drop=0.25` in training, `0.0` in eval.
  - `1-Hop` RBP protein-only micro-batch slots (`domain == "ONEHOP_RBP"`): exact `crop_onehop_nonrna_v1`
    with `target_entities` from frozen `schedule.json`, protein MSA + strict Q-60d protein templates,
    ZERO RNA MSA / RFM / RNet2 / RNA TBM.
  - Conditional Offline RNA TBM (`enable_tbm=True`, `step > 1750`, `domain == "RNA"`, `n_rna_chains == 1`):
    `provider347.Provider` + `provider347.attach_verified` (`drop=0.50`, `>=3` non-collinear anchors post-crop).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
SHARED = HUB / "shared_code"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
FLAGSHIP_DIR = V2 / "dev_post_waveB/flagship_v1_0630_ddp"
CODEX2_P346 = ROOT_LEGACY / "group_sync_20261218/work_codex2/phase0_346"

GLOBAL_CUTOFF_DATE = "2025-06-30"
_STATE: Dict[str, Any] = {}


def isolate_worker_env(scratch_root: Path) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(key, None)
    scratch_root.mkdir(parents=True, exist_ok=True)
    for key in (
        "HOME", "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
        "XDG_STATE_HOME", "TORCH_HOME", "TORCH_EXTENSIONS_DIR", "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "NUMBA_CACHE_DIR", "MPLCONFIGDIR",
    ):
        os.environ[key] = str(scratch_root)
    os.environ.update(
        PROTENIX_ROOT_DIR=str(RT),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    import tempfile
    tempfile.tempdir = str(scratch_root)


def load_ban_future_250630() -> Tuple[List[str], str]:
    """Load ONLY post-2025-06-30 future blind test PDB ban list (zero <=2025-06-30 training PDBs banned!)."""
    p = V1 / "manifests/banned_template_pdbs_250630.json"
    items = sorted({x.strip().lower() for x in json.loads(p.read_text(encoding="utf-8"))})
    sha = hashlib.sha256(("\n".join(items) + "\n").encode("utf-8")).hexdigest()
    assert len(items) == 1399, f"Unexpected future ban list size: {len(items)}"
    return items, sha


def start_worker(cfg: Dict[str, Any]) -> None:
    scratch_dir = Path(cfg["scratch_dir"]) / f"cpu_{os.getpid()}"
    isolate_worker_env(scratch_dir)

    if P3 not in sys.path or sys.path[0] != P3:
        sys.path.insert(0, P3)
    for _p in (
        str(PHASE0), str(NODEC_RNET), str(SHARED), str(FLAGSHIP_DIR),
        str(T001_CODE), str(V1 / "v1_core"), str(V2 / "core"),
        str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK), str(CODEX2_P346),
    ):
        if _p not in sys.path:
            sys.path.append(_p)

    import protenix
    assert str(protenix.__file__).startswith(P3), f"Worker wrong protenix: {protenix.__file__}"
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU worker unexpectedly initialized CUDA!")
    torch.set_num_threads(1)
    seed = int(cfg["seed"])
    torch.random.default_generator.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    import fast_msa_v3
    fast_msa_v3.install()

    from flagship_dataset import crop_onehop_nonrna_v1
    from p2_assembly_dataset import DataPipeline, Featurizer, data_type_transform, dict_to_tensor, make_dummy_feature
    from scipy.spatial.transform import Rotation
    from t001_dataset import T001BioassemblyFeaturizer, det_rng
    from v2_bridge import _extract_c1p_center_mask

    banned, ban_sha = load_ban_future_250630()

    rfm_provider = None
    if bool(cfg["use_rfm"]):
        from rfm_v4_provider import RFMv4PriorProvider
        rfm_provider = RFMv4PriorProvider(
            mode="train_oof",
            bindings_json=Path(cfg["rfm_v4_bindings"]),
            folds_jsonl=Path(cfg["folds_jsonl"]),
            audit_log_path=None,
        )

    rnet2_provider = None
    if bool(cfg["use_rnet2"]):
        import rnet2_s_only_branch as rnet_s
        rnet2_provider = rnet_s.RNet2CacheProvider(
            Path(cfg["rnet2_old_dir"]),
            Path(cfg["rnet2_delta_dir"]),
        )

    tbm_provider = None
    tbm_attach = None
    if bool(cfg.get("enable_tbm", False)):
        import provider347
        tbm_provider = provider347.Provider(
            Path(cfg["tbm_accepted_dir"]),
            str(cfg["tbm_build_id"]),
            str(cfg["tbm_catalog_sha256"]),
            rehearsal=bool(cfg.get("tbm_rehearsal", False)),
        )
        tbm_attach = provider347.attach_verified

    enable_rna_msa = bool(cfg["enable_rna_msa"])
    feat = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=banned,
        rna_msa_index_json=Path(cfg["rna_msa_index_json"]) if enable_rna_msa else None,
        rna_msa_raw_dir=(RT / "rna_msa/msas") if enable_rna_msa else None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=enable_rna_msa,
        rna_msa_drop_prob=float(cfg.get("rna_msa_drop_prob", 0.50)),
        rfm_drop_prob=float(cfg.get("rfm_drop_prob", 0.25)),
        rfm_corrupt_prob=float(cfg.get("rfm_corrupt_prob", 0.20)),
        stage="train",
        ref_pos_augment=True,
        global_cutoff_date=GLOBAL_CUTOFF_DATE,
    )

    _STATE.clear()
    _STATE.update(
        cfg=cfg,
        torch=torch,
        feat=feat,
        rfm_provider=rfm_provider,
        rnet2_provider=rnet2_provider,
        tbm_provider=tbm_provider,
        tbm_attach=tbm_attach,
        crop_onehop=crop_onehop_nonrna_v1,
        DataPipeline=DataPipeline,
        Featurizer=Featurizer,
        data_type_transform=data_type_transform,
        dict_to_tensor=dict_to_tensor,
        make_dummy_feature=make_dummy_feature,
        Rotation=Rotation,
        det_rng=det_rng,
        extract_c1p=_extract_c1p_center_mask,
        bio_lru=OrderedDict(),
        bio_lru_max=24,
    )


def _get_bio(pkl_path: str) -> Dict[str, Any]:
    lru: OrderedDict = _STATE["bio_lru"]
    if pkl_path in lru:
        lru.move_to_end(pkl_path)
        return lru[pkl_path]
    bio = _STATE["feat"].load_bioassembly(Path(pkl_path))
    lru[pkl_path] = bio
    if len(lru) > int(_STATE["bio_lru_max"]):
        lru.popitem(last=False)
    return bio


def _build_onehop_sample(bio: Dict[str, Any], slot: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], list]:
    """Build exact deterministic 1-Hop RBP protein-only sample matching crops347.py."""
    torch = _STATE["torch"]
    feat = _STATE["feat"]
    tag = str(slot["slot_seed_tag"])
    pdb_id = str(bio.get("pdb_id", "")).lower()
    crop_res = _STATE["crop_onehop"](
        bio,
        target_entities=slot["target_entities"],
        crop_size=int(cfg["crop_size"]),
        full_max_tokens=int(cfg["full_max_tokens"]),
        crop_seed_tag=f"{tag}|crop",
    )
    ta = crop_res["token_array"]
    aa = crop_res["atom_array"]
    sel_idx = crop_res["selected_token_indices"] if crop_res["is_cropped"] else None

    msa_raw = _STATE["DataPipeline"].get_msa_raw_features(
        bioassembly_dict=bio,
        selected_indices=sel_idx,
        msa_featurizer=feat.msa_featurizer_rna_off,
    )

    feat.template_featurizer._last_strict_audit.clear()
    of = feat.template_featurizer.online_featurizer
    orig_shuf = getattr(of, "_shuffle_top_k_prefiltered", None)
    orig_max_hits = getattr(of, "_max_hits", None)
    py_st = random.getstate()
    np_st = np.random.get_state()
    try:
        t_seed_i = int(_STATE["det_rng"](f"{tag}|prot_tpl").integers(0, 2**31 - 1))
        random.seed(t_seed_i)
        np.random.seed(t_seed_i)
        tpl_raw = _STATE["DataPipeline"].get_template_raw_features(
            bioassembly_dict=bio,
            selected_indices=sel_idx,
            template_featurizer=feat.template_featurizer,
        )
    finally:
        of._shuffle_top_k_prefiltered = orig_shuf
        of._max_hits = orig_max_hits
        random.setstate(py_st)
        np.random.set_state(np_st)

    tpl_audit = json.loads(json.dumps(feat.template_featurizer._last_strict_audit, default=str, allow_nan=False))

    featurizer = _STATE["Featurizer"](
        cropped_token_array=ta,
        cropped_atom_array=aa,
        ref_pos_augment=False,
        lig_atom_rename=False,
    )
    ifd = featurizer.get_all_input_features()
    labels = featurizer.get_labels()

    rng_ref = _STATE["det_rng"](f"{tag}|ref_aug")
    rp = ifd["ref_pos"].numpy().astype(np.float64, copy=True)
    uids = np.asarray(aa.ref_space_uid, dtype=np.int64)
    for uid in np.unique(uids):
        m_u = uids == uid
        pts = rp[m_u]
        pts = pts - pts.mean(axis=0, keepdims=True)
        trans = rng_ref.uniform(-1.0, 1.0, size=3)
        rot = _STATE["Rotation"].random(random_state=rng_ref).as_matrix()
        rp[m_u] = (pts + trans) @ rot.T
    ifd["ref_pos"] = torch.from_numpy(rp.astype(np.float32))

    dummy_feats: List[str] = []
    if not msa_raw:
        dummy_feats.append("msa")
    else:
        ifd.update(_STATE["dict_to_tensor"](msa_raw))
    if not tpl_raw:
        dummy_feats.append("template")
    else:
        ifd.update(_STATE["dict_to_tensor"](tpl_raw))
    ifd = _STATE["make_dummy_feature"](features_dict=ifd, dummy_feats=dummy_feats)
    ifd = _STATE["data_type_transform"](feat_or_label_dict=ifd)
    labels = _STATE["data_type_transform"](feat_or_label_dict=labels)

    ca = aa[ta.get_annotation("centre_atom_index")]
    seq_id_tok = ca.res_id.astype(np.int64)

    h_in = hashlib.sha256()
    h_in.update(f"onehop|{pdb_id}|{crop_res['crop_method']}|{len(ta)}".encode("utf-8"))
    if sel_idx is not None:
        h_in.update(np.asarray(sel_idx, dtype=np.int64).tobytes())
    h_in.update(ifd["msa"].numpy().tobytes())
    input_sha256 = h_in.hexdigest()[:16]

    sample = {
        "pdb_id": pdb_id,
        "release_date": str(bio.get("release_date", "")),
        "input_feature_dict": ifd,
        "token_orig_res_id": torch.from_numpy(seq_id_tok.astype(np.int64)),
        "atom_ref_uid": torch.from_numpy(np.asarray(aa.ref_space_uid, dtype=np.int64)),
        "cond_2d": {
            "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
            "prior_source": "onehop_off", "rfm_used": False, "corrupted": False, "swap_frac": 0.0,
        },
        "req_rna_msa": False,
        "rna_nonq_depth": 0,
        "depth_feat": 0.0,
        "is_cropped": bool(crop_res["is_cropped"]),
        "crop_method": str(crop_res["crop_method"]),
        "orig_has_protein": True,
        "orig_n_tokens": int(crop_res["orig_n_tokens"]),
        "orig_n_rna_chains": 0,
        "cropped_n_tokens": int(crop_res["cropped_n_tokens"]),
        "input_sha256": input_sha256,
        "gt_coords": labels["coordinate"].float(),
        "gt_atom_mask": labels["coordinate_mask"].float(),
        "train_o3p_pairs": torch.zeros((0, 2), dtype=torch.int64),
    }
    return sample, tpl_audit



def _compute_full_input_sha256(sample: Dict[str, Any], tpl_audit: Any, rnet2_cond: Optional[Dict[str, Any]]) -> str:
    """Comprehensive deterministic input digest covering tensors, masks, templates, RFM, and RNet2."""
    import torch
    h = hashlib.sha256()
    meta = {
        "pdb_id": str(sample.get("pdb_id", "")),
        "domain": str(sample.get("domain", "")),
        "crop_method": str(sample.get("crop_method", "")),
        "cropped_n_tokens": int(sample.get("cropped_n_tokens", 0)),
        "req_rna_msa": bool(sample.get("req_rna_msa", False)),
        "rna_nonq_depth": int(sample.get("rna_nonq_depth", 0)),
        "depth_feat_hex": float(sample.get("depth_feat", 0.0)).hex(),
        "tpl_audit": tpl_audit,
    }
    h.update(json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    ifd = sample.get("input_feature_dict") or {}
    for k in sorted(ifd.keys()):
        v = ifd[k]
        h.update(f"|ifd:{k}|".encode("utf-8"))
        if isinstance(v, torch.Tensor):
            arr = np.ascontiguousarray(v.detach().cpu().numpy())
            h.update(f"{arr.dtype}:{arr.shape}:".encode("ascii"))
            h.update(arr.tobytes())
        else:
            h.update(repr(v).encode("utf-8"))
    for tk in ("gt_coords", "gt_atom_mask", "token_orig_res_id", "atom_ref_uid", "train_o3p_pairs"):
        v = sample.get(tk)
        h.update(f"|samp:{tk}|".encode("utf-8"))
        if isinstance(v, torch.Tensor):
            arr = np.ascontiguousarray(v.detach().cpu().numpy())
            h.update(f"{arr.dtype}:{arr.shape}:".encode("ascii"))
            h.update(arr.tobytes())
    c2d = sample.get("cond_2d") or {}
    for k in sorted(c2d.keys()):
        v = c2d[k]
        h.update(f"|c2d:{k}|".encode("utf-8"))
        if isinstance(v, torch.Tensor):
            arr = np.ascontiguousarray(v.detach().cpu().numpy())
            h.update(f"{arr.dtype}:{arr.shape}:".encode("ascii"))
            h.update(arr.tobytes())
        else:
            h.update(repr(v).encode("utf-8"))
    if rnet2_cond is not None:
        for k in sorted(rnet2_cond.keys()):
            v = rnet2_cond[k]
            h.update(f"|rn:{k}|".encode("utf-8"))
            if isinstance(v, torch.Tensor):
                arr = np.ascontiguousarray(v.detach().cpu().numpy())
                h.update(f"{arr.dtype}:{arr.shape}:".encode("ascii"))
                h.update(arr.tobytes())
            else:
                h.update(repr(v).encode("utf-8"))
    return h.hexdigest()


def fetch_slot(slot: Dict[str, Any]) -> Tuple[bytes, list, Optional[bytes], Dict[str, Any], float, int]:
    """Build one deterministic Stage 1 sample with outer slot_seed_tag RNG isolation (`worker_cpu_v1`)."""
    torch = _STATE["torch"]
    tag = str(slot["slot_seed_tag"])
    py_st = random.getstate()
    np_st = np.random.get_state()
    th_st = torch.random.get_rng_state()
    outer_seed = int.from_bytes(hashlib.sha256(f"{tag}|worker_cpu_v1".encode("utf-8")).digest()[:4], "little")
    random.seed(outer_seed)
    np.random.seed(outer_seed)
    torch.random.default_generator.manual_seed(outer_seed)
    try:
        return _fetch_slot_inner(slot)
    finally:
        random.setstate(py_st)
        np.random.set_state(np_st)
        torch.random.set_rng_state(th_st)


def _fetch_slot_inner(slot: Dict[str, Any]) -> Tuple[bytes, list, Optional[bytes], Dict[str, Any], float, int]:
    """Build one deterministic Stage 1 sample (main RNA/RNP/MIXED or aux ONEHOP_RBP) in CPU memory."""
    t0 = time.perf_counter()
    torch = _STATE["torch"]
    cfg = _STATE["cfg"]
    feat = _STATE["feat"]
    rnet2_prov = _STATE["rnet2_provider"]
    tbm_prov = _STATE["tbm_provider"]
    tbm_attach = _STATE["tbm_attach"]

    bio = _get_bio(str(slot["bioassembly_pkl"]))
    tag = str(slot["slot_seed_tag"])
    domain = str(slot["domain"])

    rnet2_bytes: Optional[bytes] = None
    rcond_saved: Optional[Dict[str, Any]] = None
    rnet2_stats: Dict[str, Any] = {}
    tbm_stats: Dict[str, Any] = {"tbm_attempted": False, "tbm_has": False}

    if domain == "ONEHOP_RBP":
        sample, tpl_audit = _build_onehop_sample(bio, slot, cfg)
    else:
        crop_size = int(cfg["crop_size"])
        full_max_tokens = int(cfg["full_max_tokens"])
        safe_crop = bool(cfg["rnp_interface_safe_crop"])
        sample = feat.build_sample(
            bio,
            domain=domain,
            slot_seed_tag=tag,
            crop_size=crop_size,
            full_max_tokens=full_max_tokens,
            training=True,
            forbidden_centers=None,
            rnp_interface_safe_crop=safe_crop,
            force_rna_msa=None if bool(cfg["enable_rna_msa"]) else False,
            include_gt_labels=True,
        )
        if sample["pdb_id"] != str(slot["pdb_id"]).lower():
            raise ValueError(f"Slot pdb mismatch: {sample['pdb_id']} != {slot['pdb_id']}")
        tpl_audit = json.loads(json.dumps(feat.template_featurizer._last_strict_audit, default=str, allow_nan=False))

        # S-only RibonanzaNet2 alignment (ZERO z allocation!)
        if rnet2_prov is not None:
            rcond = rnet2_prov.build_rnet2_cond(
                bio,
                domain=domain,
                slot_seed_tag=tag,
                crop_size=crop_size,
                full_max_tokens=full_max_tokens,
                training=True,
                rnp_interface_safe_crop=safe_crop,
                rnet2_drop_prob=float(cfg.get("rnet2_drop_prob", 0.25)),
                forbidden_centers=None,
            )
            assert len(rcond["s_mask"]) == int(sample["cropped_n_tokens"])
            rnet2_stats = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
                           for k, v in rcond.items() if k not in ("s_rnet", "s_mask")}
            rcond_saved = rcond
            rbuf = io.BytesIO()
            torch.save(rcond, rbuf)
            rnet2_bytes = rbuf.getvalue()

        # Conditional Offline RNA TBM (ONLY if enabled, step > 1750, pure RNA single-chain!)
        if (
            tbm_prov is not None
            and tbm_attach is not None
            and int(slot["step"]) > 1750
            and domain == "RNA"
            and int(slot.get("n_rna_chains", 0)) == 1
        ):
            tbm_stats["tbm_attempted"] = True
            from t001_dataset import crop_bioassembly_v2
            crop_res = crop_bioassembly_v2(
                bio, domain=domain, crop_size=crop_size, full_max_tokens=full_max_tokens,
                crop_seed_tag=f"{tag}|crop", training=True, rnp_interface_safe_crop=safe_crop,
            )
            ta_c, aa_c = crop_res["token_array"], crop_res["atom_array"]
            ca_c = aa_c[ta_c.get_annotation("centre_atom_index")]
            tok_is_rna = ca_c.is_rna.astype(bool)
            tok_asym = ca_c.asym_id_int.astype(np.int64)
            tok_shas = feat._entity_rna_seq_shas(bio, ta_c, aa_c)
            tok_pos = np.where(sample["token_orig_res_id"].numpy() > 0, sample["token_orig_res_id"].numpy() - 1, -1).astype(np.int64)
            tok_c1p = _STATE["extract_c1p"](ta_c, aa_c)
            binding = {
                "slot_idx": int(slot["slot_idx"]),
                "pdb_id": str(slot["pdb_id"]).lower(),
                "token_is_rna": tok_is_rna,
                "token_asym_id": tok_asym,
                "token_entity_seq_sha": tok_shas,
                "token_orig_res_pos": tok_pos,
                "token_is_c1p_rep": tok_c1p,
            }
            ifd_out, tmeta = tbm_attach(
                tbm_prov, sample["input_feature_dict"], binding, slot,
                drop=float(cfg.get("tbm_drop_prob", 0.50)), training=True, zero_geom=False, enabled=True,
            )
            sample["input_feature_dict"] = ifd_out
            tbm_stats["tbm_has"] = bool(ifd_out.get("rna_tpl_has", False))
            tbm_stats["n_kept"] = len(tmeta.get("kept", []))
            tbm_stats["n_dropped"] = len(tmeta.get("dropped", []))

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU prefetch worker initialized CUDA!")

    buf = io.BytesIO()
    torch.save(sample, buf)
    rfm_prov = _STATE["rfm_provider"]
    full_input_sha = _compute_full_input_sha256(sample, tpl_audit, rcond_saved)
    audit_meta = {
        "rnet2_stats": rnet2_stats,
        "tbm_stats": tbm_stats,
        "full_input_sha256": full_input_sha,
        "rng_wrapper_version": "worker_cpu_v1",
        "forbidden_rfm_reads": int(rfm_prov.forbidden_rfm_reads) if rfm_prov is not None else 0,
        "verification_failures": int(rfm_prov.verification_failures) if rfm_prov is not None else 0,
    }
    return buf.getvalue(), tpl_audit, rnet2_bytes, audit_meta, time.perf_counter() - t0, os.getpid()
