#!/usr/bin/env python3
"""Isolated CPU Spawn Prefetch Worker for RNA-Pro V3 Dual-H800 DDP Trainer.

Guarantees:
  - Hides CUDA devices BEFORE importing torch (zero accidental GPU context on CPU workers!).
  - Pins Protenix_v3 FIRST on sys.path and installs verified bitwise-exact `fast_msa_v3.install()`.
  - Enforces 1,692-PDB template ban union (5c735cfe...) + global cutoff 2025-06-30 + Q-60d.
  - Supports RFMcoFold-v3 physically zero-MSA OOF provider (`--use_rfm 1`) and
    RibonanzaNet2 0..46 weighted cache provider (`--use_rnet2 1`) independently.
  - Serializes CPU sample tensors in memory (`io.BytesIO`) so no `/dev/shm` files leak.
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
from typing import Any, Dict, Optional, Tuple

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
SHARED = HUB / "shared_code"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
DATA_PREP = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/data_prep"
INNER_V3 = ROOT_LEGACY / "work_node4090_rnapro_v2/inner_val_v3"

EXPECTED_BAN1692_SHA = "5c735cfeba49211b547d13dd47ccfe786fe4df2b02f6ce0ac0f7363d3d7c0f81"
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


def load_ban_1692() -> Tuple[list, str]:
    b1 = {x.strip().lower() for x in json.loads((V1 / "manifests/banned_template_pdbs_250630.json").read_text())}
    b2_obj = json.loads((INNER_V3 / "ban_pdbs_all_heldout.json").read_text())
    b2 = {x.strip().lower() for x in b2_obj["banned_all_historical_pdbs"]}
    union = sorted(b1 | b2)
    sha = hashlib.sha256(("\n".join(union) + "\n").encode("utf-8")).hexdigest()
    assert len(union) == 1692 and sha == EXPECTED_BAN1692_SHA, f"Ban1692 mismatch: len={len(union)} sha={sha}"
    return union, sha


def start_worker(cfg: Dict[str, Any]) -> None:
    """Initialize isolated CPU worker process."""
    scratch_dir = Path(cfg["scratch_dir"]) / f"cpu_{os.getpid()}"
    isolate_worker_env(scratch_dir)

    if P3 not in sys.path or sys.path[0] != P3:
        sys.path.insert(0, P3)
    for _p in (str(SHARED), str(HUB / "nodeA/code"), str(T001_CODE), str(V1 / "v1_core"), str(V2 / "core"), str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK)):
        if _p not in sys.path:
            sys.path.append(_p)

    import protenix
    assert str(protenix.__file__).startswith(P3), f"Worker wrong protenix: {protenix.__file__}"
    import numpy as np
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

    from t001_dataset import T001BioassemblyFeaturizer

    banned, ban_sha = load_ban_1692()
    assert ban_sha == EXPECTED_BAN1692_SHA

    rfm_provider = None
    if bool(cfg["use_rfm"]):
        from rfm_v3_provider import RFMv3PriorProvider
        rfm_provider = RFMv3PriorProvider(
            mode="train_oof",
            oof_manifest_json=Path(cfg["rfm_v3_manifest"]),
            routes_tsv=Path(cfg["routes_tsv"]),
            verified_asm_json=Path(cfg["rfm_v3_asm_json"]) if cfg.get("rfm_v3_asm_json") else None,
            audit_log_path=None,  # Main process logs consolidated RFM audit cleanly!
        )

    rnet2_provider = None
    if bool(cfg["use_rnet2"]):
        from rnet2_branch import RNet2CacheProvider
        rnet2_provider = RNet2CacheProvider(Path(cfg["rnet2_cache_dir"]))

    enable_rna_msa = bool(cfg["enable_rna_msa"])
    feat = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=banned,
        rna_msa_index_json=(DATA_PREP / "rt_rna_msa_whitelist_index_nodeB.json") if enable_rna_msa else None,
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


def fetch_slot(slot: Dict[str, Any]) -> Tuple[bytes, list, Optional[bytes], Dict[str, Any], float, int]:
    """Build one deterministic training sample (+ optional RibonanzaNet2 cond) in CPU memory."""
    t0 = time.perf_counter()
    torch = _STATE["torch"]
    cfg = _STATE["cfg"]
    feat = _STATE["feat"]
    rnet2_prov = _STATE["rnet2_provider"]

    bio = _get_bio(str(slot["bioassembly_pkl"]))
    tag = str(slot["slot_seed_tag"])
    crop_size = int(cfg["crop_size"])
    full_max_tokens = int(cfg["full_max_tokens"])
    safe_crop = bool(cfg["rnp_interface_safe_crop"])
    force_rna_msa = slot.get("force_rna_msa", False if not bool(cfg["enable_rna_msa"]) else None)

    sample = feat.build_sample(
        bio,
        domain=str(slot["domain"]),
        slot_seed_tag=tag,
        crop_size=crop_size,
        full_max_tokens=full_max_tokens,
        training=True,
        forbidden_centers=None,
        rnp_interface_safe_crop=safe_crop,
        force_rna_msa=force_rna_msa,
        include_gt_labels=True,
    )
    if sample["pdb_id"] != str(slot["pdb_id"]).lower():
        raise ValueError(f"Slot pdb mismatch: {sample['pdb_id']} != {slot['pdb_id']}")

    tpl_audit = json.loads(json.dumps(feat.template_featurizer._last_strict_audit, default=str, allow_nan=False))

    rnet2_bytes: Optional[bytes] = None
    rnet2_stats: Dict[str, Any] = {}
    if rnet2_prov is not None:
        rcond = rnet2_prov.build_rnet2_cond(
            bio,
            domain=str(slot["domain"]),
            slot_seed_tag=tag,
            crop_size=crop_size,
            full_max_tokens=full_max_tokens,
            training=True,
            rnp_interface_safe_crop=safe_crop,
            rnet2_drop_prob=float(cfg.get("rnet2_drop_prob", 0.15)),
            forbidden_centers=None,
        )
        assert len(rcond["s_mask"]) == int(sample["cropped_n_tokens"]), (
            f"RNet2 length mismatch: {len(rcond['s_mask'])} != {sample['cropped_n_tokens']}"
        )
        rnet2_stats = {
            "has_rnet2": bool(rcond["has_rnet2"]),
            "dropped_by_slot_p": bool(rcond["dropped_by_slot_p"]),
            "n_rna_tokens": int(rcond["n_rna_tokens"]),
            "n_valid_tokens": int(rcond["n_valid_tokens"]),
            "n_valid_pairs": int(rcond["n_valid_pairs"]),
            "n_masked_overlen": int(rcond["n_masked_overlen"]),
            "n_masked_dup": int(rcond["n_masked_dup"]),
            "n_masked_unverified_pos": int(rcond["n_masked_unverified_pos"]),
            "n_masked_unknown_base": int(rcond["n_masked_unknown_base"]),
        }
        rbuf = io.BytesIO()
        torch.save(rcond, rbuf)
        rnet2_bytes = rbuf.getvalue()

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU prefetch worker initialized CUDA!")

    buf = io.BytesIO()
    torch.save(sample, buf)
    rfm_prov = _STATE["rfm_provider"]
    audit_meta = {
        "rnet2_stats": rnet2_stats,
        "forbidden_rfm_reads": int(rfm_prov.forbidden_rfm_reads) if rfm_prov is not None else 0,
        "verification_failures": int(rfm_prov.verification_failures) if rfm_prov is not None else 0,
    }
    return buf.getvalue(), tpl_audit, rnet2_bytes, audit_meta, time.perf_counter() - t0, os.getpid()
