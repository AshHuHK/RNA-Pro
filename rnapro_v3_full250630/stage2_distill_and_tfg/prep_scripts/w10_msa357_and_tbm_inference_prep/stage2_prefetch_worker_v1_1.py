#!/usr/bin/env python3
"""W10 Task 1 Upgrade (`stage2_prefetch_worker_v1_1.py`, clean copy in `w10_msa357_and_tbm_inference_prep/`):
Upgrades `w7/stage2_prefetch_worker.py` WITHOUT modifying any locked vault (`w4..w9/`).

Changes vs v1.0:
  1. Pins literal-sequence `rna_msa_sequence357.json` (`SHA-256 = ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb`)
     inside `start_worker()` (fail-closed against legacy hash-key `rna_msa_index_v3_8515.json` unless
     `allow_custom_rna_msa_index=True` is explicitly set).
  2. Exposes explicit RNA MSA telemetry (`req_rna_msa`, `rna_nonq_depth`, `depth_feat`, `rna_msa_index_sha256`)
     inside `audit_meta` returned by `fetch_slot()` for direct Stage-2 worker & DDP step logging.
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
SHARED = HUB / "shared_code"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W6_DIR = HUB / "node4090/w6_stage2_distill_engine"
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
P348_DIR = ROOT_LEGACY / "group_sync_20261218/work_codex2/phase0_348"

GLOBAL_CUTOFF_DATE = "2025-06-30"
DEFAULT_RNA_MSA_357_JSON = PHASE0 / "stage0_shards/rna_msa_sequence357.json"
EXPECTED_RNA_MSA_357_SHA = "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"
_STATE: Dict[str, Any] = {}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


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
    p = V1 / "manifests/banned_template_pdbs_250630.json"
    items = sorted({x.strip().lower() for x in json.loads(p.read_text(encoding="utf-8"))})
    sha = hashlib.sha256(("\n".join(items) + "\n").encode("utf-8")).hexdigest()
    assert len(items) == 1399, f"Unexpected future ban list size: {len(items)}"
    return items, sha


class DualRouteRFMv4Provider:
    """Routes Real-PDB slots to strict OOF `RFMv4PriorProvider` and Stage-2 Rfam/Tier-1 slots to Full `RFMv4PriorProvider`."""

    def __init__(
        self,
        *,
        oof_provider: Optional[Any] = None,
        stage2_full_provider: Optional[Any] = None,
    ) -> None:
        self.oof_provider = oof_provider
        self.stage2_full_provider = stage2_full_provider

    @property
    def forbidden_rfm_reads(self) -> int:
        return (
            (int(self.oof_provider.forbidden_rfm_reads) if self.oof_provider is not None else 0)
            + (int(self.stage2_full_provider.forbidden_rfm_reads) if self.stage2_full_provider is not None else 0)
        )

    @property
    def verification_failures(self) -> int:
        return (
            (int(self.oof_provider.verification_failures) if self.oof_provider is not None else 0)
            + (int(self.stage2_full_provider.verification_failures) if self.stage2_full_provider is not None else 0)
        )

    def build_cond(self, *, pdb_id: str, **kwargs: Any) -> Dict[str, Any]:
        p = str(pdb_id).lower()
        is_distilled = p.startswith("rfam15_") or p.startswith("tfg_")
        if is_distilled:
            if self.stage2_full_provider is not None and p in self.stage2_full_provider.bindings:
                return self.stage2_full_provider.build_cond(pdb_id=p, **kwargs)
            return {
                "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                "prior_source": "stage2_full_unavail_bypass", "rfm_used": False,
                "corrupted": False, "swap_frac": 0.0,
            }
        if self.oof_provider is not None:
            return self.oof_provider.build_cond(pdb_id=p, **kwargs)
        return {
            "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
            "prior_source": "real_oof_disabled_bypass", "rfm_used": False,
            "corrupted": False, "swap_frac": 0.0,
        }


def start_worker(cfg: Dict[str, Any]) -> None:
    scratch_dir = Path(cfg["scratch_dir"]) / f"cpu_{os.getpid()}"
    isolate_worker_env(scratch_dir)

    if P3 not in sys.path or sys.path[0] != P3:
        sys.path.insert(0, P3)
    for _p in (
        str(PHASE0), str(NODEC_RNET), str(SHARED), str(FLAGSHIP_DIR),
        str(T001_CODE), str(V1 / "v1_core"), str(V2 / "core"),
        str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK),
        str(CODEX2_P346), str(P348_DIR), str(W6_DIR),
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
    import rnet2_s_only_branch as rnet_s
    from functools import lru_cache

    banned, ban_sha = load_ban_future_250630()

    # Verify pinned literal-sequence RNA MSA index (`rna_msa_sequence357.json`) fail-closed!
    rna_msa_idx_p: Optional[Path] = None
    rna_msa_sha = "NONE"
    if bool(cfg["enable_rna_msa"]):
        rna_msa_idx_p = Path(cfg.get("rna_msa_index_json", str(DEFAULT_RNA_MSA_357_JSON)))
        if not rna_msa_idx_p.is_file():
            raise FileNotFoundError(f"RNA MSA index missing: {rna_msa_idx_p}")
        rna_msa_sha = file_sha256(rna_msa_idx_p)
        if (not bool(cfg.get("allow_custom_rna_msa_index", False))) and rna_msa_sha != EXPECTED_RNA_MSA_357_SHA:
            raise ValueError(
                f"Worker HARD BLOCK: RNA MSA index SHA mismatch for {rna_msa_idx_p}: got={rna_msa_sha}, "
                f"expected pinned rna_msa_sequence357.json={EXPECTED_RNA_MSA_357_SHA}"
            )

    rfm_provider = None
    if bool(cfg["use_rfm"]):
        from rfm_v4_provider import RFMv4PriorProvider
        oof_p = None
        if str(cfg.get("rfm_oof_bindings", "")).strip():
            oof_p = RFMv4PriorProvider(
                mode="train_oof",
                bindings_json=Path(cfg["rfm_oof_bindings"]),
                folds_jsonl=Path(cfg["folds_jsonl"]),
            )
        s2_p = None
        if str(cfg.get("rfm_stage2_full_bindings", "")).strip():
            s2_p = RFMv4PriorProvider(
                mode="eval_full",
                bindings_json=Path(cfg["rfm_stage2_full_bindings"]),
            )
        if oof_p is not None or s2_p is not None:
            rfm_provider = DualRouteRFMv4Provider(oof_provider=oof_p, stage2_full_provider=s2_p)

    rnet2_provider = None
    if bool(cfg["use_rnet2"]):
        search_dirs = [Path(d) for d in cfg["rnet2_search_dirs"] if Path(d).exists()]
        assert search_dirs, f"No valid RNet2 dirs in {cfg['rnet2_search_dirs']}"

        class _WorkerMultiDirRNet2(rnet_s.RNet2CacheProvider):
            def __init__(self, dirs: Sequence[Path], max_ram_items: int = 4096) -> None:
                self.dirs = list(dirs)
                for d in self.dirs:
                    for mn in ("manifest.json", "rnet2_cache_manifest.json"):
                        mf = d / mn
                        if mf.exists():
                            meta = json.loads(mf.read_text(encoding="utf-8"))
                            wsha = meta.get("weights_sha256")
                            if wsha is not None and wsha != rnet_s.WEIGHT_SHA:
                                raise ValueError(f"Incompatible RNet2 weights_sha256 in {mf}: {wsha}")
                self._load_chain = lru_cache(maxsize=max_ram_items)(self._read)

            def _read(self, seq: str) -> np.ndarray:
                L = len(seq)
                h = rnet_s.key(seq)
                if not 1 <= L <= 1500:
                    raise ValueError(f"Invalid RNet2 length {L}")
                found = None
                for d in self.dirs:
                    cand = d / "chains" / f"{h}.npz"
                    if cand.exists():
                        found = cand
                        break
                if found is None:
                    raise KeyError(f"Missing RNet2 S-only chain cache sha={h} (L={L})")
                with np.load(found, allow_pickle=False) as data:
                    a = data["s_rnet"]
                    if int(data["seq_len"]) != L or a.shape != (L, 384) or a.dtype != np.float16 or not np.isfinite(a).all():
                        raise ValueError(f"Bad RNet2 s_rnet in {found}")
                    arr = np.array(a, dtype=np.float16, copy=True)
                arr.setflags(write=False)
                return arr

        rnet2_provider = _WorkerMultiDirRNet2(search_dirs)

    tbm_provider = None
    tbm_attach = None
    if bool(cfg.get("enable_tbm", False)) and str(cfg.get("tbm_accepted_dir", "")).strip():
        import provider347
        tbm_provider = provider347.Provider(
            Path(cfg["tbm_accepted_dir"]),
            str(cfg["tbm_build_id"]),
            str(cfg["tbm_catalog_sha256"]),
        )
        tbm_attach = provider347.attach_verified

    feat = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=banned,
        rna_msa_index_json=rna_msa_idx_p if bool(cfg["enable_rna_msa"]) else None,
        rna_msa_raw_dir=(RT / "rna_msa/msas") if bool(cfg["enable_rna_msa"]) else None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=bool(cfg["enable_rna_msa"]),
        rna_msa_drop_prob=float(cfg["rna_msa_drop_prob"]),
        rfm_drop_prob=float(cfg["rfm_drop_prob"]),
        rfm_corrupt_prob=float(cfg["rfm_corrupt_prob"]),
        stage="train",
        ref_pos_augment=True,
        global_cutoff_date=GLOBAL_CUTOFF_DATE,
    )

    _STATE.update({
        "cfg": cfg,
        "torch": torch,
        "feat": feat,
        "rfm_provider": rfm_provider,
        "rnet2_provider": rnet2_provider,
        "tbm_provider": tbm_provider,
        "tbm_attach": tbm_attach,
        "rna_msa_index_sha256": rna_msa_sha,
        "bio_cache": OrderedDict(),
        "bio_max": 32,
        "crop_onehop": crop_onehop_nonrna_v1,
        "DataPipeline": DataPipeline,
        "Featurizer": Featurizer,
        "data_type_transform": data_type_transform,
        "dict_to_tensor": dict_to_tensor,
        "make_dummy_feature": make_dummy_feature,
        "Rotation": Rotation,
        "det_rng": det_rng,
        "extract_c1p": _extract_c1p_center_mask,
        "ban_sha": ban_sha,
    })


def _get_bio(pkl_path: str) -> Dict[str, Any]:
    cache: OrderedDict = _STATE["bio_cache"]
    if pkl_path in cache:
        cache.move_to_end(pkl_path)
        return cache[pkl_path]
    bio = _STATE["feat"].load_bioassembly(Path(pkl_path))
    cache[pkl_path] = bio
    while len(cache) > int(_STATE["bio_max"]):
        cache.popitem(last=False)
    return bio


def _build_onehop_sample(bio: Dict[str, Any], slot: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], list]:
    """Exact 1-Hop RBP protein-only sample matching `prefetch_worker_v3_full250630._build_onehop_sample` verbatim."""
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
    ifd.pop("bond_mask", None)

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
        "domain": "ONEHOP_RBP",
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


def fetch_slot(slot: Dict[str, Any]) -> Tuple[bytes, list, Optional[bytes], Dict[str, Any], float, int]:
    """Build one deterministic Stage-2 sample (real_pdb / rfam15 / tier1_tfg / onehop) in CPU memory."""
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
    source_kind = str(slot.get("source_kind", "real_pdb"))

    rnet2_bytes: Optional[bytes] = None
    rnet2_stats: Dict[str, Any] = {}
    tbm_stats: Dict[str, Any] = {"tbm_attempted": False, "tbm_has": False}

    if domain == "ONEHOP_RBP" or source_kind == "onehop":
        sample, tpl_audit = _build_onehop_sample(bio, slot, cfg)
    else:
        crop_size = int(cfg["crop_size"])
        full_max_tokens = int(cfg["full_max_tokens"])
        safe_crop = bool(cfg["rnp_interface_safe_crop"])
        if "force_rna_msa" in slot and slot["force_rna_msa"] is not None:
            force_rna_msa = bool(slot["force_rna_msa"])
        else:
            force_rna_msa = False if (source_kind in ("rfam15", "tier1_tfg") or not bool(cfg["enable_rna_msa"])) else None
        sample = feat.build_sample(
            bio,
            domain=domain,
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
            rnet2_stats = {
                k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
                for k, v in rcond.items()
                if k not in ("s_rnet", "s_mask")
            }
            rbuf = io.BytesIO()
            torch.save(rcond, rbuf)
            rnet2_bytes = rbuf.getvalue()

        if (
            tbm_prov is not None
            and tbm_attach is not None
            and source_kind == "real_pdb"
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
            binding = {
                "slot_idx": int(slot["slot_idx"]),
                "pdb_id": str(slot["pdb_id"]).lower(),
                "token_is_rna": ca_c.is_rna.astype(bool),
                "token_asym_id": ca_c.asym_id_int.astype(np.int64),
                "token_entity_seq_sha": feat._entity_rna_seq_shas(bio, ta_c, aa_c),
                "token_orig_res_pos": np.where(sample["token_orig_res_id"].numpy() > 0, sample["token_orig_res_id"].numpy() - 1, -1).astype(np.int64),
                "token_is_c1p_rep": _STATE["extract_c1p"](ta_c, aa_c),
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
    audit_meta = {
        "rnet2_stats": rnet2_stats,
        "tbm_stats": tbm_stats,
        "req_rna_msa": bool(sample["req_rna_msa"]),
        "rna_nonq_depth": int(sample["rna_nonq_depth"]),
        "depth_feat": round(float(sample["depth_feat"]), 6),
        "msa_rows": int(sample["input_feature_dict"]["msa"].shape[0]),
        "rna_msa_index_sha256": str(_STATE["rna_msa_index_sha256"]),
        "forbidden_rfm_reads": int(rfm_prov.forbidden_rfm_reads) if rfm_prov is not None else 0,
        "verification_failures": int(rfm_prov.verification_failures) if rfm_prov is not None else 0,
    }
    return buf.getvalue(), tpl_audit, rnet2_bytes, audit_meta, time.perf_counter() - t0, os.getpid()
