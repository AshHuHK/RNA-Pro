#!/usr/bin/env python3
"""W14c isolated CPU prefetch. Reverify selected slots, A3M and RNet2 bytes,
public template dates and deterministic student dropout before transport.
Real RNA uses MSA357. Distilled RNA uses W4 or W15, with historical signed OFF
permitted exclusively in the immutable W14b control tape."""
from __future__ import annotations
import consume381 as boundary

import gzip
import hashlib
import io
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
SHARED = HUB / "shared_code"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W6_DIR = HUB / "node4090/w6_stage2_distill_engine"
W14B_DIR = Path(__file__).resolve().parent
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

if str(W14B_DIR) not in sys.path:
    sys.path.insert(0, str(W14B_DIR))

import stage2_s2fix369_core as core  # noqa: E402

GLOBAL_CUTOFF_DATE = core.GLOBAL_CUTOFF_DATE
DEFAULT_RNA_MSA_357_JSON = PHASE0 / "stage0_shards/rna_msa_sequence357.json"
EXPECTED_RNA_MSA_357_SHA = core.EXPECTED_MSA357_SHA256
RNG_WRAPPER_VERSION = "worker_cpu_v1"
_STATE: Dict[str, Any] = {}


def file_sha256(path: Path) -> str:
    return core.sha256_file(path)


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


class DualRouteRFMv4Provider:
    """W14b strict per-slot RFM-v4 router (`VERDICT377 §四.1` & `NEXT377` row 6).

    NEVER guesses route from `pdb_id` prefix alone! Enforces strict consistency across:
      `source_kind`, `pdb_id`, `rfm_key`, `fold` (for `real_pdb` OOF), and 8-nt multi-chain layout!
    """

    def __init__(
        self,
        *,
        oof_provider: Optional[Any] = None,
        stage2_router: Optional[Any] = None,
    ) -> None:
        self.oof_provider = oof_provider
        self.stage2_router = stage2_router
        self.stage2_full_provider = stage2_router.provider if stage2_router is not None else None
        self._slot_ctx: Optional[Dict[str, Any]] = None

    def set_slot_context(self, slot: Optional[Mapping[str, Any]]) -> None:
        self._slot_ctx = dict(slot) if slot is not None else None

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

    def build_cond(
        self,
        *,
        pdb_id: str,
        source_kind: Optional[str] = None,
        expected_rfm_key: Optional[str] = None,
        expected_fold: Optional[int] = None,
        expected_rfm_route: Optional[str] = None,
        expected_rfm_view: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        p = str(pdb_id).lower()
        ctx = self._slot_ctx or {}
        sk = str(source_kind or ctx.get("source_kind", "")).strip()
        core.check(
            sk in ("real_pdb", "rfam15", "tier1_tfg", "onehop"),
            f"HARD BLOCK (§四.1): DualRouteRFMv4Provider requires explicit signed source_kind (got {sk!r} on {p})",
        )
        exp_key = str(expected_rfm_key or ctx.get("rfm_key", "")).strip()
        exp_route = str(expected_rfm_route or ctx.get("rfm_route", "")).strip()
        exp_view = str(expected_rfm_view or ctx.get("rfm_view", "")).strip()
        exp_fold = expected_fold if expected_fold is not None else ctx.get("fold")

        # Cross-check prefix vs declared source_kind (blocks prefix/source contradiction!)
        if sk == "rfam15":
            core.check(p.startswith("rfam15_"), f"HARD BLOCK (§四.1): source_kind='rfam15' contradicts pdb_id='{p}'")
        elif sk == "tier1_tfg":
            core.check(p.startswith("tfg_"), f"HARD BLOCK (§四.1): source_kind='tier1_tfg' contradicts pdb_id='{p}'")
        elif sk == "real_pdb":
            core.check(
                not (p.startswith("rfam15_") or p.startswith("tfg_")),
                f"HARD BLOCK (§四.1): source_kind='real_pdb' contradicts distilled prefix on pdb_id='{p}'",
            )
        elif sk == "onehop":
            return {
                "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                "prior_source": "onehop_off", "rfm_used": False, "corrupted": False, "swap_frac": 0.0,
            }

        if ctx and sk=="real_pdb":
            core.check(exp_key==p and self.oof_provider.expected_route[p]==exp_route,"real OOF route")
            if exp_route!="OFF":
                binding=self.oof_provider.bindings[p]
                core.check(binding["teacher"]==exp_route and binding["window_mode"]==exp_view,"real OOF teacher and view")
        # Check multi-chain 8-nt layout consistency if token info is supplied
        if "token_is_rna" in kwargs and "token_asym_id" in kwargs and "token_orig_res_pos" in kwargs:
            if exp_route == "OFF":
                return {
                    "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                    "prior_source": "gt1500_off", "rfm_used": False, "corrupted": False, "swap_frac": 0.0,
                }

        if sk in ("rfam15", "tier1_tfg"):
            if not bool(kwargs.get("enabled", True)):
                return {
                    "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                    "prior_source": "disabled_or_dropped", "rfm_used": False,
                    "corrupted": False, "swap_frac": 0.0,
                }
            if self.stage2_router is None:
                raise RuntimeError(f"HARD BLOCK (§4.2): Distilled slot '{p}' ({sk}) requested without signed W12 RFM router!")
            if sk == "tier1_tfg":
                rfm_key, b_ent, _ = self.stage2_router.resolve_tfg_key(export_pdb_id=p)
            else:
                if p not in self.stage2_full_provider.bindings:
                    raise KeyError(f"HARD BLOCK (§4.2): Rfam slot '{p}' missing from W12 bindings!")
                rfm_key = p
                b_ent = self.stage2_full_provider.bindings[rfm_key]
            if exp_key:
                core.check(rfm_key == exp_key, f"HARD BLOCK (§四.1): Slot rfm_key '{exp_key}' != resolved '{rfm_key}' on {p}")
            if exp_view and exp_view != "OFF":
                core.check(
                    str(b_ent.get("window_mode", "")) == exp_view,
                    f"HARD BLOCK (§四.1): Slot rfm_view '{exp_view}' != binding window_mode '{b_ent.get('window_mode')}' on {p}",
                )
            res = self.stage2_full_provider.build_cond(pdb_id=rfm_key, **kwargs)
            if not bool(res.get("rfm_used", False)) and str(res.get("prior_source")) not in ("disabled_or_dropped", "lt4_or_empty_valid"):
                raise RuntimeError(f"HARD BLOCK (§4.2): W12 RFM-v4 Full returned inactive on '{p}' -> '{rfm_key}': {res.get('prior_source')}")
            if bool(res.get("rfm_used", False)) and res.get("rfm_pair") is not None and res.get("rfm_valid") is not None:
                pair_np = res["rfm_pair"].numpy()
                val_np = res["rfm_valid"].numpy() > 0.5
                core.check(bool(np.isfinite(pair_np).all()), f"Non-finite rfm_pair on {p}")
                core.check(not bool(pair_np[~val_np, :20].any()), f"HARD BLOCK (NEXT377): Non-zero unobserved window corners on {p}")
            return res

        # real_pdb -> signed OOF ONLY, with strict expected_route + binding teacher fold check!
        if self.oof_provider is None:
            raise RuntimeError(f"HARD BLOCK (§4.2): Real PDB slot '{p}' requested without signed OOF RFM provider!")
        if exp_fold is not None:
            exp_fold_tag = f"fold{int(exp_fold)}"
            exp_route_map = getattr(self.oof_provider, "expected_route", None)
            if isinstance(exp_route_map, Mapping) and p in exp_route_map:
                actual_route = str(exp_route_map[p])
                core.check(
                    actual_route == exp_fold_tag,
                    f"HARD BLOCK (§四.1): Real PDB '{p}' slot fold='{exp_fold_tag}' != OOF expected_route='{actual_route}'",
                )
            b_oof_map = getattr(self.oof_provider, "bindings", None)
            if isinstance(b_oof_map, Mapping) and p in b_oof_map:
                actual_teacher = str(b_oof_map[p].get("teacher", ""))
                core.check(
                    actual_teacher == exp_fold_tag,
                    f"HARD BLOCK (§四.1): Real PDB '{p}' slot fold='{exp_fold_tag}' != OOF binding teacher='{actual_teacher}'",
                )
        res = self.oof_provider.build_cond(pdb_id=p, **kwargs)
        if bool(res.get("rfm_used", False)) and res.get("rfm_pair") is not None and res.get("rfm_valid") is not None:
            pair_np = res["rfm_pair"].numpy()
            val_np = res["rfm_valid"].numpy() > 0.5
            core.check(bool(np.isfinite(pair_np).all()), f"Non-finite OOF rfm_pair on {p}")
            core.check(not bool(pair_np[~val_np, :20].any()), f"HARD BLOCK (NEXT377): Non-zero unobserved OOF window corners on {p}")
        return res


def resolve_slot_msa_plan(slot: Mapping[str, Any], cfg: Mapping[str, Any]) -> Tuple[Optional[bool], str]:
    return boundary.resolve_plan(slot,cfg)


def verify_and_build_distilled_a3m_features(
    bio: Mapping[str, Any],
    slot: Mapping[str, Any],
    *,
    atom_array_cropped: Any,
    InferenceMSAFeaturizer: Any,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Verify per-chain signed A3M bytes & query matches, then build REAL Protenix RNA MSA features."""
    chains_meta = slot.get("rna_msa_chains")
    core.check(
        isinstance(chains_meta, list) and len(chains_meta) > 0,
        f"HARD BLOCK (§四.1/MSA): Distilled slot '{slot.get('pdb_id')}' missing signed rna_msa_chains!",
    )
    bio_seqs = list(bio.get("sequences", {}).values())
    core.check(
        len(chains_meta) == len(bio_seqs),
        f"HARD BLOCK (§四.1/MSA): Distilled rna_msa_chains len ({len(chains_meta)}) != bioassembly chains ({len(bio_seqs)}) on {slot.get('pdb_id')}",
    )
    desc_seqs: List[Dict[str, Any]] = []
    receipts: List[Dict[str, Any]] = []
    for idx, (cm, bseq) in enumerate(zip(chains_meta, bio_seqs)):
        norm_seq = str(bseq).strip().upper().replace("T", "U")
        exp_seq_sha = core.sha256_seq_rna(norm_seq)
        core.check(str(cm.get("seq_sha256", "")) == exp_seq_sha, f"Distilled MSA chain {idx} seq_sha256 mismatch on {slot.get('pdb_id')}")
        ap = Path(str(cm.get("a3m_path", "")))
        a3m_sha = core.require_hex64(cm.get("a3m_sha256"), name=f"slot_a3m_sha256({slot.get('pdb_id')}:c{idx})")
        raw = core.read_verified_bytes(ap, a3m_sha, label=f"slot_a3m:{slot.get('pdb_id')}:c{idx}")
        a3m_ver = core.verify_a3m_bytes_and_query(raw, norm_seq, label=f"{slot.get('pdb_id')}:c{idx}")
        desc_seqs.append({"rnaSequence": {"sequence": norm_seq, "count": 1, "unpairedMsaPath": str(ap)}})
        receipts.append({"chain_idx": idx, "a3m_path": str(ap), **a3m_ver})

    msa_features = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=desc_seqs,
        atom_array=atom_array_cropped,
        msa_pair_as_unpair=True,
        use_rna_msa=True,
    )
    core.check(len(msa_features) > 0, f"InferenceMSAFeaturizer produced empty features on {slot.get('pdb_id')}")
    for cm in chains_meta:
        core.read_verified_bytes(Path(cm["a3m_path"]),cm["a3m_sha256"],label="A3M after featurization")
    return dict(msa_features), receipts


def _compute_full_input_sha256(sample: Mapping[str, Any], tpl_audit: Any, rnet2_cond: Optional[Mapping[str, Any]]) -> str:
    """Comprehensive 64-hex input digest matching Stage 1 `stage1_4gpu_v371` (`VERDICT377 §四.3`)."""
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
    h.update(core.strict_json_dumps(meta).encode("utf-8"))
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
        else:
            h.update(repr(v).encode("utf-8"))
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


def start_worker(cfg: Dict[str, Any]) -> None:
    _STATE.clear()
    boundary.authz.output_dir(Path(cfg["scratch_dir"]))
    boundary.check_cfg(cfg)
    authority,slot_shas,teacher_rows=boundary.authorized_slots(cfg)
    scratch_dir = Path(cfg["scratch_dir"]) / f"cpu_{os.getpid()}"
    isolate_worker_env(scratch_dir)

    if P3 not in sys.path or sys.path[0] != P3:
        sys.path.insert(0, P3)
    for _p in (
        str(W14B_DIR), str(PHASE0), str(NODEC_RNET), str(SHARED), str(FLAGSHIP_DIR),
        str(T001_CODE), str(V1 / "v1_core"), str(V2 / "core"),
        str(P2 / "p2_core"), str(P2 / "p2_data"), str(WORK_V2), str(OMNI_WORK),
        str(CODEX2_P346), str(P348_DIR), str(W6_DIR),
    ):
        if _p not in sys.path:
            sys.path.append(_p)

    import protenix
    if not str(protenix.__file__).startswith(P3):
        raise RuntimeError(f"Worker wrong protenix: {protenix.__file__}")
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
    from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer
    from scipy.spatial.transform import Rotation
    from t001_dataset import T001BioassemblyFeaturizer, crop_bioassembly_v2, det_rng
    from v2_bridge import _extract_c1p_center_mask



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
        s2_router = None
        if str(cfg.get("rfm_stage2_full_bindings", "")).strip():
            s2_router = core.StrictSignedRFMv4Stage2Router(
                bindings_json=Path(cfg["rfm_stage2_full_bindings"]),
                expected_bindings_sha256=str(cfg.get("expected_rfm_stage2_bindings_sha256", core.EXPECTED_W12_BINDINGS_SHA256)),
            )
        if oof_p is not None or s2_router is not None:
            rfm_provider = DualRouteRFMv4Provider(oof_provider=oof_p, stage2_router=s2_router)

    rnet2_provider = None
    if bool(cfg["use_rnet2"]):
        search_dirs = [Path(d) for d in cfg["rnet2_search_dirs"] if Path(d).is_dir()]
        core.check(len(search_dirs) > 0, f"No valid RNet2 dirs in {cfg['rnet2_search_dirs']}", FileNotFoundError)
        import stage2_bioassembly_io_v3 as s2io3
        rnet2_provider = s2io3.Stage2StrictRNet2Provider(search_dirs)

    feat = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=(),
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

    gate = boundary.PublicDates(
        feat.template_featurizer,
        ban_attestation_json=cfg.get("ban_attestation_json"),
        expected_ban_attestation_sha256=cfg.get("expected_ban_attestation_sha256"),
        template_snapshot_json=cfg.get("template_snapshot_json"),
        expected_template_snapshot_sha256=cfg.get("expected_template_snapshot_sha256"),
    )
    boundary.install_template_version_gate(feat.template_featurizer, gate)
    _STATE.update({
        "date_gate":gate, "teacher_rows":teacher_rows,"authority":authority, "slot_shas":slot_shas,
        "cfg": cfg,
        "torch": torch,
        "feat": feat,
        "rfm_provider": rfm_provider,
        "rnet2_provider": rnet2_provider,
        "rna_msa_index_sha256": rna_msa_sha,
        "byte_cache": core.VerifiedImmutableByteCache(maxsize=32, reverify_disk=True),
        "core": core,
        "crop_onehop": crop_onehop_nonrna_v1,
        "crop_bioassembly_v2": crop_bioassembly_v2,
        "DataPipeline": DataPipeline,
        "Featurizer": Featurizer,
        "InferenceMSAFeaturizer": InferenceMSAFeaturizer,
        "data_type_transform": data_type_transform,
        "dict_to_tensor": dict_to_tensor,
        "make_dummy_feature": make_dummy_feature,
        "Rotation": Rotation,
        "det_rng": det_rng,
        "extract_c1p": _extract_c1p_center_mask,

    })


def _get_bio(pkl_path: str, approved_sha256: str) -> Dict[str, Any]:
    raw = _STATE["byte_cache"].get_bytes(Path(pkl_path), str(approved_sha256))
    return pickle.loads(gzip.decompress(raw))


def _build_onehop_sample(bio: Dict[str, Any], slot: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], list]:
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
    """Outer per-slot RNG isolated entry point (`worker_cpu_v1`) wrapping `_fetch_slot_inner`."""
    torch = _STATE["torch"]
    tag = str(slot["slot_seed_tag"])
    py_st = random.getstate()
    np_st = np.random.get_state()
    th_st = torch.random.get_rng_state()
    outer_seed = int.from_bytes(hashlib.sha256(f"{tag}|{RNG_WRAPPER_VERSION}".encode("utf-8")).digest()[:4], "little")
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
    t0 = time.perf_counter()
    torch = _STATE["torch"]
    cfg = _STATE["cfg"]
    feat = _STATE["feat"]
    rfm_prov = _STATE.get("rfm_provider")
    rnet2_prov = _STATE.get("rnet2_provider")


    boundary.slot_checks(slot,cfg)
    core.check(_STATE["slot_shas"].get(slot["slot_idx"])==boundary.digest(slot),"unapproved slot or modified digest")
    core.check(feat.enable_rna_msa and cfg["enable_rna_msa"],"global_off")
    for key in ("rna_msa_drop_prob","rfm_drop_prob","rfm_corrupt_prob"):
        core.check(float(getattr(feat,key)).hex()==float(cfg[key]).hex(),"worker probability drift "+key)
    bio = _get_bio(str(slot["bioassembly_pkl"]), str(slot["pkl_sha256"]))
    bio,original_date=boundary.public_bio(bio,slot,_STATE["date_gate"])
    rnet_chains=[]
    msa_pre_drop=None
    tag = str(slot["slot_seed_tag"])
    domain = str(slot["domain"])
    source_kind = str(slot.get("source_kind", "")).strip()
    core.check(source_kind in ("real_pdb", "rfam15", "tier1_tfg", "onehop"), f"Missing/invalid slot source_kind: {source_kind!r}")

    rnet2_bytes: Optional[bytes] = None
    rcond_saved: Optional[Dict[str, Any]] = None
    rnet2_stats: Dict[str, Any] = {}
    tbm_stats: Dict[str, Any] = {"tbm_attempted": False, "tbm_has": False}
    distilled_a3m_receipts: List[Dict[str, Any]] = []
    msa_source_used = "onehop_rna_off"

    if domain == "ONEHOP_RBP" or source_kind == "onehop":
        sample, tpl_audit = _build_onehop_sample(bio, slot, cfg)
    else:
        crop_size = int(cfg["crop_size"])
        full_max_tokens = int(cfg["full_max_tokens"])
        safe_crop = bool(cfg["rnp_interface_safe_crop"])

        # Resolve authoritative per-slot RNA MSA policy (`VERDICT377 §四.1`: NEVER force False on distilled!)
        force_rna_msa, msa_source_used = resolve_slot_msa_plan(slot, cfg)

        # Bind per-slot routing context on DualRouteRFMv4Provider (no prefix guessing!)
        if rfm_prov is not None and hasattr(rfm_prov, "set_slot_context"):
            rfm_prov.set_slot_context(slot)
        try:
            # For distilled sources, NEVER allow T001BioassemblyFeaturizer to read 357 as a substitute:
            # pass resolved `force_rna_msa` cleanly into build_sample, then inject verified distilled A3M features!
            orig_rna_on = getattr(feat, "msa_featurizer_rna_on", None)
            if source_kind in ("rfam15", "tier1_tfg") and orig_rna_on is not None:
                # Temporarily point rna_on to rna_off during build_sample so 357 is NEVER read for distilled targets,
                # while STILL passing exact `force_rna_msa` (`None` or bool) into `build_sample`!
                feat.msa_featurizer_rna_on = getattr(feat, "msa_featurizer_rna_off", orig_rna_on)
            try:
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
            finally:
                if source_kind in ("rfam15", "tier1_tfg") and orig_rna_on is not None:
                    feat.msa_featurizer_rna_on = orig_rna_on
        finally:
            if rfm_prov is not None and hasattr(rfm_prov, "set_slot_context"):
                rfm_prov.set_slot_context(None)

        if sample["pdb_id"] != str(slot["pdb_id"]).lower():
            raise ValueError(f"Slot pdb mismatch: {sample['pdb_id']} != {slot['pdb_id']}")
        tpl_audit = json.loads(json.dumps(feat.template_featurizer._last_strict_audit, default=str, allow_nan=False))

        # Verify baseline A3M bytes and merged features even when dropout prevents injection.
        if source_kind in ("rfam15", "tier1_tfg") and msa_source_used == "distilled_signed_a3m":
            crop_res_m = _STATE["crop_bioassembly_v2"](
                bio, domain=domain, crop_size=crop_size, full_max_tokens=full_max_tokens,
                crop_seed_tag=f"{tag}|crop", training=True, rnp_interface_safe_crop=safe_crop,
            )
            msa_raw_dist, distilled_a3m_receipts = verify_and_build_distilled_a3m_features(
                bio, slot, atom_array_cropped=crop_res_m["atom_array"], InferenceMSAFeaturizer=_STATE["InferenceMSAFeaturizer"]
            )
            msa_array=np.ascontiguousarray(msa_raw_dist["msa"])
            msa_pre_drop=dict(msa_feature_sha256=core.sha256_bytes(msa_array.astype(np.int64).tobytes()),
                msa_rows=int(msa_array.shape[0]),raw_count=int(msa_raw_dist["rna_unpair_num_alignments"]))
            if bool(sample["req_rna_msa"]):
                ifd_d = dict(sample["input_feature_dict"])
                ifd_d.update(_STATE["data_type_transform"](feat_or_label_dict=_STATE["dict_to_tensor"](msa_raw_dist)))
                ifd_d.pop("bond_mask", None)
                sample["input_feature_dict"] = ifd_d
                raw_cnts_d = core.extract_msa_raw_int_counters(ifd_d)
                nonq_d, df_d = core.depth_features(req_rna_msa=True, msa_raw=raw_cnts_d, msa_rows=int(ifd_d["msa"].shape[0]))
                if any(not rc["is_query_only"] for rc in distilled_a3m_receipts):
                    core.check(nonq_d >= 1, f"HARD BLOCK (§四.1): Non-query distilled A3M degraded to dummy on {slot['pdb_id']}!")
                sample["rna_nonq_depth"] = int(nonq_d)
                sample["depth_feat"] = float(df_d)
    
        if rnet2_prov is not None:
            rcond,rnet_chains = boundary.rnet_capture(rnet2_prov,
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
            core.check(len(rcond["s_mask"]) == int(sample["cropped_n_tokens"]), "RNet2 mask length mismatch")
            rnet2_stats = {
                k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
                for k, v in rcond.items()
                if k not in ("s_rnet", "s_mask")
            }
            if hasattr(rnet2_prov, "rnet2_manifest_sha256"):
                rnet2_stats["rnet2_manifest_sha256"] = rnet2_prov.rnet2_manifest_sha256
            rcond_saved = rcond
            rbuf = io.BytesIO()
            torch.save(rcond, rbuf)
            rnet2_bytes = rbuf.getvalue()

    if torch.cuda.is_initialized():
        raise RuntimeError("CPU prefetch worker initialized CUDA!")

    # Read TRUE raw integer MSA counters directly from actual input_feature_dict (NO fake nonq+1 back-calc!)
    ifd_final = sample["input_feature_dict"]
    _req_b = bool(sample["req_rna_msa"])
    _nonq_i = int(sample["rna_nonq_depth"])
    raw_cnts_actual = core.extract_msa_raw_int_counters(ifd_final) if _req_b else {}
    if _req_b:
        core.check(
            "rna_unpair_num_alignments" in raw_cnts_actual,
            f"HARD BLOCK (§四.1): True raw counter 'rna_unpair_num_alignments' missing from input_feature_dict on {slot['pdb_id']}!",
        )
    _exp_n, _exp_d = core.depth_features(
        req_rna_msa=_req_b,
        msa_raw=raw_cnts_actual,
        msa_rows=int(ifd_final["msa"].shape[0]),
    )
    core.check(
        _exp_n == _nonq_i and float(sample["depth_feat"]).hex() == _exp_d.hex(),
        f"HARD BLOCK (§四.1): True raw MSA counter depth mismatch on {slot['pdb_id']}: raw={raw_cnts_actual}, nonq={_nonq_i}!={_exp_n}",
    )

    msa_feature_sha256 = core.sha256_bytes(np.ascontiguousarray(ifd_final["msa"].numpy()).tobytes())
    full_input_sha256 = _compute_full_input_sha256(sample, tpl_audit, rcond_saved)

    buf = io.BytesIO()
    torch.save(sample, buf)
    audit_meta = {
        "rnet2_stats": rnet2_stats,
        "tbm_stats": tbm_stats,
        "source_kind": source_kind,
        "msa_source_used": msa_source_used,
        "distilled_a3m_receipts": distilled_a3m_receipts,
        "req_rna_msa": _req_b,
        "rna_unpair_num_alignments_raw": int(raw_cnts_actual.get("rna_unpair_num_alignments", 0)),
        "rna_nonq_depth": _nonq_i,
        "depth_feat_raw": float(_exp_d),
        "depth_feat_hex": _exp_d.hex(),
        "depth_feat_display": round(float(_exp_d), 6),
        "msa_rows": int(ifd_final["msa"].shape[0]),
        "msa_feature_sha256": msa_feature_sha256,
        "raw_input_sha256": full_input_sha256,
        "template_receipt": boundary.audit_templates(tpl_audit, slot, _STATE["date_gate"], original_date, require_content_sha=True),
        "rng_wrapper_version": RNG_WRAPPER_VERSION,
        "rna_msa_index_sha256": str(_STATE.get("rna_msa_index_sha256", "NONE")),
        "forbidden_rfm_reads": int(rfm_prov.forbidden_rfm_reads) if rfm_prov is not None else 0,
        "verification_failures": int(rfm_prov.verification_failures) if rfm_prov is not None else 0,
    }
    audit_meta.update(boundary.receipts(slot,cfg,sample,rcond_saved,rnet_chains,
        rnet2_stats.get("rnet2_manifest_sha256"),_STATE["authority"]["authority_sha256"]))
    boundary.verify_teacher_input(_STATE["teacher_rows"].get(slot["pdb_id"]),slot,sample,msa_pre_drop,audit_meta,rnet_chains)
    audit_meta["msa_source_used"]=audit_meta["msa_policy"]["reason"]
    audit_meta["full_input_sha256"]=boundary.bound_digest(slot,audit_meta)
    return buf.getvalue(), tpl_audit, rnet2_bytes, audit_meta, time.perf_counter() - t0, os.getpid()
