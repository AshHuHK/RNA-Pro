#!/usr/bin/env python3
"""Flagship V1-0630 Unified Dataset & Isolated Non-RNA 1-Hop Cropper/Featurizer.

Zero modifications to frozen `v2_clean/` or `work_nodeB/` files.
  - RNA / RNP / MIXED: strictly delegates to audited `T001Featurizer.build_sample(...)`.
  - ONEHOP_RBP: strictly isolated non-RNA path:
      * `crop_onehop_nonrna_v1`: asserts 0 RNA atoms; full-length if `<= 512`, else complete-UID spatial crop
        around a resolved center token in `target_entities` (`>=20` resolved protein tokens, `>=5` target tokens,
        0 partial `ref_space_uid`s).
      * `DataPipeline.get_msa_raw_features(..., msa_featurizer=self.base.msa_featurizer_rna_off)` (Protein MSA ON, RNA MSA OFF).
      * `DataPipeline.get_template_raw_features(..., template_featurizer=self.base.template_featurizer)` (Strict Q-60d + banned_de).
      * Deterministic `ref_pos_augment` via `det_rng` + `Rotation.random(random_state=rng_ref)` (ZERO OS entropy!).
      * ZERO RFM reads (`rfm_used=False`, `prior_source="onehop_nonrna_bypass"`), `depth_feat=0.0`, `train_o3p_pairs=empty`.
"""
from __future__ import annotations

import collections
import hashlib
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2_CORE = V1 / "v2_clean/core"
P2_DATA = ROOT / "work_phase2_20261225/p2_data"
T001_CODE = ROOT / "work_nodeB/T001_highcap_msa_rfm/code"

for _p in (str(T001_CODE), str(V2_CORE), str(P2_DATA)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from p2_assembly_dataset import (  # noqa: E402
    CropData,
    DataPipeline,
    Featurizer,
    _enforce_complete_uids,
    _spatial_uid_crop_around_center,
    data_type_transform,
    dict_to_tensor,
    make_dummy_feature,
)
from t001_dataset import (  # noqa: E402
    T001BioassemblyFeaturizer,
    T001RFMPriorProvider,
)
from v2_dataset import det_rng  # noqa: E402


def crop_onehop_nonrna_v1(
    bioassembly_dict: Mapping[str, Any],
    *,
    target_entities: Sequence[str],
    crop_size: int = 384,
    full_max_tokens: int = 512,
    crop_seed_tag: str,
) -> Dict[str, Any]:
    """Isolated complete-UID cropper for strictly 0-RNA 1-Hop RBP protein assemblies."""
    ta_full = bioassembly_dict["token_array"]
    aa_full = bioassembly_dict["atom_array"]
    n_tok_full = len(ta_full)

    if bool(np.any(aa_full.is_rna.astype(bool))):
        raise RuntimeError(f"ONEHOP_RBP violation: {bioassembly_dict.get('pdb_id')} contains RNA atoms!")
    if not bool(np.any(aa_full.is_protein.astype(bool))):
        raise RuntimeError(f"ONEHOP_RBP violation: {bioassembly_dict.get('pdb_id')} has 0 protein atoms!")

    cent_idx_full = ta_full.get_annotation("centre_atom_index")
    ca_full = aa_full[cent_idx_full]
    is_prot_full = ca_full.is_protein.astype(bool)
    is_res_full = ca_full.is_resolved.astype(bool)
    ents_full = np.asarray([str(x) for x in ca_full.label_entity_id])
    target_set = {str(x) for x in target_entities}
    target_mask_full = is_prot_full & is_res_full & np.isin(ents_full, list(target_set))
    if int(np.sum(target_mask_full)) < 5:
        raise RuntimeError(
            f"ONEHOP_RBP {bioassembly_dict.get('pdb_id')}: target entities {sorted(target_set)} "
            f"have only {int(np.sum(target_mask_full))} resolved protein tokens!"
        )

    if (crop_size <= 0) or (n_tok_full <= int(full_max_tokens)):
        sel = np.arange(n_tok_full, dtype=np.int64)
        return {
            "is_cropped": False,
            "crop_method": "onehop_no_crop",
            "crop_center_token_idx": -1,
            "distinct_center_ok": True,
            "selected_token_indices": sel,
            "token_array": ta_full,
            "atom_array": aa_full,
            "orig_has_protein": True,
            "orig_has_rna": False,
            "orig_n_tokens": n_tok_full,
            "cropped_n_tokens": n_tok_full,
            "target_tokens_kept": int(np.sum(target_mask_full)),
        }

    aa_uids = aa_full.ref_space_uid
    uid_to_toks: Dict[int, List[int]] = collections.defaultdict(list)
    tok_uids: List[Set[int]] = []
    for t_i, tok in enumerate(ta_full):
        us = {int(aa_uids[a]) for a in tok.atom_indices}
        tok_uids.append(us)
        for u in us:
            uid_to_toks[u].append(t_i)

    coords_all = ca_full.coord.astype(np.float32)
    target_toks = np.nonzero(target_mask_full)[0]
    rng = det_rng(f"{crop_seed_tag}|onehop_crop")
    order = rng.permutation(len(target_toks))

    best_sel = None
    best_center = -1
    best_kept = 0
    for idx_o in order[:32]:
        c_tok = int(target_toks[int(idx_o)])
        sel = _spatial_uid_crop_around_center(
            c_tok, int(crop_size), coords_all, is_res_full, uid_to_toks, tok_uids
        )
        sel = _enforce_complete_uids(sel, uid_to_toks, tok_uids, int(crop_size), keep_tok=c_tok)
        if sel is None or len(sel) == 0 or len(sel) > int(crop_size):
            continue
        sel_set = set(sel.tolist())
        if c_tok not in sel_set:
            continue
        uid_ok = True
        checked_u: Set[int] = set()
        for t in sel_set:
            for u in tok_uids[t]:
                if u in checked_u:
                    continue
                checked_u.add(u)
                if not all(tt in sel_set for tt in uid_to_toks[u]):
                    uid_ok = False
                    break
            if not uid_ok:
                break
        if not uid_ok:
            continue
        n_prot_kept = int(np.sum(is_prot_full[sel] & is_res_full[sel]))
        n_tgt_kept = int(np.sum(target_mask_full[sel]))
        if n_prot_kept >= 20 and n_tgt_kept >= 5:
            best_sel = sel
            best_center = c_tok
            best_kept = n_tgt_kept
            break

    if best_sel is None:
        raise RuntimeError(f"ONEHOP_RBP spatial UID crop failed for {bioassembly_dict.get('pdb_id')}")

    cropped_ta, cropped_aa = CropData.select_by_token_indices(
        token_array=ta_full,
        atom_array=aa_full,
        selected_token_indices=torch.from_numpy(best_sel),
    )
    assert not bool(np.any(cropped_aa.is_rna.astype(bool))), "Cropped ONEHOP_RBP unexpectedly has RNA!"
    return {
        "is_cropped": True,
        "crop_method": "onehop_spatial_rbp",
        "crop_center_token_idx": int(best_center),
        "distinct_center_ok": True,
        "selected_token_indices": best_sel,
        "token_array": cropped_ta,
        "atom_array": cropped_aa,
        "orig_has_protein": True,
        "orig_has_rna": False,
        "orig_n_tokens": n_tok_full,
        "cropped_n_tokens": len(cropped_ta),
        "target_tokens_kept": int(best_kept),
    }


class FlagshipFeaturizer:
    """Unified featurizer delegating RNA/RNP/MIXED strictly to `T001Featurizer` and ONEHOP_RBP to isolated non-RNA path."""

    def __init__(
        self,
        *,
        banned_template_pdbs: Iterable[str],
        rfm_provider: Optional[T001RFMPriorProvider],
        rna_msa_drop_prob: float = 0.50,
        rfm_drop_prob: float = 0.25,
        rfm_corrupt_prob: float = 0.20,
        enable_prot_template: bool = True,
        ref_pos_augment: bool = True,
    ) -> None:
        self.base = T001BioassemblyFeaturizer(
            rfm_provider=rfm_provider,
            banned_template_pdbs=banned_template_pdbs,
            enable_prot_msa=True,
            enable_prot_template=enable_prot_template,
            enable_rna_msa=True,
            rna_msa_drop_prob=rna_msa_drop_prob,
            rfm_drop_prob=rfm_drop_prob,
            rfm_corrupt_prob=rfm_corrupt_prob,
            stage="train",
            ref_pos_augment=ref_pos_augment,
        )

    @staticmethod
    def load_bioassembly(pkl_path: Path) -> Dict[str, Any]:
        return T001BioassemblyFeaturizer.load_bioassembly(pkl_path)

    def build_sample(
        self,
        bioassembly_dict: Mapping[str, Any],
        *,
        domain: str,
        slot_seed_tag: str,
        crop_size: int = 384,
        full_max_tokens: int = 512,
        training: bool = True,
        target_entities: Optional[Sequence[str]] = None,
        force_rna_msa: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if domain != "ONEHOP_RBP":
            out = self.base.build_sample(
                bioassembly_dict,
                domain=domain,
                slot_seed_tag=slot_seed_tag,
                crop_size=crop_size,
                full_max_tokens=full_max_tokens,
                training=training,
                forbidden_centers=None,  # Stateless across ranks: unique block_g per 100-slot window!
                rnp_interface_safe_crop=False,
                force_rna_msa=force_rna_msa,
                include_gt_labels=True,
            )
            out["orig_has_rna"] = True
            return out

        # Strictly isolated ONEHOP_RBP non-RNA featurization path!
        pdb_id = str(bioassembly_dict.get("pdb_id", "")).lower()
        assert target_entities and len(target_entities) > 0, f"Missing target_entities for ONEHOP_RBP {pdb_id}"
        crop_res = crop_onehop_nonrna_v1(
            bioassembly_dict,
            target_entities=target_entities,
            crop_size=crop_size,
            full_max_tokens=full_max_tokens,
            crop_seed_tag=f"{slot_seed_tag}|crop",
        )
        ta = crop_res["token_array"]
        aa = crop_res["atom_array"]
        sel_idx = crop_res["selected_token_indices"] if crop_res["is_cropped"] else None

        # 1. Native Protein MSA ONLY (`msa_featurizer_rna_off`: RNA MSA strictly OFF!)
        msa_raw = DataPipeline.get_msa_raw_features(
            bioassembly_dict=bioassembly_dict,
            selected_indices=sel_idx,
            msa_featurizer=self.base.msa_featurizer_rna_off,
        )

        # 2. Strict Q-60d + banned_template_pdbs_250630.json Protein 3D Template
        if self.base.template_featurizer is not None:
            self.base.template_featurizer._last_strict_audit.clear()
            of = self.base.template_featurizer.online_featurizer
            orig_shuf = getattr(of, "_shuffle_top_k_prefiltered", None)
            orig_max_hits = getattr(of, "_max_hits", None)
            py_st = __import__("random").getstate()
            np_st = np.random.get_state()
            try:
                if not training:
                    of._shuffle_top_k_prefiltered = None
                    of._max_hits = 4
                else:
                    t_seed_i = int(det_rng(f"{slot_seed_tag}|prot_tpl").integers(0, 2**31 - 1))
                    __import__("random").seed(t_seed_i)
                    np.random.seed(t_seed_i)
                tpl_raw = DataPipeline.get_template_raw_features(
                    bioassembly_dict=bioassembly_dict,
                    selected_indices=sel_idx,
                    template_featurizer=self.base.template_featurizer,
                )
            finally:
                of._shuffle_top_k_prefiltered = orig_shuf
                of._max_hits = orig_max_hits
                __import__("random").setstate(py_st)
                np.random.set_state(np_st)
        else:
            tpl_raw = {}

        # 3. Core Protenix Featurizer + Deterministic ref_pos_augment (ZERO OS entropy!)
        featurizer = Featurizer(
            cropped_token_array=ta,
            cropped_atom_array=aa,
            ref_pos_augment=False,
            lig_atom_rename=False,
        )
        ifd: Dict[str, Any] = featurizer.get_all_input_features()
        labels = featurizer.get_labels()
        if training and self.base.ref_pos_augment:
            rng_ref = det_rng(f"{slot_seed_tag}|ref_aug")
            rp = ifd["ref_pos"].numpy().astype(np.float64, copy=True)
            uids = np.asarray(aa.ref_space_uid, dtype=np.int64)
            for uid in np.unique(uids):
                m_u = uids == uid
                pts = rp[m_u]
                pts = pts - pts.mean(axis=0, keepdims=True)
                trans = rng_ref.uniform(-1.0, 1.0, size=3)
                rot = Rotation.random(random_state=rng_ref).as_matrix()
                rp[m_u] = (pts + trans) @ rot.T
            ifd["ref_pos"] = torch.from_numpy(rp.astype(np.float32))

        dummy_feats: List[str] = []
        if not msa_raw:
            dummy_feats.append("msa")
        else:
            ifd.update(dict_to_tensor(msa_raw))
        if not tpl_raw:
            dummy_feats.append("template")
        else:
            ifd.update(dict_to_tensor(tpl_raw))
        ifd = make_dummy_feature(features_dict=ifd, dummy_feats=dummy_feats)
        ifd = data_type_transform(feat_or_label_dict=ifd)
        labels = data_type_transform(feat_or_label_dict=labels)

        assert not bool(ifd["is_rna"].bool().any().item()), f"ONEHOP_RBP {pdb_id} has RNA atoms in ifd!"

        cent_idx = ta.get_annotation("centre_atom_index")
        ca = aa[cent_idx]
        lseq = getattr(ca, "label_seq_id", None)
        seq_id_tok = np.full(len(ta), -1, dtype=np.int64)
        if lseq is not None:
            for i_t, val in enumerate(lseq):
                sv = str(val).strip()
                if sv.isdigit():
                    seq_id_tok[i_t] = int(sv)
                else:
                    try:
                        iv = int(ca.res_id[i_t])
                        if iv > 0:
                            seq_id_tok[i_t] = iv
                    except Exception:
                        pass
        else:
            seq_id_tok = ca.res_id.astype(np.int64)

        empty_pairs = torch.zeros((0, 2), dtype=torch.long)
        cond_2d = {
            "rfm_pair": None,
            "rfm_valid": None,
            "rna_2d_available": False,
            "prior_source": "onehop_nonrna_bypass",
            "rfm_used": False,
            "corrupted": False,
            "swap_frac": 0.0,
        }

        h_in = hashlib.sha256()
        h_in.update(f"ONEHOP|{pdb_id}|{crop_res['crop_method']}|0|0|{len(ta)}".encode("utf-8"))
        if sel_idx is not None:
            h_in.update(np.asarray(sel_idx, dtype=np.int64).tobytes())
        h_in.update(ifd["msa"].numpy().tobytes())
        h_in.update(ifd["profile"].numpy().tobytes())
        h_in.update(ifd["ref_pos"].numpy().tobytes())

        return {
            "pdb_id": pdb_id,
            "release_date": str(bioassembly_dict.get("release_date", "")),
            "input_feature_dict": ifd,
            "gt_coords": labels["coordinate"].float(),
            "gt_atom_mask": labels["coordinate_mask"].float(),
            "train_o3p_pairs": empty_pairs,
            "legacy_o3p_pairs": empty_pairs,
            "covalent_o3p_pairs": empty_pairs,
            "n_legacy_o3p": 0,
            "n_covalent_o3p": 0,
            "n_train_o3p": 0,
            "n_gt_filtered_out": 0,
            "token_orig_res_id": torch.from_numpy(seq_id_tok.astype(np.int64)),
            "atom_ref_uid": torch.from_numpy(np.asarray(aa.ref_space_uid, dtype=np.int64)),
            "cond_2d": cond_2d,
            "req_rna_msa": False,
            "rna_nonq_depth": 0,
            "depth_feat": 0.0,
            "is_cropped": bool(crop_res["is_cropped"]),
            "crop_method": str(crop_res["crop_method"]),
            "crop_center_token_idx": int(crop_res["crop_center_token_idx"]),
            "rnp_intervened": False,
            "iface_retention_15A": None,
            "orig_has_protein": True,
            "orig_has_rna": False,
            "orig_n_tokens": int(crop_res["orig_n_tokens"]),
            "orig_n_rna_chains": 0,
            "cropped_n_tokens": int(crop_res["cropped_n_tokens"]),
            "target_tokens_kept": int(crop_res["target_tokens_kept"]),
            "input_sha256": h_in.hexdigest()[:16],
        }
