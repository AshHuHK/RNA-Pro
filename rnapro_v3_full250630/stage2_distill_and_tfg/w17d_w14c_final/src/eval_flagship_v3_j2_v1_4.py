#!/usr/bin/env python3
"""W14b S2-FIX-369.2 Flagship Evaluation Engine (`eval_flagship_v3_j2_v1_4.py`).

100% aligned with `CONTRACT369.md`, `VERDICT377.md §二.2 & §四.4`, & `NEXT377.md` row 8:
  - ZERO `assert` statements (`python -O` resilient!).
  - Main comparison defaults & hard gates:
      * Default `--rfm_v4_bindings` = signed `Full6107` (`05a91abd...`, `$HUB/nodeC_stage0/rfm_v4_full_export/bindings_full_6107.json`)!
        NEVER passes `rfm_provider=None` when `use_rfm == 1`!
      * Rejects `--rfm_v4_mode train_oof` unless externally signed `--oof_approval_json` + `--expected_oof_approval_sha256`!
      * Replaces legacy `rnet_s.RNet2CacheProvider` with `s2io3.Stage2StrictRNet2Provider` (per-sequence signed inventory)!
      * Locks TBM OFF (`--enable_tbm 0` default, NO `freeze01/tbm/accepted` default; unapproved `--enable_tbm 1` raises)!
      * Production REQUIRES external 64-hex `--approved_panel_sha256`, `--expected_parent_ema_sha256`, AND
        `--expected_confidence_head_sha256` (plus `core.require_teacher_signature` when signature provided)!
  - Pre-read panel gate (`preflight_eval_panel_before_any_read`):
      * Validates ALL rows' `release_date <= 2025-06-30`, non-forbidden identity, and mandatory 64-hex `pkl_sha256`
        BEFORE opening ANY `.pkl.gz` file!
      * Loads bioassembly DIRECTLY from verified bytes (`pickle.loads(gzip.decompress(raw))`), NEVER reopening by path!
  - Real RNA MSA raw counters (`core.extract_msa_raw_int_counters` directly from `ifd_cpu`, NO `nonq+1` back-calc!).
  - Strict debug / `run_pure_repair` output isolation: debug runs MUST carry `NON_PRODUCTION_DEBUG` tag prefix
    and NEVER share filenames with production summaries!
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W14B_DIR = Path(__file__).resolve().parent
P348_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_348")

for _p in (str(W14B_DIR), str(W5_DIR), str(P348_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w14c_inference as base_ej2
import w14c_authority as auth381  # noqa: E402
import stage2_s2fix369_core as core  # noqa: E402
import stage2_bioassembly_io_v3 as s2io3  # noqa: E402
import physics_repair_v3_pure as pure_rep  # noqa: E402

from m0_rna_msa_eval import DiffusionTape, MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from rfm_v4_provider import RFMv4PriorProvider  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer  # noqa: E402

EVAL_ENGINE_VERSION = "flagship_v3_j2_eval_W14c_S2FIX383_W17B"
DEFAULT_RNA_MSA_357_JSON = PHASE0 / "stage0_shards/rna_msa_sequence357.json"
EXPECTED_RNA_MSA_357_SHA = core.EXPECTED_MSA357_SHA256
DEFAULT_EVAL_RNET2_DIRS: Tuple[Path, ...] = (
    HUB / "nodeA/rnet2_cache_w0_46",
    PHASE0 / "rnet2_v4_union744",
)


def sha256_file(path: Path) -> str:
    return core.sha256_file(path)


def verify_rna_msa_index(path: Path, *, allow_custom: bool = False) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"RNA MSA index not found: {path}")
    got = sha256_file(path)
    if (not allow_custom) and got != EXPECTED_RNA_MSA_357_SHA:
        raise ValueError(
            f"HARD BLOCK: RNA MSA index SHA mismatch for {path}: got={got}, "
            f"expected pinned rna_msa_sequence357.json={EXPECTED_RNA_MSA_357_SHA}."
        )
    return got


def preflight_eval_panel_before_any_read(panel: Sequence[Mapping[str, Any]]) -> None:
    """Validate EVERY panel row's cutoff date, non-forbidden identity, and 64-hex `pkl_sha256` BEFORE reading any PKL!"""
    core.check(len(panel) > 0, "Empty evaluation panel!")
    seen_ids: Set[str] = set()
    for idx, row in enumerate(panel):
        core.check(isinstance(row, Mapping), f"Malformed panel row {idx}")
        pdb = str(row.get("pdb_id", "")).strip().lower()
        core.check(bool(pdb) and pdb not in seen_ids, f"Missing or duplicate pdb_id in panel at row {idx}: {pdb!r}")
        seen_ids.add(pdb)
        dom = str(row.get("domain", "")).strip().upper()
        core.check(dom in ("RNA", "RNP", "MIXED"), f"Invalid eval domain on {pdb}: {dom!r}")
        pkl_s = str(row.get("bioassembly_pkl", "")).strip()
        core.check(bool(pkl_s), f"Missing bioassembly_pkl path on {pdb}")
        core.assert_no_forbidden_source(f"{pdb} {pkl_s}", context=f"eval_panel:{pdb}")
        core.require_valid_cutoff_date(row.get("release_date"), ctx=f"eval_panel:{pdb}")
        core.require_hex64(row.get("pkl_sha256"), name=f"eval_panel.pkl_sha256({pdb})")
        core.check(Path(pkl_s).is_file(), f"Missing eval bioassembly .pkl.gz on {pdb}: {pkl_s}", FileNotFoundError)


def load_verified_bioassembly_bytes_only(pkl_path: Path, expected_sha256: str, *, pdb_id: str) -> Dict[str, Any]:
    """Verify full file SHA-256 and deserialize DIRECTLY from verified bytes (NEVER reopen by path!)."""
    raw = core.read_verified_bytes(pkl_path, expected_sha256, label=f"eval_pkl:{pdb_id}")
    bio = pickle.loads(gzip.decompress(raw))
    core.check(str(bio.get("pdb_id", "")).lower() == str(pdb_id).lower(), f"Eval PKL pdb_id mismatch: {bio.get('pdb_id')} != {pdb_id}")
    return bio


def validate_eval_tag_and_isolation(*, tag: str, non_prod_debug: bool, run_pure_repair: bool, out_dir: Path) -> None:
    t = str(tag).strip()
    core.check(bool(t) and "/" not in t and "\\" not in t and ".." not in t, f"Invalid eval tag: {tag!r}")
    if non_prod_debug:
        core.check(
            t.startswith(core.DEBUG_MARKER),
            f"HARD BLOCK (§四.4): Debug evaluation tag MUST start with '{core.DEBUG_MARKER}' (got {t!r}) so debug outputs never collide with production!",
        )
    else:
        core.check(
            not t.startswith(core.DEBUG_MARKER),
            f"Production evaluation cannot use debug tag '{t}'",
        )
    if run_pure_repair and not non_prod_debug:
        core.check(
            "pure_repair" in t.lower() or "secondary" in t.lower(),
            f"HARD BLOCK (§四.4): run_pure_repair=1 requires explicit secondary/pure_repair tag separation (got {t!r})!",
        )


def verify_oof_approval_artifact(approval_json: Optional[Path], expected_sha256: Optional[str]) -> Dict[str, Any]:
    core.check(
        approval_json is not None and bool(str(approval_json).strip()) and bool(str(expected_sha256 or "").strip()),
        "HARD BLOCK (§四.4): Eval mode 'train_oof' requires externally signed --oof_approval_json and --expected_oof_approval_sha256!",
        RuntimeError,
    )
    raw = core.read_verified_bytes(Path(approval_json), str(expected_sha256).strip(), label="oof_approval_json")
    doc = core.strict_json_loads(raw)
    core.check(isinstance(doc, Mapping) and doc.get("oof_eval_authorized") is True, "OOF approval missing oof_eval_authorized=True", RuntimeError)
    return dict(doc)


def lock_eval_fp32():
    import os
    import random
    core.check(os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8","eval CUDA reproducibility policy")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    seed=auth381.CHECKPOINT["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    check_eval_fp32()


def check_eval_fp32():
    c=torch.backends.cuda
    core.check(torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled()
               and torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark and not torch.is_autocast_enabled()
               and not c.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32 and c.math_sdp_enabled()
               and not (c.flash_sdp_enabled() or c.mem_efficient_sdp_enabled() or c.cudnn_sdp_enabled()),"evaluation FP32 drift")


def require_observed_msa(samp):
    value=samp["req_rna_msa"]
    core.check(isinstance(value, (bool,np.bool_)) and bool(value), "approved RNA MSA was not requested")
    core.check(int(samp["rna_nonq_depth"])>0, "no nonquery sequence for signed eval target")


def infer_and_score_v1_2(
    panel: List[Dict[str, Any]],
    *,
    model: base_ej2.UnifiedFlagshipV3J2Model,
    cfg: Any,
    model_meta: Dict[str, Any],
    out_dir: Path,
    tag: str,
    seed_prefix: str,
    device: torch.device,
    n_cycle: int = 10,
    n_sample: int = 5,
    n_step: int = 200,
    enable_rna_msa: bool = True,
    rna_msa_index_json: Path = DEFAULT_RNA_MSA_357_JSON,
    allow_custom_rna_msa_index: bool = False,
    rfm_provider: Optional[RFMv4PriorProvider] = None,
    rnet2_provider: Optional[s2io3.Stage2StrictRNet2Provider] = None,
    tbm_provider: Optional[Any] = None,
    tbm_attach: Optional[Any] = None,
    enable_tbm: bool = False,
    run_pure_repair: bool = False,
    trunk_only: bool = False,
    large_token_threshold: int = 800,
    row_chunk_prepare_cache: int = 256,
    non_prod_debug: bool = False,
) -> Dict[str, Any]:
    """Run deterministic FP32 inference with pre-read panel gate, verified-bytes-only PKL load, & real MSA counters."""
    validate_eval_tag_and_isolation(tag=tag, non_prod_debug=non_prod_debug, run_pure_repair=run_pure_repair, out_dir=out_dir)

    if bool(model.use_rfm_branch):
        core.check(rfm_provider is not None, "HARD BLOCK (§四.4): model.use_rfm_branch=True requires signed rfm_provider (empty provider FORBIDDEN!)", RuntimeError)
    if bool(model.use_rnet2_s_only):
        core.check(rnet2_provider is not None, "HARD BLOCK (§四.4): model.use_rnet2_s_only=True requires Stage2StrictRNet2Provider!", RuntimeError)
    if bool(enable_tbm):
        core.check(tbm_provider is not None and tbm_attach is not None, "enable_tbm=True requires verified TBM provider!", RuntimeError)

    # Validate the external plan at the callable entry before any path from a row is inspected.
    authority=auth381.step2()
    auth381.output_dir(out_dir)
    expected_panel=[core.strict_json_loads(line) for line in auth381.verified(
        auth381.PANEL,authority["eval"]["panel_sha256"]).splitlines() if line.strip()]
    core.check(auth381.canonical(panel)==auth381.canonical(expected_panel),"signed evaluation panel mismatch")
    core.check(non_prod_debug is True and tag==auth381.PRE+"w14c_6u79" and seed_prefix=="W14C_381_EVAL",
               "evaluation scope/tag/seed")
    core.check((n_cycle,n_sample,n_step,large_token_threshold,row_chunk_prepare_cache)==(10,5,200,800,256)
               and not run_pure_repair and not trunk_only,"evaluation procedure")
    core.check(enable_rna_msa is True and not allow_custom_rna_msa_index
               and rna_msa_index_json==DEFAULT_RNA_MSA_357_JSON,"approved evaluation MSA required")
    core.check(not enable_tbm and tbm_provider is None and tbm_attach is None
               and model.use_rfm_branch and model.use_rnet2_s_only and model.prebuild_tbm_bridge,"evaluation branches")
    core.check(model_meta["production_authorized"] is False and model_meta["ckpt_path"]==str(auth381.PAR/"ema_eval.pt")
               and model_meta["parent_sums_sha256"]==auth381.SUM
               and auth381.sha(auth381.canonical(model_meta["parent_contract"]))==auth381.CONTRACT,"evaluation parent")
    _auth_ratio = auth381.require_rnet2_max_rms_ratio(authority)
    core.check(auth381.parse_positive_finite_ratio(getattr(model,"rnet2_max_rms_ratio",None),"model.rnet2_max_rms_ratio").hex()==_auth_ratio.hex()
               and model_meta.get("rnet2_max_rms_ratio_hex")==_auth_ratio.hex(),"evaluation rnet2_max_rms_ratio")
    core.check(device.type=="cuda","actual evaluation requires CUDA")
    lock_eval_fp32()
    preflight_eval_panel_before_any_read(panel)
    cfg.enable_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from v2_bridge import _extract_c1p_center_mask

    rna_msa_sha = "NONE"
    if enable_rna_msa:
        rna_msa_sha = verify_rna_msa_index(Path(rna_msa_index_json), allow_custom=allow_custom_rna_msa_index)

    # Exactly one approved pure-RNA target. No protein template search or external list access.
    core.check(non_prod_debug and [r["pdb_id"] for r in panel]==["6u79"],"evaluation scope")
    core.check(model_meta["authority_sha256"]==authority["authority_sha256"],"evaluation authority")
    signs={}
    for src in ("rfam","tfg"):
        expected=authority["expected_teacher_signature"][src]
        core.check(expected["step"]==model_meta["step"] and expected["head"]==model_meta["confidence_head_sha256"],"eval step/head")
        for key in ("parent_ema_sha256","host_sha256","frozen_sha256","confidence_head_sha256"):
            core.check(expected["pins"][key]==model_meta[key],"evaluation loaded parent discrepancy "+src+" "+key)
        signs[src]=auth381.sha(auth381.canonical(expected))
    core.verify_confidence_head_sha256(model.host,auth381.HEAD,stage="evaluation_before")
    core.check(rfm_provider.mode=="eval_full" and rfm_provider.bindings_sha256==core.EXPECTED_FULL6107_BINDINGS_SHA256,"Full6107")
    core.check(rnet2_provider.rnet2_manifest_sha256==auth381.EVAL_RNET,"eval S-only")
    feat = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider if model.use_rfm_branch else None,
        banned_template_pdbs=(),
        rna_msa_index_json=Path(rna_msa_index_json) if enable_rna_msa else None,
        rna_msa_raw_dir=(base_ej2.RT / "rna_msa/msas") if enable_rna_msa else None,
        enable_prot_msa=True,
        enable_prot_template=False,
        enable_rna_msa=enable_rna_msa,
        rna_msa_drop_prob=0.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date=base_ej2.GLOBAL_CUTOFF_DATE,
    )

    pred_dir = out_dir / "predictions" / tag
    pred_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = out_dir / "derived_coords_pure" / tag if (run_pure_repair and not trunk_only) else None
    if rep_dir is not None:
        rep_dir.mkdir(parents=True, exist_ok=True)

    schedule = model.host.inference_noise_scheduler(N_step=int(n_step), device=device, dtype=torch.float32)
    expected_head_sha = str(model_meta.get("confidence_head_sha256", ""))
    records: List[Dict[str, Any]] = []

    for row in panel:
        t0 = time.perf_counter()
        pdb = str(row["pdb_id"]).lower()
        dom = str(row["domain"]).upper()
        pkl_p = Path(row["bioassembly_pkl"])
        rd = str(row["release_date"])

        # Deserialize DIRECTLY from verified bytes (NEVER reopen by path!)
        bio = load_verified_bioassembly_bytes_only(pkl_p, str(row["pkl_sha256"]), pdb_id=pdb)
        core.check(bio["release_date"]==rd,"positive public date mismatch")
        anchors = base_ej2.extract_pred_side_anchor_indices_input_only(bio)
        slot_tag = f"{seed_prefix}|{pdb}"

        samp = feat.build_sample(
            bio,
            domain=dom,
            crop_size=100000,
            full_max_tokens=100000,
            slot_seed_tag=slot_tag,
            training=False,
            rnp_interface_safe_crop=False,
            force_rna_msa=bool(enable_rna_msa),
            include_gt_labels=False,
        )
        ifd_cpu = dict(samp["input_feature_dict"])
        ifd_cpu.pop("bond_mask", None)
        L = int(len(ifd_cpu["token_index"]))
        n_atoms = int(len(ifd_cpu["ref_pos"]))

        # Read TRUE raw integer MSA counters directly from ifd_cpu (NO fake nonq+1 back-calculation!)
        require_observed_msa(samp)
        req_rna_msa = bool(samp["req_rna_msa"])
        rna_nonq_depth = int(samp["rna_nonq_depth"])
        raw_cnts = core.extract_msa_raw_int_counters(ifd_cpu) if req_rna_msa else {}
        if req_rna_msa:
            core.check("rna_unpair_num_alignments" in raw_cnts, f"HARD BLOCK (§四.1): Missing true raw MSA counter on eval target {pdb}!")
        _exp_n, _exp_d = core.depth_features(req_rna_msa=req_rna_msa, msa_raw=raw_cnts, msa_rows=int(ifd_cpu["msa"].shape[0]))
        core.check(_exp_n == rna_nonq_depth and float(samp["depth_feat"]).hex() == _exp_d.hex(), f"eval depth_feat binary64 mismatch on {pdb}")
        depth_feat = _exp_d
        msa_rows = int(ifd_cpu["msa"].shape[0])
        msa_feature_sha256 = core.sha256_bytes(np.ascontiguousarray(ifd_cpu["msa"].numpy()).tobytes())

        # Verify RFM conditioning was genuinely received for eligible RNA targets (<= 1500 layout)!
        ta, aa = bio["token_array"], bio["atom_array"]
        centres = aa[ta.get_annotation("centre_atom_index")]
        is_rna_tok = centres.is_rna.astype(bool)
        if bool(model.use_rfm_branch) and bool(is_rna_tok.any()):
            rna_asym_lens: Dict[int, int] = {}
            for a_i in centres.asym_id_int[is_rna_tok]:
                ai = int(a_i)
                rna_asym_lens[ai] = rna_asym_lens.get(ai, 0) + 1
            route_e, _view_e, _ll = core.classify_rfm_route_and_view(list(rna_asym_lens.values()))
            if route_e != "OFF" and sum(rna_asym_lens.values()) >= 4:
                core.check(
                    bool(samp["cond_2d"].get("rfm_used", False)),
                    f"HARD BLOCK (§四.4): Eligible eval RNA target '{pdb}' failed to receive RFM-v4 prior (prior_source={samp['cond_2d'].get('prior_source')})!",
                )

        rnet2_cpu = None
        rnet2_stats: Dict[str, Any] = {"has_rnet2": False, "n_valid_tokens": 0, "n_masked_overlen": 0}
        if model.use_rnet2_s_only and rnet2_provider is not None:
            rnet2_cpu = rnet2_provider.align(
                bio.get("sequences", {}),
                is_rna_tok,
                centres.asym_id_int,
                centres.label_entity_id,
                getattr(centres, "label_seq_id", None),
                dropped=False,
            )
            rnet2_stats = {
                k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
                for k, v in rnet2_cpu.items()
                if k not in ("s_rnet", "s_mask")
            }
            if hasattr(rnet2_provider, "rnet2_manifest_sha256"):
                rnet2_stats["rnet2_manifest_sha256"] = rnet2_provider.rnet2_manifest_sha256
            if bool(is_rna_tok.any()):
                core.check(bool(rnet2_stats.get("has_rnet2", False)), f"HARD BLOCK (§四.4): Eligible eval RNA target '{pdb}' failed to receive S-only RNet2 conditioning!")

        tbm_stats: Dict[str, Any] = {"tbm_attempted": False, "tbm_has": False, "n_kept": 0, "n_dropped": 0}
        orig_n_rna = int(row.get("n_rna_chains", len({int(x) for x in centres.asym_id_int[is_rna_tok]})))
        if enable_tbm and tbm_provider is not None and tbm_attach is not None and dom == "RNA" and orig_n_rna == 1:
            tbm_stats["tbm_attempted"] = True
            tok_shas = feat._entity_rna_seq_shas(bio, ta, aa)
            tok_pos = np.where(samp["token_orig_res_id"].numpy() > 0, samp["token_orig_res_id"].numpy() - 1, -1).astype(np.int64)
            tok_c1p = _extract_c1p_center_mask(ta, aa)
            binding = {
                "slot_idx": 0, "pdb_id": pdb,
                "token_is_rna": is_rna_tok, "token_asym_id": centres.asym_id_int.astype(np.int64),
                "token_entity_seq_sha": tok_shas, "token_orig_res_pos": tok_pos, "token_is_c1p_rep": tok_c1p,
            }
            slot_obj = {"slot_idx": 0, "step": 0, "domain": dom, "n_rna_chains": orig_n_rna, "pdb_id": pdb, "release_date": rd, "slot_seed_tag": slot_tag}
            ifd_cpu, tmeta = tbm_attach(tbm_provider, ifd_cpu, binding, slot_obj, drop=0.0, training=False, zero_geom=False, enabled=True)
            tbm_stats["tbm_has"] = bool(ifd_cpu.get("rna_tpl_has", False))
            tbm_stats["n_kept"] = len(tmeta.get("kept", []))
            tbm_stats["n_dropped"] = len(tmeta.get("dropped", []))

        rna_tok_cpu = extract_rna_token_mask(ifd_cpu, L)
        chain_cpu = ifd_cpu["asym_id"]
        has_prot = bool(samp["orig_has_protein"])
        msa_key = f"{seed_prefix}|{pdb}|RNA_MSA_{'ON' if enable_rna_msa else 'OFF'}"
        diff_key = f"{seed_prefix}|{pdb}"
        msa_tape = MSADrawTape(len(ifd_cpu["msa"]), int(n_cycle), msa_key, 16384, 1)

        torch.cuda.reset_peak_memory_stats(device)
        chunk_sz = 4 if L > 2000 else (32 if L > 1000 else (128 if L > 640 else None))
        with torch.autocast(device_type="cuda", enabled=False):
            s_inputs, s_star, z_diff, ifd_dev, _ctx, relp_store, trunk_diag = base_ej2.forward_trunk_j2_long_safe(
                model, ifd_cpu, rna_tok_cpu, chain_cpu, samp["cond_2d"], rnet2_cpu,
                has_protein_context=has_prot, n_cycle=int(n_cycle), depth_feat=depth_feat,
                enable_tbm=bool(enable_tbm), msa_tape=msa_tape, device=device,
                chunk_size=chunk_sz, large_token_threshold=int(large_token_threshold),
                verbose=(L > int(large_token_threshold)),
            )

            core.check(not has_prot and bool(trunk_diag["has_2d"]) and bool(trunk_diag["rnet2_s_applied"]) and not trunk_diag["rnet2_z_allocated"],"missing actual Full/S-only")
            core.check(samp["cond_2d"]["prior_source"]=="rfmv4_nomsa_full_full" and int(rnet2_stats["n_valid_tokens"])==int(is_rna_tok.sum()),"prior source or S coverage")
            core.check(len(trunk_diag["rnet2_cycle_audit"])==int(n_cycle),"S injections")
            if trunk_only:
                peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                s_max = float(s_star.abs().max().item())
                z_max = float(z_diff.abs().max().item())
                core.check(bool(np.isfinite(s_max) and np.isfinite(z_max)), "Non-finite trunk output", RuntimeError)
                s_sha = hashlib.sha256(s_star.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                z_sha = hashlib.sha256(z_diff.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                del s_inputs, s_star, z_diff, ifd_dev, relp_store
                torch.cuda.empty_cache()
                records.append({
                    "pdb_id": pdb, "domain": dom, "release_date": rd,
                    "n_tokens": L, "n_atoms": n_atoms, "trunk_only": True,
                    "req_rna_msa": req_rna_msa, "rna_nonq_depth": rna_nonq_depth, "msa_raw": raw_cnts,
                    "depth_feat_raw": depth_feat, "depth_feat_hex": depth_feat.hex(),
                    "msa_rows": msa_rows, "msa_feature_sha256": msa_feature_sha256,
                    "s_star_max_abs": round(s_max, 5), "z_diff_max_abs": round(z_max, 5),
                    "s_star_sha256": s_sha, "z_diff_sha256": z_sha,
                    "rnet2_stats": rnet2_stats, "tbm_stats": tbm_stats,
                    "trunk_diag": trunk_diag, "prior_source": samp["cond_2d"]["prior_source"],
                    "peak_vram_gib": peak_gib, "elapsed_s": round(time.perf_counter() - t0, 2),
                })
                continue

            diff_tape = DiffusionTape(int(n_sample), n_atoms, int(n_step), diff_key)
            z_diff_owner = [z_diff]
            del z_diff
            xyz_np, scalars, _summaries = base_ej2.run_diffusion_and_confidence_with_pae4(
                host=model.host, cfg=cfg, ifd=ifd_dev, relp_store=relp_store,
                s_inputs=s_inputs, s_star=s_star, z_diff_owner=z_diff_owner,
                anchors=anchors, schedule=schedule, diff_tape=diff_tape,
                n_sample=int(n_sample), n_cycle=int(n_cycle), chunk_size=chunk_sz,
                large_token_threshold=int(large_token_threshold), row_chunk_prepare_cache=int(row_chunk_prepare_cache),
            )
        if expected_head_sha:
            core.verify_confidence_head_sha256(model.host, expected_head_sha, stage=f"eval_post_infer:{pdb}")
        peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        del s_inputs, s_star, ifd_dev, relp_store
        torch.cuda.empty_cache()

        npz_p = pred_dir / f"{auth381.PRE}{pdb}.npz"
        npz_sha = base_ej2._atomic_save_npz(npz_p, pred_coords=xyz_np, **scalars)
        win_idx = int(np.argmax(scalars["ranking_scores"]))

        rec = {
            "pdb_id": pdb, "domain": dom, "release_date": rd,
            "n_tokens": L, "n_atoms": n_atoms, "trunk_only": False,
            "req_rna_msa": req_rna_msa, "rna_nonq_depth": rna_nonq_depth, "msa_raw": raw_cnts,
            "depth_feat_raw": depth_feat, "depth_feat_hex": depth_feat.hex(),
            "msa_rows": msa_rows, "msa_feature_sha256": msa_feature_sha256,
            "draws": s2io3.compute_diffusion_tape_draw_digests(diff_tape),
            "pred_npz": str(npz_p), "pred_npz_sha256": npz_sha, "top1_idx": win_idx,
            "native_scalars": {
                k: (bool(v.item()) if v.dtype == np.bool_ else [round(float(x), 6) for x in v.tolist()])
                for k, v in scalars.items()
            },
            "rnet2_stats": rnet2_stats, "tbm_stats": tbm_stats,
            "trunk_diag": trunk_diag, "prior_source": samp["cond_2d"]["prior_source"],
            "peak_vram_gib": peak_gib, "elapsed_s": round(time.perf_counter() - t0, 2),
        }

        if run_pure_repair and rep_dir is not None:
            topo_pure = pure_rep.extract_input_repair_topology_from_atom_array(bio["atom_array"])
            xyz_rep, rep_auds = pure_rep.repair_coords_v3_pure(xyz_np, topo_pure, mode="local_uid")
            rep_npz = rep_dir / f"{pdb}_pure_repair.npz"
            rep_npz_sha = base_ej2._atomic_save_npz(rep_npz, pred_coords=xyz_rep, **scalars)
            rec["pure_repair_secondary"] = {
                "repaired_npz": str(rep_npz), "repaired_npz_sha256": rep_npz_sha,
                "nb_clash_20_before_sum": sum(int(a["nb_clash_20_before"]) for a in rep_auds),
                "nb_clash_20_after_sum": sum(int(a["nb_clash_20_after"]) for a in rep_auds),
                "chiral_flips_sum": sum(int(a["chiral_flips"]) for a in rep_auds),
            }
        records.append(rec)

    check_eval_fp32()
    core.verify_confidence_head_sha256(model.host,auth381.HEAD,stage="evaluation_after")
    core.check(model.verify_frozen_intact(), "evaluation frozen drift")
    out_summary = {
        "eval_engine_version": EVAL_ENGINE_VERSION, "deterministic_algorithms": True, "seed": auth381.CHECKPOINT["seed"],
        "package_edition": core.PACKAGE_EDITION,
        "NON_PRODUCTION_DEBUG": bool(non_prod_debug),
        "tag": tag,
        "protein_templates": "OFF_PURE_RNA", "expected_teacher_signatures_sha256": signs,
        "authority_sha256":model_meta["authority_sha256"],
        "full6107_sha256":rfm_provider.bindings_sha256, "s_only_sha256":rnet2_provider.rnet2_manifest_sha256,
        "enable_rna_msa": bool(enable_rna_msa),
        "rna_msa_index_json": str(Path(rna_msa_index_json).resolve()) if enable_rna_msa else "NONE",
        "rna_msa_index_sha256": rna_msa_sha,
        "model_meta": model_meta,
        "n_targets": len(records),
        "n_req_rna_msa": sum(int(r["req_rna_msa"]) for r in records),
        "n_rna_msa_nonq_positive": sum(int(r["rna_nonq_depth"] > 0) for r in records),
        "n_sample": int(n_sample), "n_cycle": int(n_cycle), "n_step": int(n_step),
        "trunk_only": bool(trunk_only), "enable_tbm": bool(enable_tbm),
        "records": records,
    }
    base_ej2._atomic_write_json(out_dir / f"{tag}_summary.json", out_summary)
    return out_summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Flagship V3 J2 Evaluation Engine (W14b S2-FIX-369.2)")
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--use_rfm", type=int, default=1, choices=[0, 1])
    ap.add_argument("--use_rnet2", type=int, default=1, choices=[0, 1])
    ap.add_argument("--enable_tbm", type=int, default=0, choices=[0, 1])
    ap.add_argument("--tbm_approval_json", type=Path, default=None)
    ap.add_argument("--expected_tbm_approval_sha256", type=str, default="")
    ap.add_argument("--enable_rna_msa", type=int, default=1, choices=[0, 1])
    ap.add_argument("--rna_msa_index_json", "--rna_msa_index", dest="rna_msa_index_json", type=Path, default=DEFAULT_RNA_MSA_357_JSON)
    ap.add_argument("--allow_custom_rna_msa_index", type=int, default=0, choices=[0, 1])
    # Default to signed real Full6107 (`05a91abd...`) — NEVER None!
    ap.add_argument("--rfm_v4_bindings", type=Path, default=core.FULL6107_BINDINGS_PATH)
    ap.add_argument("--expected_rfm_bindings_sha256", type=str, default=core.EXPECTED_FULL6107_BINDINGS_SHA256)
    ap.add_argument("--rfm_v4_mode", choices=["eval_full", "train_oof"], default="eval_full")
    ap.add_argument("--rfm_v4_folds", type=Path, default=None)
    ap.add_argument("--oof_approval_json", type=Path, default=None)
    ap.add_argument("--expected_oof_approval_sha256", type=str, default="")
    ap.add_argument(
        "--rnet2_search_dirs",
        type=str,
        default=",".join(str(p) for p in DEFAULT_EVAL_RNET2_DIRS),
    )
    ap.add_argument("--expected_rnet2_manifest_sha256", type=str, default="")
    ap.add_argument("--run_pure_repair", type=int, default=0, choices=[0, 1])
    ap.add_argument("--trunk_only", type=int, default=0, choices=[0, 1])
    ap.add_argument("--approved_panel_sha256", type=str, default="")
    ap.add_argument("--expected_parent_ema_sha256", type=str, default="")
    ap.add_argument("--expected_confidence_head_sha256", type=str, default="")
    ap.add_argument("--expected_parent_step", type=int, default=0)
    ap.add_argument("--expected_parent_arm", type=str, default="")
    ap.add_argument("--teacher_signature_json", type=Path, default=None)
    ap.add_argument("--expected_teacher_signature_sha256", type=str, default="")
    ap.add_argument("--allow_step0_debug", type=int, default=0, choices=[0, 1])
    ap.add_argument("--unsafe_debug_only", type=int, default=0, choices=[0, 1])
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=5)
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--large_token_threshold", type=int, default=800)
    ap.add_argument("--seed_prefix", type=str, default="FLAGSHIP_V3_J2_W14B")
    ap.add_argument("--rnet2_max_rms_ratio", type=float, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    auth381.add_args(ap)
    args = ap.parse_args(argv)

    core.assert_no_forbidden_source(str(args.panel), context="eval_panel_path")
    unsafe_debug = bool(args.unsafe_debug_only)
    allow_step0 = bool(args.allow_step0_debug)
    if allow_step0 and not unsafe_debug:
        raise RuntimeError("HARD BLOCK (§1.1): --allow_step0_debug 1 requires --unsafe_debug_only 1!")
    non_prod_debug = bool(unsafe_debug or allow_step0 or not str(args.ckpt).strip())
    validate_eval_tag_and_isolation(
        tag=args.tag, non_prod_debug=non_prod_debug, run_pure_repair=bool(args.run_pure_repair), out_dir=args.out_dir
    )

    authority=auth381.verify_eval(args)
    core.check(args.tag==auth381.PRE+"w14c_6u79","approved evaluation tag")
    tbm_approval=None
    raw_panel=auth381.verified(args.panel,authority['eval']['panel_sha256'])
    panel=[core.strict_json_loads(l) for l in raw_panel.splitlines() if l.strip()]
    preflight_eval_panel_before_any_read(panel)
    core.check([r["pdb_id"] for r in panel]==["6u79"] and all(r["domain"]=="RNA" for r in panel),"pure RNA evaluation roster")
    # Build strict RFM-v4 provider (NEVER empty when use_rfm=1; OOF forbidden unless externally approved!)
    rfm_prov = None
    if bool(args.use_rfm):
        core.check(
            args.rfm_v4_bindings is not None
            and str(args.rfm_v4_bindings).strip() not in ("", ".")
            and Path(args.rfm_v4_bindings).is_file(),
            "HARD BLOCK (§四.4): use_rfm=1 requires signed --rfm_v4_bindings file (empty Full FORBIDDEN!)",
            RuntimeError,
        )
        if args.rfm_v4_mode == "train_oof":
            verify_oof_approval_artifact(args.oof_approval_json, args.expected_oof_approval_sha256)
            core.check(args.rfm_v4_folds is not None and Path(args.rfm_v4_folds).is_file(), "train_oof eval requires signed --rfm_v4_folds")
        else:
            core.read_verified_bytes(Path(args.rfm_v4_bindings), args.expected_rfm_bindings_sha256.strip(), label="rfm_v4_full6107_bindings")
        rfm_prov = RFMv4PriorProvider(
            mode=args.rfm_v4_mode,
            bindings_json=args.rfm_v4_bindings,
            folds_jsonl=args.rfm_v4_folds,
        )

    # Strict S-only RNet2 provider (replaces legacy RNet2CacheProvider!)
    rnet2_prov = None
    if bool(args.use_rnet2):
        rdirs = [Path(x.strip()) for x in args.rnet2_search_dirs.split(",") if x.strip()]
        rnet2_prov = s2io3.Stage2StrictRNet2Provider(
            rdirs,
            expected_rnet2_manifest_sha256=args.expected_rnet2_manifest_sha256.strip() or None,
        )

    tbm_prov = None
    tbm_attach = None
    if bool(args.enable_tbm) and tbm_approval is not None:
        import provider347
        tbm_prov = provider347.Provider(
            Path(tbm_approval["tbm_accepted_dir"]),
            str(tbm_approval["tbm_build_id"]),
            str(tbm_approval["tbm_catalog_sha256"]),
        )
        tbm_attach = provider347.attach_verified

    device = torch.device(args.device)
    lock_eval_fp32()
    model, cfg, model_meta = s2io3.build_flagship_j2_model_strict(
        ckpt_path=Path(args.ckpt) if args.ckpt.strip() else None,
        expected_parent_ema_sha256=args.expected_parent_ema_sha256.strip() or None,
        expected_confidence_head_sha256=args.expected_confidence_head_sha256.strip() or None,
        device=device,
        use_rfm=bool(args.use_rfm),
        use_rnet2=bool(args.use_rnet2),
        prebuild_tbm=True,
        n_cycle=args.n_cycle,
        n_sample=args.n_sample,
        n_step=args.n_step,
        allow_step0_debug=allow_step0,
        expected_parent_step=int(args.expected_parent_step) if int(args.expected_parent_step) > 0 else None,
        expected_parent_arm=args.expected_parent_arm.strip() or None,
        rnet2_max_rms_ratio=auth381.require_rnet2_max_rms_ratio(authority),
    )

    infer_and_score_v1_2(
        panel,
        model=model,
        cfg=cfg,
        model_meta=model_meta,
        out_dir=args.out_dir,
        tag=args.tag,
        seed_prefix=args.seed_prefix,
        device=device,
        n_cycle=args.n_cycle,
        n_sample=args.n_sample,
        n_step=args.n_step,
        enable_rna_msa=bool(args.enable_rna_msa),
        rna_msa_index_json=args.rna_msa_index_json,
        allow_custom_rna_msa_index=bool(args.allow_custom_rna_msa_index),
        rfm_provider=rfm_prov,
        rnet2_provider=rnet2_prov,
        tbm_provider=tbm_prov,
        tbm_attach=tbm_attach,
        enable_tbm=bool(args.enable_tbm),
        run_pure_repair=bool(args.run_pure_repair),
        trunk_only=bool(args.trunk_only),
        large_token_threshold=args.large_token_threshold,
        non_prod_debug=non_prod_debug,
    )


if __name__ == "__main__":
    main()
