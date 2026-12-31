#!/usr/bin/env python3
"""W14c debug-only Stage 2 mixed student. The CLI binds an externally approved
step-2 Stage 1 archive, independently replayed teacher schedule and full input
receipts. The historical preflight API accepts only the pinned test bundle."""
from __future__ import annotations
import consume381 as boundary
import w14c_authority as auth381

import os
import sys

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", "/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import protenix  # noqa: E402

if not str(protenix.__file__).startswith(P3):
    raise RuntimeError(f"FATAL: protenix imported from {protenix.__file__}, not {P3}!")

import argparse
from concurrent.futures import ProcessPoolExecutor
import datetime
import gc
import hashlib
import io
import json
import math
import multiprocessing as mp
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.distributed as dist
import protenix.model.utils as _ptx_utils

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
PHASE0 = HUB / "phase0_full250630"
SHARED = HUB / "shared_code"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W10_DIR = HUB / "node4090/w10_msa357_and_tbm_inference_prep"
W14B_DIR = Path(__file__).resolve().parent
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
FLAGSHIP_DIR = V2 / "dev_post_waveB/flagship_v1_0630_ddp"

for _p in (
    str(W14B_DIR), str(W10_DIR), str(PHASE0), str(NODEC_RNET), str(SHARED), str(FLAGSHIP_DIR), str(T001_CODE),
    str(V1 / "v1_core"), str(V2 / "core"), str(P2 / "p2_core"), str(P2 / "p2_data"),
    str(WORK_V2), str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.append(_p)

from protenix.model.generator import sample_diffusion_training  # noqa: E402
from protenix.model.loss import DistogramLoss, MSELoss  # noqa: E402

from ddp_resume_state import file_sha256, load_full_ddp_checkpoint, save_full_ddp_checkpoint  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_geom_reg import compute_low_noise_geom_reg_p2  # noqa: E402
from p2_losses import crop_masks, domain_mean, rg_losses, smooth_lddt  # noqa: E402
import rnet2_s_only_branch as rnet_s  # noqa: E402
import stage2_bioassembly_io_v3 as s2io3  # noqa: E402
import stage2_s2fix369_core as core  # noqa: E402
import stage2_prefetch_worker_v1_3 as s2worker  # noqa: E402
from train_flagship_ddp import broadcast_model_and_verify, verify_cross_rank_parity  # noqa: E402
from train_rnapro_v3_full250630_ddp import (  # noqa: E402
    EXPECTED_HOST_SHA,
    StratifiedPermutedNoiseSampler,
    _pack_sdev,
    atomic_write_json,
    audit_template_records,
    sync_grads_and_indclip_multi,
    utc_now,
)
from train_t001 import _chunked_interface_atom_mask  # noqa: E402
from unified_model_v3_j2 import UnifiedFlagshipV3J2Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402

EXPECTED_RNA_MSA_357_SHA = s2worker.EXPECTED_RNA_MSA_357_SHA
REQUIRED_SLOT_FIELDS: Tuple[str, ...] = (
    "slot_idx", "step", "rank_owner", "local_mi", "stream", "source_kind",
    "source_weight", "conf_weight", "conf_weight_hex",
    "slot_loss_multiplier_raw", "slot_loss_multiplier_hex", "slot_sha256",
    "pdb_id", "domain", "release_date", "bioassembly_pkl", "pkl_sha256",
    "rfm_key", "rfm_route", "rfm_view", "n_cycle", "slot_seed_tag", "trunk_seed", "diff_seed",
)


def safe_state_digest_64(mapping: Mapping[str, torch.Tensor]) -> str:
    """Full 64-hex SHA-256 over named tensors (byte-compatible with Stage 1 `stage1_4gpu_v371`)."""
    h = hashlib.sha256()
    for k in sorted(mapping.keys()):
        t = mapping[k].detach().cpu().contiguous().reshape(-1)
        h.update(k.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(mapping[k].shape)).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def verify_cross_rank_parity_64(
    model: UnifiedFlagshipV3J2Model, ema: Mapping[str, torch.Tensor], rank: int, world_size: int
) -> Tuple[str, str]:
    p_sha = safe_state_digest_64(model.trainable_state_dict())
    e_sha = safe_state_digest_64(ema)
    if world_size > 1:
        p_all = [None for _ in range(world_size)]
        e_all = [None for _ in range(world_size)]
        dist.all_gather_object(p_all, p_sha)
        dist.all_gather_object(e_all, e_sha)
        if len(set(p_all)) != 1:
            raise RuntimeError(f"LIVE 64-hex SHA diverged across ranks: {p_all}")
        if len(set(e_all)) != 1:
            raise RuntimeError(f"EMA 64-hex SHA diverged across ranks: {e_all}")
    return p_sha, e_sha


def compute_and_verify_step_multipliers_exact(
    step_slots_ordered: Sequence[Mapping[str, Any]],
    source_w_cli: Mapping[str, float],
    *,
    world_size: int,
) -> Dict[int, float]:
    """Exact 0-ULP multiplier check (`VERDICT377 §四.3`): uses `core.compute_step_loss_multipliers` directly!"""
    core.check(len(step_slots_ordered) > 0, "Empty step slots for multiplier computation")
    sw_list: List[float] = []
    cw_list: List[float] = []
    for sl in step_slots_ordered:
        sk = str(sl["source_kind"])
        core.check(sk in source_w_cli, f"Unknown source_kind in slot: {sk!r}")
        sw_val = float(source_w_cli[sk])
        cw_hex = sl.get("conf_weight_hex")
        core.check(isinstance(cw_hex, str) and bool(cw_hex.strip()), f"Missing conf_weight_hex on slot {sl.get('slot_idx')}")
        cw_val = float.fromhex(cw_hex)
        core.check(cw_val == float(sl["conf_weight"]), f"conf_weight raw != hex on slot {sl.get('slot_idx')}")
        sw_list.append(sw_val)
        cw_list.append(cw_val)

    mults = core.compute_step_loss_multipliers(sw_list, cw_list, world_size=world_size)
    out: Dict[int, float] = {}
    for sl, m_val in zip(step_slots_ordered, mults):
        sidx = int(sl["slot_idx"])
        exp_hex = sl.get("slot_loss_multiplier_hex")
        exp_raw = sl.get("slot_loss_multiplier_raw")
        core.check(
            isinstance(exp_hex, str) and bool(exp_hex.strip()) and exp_raw is not None,
            f"HARD BLOCK (§四.3): Missing slot_loss_multiplier_raw/hex on slot {sidx}",
        )
        core.check(
            m_val.hex() == exp_hex and m_val.hex() == core.require_real(exp_raw,name="slot multiplier raw").hex(),
            f"HARD BLOCK (§四.3): 0-ULP slot multiplier drift on slot {sidx}: "
            f"got={m_val.hex()} != schedule raw={float(exp_raw).hex()} or hex={exp_hex}",
        )
        out[sidx] = m_val
    return out


def validate_schedule_dir_strict(
    schedule_dir: Path,
    *,
    expected_schedule_sha: Optional[str],
    expected_steps_sha: Optional[str],
    expected_source_sha: Optional[str],
    world_size: int,
    total_steps_cli: int,
    cli_source_weights: Mapping[str, float],
    unsafe_debug_only: bool,
    authority: Optional[Mapping[str,Any]]=None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[int, Dict[str, Any]], Dict[Tuple[int, int], List[Dict[str, Any]]], Dict[str, str]]:
    """Check the raw tape and then independently bind the validated schedule to its teacher source."""
    sdir = Path(schedule_dir)
    core.check(unsafe_debug_only is True,"NON_PRODUCTION_DEBUG schedule only")
    if authority is not None and authority.get("profile")!="legacy":
        auth381.output_dir(sdir)
    elif sdir!=boundary.HIST:
        core.check(sdir.resolve().is_relative_to(auth381.J),"historical test scope")
    def receive(name,sha):
        path=sdir/(auth381.PRE+name)
        core.check(path.resolve()==path,"noncanonical schedule path")
        return core.read_verified_bytes(path,core.require_hex64(sha,name="expected_"+name),label=name)
    raw_sched=receive("stage2_schedule.json",expected_schedule_sha)
    raw_steps=receive("stage2_steps.jsonl",expected_steps_sha)
    raw_src=receive("source.json",expected_source_sha)
    tape_sha = core.sha256_bytes(raw_sched)
    steps_sha = core.sha256_bytes(raw_steps)
    source_sha = core.sha256_bytes(raw_src)

    sched_obj = core.strict_json_loads(raw_sched)
    src_meta = core.strict_json_loads(raw_src)

    # Check source_json_sha256 parity (closes routes377.py contradiction!)
    stats = sched_obj.get("stats")
    core.check(isinstance(stats, Mapping), "Schedule missing stats mapping")
    core.check(
        str(stats.get("source_json_sha256", "")) == source_sha,
        f"HARD BLOCK (§四.2): Schedule stats.source_json_sha256 ({stats.get('source_json_sha256')}) != actual source.json ({source_sha})",
    )

    # Bit-exact 0-ULP CLI source weight parity (closes np.nextafter(1., 2.) override!)
    sched_sw = stats.get("source_weights")
    core.check(isinstance(sched_sw, Mapping) and len(sched_sw) == 4, "Schedule missing complete 4-source source_weights")
    for k_w in ("real_pdb", "onehop", "rfam15", "tier1_tfg"):
        core.check(k_w in sched_sw and k_w in cli_source_weights, f"Missing weight key '{k_w}'")
        sv = core.require_real(sched_sw[k_w], 0.0, math.inf, name=f"sched_weight[{k_w}]")
        cv = core.require_real(cli_source_weights[k_w], 0.0, math.inf, name=f"cli_weight[{k_w}]")
        core.check(
            sv.hex() == cv.hex(),
            f"HARD BLOCK (§4.3.3/§四.3): Unsigned CLI weight drift on '{k_w}': cli={cv.hex()} != schedule={sv.hex()}",
        )

    # Strict steps.jsonl parsing: NO duplicate step, exact 1..N contiguous!
    step_meta_by_step: Dict[int, Dict[str, Any]] = {}
    for ln in raw_steps.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        r = core.strict_json_loads(ln)
        st_i = core.require_int(r.get("step"), lo=1, name="steps.step")
        core.check(st_i not in step_meta_by_step, f"HARD BLOCK (§四.2): Duplicate step {st_i} in stage2_steps.jsonl!")
        step_meta_by_step[st_i] = r

    n_steps = len(step_meta_by_step)
    core.check(n_steps > 0, "Empty stage2_steps.jsonl")
    core.check(sorted(step_meta_by_step.keys()) == list(range(1, n_steps + 1)), "Non-contiguous steps in stage2_steps.jsonl!")
    if int(total_steps_cli) > 0:
        core.check(int(total_steps_cli) == n_steps, f"CLI total_steps ({total_steps_cli}) != schedule steps ({n_steps})")
    core.check(int(stats.get("total_steps", -1)) == n_steps, "stats.total_steps mismatch")
    core.check(int(stats.get("world_size", -1)) == int(world_size), f"Schedule world_size ({stats.get('world_size')}) != {world_size}")
    main_per_rank = core.require_int(stats.get("main_per_rank"), lo=1, name="main_per_rank")

    # Strict slots + onehop_slots validation: NO dup slot_idx, NO dup/out-of-order (step, rank, local_mi), ALL ranks present, slot_sha256 + 0-ULP multiplier check!
    all_slots_raw = list(sched_obj.get("slots", [])) + list(sched_obj.get("onehop_slots", []))
    core.check(len(all_slots_raw) > 0, "Empty schedule slots")
    seen_slot_idx: Set[int] = set()
    seen_pos: Set[Tuple[int, int, int]] = set()
    by_step_rank: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)

    for sl in all_slots_raw:
        for fk in REQUIRED_SLOT_FIELDS:
            core.check(fk in sl and sl[fk] is not None, f"HARD BLOCK (§四.2): Slot missing required field '{fk}' (slot={sl.get('slot_idx')})")
        sidx = core.require_int(sl["slot_idx"], lo=0, name="slot_idx")
        st_i = core.require_int(sl["step"], lo=1, hi=n_steps, name="slot.step")
        rnk = core.require_int(sl["rank_owner"], lo=0, hi=int(world_size) - 1, name="slot.rank_owner")
        lmi = core.require_int(sl["local_mi"], lo=0, name="slot.local_mi")
        core.check(sidx not in seen_slot_idx, f"HARD BLOCK (§四.2): Duplicate slot_idx={sidx} in schedule!")
        pos_key = (st_i, rnk, lmi)
        core.check(pos_key not in seen_pos, f"HARD BLOCK (§四.2): Duplicate (step, rank_owner, local_mi)={pos_key} in schedule!")
        seen_slot_idx.add(sidx)
        seen_pos.add(pos_key)

        # Verify slot_sha256 integrity!
        sl_no_sha = {k: v for k, v in sl.items() if k != "slot_sha256"}
        recomp_slot_sha = core.canonical_json_sha256(sl_no_sha)
        core.check(
            str(sl["slot_sha256"]) == recomp_slot_sha,
            f"HARD BLOCK (§四.2): slot_sha256 mismatch on slot {sidx}: got={sl['slot_sha256']} != recomputed={recomp_slot_sha}",
        )
        by_step_rank[(st_i, rnk)].append(sl)

    # Check every step has ALL ranks 0..world_size-1, exact local_mi order, AND 0-ULP multipliers!
    for st_i in range(1, n_steps + 1):
        smeta = step_meta_by_step[st_i]
        aux_pr = core.require_int(smeta.get("aux_per_rank"), lo=0, hi=1, name=f"aux_per_rank(step={st_i})")
        exp_lmi = list(range(main_per_rank + aux_pr))
        step_slots_ordered: List[Dict[str, Any]] = []
        for rnk in range(int(world_size)):
            r_list = by_step_rank.get((st_i, rnk))
            core.check(
                r_list is not None and len(r_list) == len(exp_lmi),
                f"HARD BLOCK (§四.2): Missing rank {rnk} or wrong slot count on step {st_i} (got {0 if r_list is None else len(r_list)}, expected {len(exp_lmi)})!",
            )
            # Verify raw order is strictly ascending by local_mi (reject misordered slots!)
            got_lmis = [int(x["local_mi"]) for x in r_list]
            core.check(
                got_lmis == exp_lmi,
                f"HARD BLOCK (§四.2): Out-of-order or gapped local_mi on step {st_i} rank {rnk}: got={got_lmis} != {exp_lmi}",
            )
            step_slots_ordered.extend(r_list)
        # 0-ULP multiplier check across ALL slots of this step!
        compute_and_verify_step_multipliers_exact(step_slots_ordered, cli_source_weights, world_size=world_size)

    boundary.verify_schedule(sched_obj,src_meta,step_meta_by_step,
        dict(schedule=tape_sha,steps=steps_sha,source=source_sha),authority)
    return sched_obj, src_meta, step_meta_by_step, by_step_rank, {
        "tape_sha256": tape_sha,
        "steps_sha256": steps_sha,
        "source_sha256": source_sha,
    }


def validate_and_load_parent_ema_strict(*, model, args, authority=None):
    """Authenticate the external parent before initializing or restoring any student."""
    verified=auth381.verify_student(args)
    core.check(authority is None or verified==authority,"student authorization changed")
    return auth381.load_student_parent(model,args,verified)


def verify_restored_parent(model,ema,args,authority,stage):
    """Verify the actual archived parent and dormant bridge on this rank without reinitializing the student."""
    core.check(stage in ("post_resume","post_smoke_reload"),"restore stage")
    manifest,metadata=auth381.metadata()
    raw=auth381.verified(auth381.PAR/"ema_eval.pt",manifest["ema_eval.pt"])
    core.check(manifest["ema_eval.pt"]==auth381.EMA,"external EMA pin")
    parent=torch.load(io.BytesIO(raw),weights_only=True,map_location="cpu")
    del raw
    current=model.trainable_state_dict()
    expected_ratio = auth381.require_rnet2_max_rms_ratio(authority)
    params,step,contract=auth381.validate_archive(parent,current,
        expected_parent_step=args.expected_parent_step,expected_parent_arm=args.expected_parent_arm,
        expected_parent_host_sha256=auth381.HOST,expected_use_rfm=bool(args.use_rfm),
        expected_use_rnet2=bool(args.use_rnet2),expected_prebuild_tbm=bool(args.prebuild_tbm_bridge),
        expected_rnet2_max_rms_ratio=expected_ratio)
    core.check(step==metadata["step"] and contract==metadata["contract"],"restored parent vs metadata")
    core.check(auth381.verify_student(args)==authority,"restored parent authority")
    core.check(auth381.parse_positive_finite_ratio(getattr(model,"rnet2_max_rms_ratio",None),"model.rnet2_max_rms_ratio").hex()==expected_ratio.hex(),"restored model rnet2_max_rms_ratio")
    core.check(model.use_rfm_branch and model.use_rnet2_s_only and model.prebuild_tbm_bridge and
               model.tbm_bridge is not None and args.enable_tbm==0,"restored model switches")
    core.check(model.checkpoint_diagnostics()["rnet2_z_params"]==0,"restored S-only policy")
    core.verify_confidence_head_sha256(model.host,auth381.HEAD,stage=stage)
    core.check(model.frozen_sha256==auth381.FROZEN and model.verify_frozen_intact(),"restored frozen host")
    bridge=[k for k in params if k.startswith("tbm_bridge.")]
    core.check(bool(bridge) and set(bridge)==set(model.tbm_trainable_names),"restored bridge membership")
    for k in bridge:
        for state in (current,ema):
            v=state[k]
            core.check(v.dtype==params[k].dtype and torch.equal(v.detach().cpu(),params[k]),"dormant bridge changed: "+k)
    return dict(NON_PRODUCTION_DEBUG=True,production_authorized=False,stage=stage,parent_step=step,
        authority_sha256=authority["authority_sha256"],manifest_sha256=auth381.SUM,
        metadata_sha256=manifest["metadata.json"],state_sha256=manifest["state.pt"],
        ema_archive_sha256=manifest["ema_eval.pt"],frozen_sha256=model.frozen_sha256,
        confidence_head_sha256=auth381.HEAD,bridge_tensors=len(bridge),live_and_ema_bridge_equal=True,
        use_rfm_branch=bool(model.use_rfm_branch),use_rnet2_s_only=bool(model.use_rnet2_s_only),
        prebuild_tbm_bridge=bool(model.prebuild_tbm_bridge),enable_tbm=bool(args.enable_tbm))


def verify_replay_records_strict_64(orig_rec: Mapping[str, Any], replay_rec: Mapping[str, Any]) -> Dict[str, Any]:
    """Full 64-hex + raw-hex replay verification (`VERDICT377 §四.3` & Stage 1 `guard367_4gpu`).

    Flipping ANY single bit/char (including the 64th hex char!) in `live_sha256`, `ema_sha256`,
    `full_input_sha256`, `loss_hex`, `gstats_raw_hex`, or `cursor` IMMEDIATELY raises ValueError!
    """
    for label, r in (("original", orig_rec), ("replay", replay_rec)):
        core.require_hex64(r.get("live_sha256"), name=f"{label}.live_sha256")
        core.require_hex64(r.get("ema_sha256"), name=f"{label}.ema_sha256")
        core.check(r.get("live_sha16") == r["live_sha256"][:16], f"{label}.live_sha16 != live_sha256[:16]")
        core.check(r.get("ema_sha16") == r["ema_sha256"][:16], f"{label}.ema_sha16 != ema_sha256[:16]")

    checks = {
        "live_sha256_exact": replay_rec["live_sha256"] == orig_rec["live_sha256"],
        "ema_sha256_exact": replay_rec["ema_sha256"] == orig_rec["ema_sha256"],
        "live_sha16_exact": replay_rec["live_sha16"] == orig_rec["live_sha16"],
        "ema_sha16_exact": replay_rec["ema_sha16"] == orig_rec["ema_sha16"],
        "loss_hex_exact": replay_rec.get("loss_hex") == orig_rec.get("loss_hex") and isinstance(orig_rec.get("loss_hex"), str),
        "gstats_raw_hex_exact": replay_rec.get("gstats_raw_hex") == orig_rec.get("gstats_raw_hex") and isinstance(orig_rec.get("gstats_raw_hex"), Mapping),
        "pre_clip_norms_raw_hex_exact": replay_rec.get("pre_clip_norms_raw_hex")==orig_rec.get("pre_clip_norms_raw_hex"),
        "cursor_exact": replay_rec.get("cursor") == orig_rec.get("cursor") and isinstance(orig_rec.get("cursor"), Mapping),
    }
    om = orig_rec.get("micros", [])
    rm = replay_rec.get("micros", [])
    core.check(len(om) == len(rm) and len(om) > 0, "Replay micro count mismatch")
    micros_exact = True
    for a, b in zip(om, rm):
        core.require_hex64(a.get("full_input_sha256"), name="orig.micro.full_input_sha256")
        core.require_hex64(b.get("full_input_sha256"), name="replay.micro.full_input_sha256")
        for k in (
            "slot_idx", "slot_sha256", "full_input_sha256","raw_input_sha256","msa_feature_sha256",
            "msa_policy","rnet2_receipt","prior_receipt","template_receipt","rnet2_injection","distilled_a3m_receipts","teacher_receipt",
            "loss_multiplier_hex", "loss_hex", "depth_feat_hex",
            "req_rna_msa", "rna_nonq_depth", "rfm_used", "rnet2_used", "tbm_used",
        ):
            if a.get(k) != b.get(k):
                micros_exact = False
                raise ValueError(f"HARD BLOCK (§四.3): Replay micro mismatch on slot {a.get('slot_idx')} field '{k}': orig={a.get(k)!r} != replay={b.get(k)!r}")
    checks["micros_exact"] = micros_exact
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise ValueError(f"HARD BLOCK (§四.3): Full 64-hex replay verification failed on: {failed}")
    return checks


def _step_micro_stage2(
    model: UnifiedFlagshipV3J2Model,
    sdev: Dict[str, Any],
    *,
    n_cycle: int,
    diff_bs: int,
    diff_chunk: int,
    loss_multiplier: float,
    disto_loss_fn: DistogramLoss,
    mse_loss_fn: MSELoss,
    sigma_data: float,
    trunk_seed: int,
    diff_seed: int,
    w_clash: float,
    w_bond: float,
    w_rg: float,
    enable_tbm: bool,
    use_bf16_trunk: bool,
    source_kind: str,
) -> Dict[str, Any]:
    host = model.host
    ifd = sdev["ifd"]
    gt_c = sdev["gt_coords"]
    gt_m = sdev["gt_atom_mask"]
    valid_a = gt_m > 0.5
    supervised_count = int(valid_a.sum().item())
    core.check(bool(supervised_count > 0), f"Zero supervised atoms on {sdev['pdb_id']}!", RuntimeError)
    L = len(ifd["token_index"])
    is_onehop = (sdev["domain"] == "ONEHOP_RBP" or source_kind == "onehop")

    rna_tok = extract_rna_token_mask(ifd, L)
    rep = ifd["distogram_rep_atom_mask"].bool()
    chain = ifd["asym_id"]
    is_rna_a = ifd["is_rna"].bool()
    is_prot_a = ifd["is_protein"].bool()
    is_nuc_a = is_rna_a | ifd["is_dna"].bool()
    a2t = ifd["atom_to_token_idx"].long()

    cm = crop_masks(
        is_cropped=sdev["is_cropped"],
        visible=valid_a[rep],
        chain=chain,
        original_index=sdev["token_orig_res_id"],
    )
    if sdev["is_cropped"]:
        core.check(bool(not cm["global_rg"] and not cm["global_pose"]), "Cropped sample cannot use global Rg/pose", RuntimeError)

    rnet2_audit: List[Dict[str, Any]] = []
    cpu_st = torch.get_rng_state()
    cuda_st = torch.cuda.get_rng_state()
    np_st = np.random.get_state()
    py_st = random.getstate()
    try:
        ctx = model.encode_2d(
            rna_tok,
            chain,
            has_protein_context=sdev["orig_has_protein"],
            cond=sdev["cond"],
        )
        torch.manual_seed(trunk_seed)
        torch.cuda.manual_seed(trunk_seed)
        np.random.seed(trunk_seed)
        random.seed(trunk_seed)

        s_in, s_st, z_st, tbm_applied = model.forward_trunk(
            ifd,
            ctx,
            n_cycle=n_cycle,
            train_grad=True,
            use_bf16_trunk=bool(use_bf16_trunk),
            depth_feat=sdev["depth_feat"],
            rnet2_cond=sdev["rnet2_cond"],
            enable_tbm=enable_tbm,
            rnet2_audit=rnet2_audit,
        )
        z_diff = model.refine_pair(z_st, rna_tok, ctx)

        with torch.autocast(device_type="cuda", enabled=False):
            disto_logits = host.distogram_head(z_diff.float())
            l_dist = disto_loss_fn(logits=disto_logits, true_coordinate=gt_c, coordinate_mask=gt_m, rep_atom_mask=rep)
            pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff.float(), False)
            p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
            )

            torch.manual_seed(diff_seed)
            torch.cuda.manual_seed(diff_seed)
            np.random.seed(diff_seed)
            random.seed(diff_seed)

            eff_bs = int(diff_bs)
            eff_chunk = min(int(diff_chunk), eff_bs)
            _rot_rng = np.random.default_rng(int(diff_seed) ^ 0x5A5A5A5A)
            _orig_urr = _ptx_utils.uniform_random_rotation

            def _det_urr(N_sample: int = 1) -> torch.Tensor:
                r = Rotation.random(num=N_sample, random_state=_rot_rng)
                return torch.from_numpy(r.as_matrix()).float()

            active_noise_sampler = StratifiedPermutedNoiseSampler(host.train_noise_sampler, seed=int(diff_seed) ^ 0xA5A5A5A5)
            _ptx_utils.uniform_random_rotation = _det_urr
            try:
                _, x_den_f, sig_f = sample_diffusion_training(
                    noise_sampler=active_noise_sampler,
                    denoise_net=host.diffusion_module,
                    label_dict={"coordinate": gt_c, "coordinate_mask": gt_m},
                    input_feature_dict=ifd,
                    s_inputs=s_in.float(), s_trunk=s_st.float(), z_trunk=None,
                    pair_z=pair_z, p_lm=p_lm, c_l=c_l,
                    N_sample=eff_bs, diffusion_chunk_size=eff_chunk,
                    use_conditioning=True, enable_efficient_fusion=False,
                )
            finally:
                _ptx_utils.uniform_random_rotation = _orig_urr

            with torch.no_grad():
                true_aligned, _ = mse_loss_fn.weighted_rigid_align(
                    pred_coordinate=x_den_f.float(), true_coordinate=gt_c, coordinate_mask=gt_m,
                    is_dna=ifd["is_dna"], is_rna=ifd["is_rna"], is_ligand=ifd["is_ligand"],
                )
                iface_a = (
                    torch.zeros_like(valid_a)
                    if is_onehop
                    else _chunked_interface_atom_mask(gt_c, valid_a, is_rna_a, is_prot_a, cutoff=8.0, chunk=512)
                )

            per_sample_scale = (sig_f ** 2 + sigma_data ** 2) / ((sigma_data * sig_f) ** 2)
            atom_sq = (1.0 / 3.0) * (x_den_f.float() - true_aligned.detach()).pow(2).sum(dim=-1) * per_sample_scale[:, None]
            if is_onehop:
                prot = (valid_a & is_prot_a).unsqueeze(0)
                if bool(is_rna_a.any()) or not bool(prot.any()):
                    raise ValueError("1-Hop requires supervised protein and no RNA")
                empty = torch.zeros_like(prot)
                l_mse = domain_mean(atom_sq, {"rna": empty, "protein": prot, "interface": empty})
            else:
                l_mse = domain_mean(
                    atom_sq,
                    {
                        "rna": (valid_a & is_rna_a).unsqueeze(0),
                        "protein": (valid_a & is_prot_a).unsqueeze(0),
                        "interface": (valid_a & iface_a).unsqueeze(0),
                    },
                )
            l_sl = smooth_lddt(x_den_f.float(), gt_c, valid_a, is_nuc_a, chunk=256, rna=is_rna_a, protein=is_prot_a)
            reg = compute_low_noise_geom_reg_p2(
                x_den_f.float(), sig_f.float(), gt_m, a2t, chain,
                sdev["token_orig_res_id"], sdev["train_o3p_pairs"],
                atom_ref_uid=sdev["atom_ref_uid"],
                clash_cut=2.0, bond_lo=1.52, bond_hi=1.70, sigma_gate=2.0, block_size=256,
            )
            rgs = rg_losses(x_den_f.float(), gt_c, valid_a, is_rna_a, is_cropped=sdev["is_cropped"], low_noise=(sig_f < 2.0))
            if is_onehop:
                l_rg = rgs["whole"] if (not sdev["is_cropped"]) else gt_c.new_zeros(())
            else:
                l_rg = rgs["rna"] if (sdev["is_cropped"] or not sdev["orig_has_protein"]) else 0.5 * (rgs["rna"] + rgs["whole"])

            loss = (
                4.0 * (l_mse + l_sl)
                + 1.0 * l_dist
                + float(w_clash) * reg["loss_clash"]
                + float(w_bond) * reg["loss_bond"]
                + float(w_rg) * l_rg
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss on {sdev['pdb_id']}!")
            (loss * float(loss_multiplier)).backward()
    finally:
        torch.set_rng_state(cpu_st)
        torch.cuda.set_rng_state(cuda_st)
        np.random.set_state(np_st)
        random.setstate(py_st)

    loss_raw = float(loss.detach().item())
    mult_raw = float(loss_multiplier)
    depth_raw = float(sdev["depth_feat"])
    has_rnet2 = bool(sdev["rnet2_cond"] is not None and sdev["rnet2_cond"].get("has_rnet2", False))
    return {
        "slot_idx": int(sdev["slot_idx"]),
        "slot_sha256": str(sdev["slot_sha256"]),
        "stream": str(sdev["stream"]),
        "source_kind": str(source_kind),
        "pdb": sdev["pdb_id"],
        "domain": sdev["domain"],
        "L": int(L),
        "n_atoms": int(gt_c.shape[0]),
        "supervised_count": int(supervised_count),
        "loss_multiplier": mult_raw,
        "loss_multiplier_hex": mult_raw.hex(),
        "msa_rows": int(ifd["msa"].shape[0]),
        "req_rna_msa": bool(sdev["req_rna_msa"]),
        "rna_nonq_depth": int(sdev["rna_nonq_depth"]),
        "depth_feat": depth_raw,
        "depth_feat_hex": depth_raw.hex(),
        "n_cycle": int(n_cycle),
        "is_cropped": bool(sdev["is_cropped"]),
        "prior": str(sdev["cond"].get("prior_source", "none")),
        "rfm_used": bool(ctx.get("has_2d", False)),
        "corrupted": bool(sdev["cond"].get("corrupted", False)),
        "rnet2_used": has_rnet2,
        "rnet2_injection":rnet2_audit,
        "tbm_used": bool(tbm_applied),
        "loss_raw": loss_raw,
        "loss_hex": loss_raw.hex(),
        "loss": round(loss_raw, 6),
        "mse": round(float(l_mse.detach().item()), 5),
        "slddt": round(float(l_sl.detach().item()), 5),
        "dist": round(float(l_dist.detach().item()), 5),
        "clash": round(float(reg["loss_clash"].detach().item()), 6),
        "bond": round(float(reg["loss_bond"].detach().item()), 6),
        "rg": round(float(l_rg.detach().item()), 5),
    }


class Stage2SlotPrefetcher:
    def __init__(self, slots: List[Dict[str, Any]], worker_cfg: Dict[str, Any], workers: int):
        self.slots = slots
        self.workers = max(1, int(workers))
        self.idx = 0
        self.pending: Dict[int, Any] = {}
        self.window = max(2, 2 * self.workers)
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=s2worker.start_worker,
            initargs=(worker_cfg,),
        )
        for j in range(min(self.window, len(self.slots))):
            self.pending[j] = self.pool.submit(s2worker.fetch_slot, self.slots[j])

    def pop_next(self, expected_slot_idx: int):
        j = self.idx
        sl = self.slots[j]
        core.check(bool(int(sl["slot_idx"]) == int(expected_slot_idx)), f"Prefetch drift: {sl['slot_idx']} != {expected_slot_idx}", RuntimeError)
        t0 = time.perf_counter()
        raw, tpl_audit, rnet2_bytes, audit_meta, cpu_s, _ = self.pending.pop(j).result(timeout=900)
        wait_s = time.perf_counter() - t0
        nxt = j + self.window
        if nxt < len(self.slots):
            self.pending[nxt] = self.pool.submit(s2worker.fetch_slot, self.slots[nxt])
        self.idx += 1
        samp = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
        rnet2_cpu = torch.load(io.BytesIO(rnet2_bytes), map_location="cpu", weights_only=False) if rnet2_bytes is not None else None
        return samp, tpl_audit, rnet2_cpu, audit_meta, wait_s, cpu_s

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Isolated Stage-2 debug replay (W14c S2-FIX-381.1)",allow_abbrev=False)
    ap.add_argument("--arm", type=str, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--schedule_dir", type=Path, required=True)
    ap.add_argument("--expected_schedule_sha", type=str, default="")
    ap.add_argument("--expected_steps_sha", type=str, default="")
    ap.add_argument("--expected_source_sha", type=str, default="")
    ap.add_argument("--init_from_stage1_ema", type=str, default="")
    ap.add_argument("--expected_parent_ema_sha256", type=str, default="")
    ap.add_argument("--expected_confidence_head_sha256", type=str, default="")
    ap.add_argument("--expected_parent_step", type=int, default=0)
    ap.add_argument("--expected_parent_arm", type=str, default="")
    ap.add_argument("--expected_parent_dir", type=str, default="")
    ap.add_argument("--allow_step0_debug", type=int, default=0, choices=[0, 1])
    ap.add_argument("--unsafe_debug_only", type=int, default=0, choices=[0, 1])
    ap.add_argument("--rfm_oof_bindings", type=str, default=str(core.OOF6107_BINDINGS_PATH))
    ap.add_argument("--folds_jsonl", type=str, default=str(core.FREEZE02_DIR / "folds.jsonl"))
    ap.add_argument("--rfm_stage2_full_bindings", type=str, default=str(core.DEFAULT_W12_BINDINGS_PATH))
    ap.add_argument("--rna_msa_index_json", type=Path, default=s2worker.DEFAULT_RNA_MSA_357_JSON)
    ap.add_argument("--allow_custom_rna_msa_index", type=int, default=0, choices=[0, 1])
    ap.add_argument(
        "--rnet2_search_dirs",
        type=str,
        default=",".join([
            str(HUB / "nodeA/rnet2_cache_w0_46"),
            str(PHASE0 / "rnet2_v4_union744"),
            str(W4_DIR / "rnet2_s_only"),
            str(W5_DIR / "tier1_tfg_hints_pack/rnet2_s_only_backfill"),
        ]),
    )
    ap.add_argument("--use_rfm", type=int, default=1, choices=[0, 1])
    ap.add_argument("--use_rnet2", type=int, default=1, choices=[0, 1])
    ap.add_argument("--enable_rna_msa", type=int, default=1, choices=[0, 1])
    ap.add_argument("--prebuild_tbm_bridge", type=int, default=1, choices=[0, 1])
    ap.add_argument("--enable_tbm", type=int, default=0, choices=[0, 1])
    ap.add_argument("--tbm_approval_json", type=Path, default=None)
    ap.add_argument("--expected_tbm_approval_sha256", type=str, default="")
    ap.add_argument("--w_real", type=float, default=1.0)
    ap.add_argument("--w_onehop", type=float, default=0.5)
    ap.add_argument("--w_rfam", type=float, default=0.7)
    ap.add_argument("--w_tfg", type=float, default=0.8)
    ap.add_argument("--w_clash", type=float, default=5.0)
    ap.add_argument("--w_bond", type=float, default=0.10)
    ap.add_argument("--w_rg", type=float, default=0.10)
    ap.add_argument("--crop_size", type=int, default=384)
    ap.add_argument("--full_max_tokens", type=int, default=384)
    ap.add_argument("--rnp_interface_safe_crop", type=int, default=1, choices=[0, 1])
    ap.add_argument("--use_bf16_trunk", type=int, default=0, choices=[0, 1])
    ap.add_argument("--diff_bs", type=int, default=4)
    ap.add_argument("--diff_chunk", type=int, default=2)
    ap.add_argument("--lr_host", type=float, default=1.0e-5)
    ap.add_argument("--lr_new", type=float, default=5.0e-5)
    ap.add_argument("--lr_rnet2", type=float, default=2.5e-5)
    ap.add_argument("--lr_tbm", type=float, default=5.0e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--total_steps", type=int, default=0)
    ap.add_argument("--max_steps_this_run", type=int, default=0)
    ap.add_argument("--ema_decay", type=float, default=0.995)
    ap.add_argument("--rna_msa_drop_prob", type=float, default=0.50)
    ap.add_argument("--rfm_drop_prob", type=float, default=0.25)
    ap.add_argument("--rfm_corrupt_prob", type=float, default=0.20)
    ap.add_argument("--rnet2_drop_prob", type=float, default=0.25)
    ap.add_argument("--rnet2_max_rms_ratio", type=float, default=None)
    ap.add_argument("--ban_attestation_json", type=Path, default=None)
    ap.add_argument("--expected_ban_attestation_sha256", type=str, default="")
    ap.add_argument("--template_snapshot_json", type=Path, default=None)
    ap.add_argument("--expected_template_snapshot_sha256", type=str, default="")
    ap.add_argument("--tbm_drop_prob", type=float, default=0.50)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--deterministic", type=int, default=1, choices=[0, 1])
    ap.add_argument("--parity_smoke", type=int, default=0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--resume_expected_sums_sha", type=str, default=None)
    auth381.add_args(ap)
    args = ap.parse_args(argv)
    authority=auth381.verify_student(args)
    core.check(core.DEBUG_MARKER in args.arm,"student debug arm")
    core.check(args.workers in (1,2),"student worker count")
    core.check(args.use_rfm==args.use_rnet2==args.prebuild_tbm_bridge==args.enable_rna_msa==args.deterministic==args.rnp_interface_safe_crop==1,"student switches")
    core.check(not args.enable_tbm and not args.tbm_approval_json and not args.expected_tbm_approval_sha256 and
               not args.allow_custom_rna_msa_index and not args.use_bf16_trunk,"student policy")
    core.check((args.seed,args.total_steps,args.diff_bs,args.diff_chunk)==(20261231,3,4,2),"student schedule policy")
    verified_crop_size, verified_full_max_tokens = auth381.verify_student_debug_size(
        authority, args.crop_size, args.full_max_tokens
    )
    core.check(args.parity_smoke in (0,3) and (args.parity_smoke==3 or args.resume is not None),"isolated parity or restore only")
    if args.resume is not None:
        auth381.output_dir(args.resume)
        core.require_hex64(args.resume_expected_sums_sha,name="resume_expected_sums_sha")
    else:
        core.check(not args.resume_expected_sums_sha,"unexpected resume approval")
    expected_ratio = auth381.require_rnet2_max_rms_ratio(authority)
    for name,value in dict(rna_msa_drop_prob=.50,rfm_drop_prob=.25,rnet2_drop_prob=.25,rfm_corrupt_prob=.2,
                           w_clash=5.,w_bond=.1,w_rg=.1,lr_host=1e-5,lr_new=5e-5,
                           lr_rnet2=2.5e-5,lr_tbm=5e-5,weight_decay=1e-4,warmup_steps=50,ema_decay=.995,tbm_drop_prob=.5).items():
        core.check(float(getattr(args,name)).hex()==float(value).hex(),"unapproved student policy "+name)
    got_ratio = auth381.parse_positive_finite_ratio(args.rnet2_max_rms_ratio, "rnet2_max_rms_ratio")
    core.check(got_ratio.hex()==expected_ratio.hex(),"unapproved student policy rnet2_max_rms_ratio")
    rnet2_dirs = [x.strip() for x in args.rnet2_search_dirs.split(",") if x.strip()]
    boundary.check_cfg(dict(vars(args),rnet2_search_dirs=rnet2_dirs,use_rfm=True,use_rnet2=True,enable_rna_msa=True,rnp_interface_safe_crop=True))
    # Verify external zero-leak ban cross-attestation & positive template snapshot at CLI preflight BEFORE any model/worker/template read!
    preflight_ban_gate = boundary.PublicDates(
        ban_attestation_json=args.ban_attestation_json,
        expected_ban_attestation_sha256=args.expected_ban_attestation_sha256,
        template_snapshot_json=args.template_snapshot_json,
        expected_template_snapshot_sha256=args.expected_template_snapshot_sha256,
    )

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    core.check(bool(world_size == 2), f"Expected 2-GPU DDP (world_size=2), got {world_size}", RuntimeError)

    source_w_cli = {
        "real_pdb": float(args.w_real),
        "onehop": float(args.w_onehop),
        "rfam15": float(args.w_rfam),
        "tier1_tfg": float(args.w_tfg),
    }
    sched_obj, src_meta, step_meta_by_step, by_step_rank, sched_shas = validate_schedule_dir_strict(
        args.schedule_dir,
        expected_schedule_sha=args.expected_schedule_sha.strip() or None,
        expected_steps_sha=args.expected_steps_sha.strip() or None,
        expected_source_sha=args.expected_source_sha.strip() or None,
        world_size=world_size,
        total_steps_cli=int(args.total_steps),
        cli_source_weights=source_w_cli,
        unsafe_debug_only=bool(args.unsafe_debug_only),authority=authority,
    )
    total_steps = len(step_meta_by_step)

    student_schedule=boundary.worker_binding(args.schedule_dir,(sched_obj,src_meta,step_meta_by_step,by_step_rank,sched_shas),authority)
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))

    try:
        enforce_fp32_no_tf32()
        torch.use_deterministic_algorithms(bool(args.deterministic))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            core.check(not any(args.out_dir.iterdir()),"refusing to overwrite debug output")
        dist.barrier()

        ban_set = boundary.PublicDates(
            ban_attestation_json=args.ban_attestation_json,
            expected_ban_attestation_sha256=args.expected_ban_attestation_sha256,
            template_snapshot_json=args.template_snapshot_json,
            expected_template_snapshot_sha256=args.expected_template_snapshot_sha256,
        )
        rna_msa_sha = file_sha256(args.rna_msa_index_json) if args.enable_rna_msa else "NONE"
        if args.enable_rna_msa and (not bool(args.allow_custom_rna_msa_index)) and rna_msa_sha != EXPECTED_RNA_MSA_357_SHA:
            raise RuntimeError(
                f"Stage-2 requires pinned literal-sequence rna_msa_sequence357.json ({EXPECTED_RNA_MSA_357_SHA}), "
                f"got {rna_msa_sha} from {args.rna_msa_index_json}"
            )

        host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
        core.check(bool(host_sha == EXPECTED_HOST_SHA), f"Host SHA mismatch: {host_sha}", RuntimeError)
        cfg.enable_tf32 = False
        enforce_fp32_no_tf32(cfg)
        core.check(bool(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32), "TF32 re-lock failed!", RuntimeError)
        cfg.use_msa = True
        cfg.use_rna_msa = bool(args.enable_rna_msa)
        cfg.use_template = True

        model = UnifiedFlagshipV3J2Model(
            host,
            use_rfm_branch=bool(args.use_rfm),
            use_rnet2_s_only=bool(args.use_rnet2),
            prebuild_tbm_bridge=bool(args.prebuild_tbm_bridge),
            prediff_blocks=2,
            init_seed=20261230,
            rnet2_max_rms_ratio=expected_ratio,
        )
        diags = model.checkpoint_diagnostics()
        core.check(bool(int(diags["rnet2_z_params"]) == 0), f"Forbidden RNet2 z params: {diags}", RuntimeError)

        stage1_init_step,init_ema_sha,parent_contract=validate_and_load_parent_ema_strict(
            model=model,args=args,authority=authority)
        expected_head_sha=authority["expected_head_sha256"]
        core.check(stage1_init_step==2 and init_ema_sha==auth381.EMA,"wrong parent")

        manifest_contract = {
            "stage": "stage2_joint_distill_ddp_s2fix369_2",
            "tape_sha256": sched_shas["tape_sha256"],
            "steps_sha256": sched_shas["steps_sha256"],
            "source_sha256": sched_shas["source_sha256"],
            "positive_template_dates_sha256":boundary.DATE_SHA,
            "positive_template_filter":True,"NON_PRODUCTION_DEBUG":True,
            "ban_attestation_sha256":ban_set.ban_attestation_sha256,
            "expected_ban_normalized_sha256":ban_set.ban_attestation_receipt["expected_ban_normalized_sha256"],
            "valid_id_set_sha256":ban_set.ban_attestation_receipt["valid_id_set_sha256"],
            "obsolete_map_sha256":ban_set.obsolete_map_sha256,
            "template_date_policy":boundary.TEMPLATE_DATE_POLICY,
            "template_snapshot_sha256":ban_set.template_snapshot_sha256,
            "template_parser_version":ban_set.template_parser_version,
            "template_snapshot_n_entries":ban_set.template_snapshot["n_entries"],
            "student_debug_crop_size":verified_crop_size,
            "student_debug_full_max_tokens":verified_full_max_tokens,
            "allowed_student_debug_sizes":[list(p) for p in auth381.require_allowed_student_debug_sizes(authority)],
            "expected_rnet2_max_rms_ratio_hex":expected_ratio.hex(),
            "authority_sha256":authority["authority_sha256"],
            "expected_teacher_signature_sha256":boundary.digest(authority["expected_teacher_signature"]),
            "parent_contract_sha256":boundary.digest(parent_contract),
            "parent_sums_sha256":auth381.SUM,
            "parent_step":stage1_init_step,
            "folds_sha256":core.FREEZE02_FOLDS_SHA,
            "rnet2_dirs_sha256":boundary.digest(core.PINNED_RNET2_DIR_ANCHORS),
            "rna_msa_index_sha256": rna_msa_sha,
            "init_from_stage1_ema_sha256": init_ema_sha,
            "expected_confidence_head_sha256": expected_head_sha,
            "rfm_oof_bindings_sha256": file_sha256(Path(args.rfm_oof_bindings)) if args.rfm_oof_bindings.strip() else "NONE",
            "rfm_stage2_full_bindings_sha256": file_sha256(Path(args.rfm_stage2_full_bindings)) if args.rfm_stage2_full_bindings.strip() else "NONE",
            "tbm_build_id": "APPROVED" if args.enable_tbm else "DORMANT",
        }
        config_contract = {
            "arm": str(args.arm),
            "seed": int(args.seed),
            "deterministic": bool(args.deterministic),
            "use_rfm": bool(args.use_rfm),
            "use_rnet2": bool(args.use_rnet2),
            "enable_rna_msa": bool(args.enable_rna_msa),
            "prebuild_tbm_bridge": bool(args.prebuild_tbm_bridge),
            "enable_tbm": bool(args.enable_tbm),
            "use_bf16_trunk": bool(args.use_bf16_trunk),
            "w_real_hex": float(args.w_real).hex(),
            "w_onehop_hex": float(args.w_onehop).hex(),
            "w_rfam_hex": float(args.w_rfam).hex(),
            "w_tfg_hex": float(args.w_tfg).hex(),
            "w_clash": float(args.w_clash),
            "w_bond": float(args.w_bond),
            "w_rg": float(args.w_rg),
            "crop_size": int(verified_crop_size),
            "full_max_tokens": int(verified_full_max_tokens),
            "diff_bs": int(args.diff_bs),
            "diff_chunk": int(args.diff_chunk),
            "lr_host": float(args.lr_host),
            "lr_new": float(args.lr_new),
            "lr_rnet2": float(args.lr_rnet2),
            "lr_tbm": float(args.lr_tbm),
            "total_steps": int(total_steps),
            "init_seed":20261230,"rnp_interface_safe_crop":True,
            "online_settings": {k:float(getattr(args,k)).hex() for k in (
                "rna_msa_drop_prob","rfm_drop_prob","rfm_corrupt_prob","rnet2_drop_prob","rnet2_max_rms_ratio",
                "weight_decay","warmup_steps","ema_decay","tbm_drop_prob")},
        }

        init_sha = broadcast_model_and_verify(model, rank, world_size, device)
        core.check(bool(model.verify_frozen_intact()), "Frozen Protenix host check failed at startup!", RuntimeError)
        model.set_train_mode()

        param_groups = model.trainable_param_groups(
            lr_host=args.lr_host, lr_new=args.lr_new, lr_rnet2=args.lr_rnet2,
            lr_tbm=args.lr_tbm, weight_decay=args.weight_decay,
        )
        named_clip_groups = [(g["name"], g["params"], 1.0) for g in param_groups]
        optimizer = torch.optim.AdamW(param_groups)

        def lr_lambda(step_idx: int) -> float:
            if step_idx < args.warmup_steps:
                return float(step_idx + 1) / float(max(1, args.warmup_steps))
            prog = float(step_idx - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        ema = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}

        disto_loss_fn = DistogramLoss(**cfg.loss.distogram).to(device)
        mse_loss_fn = MSELoss(**cfg.loss.diffusion.mse).to(device)
        sigma_data = float(cfg.model.diffusion_module.sigma_data)

        start_step = 0
        cum_stats = Counter()
        if args.resume is not None:
            rc = load_full_ddp_checkpoint(
                args.resume,
                model=model,
                ema=ema,
                optimizer=optimizer,
                scheduler=scheduler,
                manifest=manifest_contract,
                config=config_contract,
                device=device,
                expected_sha256sums=args.resume_expected_sums_sha,
            )
            start_step = core.require_int(rc.get("step"), lo=1, hi=total_steps - 1, name="resume_step")
            core.check(
                int(rc.get("cursor", {}).get("next_step", -1)) == start_step + 1,
                f"Resume cursor continuity broken: next_step={rc.get('cursor', {}).get('next_step')} != {start_step + 1}",
            )
            post=verify_restored_parent(model,ema,args,authority,"post_resume")
            atomic_write_json(args.out_dir/(boundary.PRE+f"post_resume_rank{rank}.json"),dict(post,rank=rank))
            core.verify_confidence_head_sha256(model.host, expected_head_sha, stage="post_resume")
            core.check(bool(model.verify_frozen_intact()), "Frozen Protenix host drifted across resume!", RuntimeError)
            cum_stats.update(rc["cursor"].get("cum_stats", {}))

        target_end_step = args.parity_smoke if args.parity_smoke > 0 else (args.max_steps_this_run if args.max_steps_this_run > 0 else total_steps)
        target_end_step = min(int(target_end_step), total_steps)
        core.check(bool(target_end_step > start_step), f"target_end_step ({target_end_step}) <= start_step ({start_step})", RuntimeError)

        if rank == 0:
            atomic_write_json(
                args.out_dir / "NON_PRODUCTION_DEBUG_run_config.json",
                {
                    "NON_PRODUCTION_DEBUG":True,"production_authorized":False,"started_utc": utc_now(),
                    "package_edition": core.PACKAGE_EDITION,
                    "host_sha256": host_sha,
                    "expected_confidence_head_sha256": expected_head_sha,
                    "init_trainable_sha16": init_sha,
                    "stage1_init_step": stage1_init_step,
                    "parent_contract": parent_contract,
                    "diagnostics": diags,
                    "manifest_contract": manifest_contract,
                    "config_contract": config_contract,
                    "start_step": start_step,
                    "target_end_step": target_end_step,
                },
            )

        my_slots: List[Dict[str, Any]] = []
        for s_num in range(start_step + 1, target_end_step + 1):
            my_slots.extend(by_step_rank[(s_num, rank)])
        if args.parity_smoke > 0:
            core.check(bool(target_end_step >= start_step + 2), "--parity_smoke requires at least 2 steps", RuntimeError)
            my_slots.extend(by_step_rank[(target_end_step, rank)])

        worker_cfg = {
            "student_schedule":student_schedule,
            "scratch_dir": str(args.out_dir / f"NON_PRODUCTION_DEBUG_worker_scratch_r{rank}"),
            "seed": int(args.seed) + 1000 * rank,
            "use_rfm": bool(args.use_rfm),
            "use_rnet2": bool(args.use_rnet2),
            "enable_rna_msa": bool(args.enable_rna_msa),
            "allow_custom_rna_msa_index": bool(args.allow_custom_rna_msa_index),
            "enable_tbm": bool(args.enable_tbm),
            "tbm_approval_json": str(args.tbm_approval_json) if args.tbm_approval_json else "",
            "expected_tbm_approval_sha256": str(args.expected_tbm_approval_sha256),
            "rfm_oof_bindings": str(args.rfm_oof_bindings),
            "folds_jsonl": str(args.folds_jsonl),
            "rfm_stage2_full_bindings": str(args.rfm_stage2_full_bindings),
            "rna_msa_index_json": str(args.rna_msa_index_json),
            "rnet2_search_dirs": rnet2_dirs,
            "crop_size": int(verified_crop_size),
            "full_max_tokens": int(verified_full_max_tokens),
            "rnp_interface_safe_crop": bool(args.rnp_interface_safe_crop),
            "rna_msa_drop_prob": float(args.rna_msa_drop_prob),
            "rfm_drop_prob": float(args.rfm_drop_prob),
            "rfm_corrupt_prob": float(args.rfm_corrupt_prob),
            "rnet2_drop_prob": float(args.rnet2_drop_prob),
            "tbm_drop_prob": float(args.tbm_drop_prob),
            "ban_attestation_json": str(args.ban_attestation_json),
            "expected_ban_attestation_sha256": str(args.expected_ban_attestation_sha256),
            "template_snapshot_json": str(args.template_snapshot_json),
            "expected_template_snapshot_sha256": str(args.expected_template_snapshot_sha256),
        }

        prefetcher = Stage2SlotPrefetcher(my_slots, worker_cfg, workers=args.workers)
        log_path = args.out_dir / "NON_PRODUCTION_DEBUG_train_log.jsonl"
        smoke_records: List[Dict[str, Any]] = []
        smoke_save_step = target_end_step - 1 if args.parity_smoke > 0 else 0
        smoke_ckpt_dir = args.out_dir / f"NON_PRODUCTION_DEBUG_smoke_ckpt_step_{smoke_save_step:04d}"
        smoke_ckpt_receipt: Optional[Dict[str, Any]] = None

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        dist.barrier()

        def _execute_step(step_num: int, cursor_before: Mapping[str, Any]) -> Dict[str, Any]:
            t_s0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            smeta = step_meta_by_step[step_num]
            rank_slots = by_step_rank[(step_num, rank)]

            # Exact 0-ULP unified step loss multipliers via core.compute_step_loss_multipliers!
            all_step_slots = by_step_rank[(step_num, 0)] + by_step_rank[(step_num, 1)]
            mult_by_slot = compute_and_verify_step_multipliers_exact(all_step_slots, source_w_cli, world_size=world_size)

            local_ml: List[Dict[str, Any]] = []
            local_err = ""
            try:
                for sl in rank_slots:
                    samp, tpl_audit, rnet2_cpu, audit_meta, _wait_s, _cpu_s = prefetcher.pop_next(int(sl["slot_idx"]))
                    core.check(bool(int(audit_meta["forbidden_rfm_reads"]) == 0), "Forbidden RFM read!", RuntimeError)
                    core.check(bool(int(audit_meta["verification_failures"]) == 0), "RFM verification failure!", RuntimeError)
                    extra_tpl=boundary.verify_delivery(sl,worker_cfg,samp,tpl_audit,rnet2_cpu,audit_meta,ban_set,authority["authority_sha256"])
                    taud = audit_template_records(tpl_audit, str(sl["pdb_id"]), ban_set)
                    core.check(bool(not taud["violations"]), f"Template violation: {taud['violations']}", RuntimeError)

                    sk = str(sl["source_kind"])
                    mult = mult_by_slot[int(sl["slot_idx"])]
                    sdev = _pack_sdev(samp, rnet2_cpu, sl, model.host, device)
                    ml = _step_micro_stage2(
                        model,
                        sdev,
                        n_cycle=int(sl["n_cycle"]),
                        diff_bs=int(args.diff_bs),
                        diff_chunk=int(args.diff_chunk),
                        loss_multiplier=mult,
                        disto_loss_fn=disto_loss_fn,
                        mse_loss_fn=mse_loss_fn,
                        sigma_data=sigma_data,
                        trunk_seed=int(sl["trunk_seed"]),
                        diff_seed=int(sl["diff_seed"]),
                        w_clash=float(args.w_clash),
                        w_bond=float(args.w_bond),
                        w_rg=float(args.w_rg),
                        enable_tbm=bool(args.enable_tbm),
                        use_bf16_trunk=bool(args.use_bf16_trunk),
                        source_kind=sk,
                    )
                    ml["rank"] = int(rank)
                    ml["full_input_sha256"] = str(audit_meta["full_input_sha256"])
                    ml["msa_feature_sha256"] = str(audit_meta["msa_feature_sha256"])
                    ml["msa_source_used"] = str(audit_meta["msa_source_used"])
                    boundary.check_injection(ml["rnet2_injection"],sl["n_cycle"],audit_meta["rnet2_receipt"]["n_valid_tokens"],expected_ratio)
                    core.check(ml["req_rna_msa"]==audit_meta["req_rna_msa"] and ml["depth_feat_hex"]==audit_meta["depth_feat_hex"],"MSA after packing")
                    ml.update({k:audit_meta[k] for k in ("prior_receipt","rnet2_receipt","msa_policy","raw_input_sha256",
                        "distilled_a3m_receipts","rnet2_stats","rna_unpair_num_alignments_raw")})
                    ml.update(teacher_receipt=audit_meta.get("teacher_receipt"),template_receipt=extra_tpl, wait_s_raw=_wait_s,worker_s_raw=_cpu_s,
                              source_msa_r=audit_meta["rna_unpair_num_alignments_raw"],
                              verification_failures=int(audit_meta["verification_failures"]),forbidden_rfm_reads=int(audit_meta["forbidden_rfm_reads"]))
                    local_ml.append(ml)
                    del sdev, samp, rnet2_cpu
            except Exception as exc:
                __import__("traceback").print_exc()
                local_err = f"rank{rank}:{type(exc).__name__}:{exc}"
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()

            errs_all = [None, None]
            dist.all_gather_object(errs_all, local_err)
            if any(errs_all):
                raise RuntimeError(" | ".join(e for e in errs_all if e))

            rnet_glob_active = False
            if args.use_rnet2 and model.rnet2_s_branch is not None:
                loc_rn = any(bool(m["rnet2_used"]) for m in local_ml)
                rnet_glob_active = rnet_s.synchronize_activity(model.rnet2_s_branch, loc_rn)

            tbm_glob_active = False
            if model.tbm_bridge is not None:
                loc_tbm = int(any(bool(m["tbm_used"]) for m in local_ml))
                tbm_t = torch.tensor([loc_tbm], dtype=torch.long, device=device)
                dist.all_reduce(tbm_t, op=dist.ReduceOp.SUM)
                tbm_glob_active = bool(tbm_t.item() > 0)
                if not tbm_glob_active:
                    for p in model.tbm_parameters():
                        p.grad = None

            gstats,clip_raw = boundary.raw_grad_norms(sync_grads_and_indclip_multi,named_clip_groups,world_size,device)
            gstats_raw_hex = {k: (float(v).hex() if isinstance(v, float) else v) for k, v in gstats.items()}
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                sd = model.trainable_state_dict()
                dec_ema = min(float(args.ema_decay), (1.0 + step_num) / (10.0 + step_num))
                for k, v in ema.items():
                    if k.startswith("rnet2_s_branch.") and (not rnet_glob_active):
                        continue
                    if k.startswith("tbm_bridge.") and (not tbm_glob_active):
                        continue
                    v.mul_(dec_ema).add_(sd[k], alpha=1.0 - dec_ema)

            live_sha16_legacy, ema_sha16_legacy = verify_cross_rank_parity(model, ema, rank, world_size)
            live_sha256, ema_sha256 = verify_cross_rank_parity_64(model, ema, rank, world_size)
            core.check(live_sha256[:16] == live_sha16_legacy and ema_sha256[:16] == ema_sha16_legacy, "64-hex vs 16-hex prefix drift!", RuntimeError)
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t_s0
            core.check(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, "TF32 drift")

            gathered = [None, None]
            dist.all_gather_object(
                gathered,
                {
                    "rank": rank,
                    "ml": local_ml, "elapsed": dt, "allocated": int(torch.cuda.max_memory_allocated(device)),
                    "reserved": int(torch.cuda.max_memory_reserved(device)), "free": int(torch.cuda.mem_get_info(device)[0]),
                    "device_name":torch.cuda.get_device_name(device),
                    "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
                },
            )
            all_ml = sorted(gathered[0]["ml"] + gathered[1]["ml"], key=lambda x: x["slot_idx"])
            src_breakdown = Counter(m["source_kind"] for m in all_ml)
            step_loss_raw = math.fsum(float.fromhex(m["loss_hex"]) * float.fromhex(m["loss_multiplier_hex"]) for m in all_ml) / float(world_size)
            rec = {
                "step": int(step_num),
                "utc": utc_now(),
                "n_slots_in_step": len(all_ml),
                "aux_per_rank": int(smeta["aux_per_rank"]),
                "source_counts": dict(src_breakdown),
                "loss_raw": step_loss_raw,
                "loss_hex": step_loss_raw.hex(),
                "loss": round(step_loss_raw, 6),
                "mse": round(float(np.mean([m["mse"] for m in all_ml])), 5),
                "slddt": round(float(np.mean([m["slddt"] for m in all_ml])), 5),
                "dist": round(float(np.mean([m["dist"] for m in all_ml])), 5),
                "rna_msa_req_in_step": sum(int(m["req_rna_msa"]) for m in all_ml),
                "rna_msa_nonq_in_step": sum(int(m["rna_nonq_depth"] > 0) for m in all_ml),
                "rfm_on_in_step": sum(int(m["rfm_used"]) for m in all_ml),
                "rnet2_on_in_step": sum(int(m["rnet2_used"]) for m in all_ml),
                "tbm_on_in_step": sum(int(m["tbm_used"]) for m in all_ml),
                "gstats": gstats, "pre_clip_norms_raw_hex":clip_raw,
                "gstats_raw_hex": gstats_raw_hex,
                "cursor": dict(cursor_before),
                "live_sha16": live_sha256[:16],
                "ema_sha16": ema_sha256[:16],
                "live_sha256": live_sha256,
                "ema_sha256": ema_sha256,
                "sec": round(dt, 2),"NON_PRODUCTION_DEBUG":True,"production_authorized":False,
                "allow_tf32":False,"rank_metrics":[{k:v for k,v in g.items() if k!="ml"} for g in gathered],
                "peak_alloc_gib_by_rank": [gathered[0]["peak_alloc_gib"], gathered[1]["peak_alloc_gib"]],
                "micros": all_ml,
            }
            return rec

        try:
            for step in range(start_step + 1, target_end_step + 1):
                cur_snapshot = {"next_step": step, "cum_stats": dict(cum_stats)}
                rec = _execute_step(step, cur_snapshot)
                cum_stats["slots"] += rec["n_slots_in_step"]
                cum_stats["rna_msa_req"] += rec["rna_msa_req_in_step"]
                cum_stats["rna_msa_nonq"] += rec["rna_msa_nonq_in_step"]
                cum_stats["rfm_on"] += rec["rfm_on_in_step"]
                cum_stats["rnet2_on"] += rec["rnet2_on_in_step"]
                if rank == 0:
                    with log_path.open("a", encoding="utf-8") as lf:
                        lf.write(core.strict_json_dumps(rec) + "\n")

                if args.parity_smoke > 0:
                    smoke_records.append(rec)
                    if step == smoke_save_step:
                        core.check(bool(model.verify_frozen_intact()), "Frozen host drifted!", RuntimeError)
                        cursor = {"next_step": step + 1, "cum_stats": dict(cum_stats)}
                        smoke_ckpt_receipt = save_full_ddp_checkpoint(
                            smoke_ckpt_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                            step=step, cursor=cursor, manifest=manifest_contract, config=config_contract,
                            device=device, write_ema_eval=True,
                        )
                elif (args.save_every > 0 and step % args.save_every == 0) or step == target_end_step:
                    core.check(bool(model.verify_frozen_intact()), f"Frozen host drifted at step {step}!", RuntimeError)
                    ck_dir = args.out_dir / f"NON_PRODUCTION_DEBUG_ckpt_step_{step:04d}"
                    save_full_ddp_checkpoint(
                        ck_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                        step=step, cursor={"next_step": step + 1, "cum_stats": dict(cum_stats)},
                        manifest=manifest_contract, config=config_contract, device=device, write_ema_eval=True,
                    )

            if args.parity_smoke > 0:
                core.check(bool(len(smoke_records) >= 2 and smoke_ckpt_receipt is not None), "Incomplete smoke run", RuntimeError)
                rc_replay = load_full_ddp_checkpoint(
                    smoke_ckpt_dir, model=model, ema=ema, optimizer=optimizer, scheduler=scheduler,
                    manifest=manifest_contract, config=config_contract, device=device,
                    expected_sha256sums=smoke_ckpt_receipt["sha256sums_sha256"],
                )
                post=verify_restored_parent(model,ema,args,authority,"post_smoke_reload")
                atomic_write_json(args.out_dir/(boundary.PRE+f"post_smoke_reload_rank{rank}.json"),dict(post,rank=rank))
                core.check(rc_replay.get("step")==smoke_save_step and rc_replay["cursor"]["next_step"]==target_end_step,"replay cursor")
                core.verify_confidence_head_sha256(model.host, expected_head_sha, stage="post_smoke_reload")
                replay_rec = _execute_step(target_end_step, rc_replay["cursor"])
                orig_rec = smoke_records[-1]
                if rank==0:
                    atomic_write_json(args.out_dir / (boundary.PRE+"replay_observed.json"), replay_rec)
                core.check(orig_rec["pre_clip_norms_raw_hex"]==replay_rec["pre_clip_norms_raw_hex"],"gradient norms")
                replay_checks = verify_replay_records_strict_64(orig_rec, replay_rec)
                core.verify_confidence_head_sha256(model.host,expected_head_sha,stage="post_step3_replay")
                frozen_intact = bool(model.verify_frozen_intact())
                core.check(frozen_intact, "Frozen host drifted on parity replay!", RuntimeError)
                if rank == 0:
                    rep = {
                        "arm": args.arm,
                        "package_edition": core.PACKAGE_EDITION,
                        "NON_PRODUCTION_DEBUG":True,"production_authorized":False,"status": "PASS",
                        "replay_checks": replay_checks,
                        "rna_msa_index_sha256": rna_msa_sha,
                        "rnet2_z_params": int(diags["rnet2_z_params"]),
                        "frozen_host_intact": frozen_intact,
                        "stage1_ema_init_sha256": init_ema_sha,
                        "saved_ckpt_sums_sha256": str(smoke_ckpt_receipt["sha256sums_sha256"]),
                        "saved_step": smoke_save_step,
                        "replay_step": target_end_step,
                        "original": orig_rec,
                        "replay": replay_rec,
                    }
                    atomic_write_json(args.out_dir / "NON_PRODUCTION_DEBUG_parity_smoke_report.json", rep)
        finally:
            prefetcher.close()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
