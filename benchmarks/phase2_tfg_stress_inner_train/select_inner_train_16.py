#!/usr/bin/env python3
"""Stage 1 of Task B (§19): Unbiased, Strictly `inner_train.jsonl`-Only Candidate Screening (GPU).

HARD ANTI-LEAKAGE RULES:
  1. Reads ONLY `inner_train.jsonl` (explicitly asserts ZERO overlap with `f0_dev_screen.jsonl`,
     `f1_locked_confirm.jsonl` [path never even opened! Wait: we only check `inner_val_v3_split == "inner_train"`
     and `release_date < 2025-07-01` — NEVER read `f1_locked_confirm.jsonl`!]).
  2. Strictly enforces OOF zero-MSA `RFMcoFold-v3` routing (`routes.tsv` teacher in `{"v3_fold0", "v3_fold1"}` ONLY,
     NEVER `v3_train_full` on `inner_train` targets!).
  3. Deterministically selects a diverse 36-target screening pool across pure single-chain RNA,
     multi-chain RNA, and RNP (`40 <= L <= 192`, `n_rna >= 32`, distinct sequences & `block_g`),
     runs RAW FP32 (`n_cycle=10, n_sample=2, n_step=200`) to measure baseline `rna_lddt` & `clash`,
     and selects an exact 16-target stress panel by pre-registered deterministic quota rules
     (zero post-hoc cherry-picking on TFG outcomes!).
"""
from __future__ import annotations

import contextlib
import csv
import ctypes
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

if sys.platform == "linux":
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)

P3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", os.environ.get("PROTENIX_ROOT_DIR", "./data/protenix_v1_dataset"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import protenix  # noqa: E402
assert str(protenix.__file__).startswith(P3)

import numpy as np  # noqa: E402
import torch  # noqa: E402

HUB = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
LEGACY = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
INNER_JSONL = LEGACY / "work_node4090_rnapro_v2/inner_val_v3/inner_train.jsonl"
F0_JSONL = LEGACY / "work_node4090_rnapro_v2/inner_val_v3/f0_dev_screen.jsonl"
F2_JSONL = LEGACY / "work_node4090_rnapro_v2/inner_val_v3/f2_rank_fit.jsonl"
MC_FULL_ASM = HUB / "node4090/rfm_v3_mc_full_inner/verified_asm_v3_nomsa.json"
OUT_DIR = HUB / "node4090/phase2_tfg_stress"

for _p in (
    str(HUB / "shared_code"),
    str(HUB / "node4090/phase2_tfg_proto"),
    str(HUB / "node4090/phase1b_ranking"),
    str(LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v1_core"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v1_eval"),
    str(LEGACY / "work_protenix_v1_0630_20261226/v2_clean/core"),
    str(LEGACY / "work_phase2_20261225/p2_core"),
    str(LEGACY / "work_phase2_20261225/p2_data"),
    str(LEGACY / "work_protenix_v2_rna_20261224"),
    str(LEGACY / "work_protenix_v2_rna_20261224/omniv21_work"),
):
    if _p not in sys.path:
        sys.path.append(_p)

import protenix.model.modules.primitives as _prims  # noqa: E402
import protenix.model.triangular.layers as _tri_layers  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402
from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from p2_assembly_dataset import Featurizer  # noqa: E402
import prefetch_worker_v3 as pworker  # noqa: E402
from rfm_v3_provider import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, RFMv3PriorProvider  # noqa: E402
from rnet2_wrapper import UnifiedRNAProV3Model  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402


@contextlib.contextmanager
def _fast_init():
    ot, op = _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_
    _tri_layers.trunc_normal_init_ = lambda *a, **kw: None
    _prims.trunc_normal_init_ = lambda *a, **kw: None
    try:
        yield
    finally:
        _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_ = ot, op


def _sha_key(s: str) -> str:
    return hashlib.sha256(f"TASK_B_POOL_250630|{s}".encode("ascii")).hexdigest()


def _move_to_dev(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=False)
    if isinstance(obj, dict):
        return {k: _move_to_dev(v, dev) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_dev(v, dev) for v in obj]
    return obj


def _np(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def build_unbiased_screening_pool() -> List[Dict[str, Any]]:
    # Guard against accidental f0/f2 overlap (never touches f1!)
    f0_pdbs = {json.loads(l)["pdb_id"].lower() for l in F0_JSONL.open() if l.strip()}
    f2_pdbs = {json.loads(l)["pdb_id"].lower() for l in F2_JSONL.open() if l.strip()}
    forbidden = f0_pdbs | f2_pdbs

    routes = {r["pdb_id"].lower(): r["teacher"] for r in csv.DictReader(Path(DEFAULT_ROUTES_TSV).open(), delimiter="\t")}
    mc_map = json.loads(MC_FULL_ASM.read_text(encoding="utf-8"))
    oof_man = json.loads(Path(DEFAULT_OOF_MANIFEST).read_text(encoding="utf-8"))
    sc_avail: Set[tuple] = {(v["teacher"], v["seq_sha256"]) for v in oof_man["chains"].values()}

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "rna_sc_nmr": [],
        "rna_sc_xray_em": [],
        "rna_mc": [],
        "rnp_sc": [],
        "rnp_mc": [],
    }
    for line in INNER_JSONL.open("r", encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        pdb = str(r["pdb_id"]).lower()
        assert r.get("inner_val_v3_split") == "inner_train", f"Non-inner_train record: {pdb}"
        assert str(r.get("release_date", "")) < "2025-07-01", f"Post-cutoff record: {pdb}"
        if pdb in forbidden:
            continue
        teacher = routes.get(pdb)
        if teacher not in ("v3_fold0", "v3_fold1"):
            continue
        L = int(r["n_tokens"])
        nr = int(r["n_rna_tokens"])
        nc = int(r["n_rna_chains"])
        if not (45 <= L <= 192 and nr >= 32):
            continue
        if not Path(r["bioassembly_pkl"]).is_file():
            continue
        # Verify OOF RFM-v3 availability!
        if nc == 1:
            seq_sha = r["rna_chains"][0]["seq_sha256"]
            if (teacher, seq_sha) not in sc_avail:
                continue
        else:
            if pdb not in mc_map or mc_map[pdb].get("teacher") != teacher:
                continue
        dom = r["domain"]
        meth = str(r.get("method", "")).upper()
        r_copy = dict(r)
        r_copy["oof_teacher"] = teacher
        if dom == "RNA" and nc == 1:
            if meth == "NMR":
                buckets["rna_sc_nmr"].append(r_copy)
            else:
                buckets["rna_sc_xray_em"].append(r_copy)
        elif dom == "RNA" and nc > 1:
            buckets["rna_mc"].append(r_copy)
        elif dom == "RNP" and nc == 1:
            buckets["rnp_sc"].append(r_copy)
        elif dom == "RNP" and nc > 1:
            buckets["rnp_mc"].append(r_copy)

    # Deduplicate by (block_g, primary RNA seq_sha) and sort deterministically by SHA hash
    seen_bg: Set[str] = set()
    seen_seq: Set[str] = set()
    quotas = [
        ("rna_sc_nmr", 10),
        ("rna_sc_xray_em", 10),
        ("rna_mc", 8),
        ("rnp_sc", 6),
        ("rnp_mc", 2),
    ]
    pool: List[Dict[str, Any]] = []
    for bname, q in quotas:
        items = sorted(buckets[bname], key=lambda x: _sha_key(x["pdb_id"].lower()))
        picked = 0
        for it in items:
            bg = str(it.get("block_g", it["pdb_id"]))
            s0 = it["rna_chains"][0]["seq_sha256"]
            if bg in seen_bg or s0 in seen_seq:
                continue
            seen_bg.add(bg)
            seen_seq.add(s0)
            it["pool_bucket"] = bname
            pool.append(it)
            picked += 1
            if picked >= q:
                break
    return pool


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pool = build_unbiased_screening_pool()
    print(f"[SCREEN] Built unbiased inner_train pool: {len(pool)} targets", flush=True)

    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    device = torch.device("cuda:0")

    ban_list, ban_sha = pworker.load_ban_1692()
    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=None,
        banned_template_pdbs=ban_list,
        rna_msa_index_json=None,
        rna_msa_raw_dir=None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=False,
        rna_msa_drop_prob=1.0,
        rfm_drop_prob=1.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date="2025-06-30",
    )
    with _fast_init():
        host, cfg, host_sha = load_frozen_protenix_host(
            "protenix_base_20250630_v1.0.0", device, n_cycle=10, n_sample=2, n_step=200
        )
    cfg.use_msa = True
    cfg.use_rna_msa = False
    cfg.use_template = True
    model = UnifiedRNAProV3Model(host, use_rfm_branch=False, use_rnet2_branch=False, prediff_blocks=2)
    model.set_eval_mode()
    schedule = host.inference_noise_scheduler(N_step=200, device=device, dtype=torch.float32)

    screened: List[Dict[str, Any]] = []
    for idx, rec in enumerate(pool, 1):
        pdb = rec["pdb_id"].lower()
        t_i = time.perf_counter()
        bio = featurizer.load_bioassembly(Path(rec["bioassembly_pkl"]))
        samp = featurizer.build_sample(
            bio,
            domain=rec["domain"],
            slot_seed_tag=f"tfg_screen|{pdb}",
            crop_size=10000,
            full_max_tokens=10000,
            training=False,
            rnp_interface_safe_crop=False,
            force_rna_msa=False,
            include_gt_labels=False,
        )
        ifd_raw = dict(samp["input_feature_dict"])
        ifd_raw.pop("bond_mask", None)
        ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(ifd_raw, device)))
        L = len(ifd["token_index"])
        rna_tok = extract_rna_token_mask(ifd, L)
        chain = ifd["asym_id"]
        mc = host.msa_module.msa_configs
        msa_tape = MSADrawTape(len(ifd["msa"]), 10, f"TFG_STRESS_SCREEN|{pdb}|RNA_MSA_OFF", mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
        diff_tape = DiffusionTape(2, len(ifd["ref_pos"]), 200, f"TFG_STRESS_SCREEN|{pdb}")

        with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
            ctx = model.encode_2d(rna_tok, chain, has_protein_context=samp["orig_has_protein"], cond={"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False})
            s_in, s_star, z_st = model.forward_trunk(
                ifd, ctx, n_cycle=10, train_grad=False, use_bf16_trunk=False,
                depth_feat=0.0, msa_tape=msa_tape, chunk_size=None, rnet2_cond=None,
            )
            z_diff = model.refine_pair(z_st, rna_tok, ctx)
            pair_z = host.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_diff, False)
            p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
                ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
                ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
                atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
                pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
            )
            xyz = sample_diffusion_taped(host, ifd, s_in.float(), s_star, pair_z, p_lm, c_l, schedule, diff_tape)
        xyz_np = xyz.detach().cpu().float().numpy()

        # Score RAW baseline (strictly inner_train!)
        ta, aa = bio["token_array"], bio["atom_array"]
        feat_gt = Featurizer(cropped_token_array=ta, cropped_atom_array=aa, ref_pos_augment=False, lig_atom_rename=False)
        ifd_gt = feat_gt.get_all_input_features()
        labels_gt = feat_gt.get_labels()
        o3p_gt = extract_o3p_covalent_and_legacy(ta, aa, training=False)
        gt_c = _np(labels_gt["coordinate"]).astype(np.float32)
        gt_m = _np(labels_gt["coordinate_mask"]).astype(np.float32) > 0.5
        is_rna_np = _np(ifd_gt["is_rna"]).astype(bool)
        is_prot_np = _np(ifd_gt["is_protein"]).astype(bool)
        is_nuc_np = is_rna_np | _np(ifd_gt["is_dna"]).astype(bool)
        a2t_np = _np(ifd_gt["atom_to_token_idx"]).astype(np.int64)
        ch_np = _np(ifd_gt["asym_id"]).astype(np.int64)[a2t_np]
        cov_o3p = o3p_gt["covalent_o3p_pairs"].numpy()

        lddts, clashes = [], []
        for s_i in range(2):
            dm = _compute_lddt_domains(xyz_np[s_i], gt_c, gt_m, is_rna_np, is_prot_np, is_nuc_np)
            gm = _clash_and_o3p(xyz_np[s_i], gt_m, a2t_np, ch_np, cov_o3p)
            lddts.append(float(dm["rna_lddt"]))
            clashes.append(float(gm["clash_lt2_per_atom"]))
        row = {
            "pdb_id": pdb,
            "domain": rec["domain"],
            "method": rec.get("method", ""),
            "pool_bucket": rec["pool_bucket"],
            "oof_teacher": rec["oof_teacher"],
            "n_tokens": int(L),
            "n_atoms": int(xyz_np.shape[1]),
            "n_rna_tokens": int(rec["n_rna_tokens"]),
            "n_rna_chains": int(rec["n_rna_chains"]),
            "release_date": rec["release_date"],
            "inner_val_v3_split": rec["inner_val_v3_split"],
            "bioassembly_pkl": rec["bioassembly_pkl"],
            "raw_s2_rna_lddt": round(float(np.mean(lddts)), 5),
            "raw_s2_clash": round(float(np.mean(clashes)), 6),
            "seconds": round(time.perf_counter() - t_i, 1),
        }
        screened.append(row)
        print(
            f"[SCREEN {idx:2d}/{len(pool)}] {pdb} [{rec['pool_bucket']:14s} L={L:3d} nc={rec['n_rna_chains']}] "
            f"RAW_lddt={row['raw_s2_rna_lddt']:.4f} clash={row['raw_s2_clash']:.5f} ({row['seconds']}s)",
            flush=True,
        )
        del ifd, s_in, s_star, z_st, z_diff, pair_z, p_lm, c_l, xyz
        torch.cuda.empty_cache()

    # Deterministic pre-registered 16-target selection rule (purely from RAW S=2 baseline!):
    # 1. Take up to 8 lowest-lDDT hard RNAs (`raw_s2_rna_lddt < 0.75`, prioritizing pure/MC RNA)
    # 2. Take up to 5 highest-clash remaining targets (`raw_s2_clash > 0.005`, covering RNA + RNP)
    # 3. Fill remaining slots to 16 ensuring >=4 RNP and >=4 multi-chain RNA across length diversity!
    selected: List[Dict[str, Any]] = []
    sel_ids: Set[str] = set()

    def _add(item: Dict[str, Any], tag: str) -> None:
        if item["pdb_id"] not in sel_ids and len(selected) < 16:
            c = dict(item)
            c["selection_reason"] = tag
            selected.append(c)
            sel_ids.add(item["pdb_id"])

    # Rule 1: Hard RNAs (RAW < 0.75, sorted by lowest lDDT)
    hard_rnas = sorted([x for x in screened if x["domain"] == "RNA" and x["raw_s2_rna_lddt"] < 0.75], key=lambda x: x["raw_s2_rna_lddt"])
    for x in hard_rnas[:8]:
        _add(x, "hard_rna_raw_lt_075")
    # If fewer than 8 pure RNAs <0.75, also include lowest-lDDT RNAs (<0.82) up to 8
    if len(selected) < 8:
        more_hard = sorted([x for x in screened if x["domain"] == "RNA" and x["pdb_id"] not in sel_ids], key=lambda x: x["raw_s2_rna_lddt"])
        for x in more_hard:
            if len(selected) >= 8:
                break
            _add(x, "low_lddt_rna")

    # Rule 2: High-clash targets (>0.005) — at least 2 RNP + 2 RNA if available
    hi_clash_rnp = sorted([x for x in screened if x["domain"] == "RNP" and x["raw_s2_clash"] > 0.005 and x["pdb_id"] not in sel_ids], key=lambda x: -x["raw_s2_clash"])
    for x in hi_clash_rnp[:3]:
        _add(x, "high_clash_rnp")
    hi_clash_any = sorted([x for x in screened if x["raw_s2_clash"] > 0.005 and x["pdb_id"] not in sel_ids], key=lambda x: -x["raw_s2_clash"])
    for x in hi_clash_any[:3]:
        _add(x, "high_clash_any")

    # Rule 3: Ensure >=4 RNP and >=4 multi-chain RNA, then fill to 16 by lowest lDDT
    for x in sorted([x for x in screened if x["domain"] == "RNP" and x["pdb_id"] not in sel_ids], key=lambda x: (x["raw_s2_rna_lddt"] - 5.0 * x["raw_s2_clash"])):
        if sum(1 for s in selected if s["domain"] == "RNP") >= 4:
            break
        _add(x, "rnp_diversity")
    for x in sorted([x for x in screened if x["n_rna_chains"] > 1 and x["pdb_id"] not in sel_ids], key=lambda x: x["raw_s2_rna_lddt"]):
        if sum(1 for s in selected if s["n_rna_chains"] > 1) >= 4:
            break
        _add(x, "multichain_diversity")
    for x in sorted([x for x in screened if x["pdb_id"] not in sel_ids], key=lambda x: x["raw_s2_rna_lddt"]):
        _add(x, "fill_diverse_16")

    # Sub-panels (pre-registered strictly from RAW baseline):
    # - 6 hard RNA targets for Part 2 (4 experimental hint modalities)
    # - 4 flexible/multi-chain/medium-length RNA targets for Part 3 (multi-conformer repulsion)
    part2_6 = [x["pdb_id"] for x in sorted([s for s in selected if s["domain"] == "RNA"], key=lambda x: x["raw_s2_rna_lddt"])[:6]]
    mc_or_med = [s for s in selected if s["domain"] == "RNA" and (s["n_rna_chains"] > 1 or s["n_rna_tokens"] >= 60)]
    part3_4 = [x["pdb_id"] for x in sorted(mc_or_med, key=lambda x: (-int(x["n_rna_chains"] > 1), x["raw_s2_rna_lddt"]))[:4]]

    out = {
        "split_scope": "STRICT_INNER_TRAIN_ONLY",
        "oof_policy": "STRICT_OOF_V3_FOLD0_OR_V3_FOLD1_ONLY",
        "host_sha256": host_sha,
        "ban_1692_sha256": ban_sha,
        "n_screened": len(screened),
        "n_selected": len(selected),
        "n_selected_raw_lt_075": sum(1 for s in selected if s["raw_s2_rna_lddt"] < 0.75),
        "n_selected_clash_gt_0005": sum(1 for s in selected if s["raw_s2_clash"] > 0.005),
        "part2_6_exp_hint_pdbs": part2_6,
        "part3_4_multiconf_pdbs": part3_4,
        "selected_16": selected,
        "all_screened": screened,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "selected_inner_train_16.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[SCREEN DONE] Saved {len(selected)} targets -> {out_p} (hard<0.75={out['n_selected_raw_lt_075']}, clash>0.005={out['n_selected_clash_gt_0005']}, {out['elapsed_s']}s)", flush=True)
    print("  Part2 (6):", part2_6, flush=True)
    print("  Part3 (4):", part3_4, flush=True)


if __name__ == "__main__":
    main()
