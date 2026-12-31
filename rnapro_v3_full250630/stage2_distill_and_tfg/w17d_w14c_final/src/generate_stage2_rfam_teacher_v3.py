#!/usr/bin/env python3
"""W14b S2-FIX-369.2 Rfam 15.0 Strong-Teacher Generator (`generate_stage2_rfam_teacher_v3.py`).

100% aligned with `CONTRACT369.md`, `VERDICT377.md §三`, & `NEXT377.md`:
  - ZERO `assert` statements (`python -O` resilient!).
  - External A3M SHA verification against signed `W4 SHA256SUMS` (`1bc52fcc...`) BEFORE reading A3M!
  - Pre-flight: rejects non-empty output dir, duplicate target ACs, invalid shard bounds, unapproved TBM.
  - Saves full input-only topology (`topo_*` incl. `element` & raw covalent `bonds`), per-draw noise slice
    digests, `msa_tape_sha256`, `msa_feature_sha256`, `rnet2_stats` chain receipts, and full `teacher_signature`
    verified via `core.require_teacher_signature`!
  - Runtime exception safety: preserves explicit `outcome: "ERROR"` record and REFUSES to seal incomplete batch!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

W14B_DIR = Path(__file__).resolve().parent
if str(W14B_DIR) not in sys.path:
    sys.path.insert(0, str(W14B_DIR))

import stage2_bioassembly_io_v3 as s2io  # noqa: E402
import stage2_s2fix369_core as core  # noqa: E402
import w14c_inference as base_ej2
import w14c_authority as auth381  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from geometry_metrics import compute_rna_tm_score  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from v3_tfg_core import check_fp32_deterministic, lock_fp32_deterministic  # noqa: E402


def verify_w4_a3m_file_strict(
    a3m_path: Path,
    expected_seq: str,
    *,
    expected_a3m_sha256: str,
) -> Dict[str, Any]:
    """Verify W4 Rfam A3M against EXTERNAL signed SHA-256 BEFORE parsing, then check query match."""
    raw = core.read_verified_bytes(a3m_path, expected_a3m_sha256, label=f"w4_a3m:{a3m_path.name}")
    info = core.verify_a3m_bytes_and_query(raw, expected_seq, label=a3m_path.name)
    return {
        "a3m_path": str(a3m_path),
        "a3m_sha256": info["a3m_sha256"],
        "n_raw_a3m_seqs": info["n_raw_a3m_seqs"],
        "is_query_only": info["is_query_only"],
        "query_seq_sha256": info["query_seq_sha256"],
    }


def preflight_rfam_targets(
    all_rows: Sequence[Mapping[str, Any]],
    *,
    rfam_acs_csv: str,
    shard_id: int,
    num_shards: int,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    """Strict preflight: no duplicate targets in index or request, valid shards, empty out_dir."""
    core.require_int(num_shards, lo=1, name="num_shards")
    core.require_int(shard_id, lo=0, hi=int(num_shards) - 1, name="shard_id")
    if out_dir.exists():
        existing = list(out_dir.iterdir())
        core.check(
            len(existing) == 0,
            f"HARD BLOCK (§三): Output directory must be empty/fresh to prevent cross-run splicing: {out_dir} ({len(existing)} entries)",
            RuntimeError,
        )

    by_ac: Dict[str, Dict[str, Any]] = {}
    for r in all_rows:
        ac = str(r["rfam_ac"]).strip().upper()
        core.check(ac not in by_ac, f"Duplicate rfam_ac in index: {ac}")
        by_ac[ac] = dict(r)

    if rfam_acs_csv.strip():
        wanted = [x.strip().upper() for x in rfam_acs_csv.split(",") if x.strip()]
        core.check(len(wanted) == len(set(wanted)), f"Duplicate requested rfam_ac in --rfam_acs: {wanted}")
        selected = []
        for w in wanted:
            if w not in by_ac:
                raise KeyError(f"Requested Rfam AC not found in signed index: {w}")
            selected.append(by_ac[w])
    else:
        ordered = [dict(r) for r in all_rows]
        selected = ordered[shard_id::num_shards]
    core.check(len(selected) > 0, "Empty selected Rfam target slice!")
    return selected


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Rfam 15.0 Strong-Teacher Generator (W14b S2-FIX-369.2)")
    ap.add_argument("--rfam_jsonl", type=Path, default=s2io.W4_DIR / "rfam15_distill_3000.jsonl")
    ap.add_argument("--a3m_root", type=Path, default=s2io.W4_DIR)
    ap.add_argument("--w4_sha256sums", type=Path, default=s2io.W4_DIR / "SHA256SUMS")
    ap.add_argument("--expected_w4_sha256sums_sha", type=str, default=core.EXPECTED_W4_SHA256SUMS_SHA)
    ap.add_argument("--ckpt_path", type=str, default="", help="REQUIRED in production: Stage-1 EMA checkpoint")
    ap.add_argument("--expected_parent_ema_sha256", type=str, default="")
    ap.add_argument("--expected_confidence_head_sha256", type=str, default="")
    ap.add_argument("--expected_parent_step", type=int, default=0)
    ap.add_argument("--expected_parent_arm", type=str, default="")
    ap.add_argument("--rfm_v4_bindings", type=str, default=str(core.DEFAULT_W12_BINDINGS_PATH))
    ap.add_argument("--expected_rfm_bindings_sha256", type=str, default=core.EXPECTED_W12_BINDINGS_SHA256)
    ap.add_argument("--enable_tbm", type=int, default=0, choices=[0, 1])
    ap.add_argument("--tbm_approval_json", type=Path, default=None)
    ap.add_argument("--expected_tbm_approval_sha256", type=str, default="")
    ap.add_argument("--allow_step0_debug", type=int, default=0, choices=[0, 1])
    ap.add_argument("--unsafe_debug_only", type=int, default=0, choices=[0, 1])
    ap.add_argument("--rfam_acs", type=str, default="")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=4)
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--seed_prefix", type=str, default="W14B_S2FIX369_RFAM15")
    ap.add_argument("--rnet2_max_rms_ratio", type=float, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    auth381.add_args(ap)
    args = ap.parse_args(argv)
    authority = auth381.verify_teacher(args,'rfam')

    core.check(int(args.n_sample) == 4, f"HARD BLOCK (§1.2): Rfam fixed S=4 required, got n_sample={args.n_sample}")
    if int(args.enable_tbm) != 0:
        core.verify_tbm_approval_artifact(args.tbm_approval_json, args.expected_tbm_approval_sha256)

    allow_step0 = bool(args.allow_step0_debug)
    unsafe_debug = bool(args.unsafe_debug_only)
    if allow_step0 and not unsafe_debug:
        raise RuntimeError("HARD BLOCK (§1.1): --allow_step0_debug 1 ALSO requires explicit --unsafe_debug_only 1!")

    ckpt_str = str(args.ckpt_path).strip()
    if not ckpt_str:
        if not (allow_step0 and unsafe_debug):
            raise RuntimeError("HARD BLOCK (§4.3.1): --ckpt_path is REQUIRED in production mode!")
        ckpt_arg: Optional[Path] = None
    else:
        ckpt_arg = Path(ckpt_str)
        core.check(ckpt_arg.is_file(), f"Missing --ckpt_path: {ckpt_arg}", FileNotFoundError)

    non_prod_debug = bool(allow_step0 or unsafe_debug or ckpt_arg is None)
    file_prefix = f"{core.DEBUG_MARKER}_" if non_prod_debug else ""

    # Verify external W4 SHA256SUMS & Rfam 15.0 index SHA BEFORE any GPU / model init!
    w4_sums_raw = core.read_verified_bytes(args.w4_sha256sums, args.expected_w4_sha256sums_sha, label="W4 SHA256SUMS")
    w4_sums_map = core.parse_sha256sums_bytes(w4_sums_raw)
    w4_sums_sha = core.sha256_bytes(w4_sums_raw)
    core.check(
        w4_sums_map.get("rfam15_distill_3000.jsonl") == core.EXPECTED_RFAM15_INDEX_SHA256,
        "W4 SHA256SUMS mismatch for rfam15_distill_3000.jsonl",
    )

    rfam_raw = core.read_verified_bytes(args.rfam_jsonl, core.EXPECTED_RFAM15_INDEX_SHA256, label="rfam15_distill_3000.jsonl")
    all_rows = [core.strict_json_loads(ln) for ln in rfam_raw.decode("utf-8").splitlines() if ln.strip()]

    out_dir = Path(args.out_dir)
    selected = preflight_rfam_targets(
        all_rows,
        rfam_acs_csv=args.rfam_acs,
        shard_id=int(args.shard_id),
        num_shards=int(args.num_shards),
        out_dir=out_dir,
    )

    lock_fp32_deterministic()
    check_fp32_deterministic()
    device = torch.device("cuda:0")

    out_dir.mkdir(parents=True, exist_ok=True)
    pkl_dir = out_dir / f"{file_prefix}bioassemblies"
    npz_dir = out_dir / f"{file_prefix}native_predictions"
    pkl_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)

    rfm_router = core.StrictSignedRFMv4Stage2Router(
        bindings_json=Path(args.rfm_v4_bindings),
        expected_bindings_sha256=str(args.expected_rfm_bindings_sha256),
        audit_log_path=out_dir / f"{file_prefix}rfm_v4_audit_shard{args.shard_id}.jsonl",
    )
    rnet2_prov = s2io.Stage2StrictRNet2Provider()

    model, cfg, model_meta = s2io.build_flagship_j2_model_strict(
        ckpt_path=ckpt_arg,
        expected_parent_ema_sha256=args.expected_parent_ema_sha256.strip() or None,
        expected_confidence_head_sha256=args.expected_confidence_head_sha256.strip() or None,
        device=device,
        use_rfm=True,
        use_rnet2=True,
        prebuild_tbm=True,
        n_cycle=int(args.n_cycle),
        n_sample=4,
        n_step=int(args.n_step),
        allow_step0_debug=allow_step0,
        expected_parent_step=int(args.expected_parent_step) if int(args.expected_parent_step) > 0 else None,
        expected_parent_arm=args.expected_parent_arm.strip() or None,
        rnet2_max_rms_ratio=auth381.require_rnet2_max_rms_ratio(authority),
    )
    schedule = model.host.inference_noise_scheduler(N_step=int(args.n_step), device=device, dtype=torch.float32)

    sampler_policy = {
        "sampling": core.SAMPLING_PROTOCOL,
        "draws": 4,
        "draw_ids": [0, 1, 2, 3],
        "n_cycle": int(args.n_cycle),
        "n_step": int(args.n_step),
        "fp32": True,
        "allow_tf32_matmul": False,
        "allow_tf32_cudnn": False,
        "seed_prefix": str(args.seed_prefix),
    }
    code_hashes = {
        "core": core.sha256_file(W14B_DIR / "stage2_s2fix369_core.py"),
        "io": core.sha256_file(W14B_DIR / "stage2_bioassembly_io_v3.py"),
        "rfam_gen": core.sha256_file(Path(__file__)),
    }
    pins = {
        "parent_ema_sha256": model_meta["parent_ema_sha256"],
        "host_sha256": model_meta["host_sha256"],
        "frozen_sha256": model_meta["frozen_sha256"],
        "confidence_head_sha256": model_meta["confidence_head_sha256"],
        "rfm_v4_full_bindings_sha256": rfm_router.bindings_sha256,
        "rnet2_manifest_sha256": rnet2_prov.rnet2_manifest_sha256,
        "msa_manifest_sha256": w4_sums_sha,
        "selector_policy": core.RFAM_SELECTOR_POLICY,
        "tbm_policy": "OFF",
        "sampler_policy_sha256": core.canonical_json_sha256(sampler_policy),
        "query_manifest_sha256": core.EXPECTED_RFAM15_INDEX_SHA256,
        "template_sha256": "PROTEIN_TEMPLATE_OFF_PURE_RNA",
        "code_sha256": core.canonical_json_sha256(code_hashes),
        "contract_sha256": core.CONTRACT369_SHA256,
    }
    sig_files = {
        "rfam_index": {"path": str(args.rfam_jsonl.resolve()), "sha256": core.EXPECTED_RFAM15_INDEX_SHA256},
        "w4_sha256sums": {"path": str(args.w4_sha256sums.resolve()), "sha256": w4_sums_sha},
        "rfm_bindings": {"path": str(Path(args.rfm_v4_bindings).resolve()), "sha256": rfm_router.bindings_sha256},
    }
    teacher_sig = core.build_teacher_signature_block(
        state_key="ema" if ckpt_arg is not None else "step0_debug_host",
        step=int(model_meta["step"]),
        head=model_meta["confidence_head_sha256"],
        selector=core.RFAM_SELECTOR_POLICY,
        scalar_map="per_atom_fp32_to_binary64_fsum_100",
        template_mode="OFF",
        rfm_role="eval_full_w12",
        route_id="rfam15_strong_teacher_v3",
        arm=f"rfam15_s4_{'debug' if non_prod_debug else 'prod'}",
        pins=pins,
        files=sig_files,
    )
    auth381.check_signature(authority,'rfam',teacher_sig)
    core.verify_confidence_head_sha256(model.host,auth381.HEAD,stage='teacher_before_generation')

    manifest_rows: List[Dict[str, Any]] = []
    outcome_counts: Counter = Counter()

    with tempfile.TemporaryDirectory(prefix="w14b_rfam_infer_") as tmp_dump:
        infer_ds = s2io.build_protenix_infer_dataset(cfg, Path(tmp_dump), use_rna_msa=True)

        for r in selected:
            t0 = time.perf_counter()
            ac = str(r["rfam_ac"]).upper()
            seq = str(r["sequence"]).strip().upper().replace("T", "U")
            L = len(seq)
            distill_pdb_id = f"rfam15_{ac.lower()}"
            try:
                core.assert_no_forbidden_source(f"{ac} {r.get('rfam_id', '')} {r.get('description', '')}", context=ac)

                elig, inelig_reason = core.check_canonical_rna_eligibility([seq], min_len=30, max_len=1500)
                if not elig:
                    outcome_counts[core.OUTCOME_INELIGIBLE] += 1
                    manifest_rows.append({
                        "schema_version": "rfam_teacher_manifest_s2fix369_2",
                        "contract_version": core.CONTRACT_VERSION,
                        "package_edition": core.PACKAGE_EDITION,
                        "NON_PRODUCTION_DEBUG": non_prod_debug,
                        "outcome": core.OUTCOME_INELIGIBLE,
                        "ineligible_reason": inelig_reason,
                        "pdb_id": distill_pdb_id,
                        "rfam_ac": ac,
                        "rfam_id": str(r.get("rfam_id", "")),
                        "length": L,
                        "shard_id": int(args.shard_id),
                        "num_shards": int(args.num_shards),
                        "seed_prefix": str(args.seed_prefix),
                        "pins": pins,
                        "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                    })
                    continue

                seq_sha = core.sha256_seq_rna(seq)
                core.check(seq_sha == str(r["seq_sha256"]), f"seq_sha256 mismatch on {ac}")
                a3m_rel = str(r["a3m_relpath"])
                core.check(a3m_rel in w4_sums_map, f"HARD BLOCK (§三): A3M '{a3m_rel}' missing from external W4 SHA256SUMS!")
                a3m_info = verify_w4_a3m_file_strict(
                    args.a3m_root / a3m_rel,
                    seq,
                    expected_a3m_sha256=w4_sums_map[a3m_rel],
                )

                ifd_cpu, aa_tpl, ta_tpl, seq_by_entity = s2io.build_rna_ifd_and_bio(
                    infer_ds, model.host, distill_pdb_id, [seq], a3m_paths=[Path(a3m_info["a3m_path"])]
                )
                rnet2_cpu, rnet2_stats = s2io.align_rnet2_for_bio(rnet2_prov, seq_by_entity, aa_tpl, ta_tpl)
                core.check(rnet2_stats["has_rnet2"] and rnet2_stats["n_valid_tokens"] == L, f"RNet2 incomplete on {ac}")

                rfm_key, _b_entry = rfm_router.resolve_rfam_key(ac, seq)
                cond_2d_cpu, rfm_meta = rfm_router.build_cond_strict(
                    rfm_key=rfm_key,
                    atom_array_template=aa_tpl,
                    token_array_template=ta_tpl,
                    seq_by_entity=seq_by_entity,
                    slot_tag=f"{args.seed_prefix}|{ac}",
                )

                msa_rows = int(ifd_cpu["msa"].shape[0])
                msa_feature_sha256 = core.sha256_bytes(np.ascontiguousarray(ifd_cpu["msa"].numpy()).tobytes())
                msa_cnts = core.extract_msa_raw_int_counters(ifd_cpu)
                rna_nonq_depth, depth_feat_raw = core.depth_features(
                    req_rna_msa=True, msa_raw=msa_cnts, msa_rows=msa_rows, layout="single_rna"
                )
                if not a3m_info["is_query_only"]:
                    core.check(rna_nonq_depth >= 1, f"HARD BLOCK (§4.1): Non-query A3M degraded to dummy on {ac}!")

                n_atoms = int(len(aa_tpl))
                c1_idx = core.extract_strict_c1_indices(aa_tpl, ta_tpl)
                topo_pack = core.pack_atom_topology_for_npz(aa_tpl)
                rna_tok_cpu = extract_rna_token_mask(ifd_cpu, L)
                chain_cpu = ifd_cpu["asym_id"]
                msa_key = f"{args.seed_prefix}|{ac}|MSA"
                diff_key = f"{args.seed_prefix}|{ac}|DIFF"
                msa_tape = MSADrawTape(msa_rows, int(args.n_cycle), msa_key, 16384, 1)
                msa_tape_sha = s2io.compute_msa_tape_digest(msa_tape)
                chunk_sz = 32 if L > 1000 else (128 if L > 640 else None)

                s2io.enforce_fp32_strict(cfg)
                torch.cuda.reset_peak_memory_stats(device)
                with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
                    s_inputs, s_star, z_diff, ifd_dev, _ctx, relp_store, trunk_diag = base_ej2.forward_trunk_j2_long_safe(
                        model, ifd_cpu, rna_tok_cpu, chain_cpu, cond_2d_cpu, rnet2_cpu,
                        has_protein_context=False, n_cycle=int(args.n_cycle), depth_feat=depth_feat_raw,
                        enable_tbm=False, msa_tape=msa_tape, device=device, chunk_size=chunk_sz,
                        large_token_threshold=800, verbose=False,
                    )
                    diff_tape = DiffusionTape(4, n_atoms, int(args.n_step), diff_key)
                    diff_tape_digests = s2io.compute_diffusion_tape_draw_digests(diff_tape)
                    z_diff_owner = [z_diff]
                    del z_diff
                    xyz_np, scalars, per_atom_plddt_01 = s2io.run_diffusion_and_confidence_s2fix369(
                        host=model.host, cfg=cfg, ifd=ifd_dev, relp_store=relp_store,
                        s_inputs=s_inputs, s_star=s_star, z_diff_owner=z_diff_owner,
                        atom_array=aa_tpl, token_array=ta_tpl, schedule=schedule, diff_tape=diff_tape,
                        expected_head_sha256=model_meta["confidence_head_sha256"],
                        n_sample=4, n_cycle=int(args.n_cycle), chunk_size=chunk_sz, large_token_threshold=800,
                        row_chunk_prepare_cache=256, require_all_atoms_rna=True,
                    )
                peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                del s_inputs, s_star, ifd_dev, relp_store
                torch.cuda.empty_cache()

                c1_points = [xyz_np[i, c1_idx, :].astype(np.float64) for i in range(4)]
                cons = core.consensus(
                    c1_points,
                    scalars["ranking_scores"].tolist(),
                    [0, 1, 2, 3],
                    lambda pa, pb: float(compute_rna_tm_score(pa, pb)),
                )
                top1_draw_id = int(cons["top1_draw_id"])
                top1_idx = int(cons["top1_storage_idx"])

                per_draw_records: List[Dict[str, Any]] = []
                for d_i in range(4):
                    ga = core.audit_atom_array_native_rccd369(xyz_np[d_i], [seq], aa_tpl)
                    per_draw_records.append({
                        "draw_id": d_i,
                        "noise_slice_sha256": diff_tape_digests[d_i]["noise_slice_sha256"],
                        "ranking_score_raw": float(scalars["ranking_scores"][d_i]),
                        "ranking_score_hex": float(scalars["ranking_scores"][d_i]).hex(),
                        "rna_mean_plddt_raw": float(scalars["rna_mean_plddt_raw"][d_i]),
                        "rna_mean_plddt_hex": scalars["rna_mean_plddt_hex"][d_i],
                        "rna_mean_plddt_display": round(float(scalars["rna_mean_plddt_raw"][d_i]), 6),
                        "ptm_raw": float(scalars["ptm"][d_i]),
                        "coord_le_f32_sha256": core.sha256_bytes(core.canonical_f32_le_bytes(xyz_np[d_i])),
                        "native_abs_geom_audit": ga,
                    })

                top1_rec = per_draw_records[top1_idx]
                top1_geom = top1_rec["native_abs_geom_audit"]
                gates = core.evaluate_rfam_gates_exact(
                    plddt_raw=top1_rec["rna_mean_plddt_raw"],
                    sym_pairwise_c1_lddt_mean_raw=cons["sym_pairwise_c1_lddt_mean_raw"],
                    top1_support_sym_lddt_mean_raw=cons["top1_support_sym_lddt_mean_raw"],
                    native_geom_hard_ok=bool(top1_geom["passes_hard_gate"]),
                )
                accepted = bool(gates["full_teacher_accept"])
                conf_w_raw = core.compute_conf_weight_raw(
                    top1_rec["rna_mean_plddt_raw"], cons["sym_pairwise_c1_lddt_mean_raw"]
                )

                native_npz = npz_dir / f"{ac}_native.npz"
                native_npz_sha = base_ej2._atomic_save_npz(
                    native_npz,
                    pred_coords=np.ascontiguousarray(xyz_np, dtype="<f4"),
                    per_atom_plddt_01_fp32=np.ascontiguousarray(per_atom_plddt_01, dtype="<f4"),
                    ranking_scores=scalars["ranking_scores"],
                    rna_mean_plddt_raw=scalars["rna_mean_plddt_raw"],
                    ptm=scalars["ptm"],
                    c1_indices=c1_idx,
                    draw_ids=np.asarray([0, 1, 2, 3], dtype=np.int64),
                    **topo_pack,
                )
                top1_coord_sha = core.sha256_bytes(core.canonical_f32_le_bytes(xyz_np[top1_idx]))

                pkl_path_str: Optional[str] = None
                pkl_sha: Optional[str] = None
                if accepted or non_prod_debug:
                    distill_meta = {
                        "contract_version": core.CONTRACT_VERSION,
                        "package_edition": core.PACKAGE_EDITION,
                        "NON_PRODUCTION_DEBUG": non_prod_debug,
                        "distill_track": "rfam15_strong_teacher_s2fix369_2",
                        "rfam_ac": ac,
                        "seq_sha256": seq_sha,
                        "coord_source": core.RFAM_NATIVE_TAG,
                        "top1_draw_id": top1_draw_id,
                        "top1_storage_idx": top1_idx,
                        "top1_coord_le_f32_sha256": top1_coord_sha,
                        "native_npz": str(native_npz),
                        "native_npz_sha256": native_npz_sha,
                        "gates": gates,
                        "conf_weight_raw": conf_w_raw,
                        "conf_weight_hex": conf_w_raw.hex(),
                        "pins": pins,
                        "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                    }
                    pkl_p, pkl_sha = s2io.export_distill_bioassembly_pkl_gz(
                        pkl_dir / f"{file_prefix}{distill_pdb_id}.pkl.gz",
                        pdb_id=distill_pdb_id,
                        seq_by_entity=seq_by_entity,
                        atom_array_template=aa_tpl,
                        token_array_template=ta_tpl,
                        xyz_coords_f32=xyz_np[top1_idx],
                        distill_meta=distill_meta,
                        release_date=core.GLOBAL_CUTOFF_DATE,
                    )
                    pkl_path_str = str(pkl_p)

                outcome = core.OUTCOME_ACCEPT if accepted else core.OUTCOME_REJECT
                outcome_counts[outcome] += 1
                elapsed_s = round(time.perf_counter() - t0, 2)
                manifest_rows.append({
                    "schema_version": "rfam_teacher_manifest_s2fix369_2",
                    "contract_version": core.CONTRACT_VERSION,
                    "package_edition": core.PACKAGE_EDITION,
                    "NON_PRODUCTION_DEBUG": non_prod_debug,
                    "outcome": outcome,
                    "pdb_id": distill_pdb_id,
                    "rfam_ac": ac,
                    "rfam_id": str(r.get("rfam_id", "")),
                    "clan": str(r.get("clan", "")),
                    "domain": "RNA",
                    "release_date": core.GLOBAL_CUTOFF_DATE,
                    "sequences": [seq],
                    "length": L,
                    "n_atoms": n_atoms,
                    "seq_sha256": seq_sha,
                    "a3m_info": a3m_info,
                    "msa_rows": msa_rows,
                    "msa_feature_sha256": msa_feature_sha256,
                    "msa_tape_sha256": msa_tape_sha,
                    "req_rna_msa": True,
                    "rna_unpair_num_alignments": int(msa_cnts["rna_unpair_num_alignments"]),
                    "rna_nonq_depth": int(rna_nonq_depth),
                    "depth_feat_raw": depth_feat_raw,
                    "depth_feat_hex": depth_feat_raw.hex(),
                    "depth_feat_display": round(depth_feat_raw, 6),
                    "rnet2_stats": rnet2_stats,
                    "rfm_v4_prior": rfm_meta,
                    "sampler_policy": sampler_policy,
                    "diff_tape_draw_digests": diff_tape_digests,
                    "shard_id": int(args.shard_id),
                    "num_shards": int(args.num_shards),
                    "seed_prefix": str(args.seed_prefix),
                    "pins": pins,
                    "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                    "coord_source": core.RFAM_NATIVE_TAG,
                    "top1_draw_id": top1_draw_id,
                    "top1_storage_idx": top1_idx,
                    "top1_coord_le_f32_sha256": top1_coord_sha,
                    "top1_rna_mean_plddt_raw": top1_rec["rna_mean_plddt_raw"],
                    "top1_rna_mean_plddt_hex": top1_rec["rna_mean_plddt_hex"],
                    "top1_native_abs_geom_audit": top1_geom,
                    "consensus": cons,
                    "per_draw_records": per_draw_records,
                    "gates": gates,
                    "conf_weight_raw": conf_w_raw,
                    "conf_weight_hex": conf_w_raw.hex(),
                    "rejection_reasons": list(gates["rejection_reasons"]),
                    "native_npz": str(native_npz),
                    "native_npz_sha256": native_npz_sha,
                    "bioassembly_pkl": pkl_path_str,
                    "bioassembly_pkl_sha256": pkl_sha,
                    "peak_vram_gib_display": peak_gib,
                    "elapsed_s_display": elapsed_s,
                })
                print(
                    f"[RFAM-W14B {ac}] L={L} nonq={rna_nonq_depth} df={depth_feat_raw:.4f} rfm={rfm_meta['rfm_used']} "
                    f"plddt={top1_rec['rna_mean_plddt_raw']:.3f} sym_pw={cons['sym_pairwise_c1_lddt_mean_raw']:.4f} "
                    f"top1_sup={cons['top1_support_sym_lddt_mean_raw']:.4f} "
                    f"rccd={top1_geom['passes_hard_gate']}(ch={top1_geom['chiral_bad']},b={top1_geom['non_o3p_bad']},"
                    f"o3p={top1_geom['o3p_bad_145_178']},nb={top1_geom['nb_clash_20']}) outcome={outcome} {elapsed_s}s",
                    flush=True,
                )
            except Exception as exc:
                outcome_counts[core.OUTCOME_ERROR] += 1
                manifest_rows.append({
                    "schema_version": "rfam_teacher_manifest_s2fix369_2",
                    "contract_version": core.CONTRACT_VERSION,
                    "package_edition": core.PACKAGE_EDITION,
                    "NON_PRODUCTION_DEBUG": non_prod_debug,
                    "outcome": core.OUTCOME_ERROR,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "error_traceback": traceback.format_exc()[-1000:],
                    "pdb_id": distill_pdb_id,
                    "rfam_ac": ac,
                    "length": L,
                    "shard_id": int(args.shard_id),
                    "num_shards": int(args.num_shards),
                    "seed_prefix": str(args.seed_prefix),
                    "pins": pins,
                    "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                })
                print(f"[RFAM-W14B ERROR {ac}] {type(exc).__name__}: {exc}", flush=True)

    core.check(len(manifest_rows) == len(selected), "Outcome conservation violated!")
    core.verify_confidence_head_sha256(model.host,auth381.HEAD,stage="teacher_after_generation")
    core.check(model.verify_frozen_intact(), "frozen drift")
    has_error = int(outcome_counts.get(core.OUTCOME_ERROR, 0)) > 0
    manifest_path = out_dir / f"{file_prefix}rfam_teacher_manifest_shard{args.shard_id}.jsonl"
    summary_path = out_dir / f"{file_prefix}rfam_teacher_summary_shard{args.shard_id}.json"
    m_sha = core.atomic_write_jsonl(manifest_path, manifest_rows)
    summary = {
        "schema_version": "rfam_teacher_summary_s2fix369_2",
        "contract_version": core.CONTRACT_VERSION,
        "package_edition": core.PACKAGE_EDITION,
        "NON_PRODUCTION_DEBUG": non_prod_debug,
        "batch_sealed": not has_error,
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "seed_prefix": str(args.seed_prefix),
        "n_planned": len(selected),
        "outcome_counts": dict(outcome_counts),
        "conservation_ok": sum(outcome_counts.values()) == len(selected),
        "pins": pins,
        "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
        "manifest_jsonl": str(manifest_path),
        "manifest_sha256": m_sha,
    }
    s_sha = core.atomic_write_json(summary_path, summary)
    print(f"[RFAM-W14B DONE] {manifest_path} sha={m_sha[:16]} summary={s_sha[:16]} sealed={not has_error} outcomes={dict(outcome_counts)}", flush=True)
    if has_error:
        raise RuntimeError(f"HARD BLOCK (§三): Refusing to seal Rfam batch with {outcome_counts[core.OUTCOME_ERROR]} ERROR record(s)!")


if __name__ == "__main__":
    main()
