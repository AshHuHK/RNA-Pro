#!/usr/bin/env python3
"""W14b S2-FIX-369.2 Tier-1 Wet-Lab TFG Generator (`generate_stage2_tfg_teacher_v3.py`).

100% aligned with `CONTRACT369.md §5`, `VERDICT377.md §三`, & `NEXT377.md`:
  - ZERO `assert` statements (`python -O` resilient!).
  - Primary arm HARD-LOCKED: `hpolish=False`, `pure_repair=False`, tag=`guided_unrepaired_top1`!
  - External MSA contract (`VERDICT377 §三 & NEXT377 row 5`):
      * MSA ON: requires signed `--tfg_msa_manifest` + `--expected_tfg_msa_manifest_sha256`, verifying EVERY
        chain's `a3m_sha256` & query sequence match before reading!
      * MSA OFF: requires BOTH `--explicit_msa_off_arm 1` AND externally signed `--msa_off_approval_json` +
        `--expected_msa_off_approval_sha256` (CLI alone can NEVER self-declare OFF!).
  - XSI distance computation (`L430-436` fix!): casts `c1` coordinates to `float64` BEFORE computing
    `au_tips_kta` and tip distances so ranking operates on unrounded float64, saving full candidate tables
    for independent scheduler selector replay!
  - Full 7-modality router + 26 same-seq SHAPE/DMS provenance & holdout-isolation evidence (`L591` fix!)
    + full input-only topology (`topo_*` incl. `element` & raw covalent `bonds`) + `teacher_signature`
    verified via `core.require_teacher_signature`!
  - Pre-flight: empty output dir, no duplicate hints, valid shards; runtime exceptions emit explicit
    `outcome: "ERROR"` and FORBID sealing incomplete batch!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

W14B_DIR = Path(__file__).resolve().parent
if str(W14B_DIR) not in sys.path:
    sys.path.insert(0, str(W14B_DIR))

import stage2_bioassembly_io_v3 as s2io  # noqa: E402
import stage2_s2fix369_core as core  # noqa: E402
import w14c_inference as base_ej2
import w14c_authority as auth381  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import erf  # noqa: E402

from m0_rna_msa_eval import DiffusionTape  # noqa: E402
from v1_0630_tfg_bridge import m0_tape_to_v3_tape, make_2d_ss_term, make_w2_bimodal_term  # noqa: E402
from v3_tfg_core import (  # noqa: E402
    ModalityTerm,
    MultiModalGuide,
    check_fp32_deterministic,
    ensemble_w2_bimodal_pr_loss,
    lock_fp32_deterministic,
    make_loss_force_fn,
    sample_v3_tfg,
)

RNAFOLD_BIN = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/vienna/bin/RNAfold")


def gaussian_mixture_quantiles(mu_a: float, mu_b: float, sigma: float, n_rep: int, w_a: float = 0.5) -> np.ndarray:
    def _cdf(r: float) -> float:
        za = (r - mu_a) / (sigma * math.sqrt(2.0))
        zb = (r - mu_b) / (sigma * math.sqrt(2.0))
        return w_a * 0.5 * (1.0 + erf(za)) + (1.0 - w_a) * 0.5 * (1.0 + erf(zb))

    lo = min(mu_a, mu_b) - 6.0 * sigma
    hi = max(mu_a, mu_b) + 6.0 * sigma
    qs = [float(brentq(lambda r: _cdf(r) - ((k + 0.5) / float(n_rep)), lo, hi, xtol=1e-6)) for k in range(n_rep)]
    return np.asarray(qs, dtype=np.float32)


def au_tips_kta(x_c1: torch.Tensor, seq1: int = 27, rad: float = 6.7) -> torch.Tensor:
    """Works in native dtype (`float32` for guidance gradient, `float64` for exact selection sorting!)."""
    def _unit(z: torch.Tensor) -> torch.Tensor:
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12 if z.dtype == torch.float64 else 1e-6)

    def _tip(out: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
        mid = 0.5 * (out + inner)
        u = _unit(mid[:, :3].mean(1) - mid[:, 4:7].mean(1))
        b = out[:, 0] - mid[:, 0]
        b = _unit(b - (b * u).sum(-1, keepdim=True) * u)
        ang = math.radians(-28.5)
        return mid[:, 0] + 9.6 * u + rad * (math.cos(ang) * b + math.sin(ang) * torch.linalg.cross(u, b))

    a = _tip(x_c1[:, -7:].flip(1), x_c1[:, :7])
    b = _tip(x_c1[:, seq1 - 7 : seq1].flip(1), x_c1[:, seq1 : seq1 + 7])
    return torch.stack((a, b), dim=1)


def compute_kta_tip_distances_f64(g_np: np.ndarray, c1_idx: np.ndarray, seq1_len: int) -> List[float]:
    """Fix VERDICT377 §三 (`L430-436`): cast coordinates to float64 BEFORE tip geometry & norm!"""
    t_c1_64 = torch.from_numpy(np.asarray(g_np[:, c1_idx, :], dtype=np.float64))
    tips_64 = au_tips_kta(t_c1_64, seq1=seq1_len, rad=6.7)
    d_64 = torch.linalg.norm(tips_64[:, 0] - tips_64[:, 1], dim=-1).numpy()
    core.check(bool(np.isfinite(d_64).all()), "Non-finite float64 XSI tip distance")
    return [float(v) for v in d_64.tolist()]


def make_kta_w2_term(rna_c1_idx: torch.Tensor, target_q: np.ndarray, seq1: int = 27) -> ModalityTerm:
    dev = rna_c1_idx.device
    q_t = torch.tensor(target_q, device=dev, dtype=torch.float32).reshape(-1, 1)
    idx_i = torch.tensor([0], device=dev, dtype=torch.long)
    idx_j = torch.tensor([1], device=dev, dtype=torch.long)

    def _loss(x: torch.Tensor, t: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
        tips = au_tips_kta(x[:, rna_c1_idx], seq1=seq1, rad=6.7)
        return ensemble_w2_bimodal_pr_loss(tips, idx_i, idx_j, q_t)

    return ModalityTerm(name="xsi_kta_w2_bimodal", force_fn=make_loss_force_fn(_loss), weight=1.0, deadzone_floor=1e-4, ensemble=True, normalize=True)


def vienna_shape_fold_edges(seq: str, react: Sequence[float]) -> List[Tuple[int, int]]:
    core.check(RNAFOLD_BIN.is_file(), f"Missing ViennaRNA binary: {RNAFOLD_BIN}", FileNotFoundError)
    with tempfile.TemporaryDirectory() as td:
        shp_p = Path(td) / "r.shape"
        lines = [f"{i}\t{max(0.0, float(v)):.4f}" for i, v in enumerate(react, 1) if v is not None and np.isfinite(v)]
        shp_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [str(RNAFOLD_BIN), "--noPS", f"--shape={shp_p}", "--shapeMethod=Dm1.8b-0.6"],
            input=f">q\n{seq}\n", text=True, capture_output=True, check=True,
        )
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    db = out_lines[-1].split()[0]
    stack: List[int] = []
    edges: List[Tuple[int, int]] = []
    for i, ch in enumerate(db):
        if ch == "(":
            stack.append(i)
        elif ch == ")" and stack:
            edges.append((stack.pop(), i))
    return sorted(edges)


def export_slug_for_hint(hid: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in hid.lower()).strip("_")[:48]


def verify_tfg_msa_contract(
    *,
    tfg_msa_manifest: str,
    expected_tfg_msa_manifest_sha256: str,
    explicit_msa_off_arm: bool,
    msa_off_approval_json: str,
    expected_msa_off_approval_sha256: str,
) -> Tuple[bool, str, Dict[str, List[Dict[str, str]]], Optional[Dict[str, Any]]]:
    """External signed MSA contract for TFG (`VERDICT377 §三 & NEXT377 row 5`): CLI alone NEVER approves OFF!"""
    if str(tfg_msa_manifest).strip():
        core.check(not explicit_msa_off_arm, "Conflicting --tfg_msa_manifest and --explicit_msa_off_arm 1!")
        mp = Path(tfg_msa_manifest)
        exp_sha = core.require_hex64(expected_tfg_msa_manifest_sha256, name="expected_tfg_msa_manifest_sha256")
        raw = core.read_verified_bytes(mp, exp_sha, label="tfg_msa_manifest")
        doc = core.strict_json_loads(raw)
        core.check(isinstance(doc, Mapping) and len(doc) > 0, "Empty tfg_msa_manifest")
        norm_map: Dict[str, List[Dict[str, str]]] = {}
        for hid, entries in doc.items():
            core.check(isinstance(entries, list) and len(entries) > 0, f"Malformed tfg_msa_manifest entry for {hid}")
            chain_list: List[Dict[str, str]] = []
            for ch in entries:
                core.check(isinstance(ch, Mapping), f"Each TFG MSA chain entry must be dict with path + a3m_sha256 ({hid})")
                chain_list.append({
                    "a3m_path": str(ch["a3m_path"]),
                    "a3m_sha256": core.require_hex64(ch.get("a3m_sha256"), name=f"tfg_a3m_sha256({hid})"),
                    "seq_sha256": core.require_hex64(ch.get("seq_sha256"), name=f"tfg_a3m_seq_sha256({hid})"),
                })
            norm_map[str(hid)] = chain_list
        return True, exp_sha, norm_map, None

    if explicit_msa_off_arm:
        core.check(
            bool(str(msa_off_approval_json).strip()) and bool(str(expected_msa_off_approval_sha256).strip()),
            "HARD BLOCK (§三/MSA): --explicit_msa_off_arm 1 REQUIRES external signed --msa_off_approval_json and --expected_msa_off_approval_sha256 (CLI self-declaration FORBIDDEN!)",
            RuntimeError,
        )
        ap = Path(msa_off_approval_json)
        exp_sha = core.require_hex64(expected_msa_off_approval_sha256, name="expected_msa_off_approval_sha256")
        raw = core.read_verified_bytes(ap, exp_sha, label="msa_off_approval_json")
        doc = core.strict_json_loads(raw)
        core.check(
            isinstance(doc, Mapping) and doc.get("msa_off_authorized") is True and str(doc.get("scope", "")) == "tier1_tfg",
            "Invalid msa_off_approval_json: must declare msa_off_authorized=True and scope='tier1_tfg'",
            RuntimeError,
        )
        return False, exp_sha, {}, dict(doc)

    raise RuntimeError(
        "HARD BLOCK (§4.1/§三): TFG requires signed --tfg_msa_manifest + --expected_tfg_msa_manifest_sha256 "
        "OR externally approved --explicit_msa_off_arm 1 + --msa_off_approval_json!"
    )


def preflight_tfg_targets(
    all_hints: Sequence[Mapping[str, Any]],
    *,
    hint_ids_csv: str,
    shard_id: int,
    num_shards: int,
    out_dir: Path,
) -> List[Dict[str, Any]]:
    core.require_int(num_shards, lo=1, name="num_shards")
    core.require_int(shard_id, lo=0, hi=int(num_shards) - 1, name="shard_id")
    if out_dir.exists():
        existing = list(out_dir.iterdir())
        core.check(
            len(existing) == 0,
            f"HARD BLOCK (§三): Output directory must be empty/fresh: {out_dir} ({len(existing)} entries)",
            RuntimeError,
        )
    by_id: Dict[str, Dict[str, Any]] = {}
    for r in all_hints:
        hid = str(r["hint_id"])
        core.check(hid not in by_id, f"Duplicate hint_id in tier1_hints_index: {hid}")
        by_id[hid] = dict(r)

    if hint_ids_csv.strip():
        wanted = [x.strip() for x in hint_ids_csv.split(",") if x.strip()]
        core.check(len(wanted) == len(set(wanted)), f"Duplicate requested hint_id in --hint_ids: {wanted}")
        selected = []
        for w in wanted:
            if w not in by_id:
                raise KeyError(f"Requested hint_id not found: {w}")
            selected.append(by_id[w])
    else:
        selected = [dict(r) for r in all_hints][shard_id::num_shards]
    core.check(len(selected) > 0, "Empty selected TFG target slice!")
    return selected


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Tier-1 Wet-Lab TFG Generator (W14b S2-FIX-369.2, hpolish=False)")
    ap.add_argument("--tier1_dir", type=Path, default=s2io.W5_DIR / "tier1_tfg_hints_pack")
    ap.add_argument("--ckpt_path", type=str, default="")
    ap.add_argument("--expected_parent_ema_sha256", type=str, default="")
    ap.add_argument("--expected_confidence_head_sha256", type=str, default="")
    ap.add_argument("--expected_parent_step", type=int, default=0)
    ap.add_argument("--expected_parent_arm", type=str, default="")
    ap.add_argument("--rfm_v4_bindings", type=str, default=str(core.DEFAULT_W12_BINDINGS_PATH))
    ap.add_argument("--expected_rfm_bindings_sha256", type=str, default=core.EXPECTED_W12_BINDINGS_SHA256)
    ap.add_argument("--tfg_msa_manifest", type=str, default="")
    ap.add_argument("--expected_tfg_msa_manifest_sha256", type=str, default="")
    ap.add_argument("--explicit_msa_off_arm", type=int, default=0, choices=[0, 1])
    ap.add_argument("--msa_off_approval_json", type=str, default="")
    ap.add_argument("--expected_msa_off_approval_sha256", type=str, default="")
    ap.add_argument("--enable_tbm", type=int, default=0, choices=[0, 1])
    ap.add_argument("--tbm_approval_json", type=Path, default=None)
    ap.add_argument("--expected_tbm_approval_sha256", type=str, default="")
    ap.add_argument("--allow_step0_debug", type=int, default=0, choices=[0, 1])
    ap.add_argument("--unsafe_debug_only", type=int, default=0, choices=[0, 1])
    ap.add_argument("--hint_ids", type=str, default="")
    ap.add_argument("--shard_id", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--dance_replicas", type=int, default=4)
    ap.add_argument("--seed_prefix", type=str, default="W14B_S2FIX369_TFG")
    ap.add_argument("--rnet2_max_rms_ratio", type=float, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    auth381.add_args(ap)
    args = ap.parse_args(argv)
    authority = auth381.verify_teacher(args,'tfg')

    core.check(int(args.n_step) == 200, f"HARD BLOCK: v3_tfg_core.sample_v3_tfg requires canonical n_step=200, got {args.n_step}")
    if int(args.enable_tbm) != 0:
        core.verify_tbm_approval_artifact(args.tbm_approval_json, args.expected_tbm_approval_sha256)

    allow_step0 = bool(args.allow_step0_debug)
    unsafe_debug = bool(args.unsafe_debug_only)
    if allow_step0 and not unsafe_debug:
        raise RuntimeError("HARD BLOCK (§1.1): --allow_step0_debug 1 requires --unsafe_debug_only 1!")

    ckpt_str = str(args.ckpt_path).strip()
    if not ckpt_str:
        if not (allow_step0 and unsafe_debug):
            raise RuntimeError("HARD BLOCK (§4.3.1): --ckpt_path is REQUIRED in production mode!")
        ckpt_arg: Optional[Path] = None
    else:
        ckpt_arg = Path(ckpt_str)
        core.check(ckpt_arg.is_file(), f"Missing --ckpt_path: {ckpt_arg}", FileNotFoundError)

    req_rna_msa, msa_manifest_sha, tfg_msa_map, msa_off_doc = verify_tfg_msa_contract(
        tfg_msa_manifest=args.tfg_msa_manifest,
        expected_tfg_msa_manifest_sha256=args.expected_tfg_msa_manifest_sha256,
        explicit_msa_off_arm=bool(args.explicit_msa_off_arm),
        msa_off_approval_json=args.msa_off_approval_json,
        expected_msa_off_approval_sha256=args.expected_msa_off_approval_sha256,
    )

    non_prod_debug = bool(allow_step0 or unsafe_debug or ckpt_arg is None)
    file_prefix = f"{core.DEBUG_MARKER}_" if non_prod_debug else ""

    tier1_idx_path = args.tier1_dir / "tier1_hints_index.jsonl"
    raw_idx = core.read_verified_bytes(tier1_idx_path, core.EXPECTED_TIER1_INDEX_SHA256, label="tier1_hints_index.jsonl")
    all_hints = [core.strict_json_loads(ln) for ln in raw_idx.decode("utf-8").splitlines() if ln.strip()]
    same_seq_audit = core.audit_same_seq_shape_dms_pairs(all_hints)
    same_seq_by_sha = {p["seq_sha256"]: p for p in same_seq_audit["pairs"]}

    out_dir = Path(args.out_dir)
    selected = preflight_tfg_targets(
        all_hints,
        hint_ids_csv=args.hint_ids,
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
        audit_log_path=out_dir / f"{file_prefix}tfg_rfm_v4_audit_shard{args.shard_id}.jsonl",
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
        n_step=200,
        allow_step0_debug=allow_step0,
        expected_parent_step=int(args.expected_parent_step) if int(args.expected_parent_step) > 0 else None,
        expected_parent_arm=args.expected_parent_arm.strip() or None,
        rnet2_max_rms_ratio=auth381.require_rnet2_max_rms_ratio(authority),
    )
    schedule = model.host.inference_noise_scheduler(N_step=200, device=device, dtype=torch.float32)

    sampler_policy = {
        "hpolish": False,
        "pure_repair": False,
        "tag": core.TFG_NATIVE_TAG,
        "paired_modes_atomic": True,
        "n_cycle": int(args.n_cycle),
        "n_step": 200,
        "fp32": True,
        "allow_tf32_matmul": False,
        "allow_tf32_cudnn": False,
        "seed_prefix": str(args.seed_prefix),
    }
    code_hashes = {
        "core": core.sha256_file(W14B_DIR / "stage2_s2fix369_core.py"),
        "io": core.sha256_file(W14B_DIR / "stage2_bioassembly_io_v3.py"),
        "tfg_gen": core.sha256_file(Path(__file__)),
    }
    pins = {
        "parent_ema_sha256": model_meta["parent_ema_sha256"],
        "host_sha256": model_meta["host_sha256"],
        "frozen_sha256": model_meta["frozen_sha256"],
        "confidence_head_sha256": model_meta["confidence_head_sha256"],
        "rfm_v4_full_bindings_sha256": rfm_router.bindings_sha256,
        "rnet2_manifest_sha256": rnet2_prov.rnet2_manifest_sha256,
        "msa_manifest_sha256": msa_manifest_sha,
        "selector_policy": core.TFG_SELECTOR_POLICY,
        "tbm_policy": "OFF",
        "sampler_policy_sha256": core.canonical_json_sha256(sampler_policy),
        "query_manifest_sha256": core.EXPECTED_TIER1_INDEX_SHA256,
        "template_sha256": "PROTEIN_TEMPLATE_OFF_PURE_RNA",
        "code_sha256": core.canonical_json_sha256(code_hashes),
        "contract_sha256": core.CONTRACT369_SHA256,
    }
    sig_files = {
        "tier1_index": {"path": str(tier1_idx_path.resolve()), "sha256": core.EXPECTED_TIER1_INDEX_SHA256},
        "crosswalk369": {"path": str(core.CROSSWALK369_PATH.resolve()), "sha256": core.CROSSWALK369_SHA256},
        "rfm_bindings": {"path": str(Path(args.rfm_v4_bindings).resolve()), "sha256": rfm_router.bindings_sha256},
    }
    if req_rna_msa:
        sig_files["tfg_msa_manifest"] = {"path": str(Path(args.tfg_msa_manifest).resolve()), "sha256": msa_manifest_sha}
    else:
        sig_files["msa_off_approval"] = {"path": str(Path(args.msa_off_approval_json).resolve()), "sha256": msa_manifest_sha}

    teacher_sig = core.build_teacher_signature_block(
        state_key="ema" if ckpt_arg is not None else "step0_debug_host",
        step=int(model_meta["step"]),
        head=model_meta["confidence_head_sha256"],
        selector=core.TFG_SELECTOR_POLICY,
        scalar_map="tfg_unrounded_f64_guide_only",
        template_mode="OFF",
        rfm_role="eval_full_w12_crosswalk369",
        route_id="tier1_tfg_teacher_v3",
        arm=f"tfg_unrepaired_{'msa_on' if req_rna_msa else 'msa_off'}_{'debug' if non_prod_debug else 'prod'}",
        pins=pins,
        files=sig_files,
    )
    auth381.check_signature(authority,'tfg',teacher_sig)
    core.verify_confidence_head_sha256(model.host,auth381.HEAD,stage='teacher_before_generation')

    target_records: List[Dict[str, Any]] = []
    conformer_manifest_rows: List[Dict[str, Any]] = []
    outcome_counts: Counter = Counter()

    with tempfile.TemporaryDirectory(prefix="w14b_tfg_infer_") as tmp_dump:
        infer_ds = s2io.build_protenix_infer_dataset(cfg, Path(tmp_dump), use_rna_msa=req_rna_msa)

        for row in selected:
            t0 = time.perf_counter()
            hid = str(row["hint_id"])
            mod = str(row["modality"])
            src = str(row["source_asset_id"])
            rd = str(row["release_or_pub_date"])
            seqs = [str(s).strip().upper().replace("T", "U") for s in row["sequences"]]
            L_total = sum(len(s) for s in seqs)

            try:
                core.assert_no_forbidden_source(f"{hid} {src} {mod}", context=hid)
                core.require_valid_cutoff_date(rd, ctx=hid)
                core.check(mod in core.ALL_TIER1_MODALITIES, f"Unknown Tier-1 modality '{mod}' on {hid}")

                if mod in core.INELIGIBLE_DEFAULT_MODALITIES:
                    outcome_counts[core.OUTCOME_INELIGIBLE] += 1
                    target_records.append({
                        "contract_version": core.CONTRACT_VERSION,
                        "package_edition": core.PACKAGE_EDITION,
                        "NON_PRODUCTION_DEBUG": non_prod_debug,
                        "hint_id": hid, "modality": mod, "outcome": core.OUTCOME_INELIGIBLE,
                        "ineligible_reason": "independent_validation_rdat_2d_excluded_by_default",
                        "length": L_total, "pins": pins, "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                    })
                    continue

                elig, inelig_reason = core.check_canonical_rna_eligibility(seqs, min_len=30, max_len=1500)
                if not elig:
                    outcome_counts[core.OUTCOME_INELIGIBLE] += 1
                    target_records.append({
                        "contract_version": core.CONTRACT_VERSION,
                        "package_edition": core.PACKAGE_EDITION,
                        "NON_PRODUCTION_DEBUG": non_prod_debug,
                        "hint_id": hid, "modality": mod, "outcome": core.OUTCOME_INELIGIBLE,
                        "ineligible_reason": inelig_reason,
                        "length": L_total, "pins": pins, "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                    })
                    continue

                payload_path = args.tier1_dir / str(row["payload_relpath"])
                payload_sha = core.require_hex64(row.get("payload_sha256"), name=f"payload_sha256({hid})")
                payload_raw = core.read_verified_bytes(payload_path, payload_sha, label=f"tfg_payload:{hid}")
                import io as _io
                payload = np.load(_io.BytesIO(payload_raw), allow_pickle=True)
                tpl = dict(row["v3_tfg_core_template"])

                if mod == "chemical_probing_1d_single_archii":
                    gkey = str(tpl.get("guide_key", "guide_shape_2a3"))
                    core.check(gkey in payload.files, f"Missing guide key '{gkey}' on {hid}")
                    g_arr = np.asarray(payload[gkey], dtype=np.float64)
                    if not bool(np.isfinite(g_arr).any()):
                        outcome_counts[core.OUTCOME_REJECT] += 1
                        target_records.append({
                            "contract_version": core.CONTRACT_VERSION,
                            "package_edition": core.PACKAGE_EDITION,
                            "NON_PRODUCTION_DEBUG": non_prod_debug,
                            "hint_id": hid, "modality": mod, "outcome": core.OUTCOME_REJECT,
                            "rejection_reasons": ["single_archii_no_finite_guide_2a3_never_swap_holdout_dms"],
                            "length": L_total, "pins": pins, "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                        })
                        continue

                # Verify per-chain A3M files & query matches when MSA ON!
                a3m_paths: Optional[List[Path]] = None
                chain_a3m_receipts: List[Dict[str, Any]] = []
                if req_rna_msa:
                    core.check(hid in tfg_msa_map and len(tfg_msa_map[hid]) == len(seqs), f"HARD BLOCK (§4.1): Missing per-chain A3M entry in tfg_msa_manifest for {hid}")
                    a3m_paths = []
                    for ci, (c_ent, seq_i) in enumerate(zip(tfg_msa_map[hid], seqs)):
                        ap = Path(c_ent["a3m_path"])
                        exp_seq_sha = core.sha256_seq_rna(seq_i)
                        core.check(c_ent["seq_sha256"] == exp_seq_sha, f"TFG MSA manifest seq_sha256 mismatch on {hid} chain {ci}")
                        a3m_raw = core.read_verified_bytes(ap, c_ent["a3m_sha256"], label=f"tfg_a3m:{hid}:c{ci}")
                        a3m_ver = core.verify_a3m_bytes_and_query(a3m_raw, seq_i, label=f"{hid}:c{ci}")
                        a3m_paths.append(ap)
                        chain_a3m_receipts.append({"chain_idx": ci, "a3m_path": str(ap), "seq_sha256": exp_seq_sha, **a3m_ver})

                ifd_cpu, aa_tpl, ta_tpl, seq_by_entity = s2io.build_rna_ifd_and_bio(
                    infer_ds, model.host, hid, seqs, a3m_paths=a3m_paths
                )
                rnet2_cpu, rnet2_stats = s2io.align_rnet2_for_bio(rnet2_prov, seq_by_entity, aa_tpl, ta_tpl)
                core.check(rnet2_stats["has_rnet2"] and rnet2_stats["n_valid_tokens"] == L_total, f"RNet2 incomplete on {hid}")

                rfm_key, _b_entry, _cw_row = rfm_router.resolve_tfg_key(source_hint_id=hid, chain_seqs=seqs)
                cond_2d_cpu, rfm_meta = rfm_router.build_cond_strict(
                    rfm_key=rfm_key,
                    atom_array_template=aa_tpl,
                    token_array_template=ta_tpl,
                    seq_by_entity=seq_by_entity,
                    slot_tag=f"{args.seed_prefix}|{hid}",
                )

                torch.cuda.reset_peak_memory_stats(device)
                trunk = s2io.run_j2_trunk_and_build_predict_v3(
                    model, ifd_cpu, rnet2_cpu=rnet2_cpu, cond_2d_cpu=cond_2d_cpu,
                    n_cycle=int(args.n_cycle), msa_key=f"{args.seed_prefix}|{hid}|MSA",
                    device=device, req_rna_msa=req_rna_msa, enable_tbm=False,
                )
                if req_rna_msa and any(not rc["is_query_only"] for rc in chain_a3m_receipts):
                    core.check(int(trunk["rna_nonq_depth"]) >= 1, f"HARD BLOCK (§4.1): Non-query TFG A3M degraded to dummy on {hid}!")

                topo = trunk["topo"]
                c1_idx = core.extract_strict_c1_indices(aa_tpl, ta_tpl)
                topo_pack = core.pack_atom_topology_for_npz(aa_tpl)
                n_atoms = int(len(aa_tpl))

                def _make_v3_tape(B: int, tag: str) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, str]]]:
                    m0_t = DiffusionTape(B, n_atoms, 200, f"{args.seed_prefix}|{hid}|{tag}")
                    digs = s2io.compute_diffusion_tape_draw_digests(m0_t)
                    return m0_tape_to_v3_tape(m0_t, schedule, device), digs

                expected_tags, _cw_tag_map = core.derive_expected_tfg_modes_from_crosswalk(
                    row, rfm_router.crosswalk_by_hint[hid]
                )
                selected_modes: List[Tuple[str, int, np.ndarray, Dict[str, Any], Dict[str, Any], np.ndarray, List[Dict[str, str]]]] = []
                reject_reasons: List[str] = []

                if mod == "chemical_probing_multiconf_diff2d":
                    B = int(args.dance_replicas)
                    draw_ids = list(range(B))
                    edges_arr = np.asarray(payload[tpl.get("edge_key", "direct_diff_edges")], dtype=np.float32)
                    s0_tgt = [(int(r[0]), int(r[1])) for r in edges_arr if float(r[2]) > 0.0]
                    s0_w = [abs(float(r[2])) for r in edges_arr if float(r[2]) > 0.0]
                    s1_tgt = [(int(r[0]), int(r[1])) for r in edges_arr if float(r[3]) > 0.0]
                    s1_w = [abs(float(r[3])) for r in edges_arr if float(r[3]) > 0.0]

                    v3_tape, digs = _make_v3_tape(B, "DANCE")
                    term_s0 = make_2d_ss_term(topo.rna_c1, s0_tgt, competitor_edges=s1_tgt, weights=s0_w, excl_boost=1.8, repel_strength=0.30, name="dance_state0")
                    guide_s0 = MultiModalGuide(topo, [term_s0], budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]), mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]), t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]))
                    xyz_s0, _ = sample_v3_tfg(trunk["predict"], v3_tape, mode="guided", guide=guide_s0, hpolish=False, guide_stride=int(tpl["guide_stride"]))
                    s0_np = xyz_s0.numpy()

                    term_s1 = make_2d_ss_term(topo.rna_c1, s1_tgt, competitor_edges=s0_tgt, weights=s1_w, excl_boost=1.8, repel_strength=0.30, name="dance_state1")
                    guide_s1 = MultiModalGuide(topo, [term_s1], budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]), mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]), t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]))
                    xyz_s1, _ = sample_v3_tfg(trunk["predict"], v3_tape, mode="guided", guide=guide_s1, hpolish=False, guide_stride=int(tpl["guide_stride"]))
                    s1_np = xyz_s1.numpy()

                    s0_own = core.eval_2d_edge_satisfaction_raw_f64(s0_np, c1_idx, s0_tgt)
                    s0_cmp = core.eval_2d_edge_satisfaction_raw_f64(s0_np, c1_idx, s1_tgt)
                    s1_own = core.eval_2d_edge_satisfaction_raw_f64(s1_np, c1_idx, s1_tgt)
                    s1_cmp = core.eval_2d_edge_satisfaction_raw_f64(s1_np, c1_idx, s0_tgt)
                    sc0 = [a - b for a, b in zip(s0_own, s0_cmp)]
                    sc1 = [a - b for a, b in zip(s1_own, s1_cmp)]
                    idx0 = core.select_tfg_guide_top1(sc0, draw_ids)
                    idx1 = core.select_tfg_guide_top1(sc1, draw_ids)
                    aud0 = core.audit_atom_array_native_rccd369(s0_np[idx0], seqs, aa_tpl)
                    aud1 = core.audit_atom_array_native_rccd369(s1_np[idx1], seqs, aa_tpl)
                    selected_modes = [
                        ("state0", idx0, s0_np[idx0], aud0, {"selector_kind": "dance_diff2d", "draw_ids": draw_ids, "guide_score_raw": sc0[idx0], "all_scores_raw": sc0, "all_scores_hex": [x.hex() for x in sc0], "own_edges": [list(e) for e in s0_tgt], "competitor_edges": [list(e) for e in s1_tgt]}, s0_np, digs),
                        ("state1", idx1, s1_np[idx1], aud1, {"selector_kind": "dance_diff2d", "draw_ids": draw_ids, "guide_score_raw": sc1[idx1], "all_scores_raw": sc1, "all_scores_hex": [x.hex() for x in sc1], "own_edges": [list(e) for e in s1_tgt], "competitor_edges": [list(e) for e in s0_tgt]}, s1_np, digs),
                    ]

                elif mod == "multiconf_bimodal_pr_ensemble_w2":
                    B = int(tpl.get("batch_replicas", 8))
                    draw_ids = list(range(B))
                    v3_tape, digs = _make_v3_tape(B, "W2")
                    if "XSI_KTA" in hid.upper():
                        q_bimodal = np.asarray(payload["target_quantiles_bimodal"], dtype=np.float32).reshape(B, 1)
                        seq1_len = len(seqs[0])
                        term = make_kta_w2_term(topo.rna_c1, q_bimodal, seq1=seq1_len)
                        guide = MultiModalGuide(topo, [term], budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]), mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]), t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]))
                        xyz_g, _ = sample_v3_tfg(trunk["predict"], v3_tape, mode="guided", guide=guide, hpolish=False, guide_stride=int(tpl["guide_stride"]))
                        g_np = xyz_g.numpy()
                        # Exact float64 tip distance calculation BEFORE sorting!
                        d_g = compute_kta_tip_distances_f64(g_np, c1_idx, seq1_len)
                        idx_lo, idx_hi, xsi_meta = core.select_xsi_bimodal_indices(d_g, q_bimodal, draw_ids)
                        aud_lo = core.audit_atom_array_native_rccd369(g_np[idx_lo], seqs, aa_tpl)
                        aud_hi = core.audit_atom_array_native_rccd369(g_np[idx_hi], seqs, aa_tpl)
                        selected_modes = [
                            ("low_mode", idx_lo, g_np[idx_lo], aud_lo, {"selector_kind": "xsi_bimodal_f64", "seq1_len": seq1_len, "au_tip_dist_raw": d_g[idx_lo], "au_tip_dist_hex": d_g[idx_lo].hex(), **xsi_meta}, g_np, digs),
                            ("high_mode", idx_hi, g_np[idx_hi], aud_hi, {"selector_kind": "xsi_bimodal_f64", "seq1_len": seq1_len, "au_tip_dist_raw": d_g[idx_hi], "au_tip_dist_hex": d_g[idx_hi].hex(), **xsi_meta}, g_np, digs),
                        ]
                    else:
                        work_pairs = np.asarray(payload["work_pairs"], dtype=np.int64)
                        w_da = np.asarray(payload["work_dist_A"], dtype=np.float64)
                        w_db = np.asarray(payload["work_dist_B"], dtype=np.float64)
                        sigma_a = float(np.asarray(payload["sigma_a"]).ravel()[0])
                        q_work = np.stack([gaussian_mixture_quantiles(w_da[m], w_db[m], sigma_a, B, 0.5) for m in range(len(work_pairs))], axis=1)
                        term = make_w2_bimodal_term(topo.rna_c1, work_pairs.tolist(), q_work, deadzone_floor=1e-4, name="deer_w2_50_50")
                        guide = MultiModalGuide(topo, [term], budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]), mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]), t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]))
                        xyz_g, _ = sample_v3_tfg(trunk["predict"], v3_tape, mode="guided", guide=guide, hpolish=False, guide_stride=int(tpl["guide_stride"]))
                        g_np = xyz_g.numpy()
                        ci, cj = c1_idx[work_pairs[:, 0]], c1_idx[work_pairs[:, 1]]
                        dw_g = np.linalg.norm(g_np[:, ci, :].astype(np.float64) - g_np[:, cj, :].astype(np.float64), axis=-1)
                        idx_a, idx_b, deer_meta = core.select_deer_bimodal_indices(dw_g, w_da, w_db, draw_ids)
                        if idx_a is None or idx_b is None:
                            reject_reasons.append(str(deer_meta["reject_reason"]))
                        else:
                            aud_a = core.audit_atom_array_native_rccd369(g_np[idx_a], seqs, aa_tpl)
                            aud_b = core.audit_atom_array_native_rccd369(g_np[idx_b], seqs, aa_tpl)
                            selected_modes = [
                                ("modeA_5e54", idx_a, g_np[idx_a], aud_a, {"selector_kind": "deer_strict_partition_f64", "work_pairs": work_pairs.tolist(), "work_dist_A": w_da.tolist(), "work_dist_B": w_db.tolist(), "work_err_raw": deer_meta["err_a"][idx_a], "deer_partition": deer_meta}, g_np, digs),
                                ("modeB_5swe", idx_b, g_np[idx_b], aud_b, {"selector_kind": "deer_strict_partition_f64", "work_pairs": work_pairs.tolist(), "work_dist_A": w_da.tolist(), "work_dist_B": w_db.tolist(), "work_err_raw": deer_meta["err_b"][idx_b], "deer_partition": deer_meta}, g_np, digs),
                            ]

                elif mod in (
                    "chemical_probing_1d_shape",
                    "chemical_probing_1d_dual_2a3_dms",
                    "chemical_probing_1d_dms",
                    "chemical_probing_1d_single_archii",
                ):
                    B = int(tpl.get("batch_replicas", 4))
                    draw_ids = list(range(B))
                    seq0 = seqs[0]
                    if mod in ("chemical_probing_1d_dual_2a3_dms", "chemical_probing_1d_single_archii"):
                        gkey = str(tpl.get("guide_key", "guide_shape_2a3"))
                        guide_react = np.asarray(payload[gkey], dtype=np.float64)
                    else:
                        gkey = str(tpl.get("reactivity_key", "react_norm"))
                        guide_react = np.asarray(payload[gkey], dtype=np.float64)

                    shape_edges = vienna_shape_fold_edges(seq0, guide_react.tolist())
                    if not shape_edges:
                        reject_reasons.append("empty_vienna_guide_edges")
                    else:
                        v3_tape, digs = _make_v3_tape(B, "PROB1D")
                        term_2d = make_2d_ss_term(topo.rna_c1, shape_edges, name="soft_deigan_2d")
                        guide = MultiModalGuide(topo, [term_2d], budget=float(tpl["budget"]), phys_budget=float(tpl["phys_budget"]), mag_floor=float(tpl["mag_floor"]), pcgrad=bool(tpl["pcgrad"]), t_min=float(tpl["t_min"]), t_max=float(tpl["t_max"]))
                        xyz_g, _ = sample_v3_tfg(trunk["predict"], v3_tape, mode="guided", guide=guide, hpolish=False, guide_stride=int(tpl["guide_stride"]))
                        g_np = xyz_g.numpy()
                        sats = core.eval_2d_edge_satisfaction_raw_f64(g_np, c1_idx, shape_edges)
                        idx_top = core.select_tfg_guide_top1(sats, draw_ids)
                        aud_top = core.audit_atom_array_native_rccd369(g_np[idx_top], seqs, aa_tpl)
                        selected_modes = [
                            ("guided_top1", idx_top, g_np[idx_top], aud_top, {"selector_kind": "probing_1d_f64", "draw_ids": draw_ids, "guide_edge_sat_raw": sats[idx_top], "guide_edge_sat_hex": sats[idx_top].hex(), "all_scores_raw": sats, "all_scores_hex": [x.hex() for x in sats], "guide_edges": [list(e) for e in shape_edges], "n_guide_edges": len(shape_edges)}, g_np, digs),
                        ]
                else:
                    raise ValueError(f"Unhandled modality: {mod}")

                core.verify_confidence_head_sha256(model.host, model_meta["confidence_head_sha256"], stage="post_tfg_inference")

                if not reject_reasons:
                    atomic_ok, atomic_reasons = core.verify_atomic_paired_modes(
                        [(m[0], m[2], m[3]) for m in selected_modes],
                        expected_tags=expected_tags,
                    )
                    reject_reasons.extend(atomic_reasons)
                else:
                    atomic_ok = False

                peak_gib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
                elapsed_s = round(time.perf_counter() - t0, 2)
                outcome = core.OUTCOME_ACCEPT if atomic_ok else core.OUTCOME_REJECT
                outcome_counts[outcome] += 1

                # Same-sequence SHAPE/DMS provenance & holdout isolation metadata (`VERDICT377 §三 L591`)!
                s_sha_join = str(row.get("seq_sha256", ""))
                pair_info = same_seq_by_sha.get(s_sha_join)
                same_seq_evidence = {
                    "in_same_seq_shape_dms_26_pairs": pair_info is not None,
                    "source_asset_id": src,
                    "validation_holdout_meta": dict(row.get("validation_holdout_meta", {})) if isinstance(row.get("validation_holdout_meta"), Mapping) else {},
                    "holdout_isolated_from_selection": True,
                    "holdout_reagent_never_read": True,
                    "partner_hints": (pair_info["dms_hints"] if mod == "chemical_probing_1d_shape" else pair_info["shape_hints"]) if pair_info is not None else [],
                }

                safe_slug = export_slug_for_hint(hid)
                mode_subrecords: List[Dict[str, Any]] = []
                for conf_tag, sel_idx, xyz_sel, geom_aud, sel_meta, full_batch_np, digs in selected_modes:
                    export_pdb_id = f"tfg_{safe_slug}_{conf_tag.lower()}"
                    cw_rfm_key, _, cw_entry = rfm_router.resolve_tfg_key(export_pdb_id=export_pdb_id, chain_seqs=seqs)
                    core.check(cw_rfm_key == rfm_key, f"Crosswalk key mismatch: {cw_rfm_key} != {rfm_key}")
                    core.check(str(cw_entry["tag"]).lower() == conf_tag.lower(), f"Crosswalk tag mismatch: {cw_entry['tag']} != {conf_tag}")

                    nat_npz_p = npz_dir / f"{file_prefix}{export_pdb_id}_guided_unrepaired.npz"
                    nat_npz_sha = base_ej2._atomic_save_npz(
                        nat_npz_p,
                        pred_coords=np.ascontiguousarray(full_batch_np, dtype="<f4"),
                        selected_draw_id=np.asarray([sel_idx], dtype=np.int64),
                        draw_ids=np.asarray(list(range(full_batch_np.shape[0])), dtype=np.int64),
                        c1_indices=c1_idx,
                        **topo_pack,
                    )
                    sel_coord_sha = core.sha256_bytes(core.canonical_f32_le_bytes(xyz_sel))

                    pkl_path_str: Optional[str] = None
                    pkl_sha: Optional[str] = None
                    if atomic_ok or non_prod_debug:
                        dmeta = {
                            "contract_version": core.CONTRACT_VERSION,
                            "package_edition": core.PACKAGE_EDITION,
                            "NON_PRODUCTION_DEBUG": non_prod_debug,
                            "distill_track": "tier1_wetlab_tfg_s2fix369_2",
                            "source_hint_id": hid,
                            "export_pdb_id": export_pdb_id,
                            "rfm_key": rfm_key,
                            "conformer_tag": conf_tag,
                            "modality": mod,
                            "gate_status": core.TFG_NATIVE_TAG,
                            "hpolish": False,
                            "pure_repair": False,
                            "paired_modes_atomic_pass": atomic_ok,
                            "selected_draw_id": int(sel_idx),
                            "selected_coord_le_f32_sha256": sel_coord_sha,
                            "native_npz": str(nat_npz_p),
                            "native_npz_sha256": nat_npz_sha,
                            "native_abs_geom_audit": geom_aud,
                            "pins": pins,
                            "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                        }
                        pkl_p, pkl_sha = s2io.export_distill_bioassembly_pkl_gz(
                            pkl_dir / f"{file_prefix}{export_pdb_id}.pkl.gz",
                            pdb_id=export_pdb_id,
                            seq_by_entity=seq_by_entity,
                            atom_array_template=aa_tpl,
                            token_array_template=ta_tpl,
                            xyz_coords_f32=xyz_sel,
                            distill_meta=dmeta,
                            release_date=core.GLOBAL_CUTOFF_DATE,
                        )
                        pkl_path_str = str(pkl_p)

                    mrec = {
                        "schema_version": "tfg_teacher_manifest_s2fix369_2",
                        "contract_version": core.CONTRACT_VERSION,
                        "package_edition": core.PACKAGE_EDITION,
                        "NON_PRODUCTION_DEBUG": non_prod_debug,
                        "outcome": outcome,
                        "pdb_id": export_pdb_id,
                        "export_pdb_id": export_pdb_id,
                        "source_hint_id": hid,
                        "rfm_key": rfm_key,
                        "ordered_chain_shas": [core.sha256_seq_rna(s) for s in seqs],
                        "chain_lengths": [len(s) for s in seqs],
                        "domain": "RNA",
                        "release_date": core.GLOBAL_CUTOFF_DATE,
                        "modality": mod,
                        "conformer_tag": conf_tag,
                        "expected_mode_tags": expected_tags,
                        "n_chains": len(seqs),
                        "sequences": seqs,
                        "length": L_total,
                        "n_atoms": n_atoms,
                        "in_same_seq_shape_dms_26_pairs": pair_info is not None,
                        "same_seq_pair_evidence": same_seq_evidence,
                        "req_rna_msa": req_rna_msa,
                        "msa_off_approved": not req_rna_msa,
                        "msa_off_approval_sha256": None if req_rna_msa else msa_manifest_sha,
                        "rna_msa_chains": chain_a3m_receipts,
                        "rna_unpair_num_alignments": int(trunk["rna_unpair_num_alignments"]),
                        "rna_nonq_depth": int(trunk["rna_nonq_depth"]),
                        "depth_feat_raw": float(trunk["depth_feat_raw"]),
                        "depth_feat_hex": trunk["depth_feat_hex"],
                        "msa_rows": int(trunk["msa_rows"]),
                        "sampler_policy": sampler_policy,
                        "msa_feature_sha256": trunk["msa_feature_sha256"],
                        "msa_tape_sha256": trunk["msa_tape_sha256"],
                        "diff_tape_draw_digests": digs,
                        "rnet2_stats": rnet2_stats,
                        "rfm_v4_prior": rfm_meta,
                        "shard_id": int(args.shard_id),
                        "num_shards": int(args.num_shards),
                        "seed_prefix": str(args.seed_prefix),
                        "pins": pins,
                        "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
                        "gate_status": core.TFG_NATIVE_TAG,
                        "hpolish": False,
                        "pure_repair": False,
                        "paired_modes_complete": atomic_ok,
                        "selected_draw_id": int(sel_idx),
                        "selected_coord_le_f32_sha256": sel_coord_sha,
                        "selection_meta": sel_meta,
                        "native_abs_geom_audit": geom_aud,
                        "final_export_audit": geom_aud,
                        "rejection_reasons": list(reject_reasons),
                        "native_npz": str(nat_npz_p),
                        "native_npz_sha256": nat_npz_sha,
                        "bioassembly_pkl": pkl_path_str,
                        "bioassembly_pkl_sha256": pkl_sha,
                    }
                    mode_subrecords.append(mrec)
                    conformer_manifest_rows.append(mrec)
                    print(
                        f"[TFG-W14B {hid}/{conf_tag}] L={L_total} hpolish=False rfm={rfm_key} "
                        f"rccd={geom_aud['passes_hard_gate']}(ch={geom_aud['chiral_bad']},b={geom_aud['non_o3p_bad']},"
                        f"o3p={geom_aud['o3p_bad_145_178']},nb={geom_aud['nb_clash_20']}) outcome={outcome} {elapsed_s}s",
                        flush=True,
                    )

                target_records.append({
                    "contract_version": core.CONTRACT_VERSION,
                    "package_edition": core.PACKAGE_EDITION,
                    "NON_PRODUCTION_DEBUG": non_prod_debug,
                    "hint_id": hid, "modality": mod, "outcome": outcome,
                    "expected_mode_tags": expected_tags,
                    "rejection_reasons": list(reject_reasons),
                    "n_modes_emitted": len(mode_subrecords),
                    "peak_vram_gib_display": peak_gib, "elapsed_s_display": elapsed_s,
                })
                del trunk
                torch.cuda.empty_cache()
            except Exception as exc:
                outcome_counts[core.OUTCOME_ERROR] += 1
                target_records.append({
                    "contract_version": core.CONTRACT_VERSION,
                    "package_edition": core.PACKAGE_EDITION,
                    "NON_PRODUCTION_DEBUG": non_prod_debug,
                    "hint_id": hid, "modality": mod, "outcome": core.OUTCOME_ERROR,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "error_traceback": traceback.format_exc()[-1000:],
                    "n_modes_emitted": 0,
                })
                print(f"[TFG-W14B ERROR {hid}] {type(exc).__name__}: {exc}", flush=True)

    core.check(len(target_records) == len(selected), "TFG target outcome conservation violated!")
    core.verify_confidence_head_sha256(model.host,auth381.HEAD,stage="teacher_after_generation")
    core.check(model.verify_frozen_intact(), "frozen drift")
    has_error = int(outcome_counts.get(core.OUTCOME_ERROR, 0)) > 0
    manifest_path = out_dir / f"{file_prefix}tfg_teacher_manifest_shard{args.shard_id}.jsonl"
    summary_path = out_dir / f"{file_prefix}tfg_teacher_summary_shard{args.shard_id}.json"
    m_sha = core.atomic_write_jsonl(manifest_path, conformer_manifest_rows)
    summary = {
        "schema_version": "tfg_teacher_summary_s2fix369_2",
        "contract_version": core.CONTRACT_VERSION,
        "package_edition": core.PACKAGE_EDITION,
        "NON_PRODUCTION_DEBUG": non_prod_debug,
        "batch_sealed": not has_error,
        "shard_id": int(args.shard_id),
        "num_shards": int(args.num_shards),
        "seed_prefix": str(args.seed_prefix),
        "n_planned_targets": len(selected),
        "outcome_counts": dict(outcome_counts),
        "conservation_ok": sum(outcome_counts.values()) == len(selected),
        "n_conformer_rows": len(conformer_manifest_rows),
        "same_seq_shape_dms_audit_n_pairs": same_seq_audit["n_shared_seq_shas"],
        "msa_off_approval": msa_off_doc,
        "pins": pins,
        "teacher_signature": teacher_sig, "authority_sha256": authority["authority_sha256"],
        "manifest_jsonl": str(manifest_path),
        "manifest_sha256": m_sha,
        "target_records": target_records,
    }
    s_sha = core.atomic_write_json(summary_path, summary)
    print(f"[TFG-W14B DONE] {manifest_path} sha={m_sha[:16]} summary={s_sha[:16]} sealed={not has_error} outcomes={dict(outcome_counts)}", flush=True)
    if has_error:
        raise RuntimeError(f"HARD BLOCK (§三): Refusing to seal TFG batch with {outcome_counts[core.OUTCOME_ERROR]} ERROR record(s)!")


if __name__ == "__main__":
    main()
