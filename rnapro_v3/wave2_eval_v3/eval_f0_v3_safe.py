#!/usr/bin/env python3
"""Hardened Standalone Wave-2 Safe FP32 Evaluator (`wave2_eval_v3.0`) integrating ALL Dual-Codex (§309 + §315 + §317) Fixes.

Independent self-contained release under `$HUB/node4090/wave2_eval_v3/` (ZERO mutation of `$HUB/shared_code/`,
`wave2_eval_v2/`, `diag_long_conf_7u5d/`, `Protenix_v3/`, `nodeA/`, `nodeC/`, `nodeD/`, or any frozen vault!).

Upgrades over `wave2_eval_v2`:
  1. **Codex #2 `prediff317.patch`**: `sparse_prediff_refine` now multiplies by trained scalar protein gate `ctx["g"]`
     matching `T001Model.refine_pair` (`z + g * (prediff - z)`), eliminating the `0.129` RNP/MIXED drift under trained EMA!
  2. **Codex #2 `offload317.patch` + `row_chunk=256`**: Single-owner `z_diff_owner = [z_diff]; del z_diff` handoff frees the
     full `8.0313 GiB` (`L=4104` FP32) during diffusion, and locks `row_chunk_prepare_cache = 256` (4090-verified `18.115 GiB`).
  3. **Codex #2 `bank317.py` + Codex #1 `§309` 8-way attribution & anti-tamper locks**:
     - Both `stage_infer` (resume) AND `stage_score` construct trusted `expected` identity (`run_config_sha256`,
       `ckpt_step`, `ckpt_sha256`, `host_sha256`, `input_sha256`, `msa_tape_sha256`, `diff_tape_sha256`, `fresh_templates`)
       independently of candidate meta and enforce `guard315_v3.verify_bank_strict(...)` against trusted `bank_root`!
     - Strict formal 5-column finite native export (`ranking_scores, ptm, iptm, gpde, plddt_mean_0_100`) with zero `NaN` placeholders.
     - Strict split <-> draw budget <-> cache <-> mode locks:
         * `--split f0`: strictly locks `n_sample == 5`, mounts ONLY `nodeA/rnet2_cache_w0_46` (refuses `f2` cache!), default `--stage both`.
         * `--split f2`: strictly locks `n_sample == 10`, mounts `nodeA + f2` caches, default `--stage infer` (pure label-free;
           `score`/`both` blocked unless `--authorize_f2_score` is explicitly passed!).
     - Formal step lock: allows `ckpt_step in {0, 1050}` by default (diagnostic steps like `250` require explicit `--allow_diag_step`).
     - Supports `--targets-first` / `--targets_first` (e.g. `7u5d,7u5e`) to prioritize `L=4104` long targets at the very front!
"""
from __future__ import annotations

import ctypes
import os
import sys

if sys.platform == "linux":
    try:
        ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)  # PR_SET_THP_DISABLE: prevents 16m THP stall on L=4104 bioassemblies
    except Exception:
        pass

P3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", os.environ.get("PROTENIX_ROOT_DIR", "./data/protenix_v1_dataset"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import protenix  # noqa: E402

assert str(protenix.__file__).startswith(P3), f"FATAL: protenix imported from {protenix.__file__}, not {P3}!"

import argparse
import contextlib
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
HUB = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
SHARED = HUB / "shared_code"
ROOT_LEGACY = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
V1 = ROOT_LEGACY / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT_LEGACY / "work_phase2_20261225"
WORK_V2 = ROOT_LEGACY / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_CODE = ROOT_LEGACY / "work_nodeB/T001_highcap_msa_rfm/code"
INNER_V3 = ROOT_LEGACY / "work_node4090_rnapro_v2/inner_val_v3"

for _p in (
    str(THIS_DIR),
    str(THIS_DIR / "suite"),
    str(SHARED),
    str(HUB / "nodeA/code"),
    str(T001_CODE),
    str(V1 / "v1_core"),
    str(V1 / "v1_eval"),
    str(V2 / "core"),
    str(P2 / "p2_core"),
    str(P2 / "p2_data"),
    str(WORK_V2),
    str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.append(_p)

import protenix.model.modules.primitives as _prims  # noqa: E402
import protenix.model.triangular.layers as _tri_layers  # noqa: E402
from eval_v1_2025h2 import _clash_and_o3p, _compute_lddt_domains, _kabsch_rmsd  # noqa: E402
from geometry_metrics import compute_c1_lddt, compute_rg_ratio, compute_rna_tm_score  # noqa: E402
import guard315_v3 as g315  # noqa: E402
from long_target_safe_eval_v3 import (  # noqa: E402
    assert_finite_chunked,
    forward_trunk_long_safe,
    run_diffusion_and_confidence_long_safe,
)
from m0_rna_msa_eval import DiffusionTape, MSADrawTape, sample_diffusion_taped  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
import prefetch_worker_v3 as pworker  # noqa: E402
from rfm_v3_provider import DEFAULT_OOF_MANIFEST, DEFAULT_ROUTES_TSV, RFMv3PriorProvider  # noqa: E402
from rnet2_branch import RNet2CacheProvider  # noqa: E402
from rnet2_wrapper import UnifiedRNAProV3Model  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, extract_o3p_covalent_and_legacy  # noqa: E402
from train_rnapro_v3_ddp import EXPECTED_BAN1692_SHA, EXPECTED_HOST_SHA, GLOBAL_CUTOFF_DATE  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402

EVAL_VERSION = "wave2_eval_v3.0"
DEFAULT_ROW_CHUNK_PREPARE_CACHE = 256
MSA_TEST_CUTOFF = 16384
MSA_TEST_LOWERB = 1

NODEA_RNET2_CACHE = HUB / "nodeA/rnet2_cache_w0_46"
F2_RNET2_CACHE = HUB / "node4090/rnet2_cache_w0_46_f2"
DEFAULT_RFM_V3_ASM_JSON = HUB / "shared_code/rfm_v3_mc_nomsa/verified_asm_v3_nomsa.json"

SPLIT_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "f0": {
        "split_name": "f0_dev_screen",
        "panel": INNER_V3 / "f0_dev_screen.jsonl",
        "manifest_sha256": "a0e562ffba6e2a7c49c915780ad199ab30594ce0c1700180595920b48d87f37c",
        "expected_n": 99,
        "expected_comps": 39,
        "locked_n_sample": 5,
        "seed_prefix": "RNAPRO_V3_F0",
        "default_stage": "both",
        "default_rnet2_dirs": [NODEA_RNET2_CACHE],
    },
    "f2": {
        "split_name": "f2_rank_fit",
        "panel": INNER_V3 / "f2_rank_fit.jsonl",
        "manifest_sha256": "ab84b82b90989bc952dc8e8e21d1a46accb5a5ee7fc09aa7cfbc140bd01332da",
        "expected_n": 81,
        "expected_comps": 39,
        "locked_n_sample": 10,
        "seed_prefix": "RNAPRO_V3_F2",
        "default_stage": "infer",
        "default_rnet2_dirs": [NODEA_RNET2_CACHE, F2_RNET2_CACHE],
    },
}

FORBIDDEN_RE = re.compile(
    r"(?:^|[/_\-.])(f1_locked_confirm|f1|2025h2|dev_2025h2|e2026|2026_test|sealed71|lockbox|mc_blindtest|mc-blindtest)(?:$|[/_\-.])",
    re.IGNORECASE,
)


def _assert_not_forbidden(val: Any, ctx: str) -> None:
    if FORBIDDEN_RE.search(str(val)):
        raise ValueError(f"HARD BLOCK [{ctx}]: Forbidden split/benchmark reference `{val}`!")


def _file_sha256(p: Optional[Path]) -> Optional[str]:
    if p is None or not Path(p).is_file():
        return None
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False) as tf:
        tmp = Path(tf.name)
        tf.write(text)
        tf.flush()
        os.fsync(tf.fileno())
    os.replace(tmp, path)
    return _file_sha256(path) or ""


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp.npz", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        np.savez_compressed(tmp, **arrays)
        with tmp.open("rb") as rf:
            os.fsync(rf.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return _file_sha256(path) or ""


@contextlib.contextmanager
def _fast_host_init():
    ot, op = _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_
    _tri_layers.trunc_normal_init_ = lambda *a, **kw: None
    _prims.trunc_normal_init_ = lambda *a, **kw: None
    try:
        yield
    finally:
        _tri_layers.trunc_normal_init_, _prims.trunc_normal_init_ = ot, op


class MultiDirRNet2CacheProvider(RNet2CacheProvider):
    """Merged read-only RibonanzaNet2 cache reader across verified cache dirs (`nodeA` on f0; `nodeA+f2` on f2)."""

    def __init__(self, cache_dirs: Sequence[Path], max_ram_items: int = 4096):
        valid_dirs = [Path(d) for d in cache_dirs if Path(d).is_dir()]
        if not valid_dirs:
            raise FileNotFoundError(f"No valid RibonanzaNet2 cache directories found in {cache_dirs}")
        super().__init__(valid_dirs[0], max_ram_items=max_ram_items)
        self.all_cache_dirs: List[Path] = []
        self.all_chains_dirs: List[Path] = []
        self.manifest_shas: Dict[str, str] = {}
        for d in valid_dirs:
            man_p = d / "rnet2_cache_manifest.json"
            if not man_p.is_file():
                raise FileNotFoundError(f"Missing RibonanzaNet2 cache manifest: {man_p}")
            man = json.loads(man_p.read_text(encoding="utf-8"))
            if man.get("cache_version") != "RNET2_PER_CHAIN_W0_46_L1024_FP16_V1":
                raise ValueError(f"Refusing wrong cache version in {d}: {man.get('cache_version')}")
            if man.get("weights_sha256") != "06b5b78b2fef3932ec459d32839b3aeef22c7e384373fbddc2ec608b296d6128":
                raise ValueError(f"Refusing wrong RNet2 weights SHA in {d}")
            if int(man["l_max"]) != self.l_max:
                raise ValueError(f"Mismatched l_max in {d}")
            self.all_cache_dirs.append(d)
            self.all_chains_dirs.append(d / "chains")
            self.manifest_shas[str(d.resolve())] = _file_sha256(man_p) or ""

    def _load_chain(self, seq_sha: str, expected_len: int) -> Tuple[np.ndarray, np.ndarray]:
        hit = self._ram_cache.get(seq_sha)
        if hit is not None:
            return hit
        found_p: Optional[Path] = None
        for cdir in self.all_chains_dirs:
            cand = cdir / f"{seq_sha}.npz"
            if cand.is_file():
                found_p = cand
                break
        if found_p is None:
            raise FileNotFoundError(
                f"Missing expected RibonanzaNet2 cache file for L={expected_len} <= {self.l_max} "
                f"across {self.all_chains_dirs}: {seq_sha}.npz"
            )
        with np.load(found_p, allow_pickle=False) as d:
            s = np.array(d["s_rnet"], dtype=np.float16, copy=True)
            z = np.array(d["z_rnet"], dtype=np.float16, copy=True)
            sl = int(d["seq_len"])
        if sl != expected_len or s.shape != (expected_len, 384) or z.shape != (expected_len, expected_len, 128):
            raise ValueError(f"Corrupt cache shape in {found_p}: len={sl} vs {expected_len}, s={s.shape}, z={z.shape}")
        if not (bool(np.isfinite(s).all()) and bool(np.isfinite(z).all())):
            raise ValueError(f"Non-finite values in cache file {found_p}")
        if len(self._ram_cache) < self.max_ram_items:
            self._ram_cache[seq_sha] = (s, z)
        return s, z


def _o3p_stats(pred: np.ndarray, pairs: np.ndarray) -> Dict[str, Any]:
    n = int(len(pairs))
    if n == 0:
        return {"n_bonds": 0, "n_bad": 0, "bad_frac": None}
    d = np.linalg.norm(pred[pairs[:, 0]] - pred[pairs[:, 1]], axis=1)
    bad = int(((d < 1.45) | (d > 1.78)).sum())
    return {"n_bonds": n, "n_bad": bad, "bad_frac": float(bad / n)}


def _resolve_rnet2_dirs(args: argparse.Namespace) -> List[Path]:
    sc = SPLIT_CONTRACTS[args.split]
    if not args.rnet2_cache_dir:
        dirs = [Path(d) for d in sc["default_rnet2_dirs"]]
    else:
        dirs = []
        for raw in args.rnet2_cache_dir:
            for tok in str(raw).split(","):
                tok = tok.strip()
                if tok:
                    dirs.append(Path(tok))
    if args.split == "f0":
        for d in dirs:
            s = str(d).lower()
            if "rnet2_cache_w0_46_f2" in s or "/f2" in s or "_f2" in s:
                raise ValueError(
                    f"HARD BLOCK [split=f0]: Refusing to mount f2 RibonanzaNet2 cache `{d}` during f0 evaluation!"
                )
    return dirs


def _resolve_arm_spec(
    args: argparse.Namespace,
    *,
    panel_info: Dict[str, Any],
    ban_sha: str,
    load_weights: bool,
) -> Dict[str, Any]:
    """Compute trusted arm configuration, checkpoint SHA, prior SHAs, and canonical `run_config_sha256`."""
    ckpt_p = Path(args.ckpt) if args.ckpt is not None else None
    ckpt_sha = _file_sha256(ckpt_p) if ckpt_p is not None else None
    ck: Optional[Dict[str, Any]] = None
    if ckpt_p is not None:
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")
        ck_raw = torch.load(ckpt_p, map_location="cpu", weights_only=True, mmap=True)
        ccfg = ck_raw["contract"]["config"]
        use_rfm = bool(ccfg["use_rfm"])
        use_rnet2 = bool(ccfg["use_rnet2"])
        ckpt_step = int(ck_raw["step"])
        arm_label = str(ccfg.get("arm", "trained_ckpt"))
        if load_weights:
            ck = ck_raw
    else:
        use_rfm = bool(args.force_use_rfm)
        use_rnet2 = bool(args.force_use_rnet2)
        ckpt_step = 0
        arm_label = "raw_host" if (not use_rfm and not use_rnet2) else "step0_diag"

    allowed_steps = (0, 1050) if not bool(args.allow_diag_step) else (0, 250, 500, 750, 1050)
    if ckpt_step not in allowed_steps:
        raise ValueError(
            f"HARD BLOCK [ckpt_step]: step={ckpt_step} not in allowed steps {allowed_steps}. "
            f"Formal evaluation allows only (0, 1050); pass --allow_diag_step only for diagnostic checks!"
        )

    asm_json = Path(args.rfm_v3_asm_json) if args.rfm_v3_asm_json is not None else (
        DEFAULT_RFM_V3_ASM_JSON if DEFAULT_RFM_V3_ASM_JSON.is_file() else None
    )
    rfm_manifest_sha = _file_sha256(args.rfm_v3_manifest) if use_rfm else None
    routes_sha = _file_sha256(args.routes_tsv) if use_rfm else None
    asm_sha = _file_sha256(asm_json) if (use_rfm and asm_json is not None) else None

    rnet2_dirs = _resolve_rnet2_dirs(args) if use_rnet2 else []
    rnet2_manifest_shas = {
        str(d.resolve()): (_file_sha256(d / "rnet2_cache_manifest.json") or "")
        for d in rnet2_dirs
    }
    if use_rnet2:
        for d, msha in rnet2_manifest_shas.items():
            if not msha:
                raise FileNotFoundError(f"Missing rnet2_cache_manifest.json under {d}")

    payload = {
        "eval_version": EVAL_VERSION,
        "split_key": args.split,
        "manifest_sha256": panel_info["manifest_sha256"],
        "host_sha256": EXPECTED_HOST_SHA,
        "ban_1692_sha256": ban_sha,
        "ckpt_sha256": ckpt_sha or f"RAW_HOST_ONLY:{EXPECTED_HOST_SHA}",
        "ckpt_step": int(ckpt_step),
        "use_rfm": bool(use_rfm),
        "use_rnet2": bool(use_rnet2),
        "rfm_v3_manifest_sha256": rfm_manifest_sha,
        "routes_tsv_sha256": routes_sha,
        "rfm_v3_asm_json_sha256": asm_sha,
        "rnet2_cache_manifest_shas": rnet2_manifest_shas,
        "n_cycle": int(args.n_cycle),
        "n_sample": int(args.n_sample),
        "n_step": int(args.n_step),
        "seed_prefix": panel_info["seed_prefix"],
        "row_chunk_prepare_cache": int(args.row_chunk_prepare_cache),
        "fp32_deterministic": True,
        "tf32": False,
        "math_sdpa_only": True,
        "layernorm_type": "torch",
    }
    run_cfg_sha = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "arm_label": arm_label,
        "ckpt_path": str(ckpt_p) if ckpt_p is not None else None,
        "ckpt_sha256": ckpt_sha or f"RAW_HOST_ONLY:{EXPECTED_HOST_SHA}",
        "ckpt_step": int(ckpt_step),
        "allowed_steps": allowed_steps,
        "ck": ck,
        "use_rfm": use_rfm,
        "use_rnet2": use_rnet2,
        "asm_json": asm_json,
        "rnet2_dirs": rnet2_dirs,
        "run_config_payload": payload,
        "run_config_sha256": run_cfg_sha,
    }


def _load_locked_panel(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    sc = SPLIT_CONTRACTS[args.split]
    panel_p = Path(args.panel) if args.panel is not None else Path(sc["panel"])
    _assert_not_forbidden(panel_p, "panel")
    manifest_sha = _file_sha256(panel_p)
    if manifest_sha != sc["manifest_sha256"]:
        raise ValueError(
            f"Manifest SHA mismatch for split={args.split}: got {manifest_sha} != expected {sc['manifest_sha256']}"
        )
    rows = [json.loads(l) for l in panel_p.open("r", encoding="utf-8") if l.strip()]
    comps = set()
    seen_pdbs = set()
    for r in rows:
        pdb = str(r["pdb_id"]).lower()
        if pdb in seen_pdbs:
            raise ValueError(f"Duplicate pdb_id in locked manifest: {pdb}")
        seen_pdbs.add(pdb)
        rd = str(r.get("release_date", ""))
        if not (rd <= GLOBAL_CUTOFF_DATE and rd < "2026-01-01"):
            raise ValueError(f"Cutoff/E=2026 violation on {pdb}: {rd}")
        comps.add(str(r["inner_val_v3_comp_id"]))
    if len(rows) != sc["expected_n"] or len(comps) != sc["expected_comps"]:
        raise ValueError(
            f"Split {args.split} contract violation: n={len(rows)}/{sc['expected_n']}, comps={len(comps)}/{sc['expected_comps']}"
        )

    selected = list(rows)
    if getattr(args, "pdbs", ""):
        wanted = {x.strip().lower() for x in str(args.pdbs).split(",") if x.strip()}
        selected = [r for r in selected if str(r["pdb_id"]).lower() in wanted]
        missing = sorted(wanted - {str(r["pdb_id"]).lower() for r in selected})
        if missing:
            raise ValueError(f"Requested --pdbs not found in {args.split}: {missing}")
    if int(getattr(args, "max_tokens", 0)) > 0:
        selected = [r for r in selected if int(r["n_tokens"]) <= int(args.max_tokens)]

    panel_info = {
        "split_key": args.split,
        "split_name": sc["split_name"],
        "panel_path": str(panel_p),
        "manifest_sha256": manifest_sha,
        "seed_prefix": sc["seed_prefix"],
        "n_full_panel": len(rows),
        "n_selected": len(selected),
    }
    return selected, panel_info


def _order_panel(panel: List[Dict[str, Any]], targets_first_csv: str = "") -> List[Dict[str, Any]]:
    """Order panel descending by `n_tokens` (then `pdb_id`), placing `--targets-first` PDBs at the very front."""
    tf_list = [x.strip().lower() for x in str(targets_first_csv or "").split(",") if x.strip()]
    tf_rank = {p: i for i, p in enumerate(tf_list)}
    panel_pdbs = {str(r["pdb_id"]).lower() for r in panel}
    missing = [p for p in tf_list if p not in panel_pdbs]
    if missing:
        raise ValueError(f"--targets-first PDBs not in selected panel: {missing}")
    return sorted(
        panel,
        key=lambda r: (
            0 if str(r["pdb_id"]).lower() in tf_rank else 1,
            tf_rank.get(str(r["pdb_id"]).lower(), 0),
            -int(r["n_tokens"]),
            str(r["pdb_id"]).lower(),
        ),
    )


def _build_featurizer(args: argparse.Namespace, arm: Dict[str, Any], ban_list: List[str]) -> T001BioassemblyFeaturizer:
    rfm_provider = (
        RFMv3PriorProvider(
            mode="eval_train_full",
            oof_manifest_json=args.rfm_v3_manifest,
            routes_tsv=args.routes_tsv,
            verified_asm_json=arm["asm_json"],
        )
        if arm["use_rfm"]
        else None
    )
    return T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=ban_list,
        rna_msa_index_json=None,
        rna_msa_raw_dir=None,
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=False,
        rna_msa_drop_prob=1.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
        global_cutoff_date=GLOBAL_CUTOFF_DATE,
    )


def _build_fresh_sample_and_expected(
    featurizer: T001BioassemblyFeaturizer,
    rec: Dict[str, Any],
    *,
    panel_info: Dict[str, Any],
    arm: Dict[str, Any],
    ban_set: set,
    ban_sha: str,
    n_cycle: int,
    n_sample: int,
    n_step: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, str]], MSADrawTape, DiffusionTape, Dict[str, Any]]:
    """Build deterministic features, tapes, fresh template audit, and trusted `expected` identity dict."""
    pdb = str(rec["pdb_id"]).lower()
    bio = featurizer.load_bioassembly(Path(rec["bioassembly_pkl"]))
    samp = featurizer.build_sample(
        bio,
        domain=rec["domain"],
        slot_seed_tag=f"eval_v3|{pdb}",
        crop_size=10000,
        full_max_tokens=10000,
        training=False,
        rnp_interface_safe_crop=False,
        force_rna_msa=False,
        include_gt_labels=False,
    )
    flat_tpls = g315.flat_templates(
        featurizer.template_featurizer._last_strict_audit,
        pdb=pdb,
        banned=ban_set,
        release=str(rec["release_date"]),
    )
    ifd_raw = dict(samp["input_feature_dict"])
    ifd_raw.pop("bond_mask", None)
    n_atoms = int(len(ifd_raw["ref_pos"]))

    msa_key = f"{panel_info['seed_prefix']}|{pdb}|RNA_MSA_OFF"
    diff_key = f"{panel_info['seed_prefix']}|{pdb}"
    msa_tape = MSADrawTape(len(ifd_raw["msa"]), int(n_cycle), msa_key, MSA_TEST_CUTOFF, MSA_TEST_LOWERB)
    diff_tape = DiffusionTape(int(n_sample), n_atoms, int(n_step), diff_key)

    expected_identity = {
        "eval_version": EVAL_VERSION,
        "split": panel_info["split_name"],
        "pdb_id": pdb,
        "run_config_sha256": arm["run_config_sha256"],
        "ckpt_sha256": arm["ckpt_sha256"],
        "host_sha256": EXPECTED_HOST_SHA,
        "ban_1692_sha256": ban_sha,
        "manifest_sha256": panel_info["manifest_sha256"],
        "input_sha256": str(samp["input_sha256"]),
        "msa_tape_sha256": str(getattr(msa_tape, "tape_sha256", getattr(msa_tape, "sha256", ""))),
        "diff_tape_sha256": str(getattr(diff_tape, "tape_sha256", getattr(diff_tape, "sha256", ""))),
        "ckpt_step": int(arm["ckpt_step"]),
        "n_sample": int(n_sample),
    }
    return bio, samp, flat_tpls, msa_tape, diff_tape, expected_identity


def stage_infer(args: argparse.Namespace) -> None:
    _assert_not_forbidden(args.out_dir, "out_dir")
    _assert_not_forbidden(args.tag, "tag")
    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    device = torch.device(args.device)
    pred_dir = args.out_dir / "predictions" / args.tag
    pred_dir.mkdir(parents=True, exist_ok=True)

    panel, panel_info = _load_locked_panel(args)
    panel_sorted = _order_panel(panel, args.targets_first)
    my_panel = [r for i, r in enumerate(panel_sorted) if i % int(args.num_shards) == int(args.shard_idx)]

    ban_list, ban_sha = pworker.load_ban_1692()
    assert ban_sha == EXPECTED_BAN1692_SHA
    ban_set = set(ban_list)

    arm = _resolve_arm_spec(args, panel_info=panel_info, ban_sha=ban_sha, load_weights=True)
    featurizer = _build_featurizer(args, arm, ban_list)
    rnet2_provider = MultiDirRNet2CacheProvider(arm["rnet2_dirs"]) if arm["use_rnet2"] else None

    with _fast_host_init():
        host, cfg, host_sha = load_frozen_protenix_host(
            "protenix_base_20250630_v1.0.0", device, n_cycle=args.n_cycle, n_sample=args.n_sample, n_step=args.n_step
        )
    assert host_sha == EXPECTED_HOST_SHA
    mc = host.msa_module.msa_configs
    assert int(mc.get("test_cutoff", 16384)) == MSA_TEST_CUTOFF and int(mc.get("test_lowerb", 1)) == MSA_TEST_LOWERB
    cfg.use_msa = True
    cfg.use_rna_msa = False
    cfg.use_template = True

    model = UnifiedRNAProV3Model(host, use_rfm_branch=arm["use_rfm"], use_rnet2_branch=arm["use_rnet2"], prediff_blocks=2)
    if arm["ck"] is not None:
        if arm["ck"]["frozen_sha256"] != model.frozen_sha256:
            raise ValueError("Frozen host SHA mismatch!")
        model.load_trainable_state_dict(arm["ck"]["ema"])
    model.set_eval_mode()

    schedule = host.inference_noise_scheduler(N_step=args.n_step, device=device, dtype=torch.float32)

    if int(args.shard_idx) == 0:
        _atomic_write_json(
            args.out_dir / f"run_summary_{args.tag}.json",
            {
                "eval_version": EVAL_VERSION,
                "tag": args.tag,
                "arm_label": arm["arm_label"],
                "run_config_sha256": arm["run_config_sha256"],
                "run_config": arm["run_config_payload"],
                "ckpt_path": arm["ckpt_path"],
                "diagnostic_step_mode": bool(args.allow_diag_step),
                "targets_first": args.targets_first,
                "panel_info": panel_info,
                "pred_dir": str(pred_dir.resolve()),
            },
        )

    with torch.no_grad():
        for idx, rec in enumerate(my_panel, 1):
            pdb = str(rec["pdb_id"]).lower()
            meta_p = pred_dir / f"{pdb}.meta.json"
            npz_p = pred_dir / f"{pdb}.npz"

            t0 = time.perf_counter()
            bio, samp, flat_tpls, msa_tape, diff_tape, expected_identity = _build_fresh_sample_and_expected(
                featurizer,
                rec,
                panel_info=panel_info,
                arm=arm,
                ban_set=ban_set,
                ban_sha=ban_sha,
                n_cycle=args.n_cycle,
                n_sample=args.n_sample,
                n_step=args.n_step,
            )
            ifd_raw = dict(samp["input_feature_dict"])
            ifd_raw.pop("bond_mask", None)
            L = int(len(ifd_raw["token_index"]))
            n_atoms = int(len(ifd_raw["ref_pos"]))

            # FULL 8-WAY STRICT INTEGRITY RESUME CHECK (Codex #2 §315 + §317 `bank317.check`)
            if meta_p.is_file() and npz_p.is_file():
                try:
                    existing_meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    g315.verify_bank_strict(
                        existing_meta,
                        pred_dir,
                        expected_identity,
                        n_atoms,
                        ban_set,
                        str(rec["release_date"]),
                        fresh_templates=flat_tpls,
                        allowed_ckpt_steps=arm["allowed_steps"],
                    )
                    print(f"[EVAL-V3 {args.tag} s{args.shard_idx}] ({idx:2d}/{len(my_panel)}) {pdb} VERIFIED-SKIP", flush=True)
                    continue
                except Exception as exc:
                    print(
                        f"[EVAL-V3 {args.tag} s{args.shard_idx}] ({idx:2d}/{len(my_panel)}) {pdb} "
                        f"RESUME REJECTED ({exc}); recomputing from scratch!",
                        flush=True,
                    )

            rnet2_cpu = None
            rnet2_used = False
            if rnet2_provider is not None:
                rc_cpu = rnet2_provider.build_rnet2_cond(
                    bio,
                    domain=rec["domain"],
                    slot_seed_tag=f"eval_v3|{pdb}",
                    crop_size=10000,
                    full_max_tokens=10000,
                    training=False,
                    rnp_interface_safe_crop=False,
                    rnet2_drop_prob=0.0,
                )
                rnet2_used = bool(rc_cpu["has_rnet2"])
                rnet2_cpu = rc_cpu

            rna_tok_cpu = extract_rna_token_mask(ifd_raw, L)
            chain_cpu = ifd_raw["asym_id"]
            chunk_sz = 4 if L > 2000 else (32 if L > 1000 else (128 if L > 640 else None))

            cond_cpu = {
                "rfm_pair": samp["cond_2d"]["rfm_pair"],
                "rfm_valid": samp["cond_2d"]["rfm_valid"],
                "rna_2d_available": bool(samp["cond_2d"]["rna_2d_available"]),
            }

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)

            with torch.autocast(device_type="cuda", enabled=False):
                s_in, s_star, z_diff, ifd, ctx, relp_store = forward_trunk_long_safe(
                    model,
                    ifd_raw,
                    rna_tok_cpu,
                    chain_cpu,
                    has_protein_context=bool(samp["orig_has_protein"]),
                    cond_cpu=cond_cpu,
                    rnet2_cpu=rnet2_cpu,
                    device=device,
                    n_cycle=args.n_cycle,
                    msa_tape=msa_tape,
                    chunk_size=chunk_sz,
                    verbose=True,
                )
                s_max = assert_finite_chunked(s_star, f"{pdb}:s_star")
                z_max = assert_finite_chunked(z_diff, f"{pdb}:z_diff")

                # Single-owner handoff (Codex #2 offload317.patch): releases 8.0313 GiB z_diff during L=4104 diffusion!
                z_diff_owner = [z_diff]
                del z_diff
                xyz_np, _, summaries = run_diffusion_and_confidence_long_safe(
                    host=host,
                    cfg=cfg,
                    ifd=ifd,
                    relp_store=relp_store,
                    s_inputs=s_in,
                    s_star=s_star,
                    z_diff_owner=z_diff_owner,
                    schedule=schedule,
                    diff_tape=diff_tape,
                    n_sample=args.n_sample,
                    n_cycle=args.n_cycle,
                    chunk_size=chunk_sz,
                    sample_diffusion_fn=sample_diffusion_taped,
                    row_chunk_prepare_cache=int(args.row_chunk_prepare_cache),
                )

            peak_vram_gib = (
                round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**3), 3)
                if torch.cuda.is_available()
                else 0.0
            )

            # HARD NATIVE SCORE GATE BEFORE ARGMAX OR SAVING (5 strictly finite native cols, zero NaN placeholders!)
            assert xyz_np.dtype == np.float32 and xyz_np.shape == (int(args.n_sample), n_atoms, 3)
            assert np.isfinite(xyz_np).all(), f"Non-finite coords on {pdb}"
            nat = g315.extract_native_details(summaries, int(args.n_sample), require_all_5=True)
            rscores = nat["ranking_scores"]
            top1_idx = int(nat["top1_idx"])

            npz_sha = _atomic_save_npz(
                npz_p,
                pred_coords=xyz_np.astype(np.float32, copy=False),
                ranking_scores=np.asarray(rscores, dtype=np.float64),
                ptm=np.asarray(nat["ptm"], dtype=np.float64),
                iptm=np.asarray(nat["iptm"], dtype=np.float64),
                gpde=np.asarray(nat["gpde"], dtype=np.float64),
                plddt_mean_0_100=np.asarray(nat["plddt_mean_0_100"], dtype=np.float64),
            )
            dt_s = round(time.perf_counter() - t0, 1)
            meta_obj = {
                **expected_identity,
                "arm_label": arm["arm_label"],
                "diagnostic_step_mode": bool(args.allow_diag_step),
                "row_chunk_prepare_cache": int(args.row_chunk_prepare_cache),
                "protenix_file": str(protenix.__file__),
                "domain": str(rec["domain"]).upper(),
                "release_date": str(rec["release_date"]),
                "comp_id": str(rec.get("inner_val_v3_comp_id", "")),
                "n_tokens": int(L),
                "n_atoms": int(n_atoms),
                "prior_source": str(samp["cond_2d"].get("prior_source", "none")),
                "rfm_used": bool(ctx.get("has_2d", False)),
                "rnet2_used": bool(rnet2_used),
                "protein_gate_g": round(float(ctx["g"].item()), 6) if torch.is_tensor(ctx.get("g")) else float(ctx.get("g", 1.0)),
                "selected_templates": flat_tpls,
                "tpl_selected": flat_tpls,
                "n_tpl_selected": len(flat_tpls),
                "tpl_count": len(flat_tpls),
                "ranking_scores": rscores,
                "ptm": nat["ptm"],
                "iptm": nat["iptm"],
                "gpde": nat["gpde"],
                "plddt_mean_0_100": nat["plddt_mean_0_100"],
                "disorder": nat["disorder"],
                "has_clash": nat["has_clash"],
                "top1_idx": top1_idx,
                "stage_finiteness_summary": {
                    "s_trunk_absmax": round(float(s_max), 4),
                    "z_diff_absmax": round(float(z_max), 4),
                    "xyz_absmax": round(float(np.abs(xyz_np).max()), 4),
                    "peak_vram_gib": peak_vram_gib,
                    "all_draws_finite": True,
                },
                "pred_npz": str(npz_p.resolve()),
                "pred_npz_sha256": npz_sha,
                "seconds": dt_s,
            }
            # Self-verify written bank with full 8-way `verify_bank_strict` BEFORE atomic meta commit!
            g315.verify_bank_strict(
                meta_obj,
                pred_dir,
                expected_identity,
                n_atoms,
                ban_set,
                str(rec["release_date"]),
                fresh_templates=flat_tpls,
                allowed_ckpt_steps=arm["allowed_steps"],
            )
            _atomic_write_json(meta_p, meta_obj)
            print(
                f"[EVAL-V3 {args.tag} s{args.shard_idx}] ({idx:2d}/{len(my_panel)}) {pdb} "
                f"[{rec['domain']:5s} L={L:4d} S={args.n_sample}] rfm={int(meta_obj['rfm_used'])} "
                f"rnet={int(rnet2_used)} g={meta_obj['protein_gate_g']:.4f} tpl={len(flat_tpls)} "
                f"rk={rscores[top1_idx]:.4f} vram={peak_vram_gib:.2f}GiB ({dt_s:.1f}s)",
                flush=True,
            )
            del ifd, s_in, s_star, z_diff_owner, relp_store
            torch.cuda.empty_cache()


def stage_score(args: argparse.Namespace) -> None:
    _assert_not_forbidden(args.out_dir, "out_dir")
    _assert_not_forbidden(args.tag, "tag")
    if args.split == "f2" and not bool(args.authorize_f2_score):
        raise ValueError("HARD BLOCK [split=f2]: Scoring f2 requires explicit --authorize_f2_score after champion freeze!")

    pred_dir = args.out_dir / "predictions" / args.tag
    panel, panel_info = _load_locked_panel(args)
    ban_list, ban_sha = pworker.load_ban_1692()
    assert ban_sha == EXPECTED_BAN1692_SHA
    ban_set = set(ban_list)

    # Rebuild trusted arm config & featurizer independently of candidate meta (Codex #2 bank317.py!)
    arm = _resolve_arm_spec(args, panel_info=panel_info, ban_sha=ban_sha, load_weights=False)
    featurizer = _build_featurizer(args, arm, ban_list)

    from p2_assembly_dataset import Featurizer, Phase2BioassemblyFeaturizer

    scored_recs: List[Dict[str, Any]] = []
    for pr in panel:
        pdb = str(pr["pdb_id"]).lower()
        dom = str(pr["domain"]).upper()
        meta_p = pred_dir / f"{pdb}.meta.json"
        if not meta_p.is_file():
            raise FileNotFoundError(f"Missing prediction meta for {pdb}: {meta_p}")
        rec = json.loads(meta_p.read_text(encoding="utf-8"))

        # Compute fresh independent expected identity, n_atoms, and templates (ZERO trust in candidate meta!)
        _, samp, flat_tpls, _, _, expected_identity = _build_fresh_sample_and_expected(
            featurizer,
            pr,
            panel_info=panel_info,
            arm=arm,
            ban_set=ban_set,
            ban_sha=ban_sha,
            n_cycle=args.n_cycle,
            n_sample=args.n_sample,
            n_step=args.n_step,
        )
        n_atoms = int(len(samp["input_feature_dict"]["ref_pos"]))

        # FULL 8-WAY PRE-SCORING BANK VERIFICATION against trusted `pred_dir`!
        win_idx = g315.verify_bank_strict(
            rec,
            pred_dir,
            expected_identity,
            n_atoms,
            ban_set,
            str(pr["release_date"]),
            fresh_templates=flat_tpls,
            allowed_ckpt_steps=arm["allowed_steps"],
        )

        # Always read from trusted `pred_dir / f"{pdb}.npz"` (verified equal to meta["pred_npz"] above!)
        npz_p = pred_dir / f"{pdb}.npz"
        with np.load(npz_p, allow_pickle=False) as z:
            xyz_np = z["pred_coords"].astype(np.float32)
            rscores = z["ranking_scores"].astype(np.float64).tolist()

        bio = Phase2BioassemblyFeaturizer.load_bioassembly(Path(pr["bioassembly_pkl"]))
        ta, aa = bio["token_array"], bio["atom_array"]
        feat = Featurizer(cropped_token_array=ta, cropped_atom_array=aa, ref_pos_augment=False, lig_atom_rename=False)
        ifd_gt = feat.get_all_input_features()
        labels = feat.get_labels()
        o3p_info = extract_o3p_covalent_and_legacy(ta, aa, training=False)

        def _np(x):
            return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)

        gt_c_np = _np(labels["coordinate"]).astype(np.float32)
        gt_m_np = _np(labels["coordinate_mask"]).astype(np.float32) > 0.5
        is_rna_np = _np(ifd_gt["is_rna"]).astype(bool)
        is_prot_np = _np(ifd_gt["is_protein"]).astype(bool)
        is_nuc_np = is_rna_np | _np(ifd_gt["is_dna"]).astype(bool)
        a2t_np = _np(ifd_gt["atom_to_token_idx"]).astype(np.int64)
        ch_np = _np(ifd_gt["asym_id"]).astype(np.int64)[a2t_np]
        leg_o3p = o3p_info["legacy_o3p_pairs"].numpy()
        cov_o3p = o3p_info["covalent_o3p_pairs"].numpy()
        c1_idx = np.asarray(o3p_info["atom_indices"]["C1p"], dtype=np.int64)
        c1_valid = c1_idx[(c1_idx >= 0) & gt_m_np[np.maximum(c1_idx, 0)]]

        has_resolved_prot = bool((is_prot_np & gt_m_np).any())
        required_draw_keys = ["ranking_score", "native_ranking_score", "rna_lddt", "complex_lddt", "clash_lt2_per_atom"]
        if has_resolved_prot:
            required_draw_keys.append("prot_lddt")

        n_samp = int(args.n_sample)
        sample_metrics = []
        for s_i in range(n_samp):
            dm = _compute_lddt_domains(xyz_np[s_i], gt_c_np, gt_m_np, is_rna_np, is_prot_np, is_nuc_np)
            gm = _clash_and_o3p(xyz_np[s_i], gt_m_np, a2t_np, ch_np, leg_o3p)
            ol = _o3p_stats(xyz_np[s_i], leg_o3p)
            oc = _o3p_stats(xyz_np[s_i], cov_o3p)
            rmsd = _kabsch_rmsd(xyz_np[s_i][c1_valid], gt_c_np[c1_valid]) if len(c1_valid) >= 3 else None
            c1_lddt = compute_c1_lddt(xyz_np[s_i][c1_valid], gt_c_np[c1_valid]) if len(c1_valid) >= 3 else None
            rna_tm = compute_rna_tm_score(xyz_np[s_i][c1_valid], gt_c_np[c1_valid]) if len(c1_valid) >= 3 else None
            rg_rat = compute_rg_ratio(xyz_np[s_i][c1_valid], gt_c_np[c1_valid]) if len(c1_valid) >= 3 else None
            sample_metrics.append({
                "draw_id": s_i,
                "ranking_score": float(rscores[s_i]),
                "native_ranking_score": float(rscores[s_i]),
                "rna_c1_rmsd": rmsd,
                "c1_lddt": c1_lddt,
                "rna_tm_score": rna_tm,
                "rg_ratio": rg_rat,
                **dm,
                "clash_lt2_per_atom": gm["clash_lt2_per_atom"],
                "clash_gt_0005": bool(gm["clash_lt2_per_atom"] > 0.005),
                "o3p_legacy_bad_frac": ol["bad_frac"],
                "o3p_legacy_n_bad": ol["n_bad"],
                "o3p_legacy_n_bonds": ol["n_bonds"],
                "o3p_covalent_bad_frac": oc["bad_frac"],
                "o3p_covalent_n_bad": oc["n_bad"],
                "o3p_covalent_n_bonds": oc["n_bonds"],
            })

        g315.check_draws(sample_metrics, n_samp, required_draw_keys)

        top1 = sample_metrics[win_idx]
        mkeys = ("complex_lddt", "rna_lddt", "prot_lddt", "iface_lddt", "c1_lddt", "rna_tm_score", "rna_c1_rmsd", "clash_lt2_per_atom", "o3p_covalent_bad_frac", "rg_ratio")
        mean_s = {
            k: (float(np.mean([x[k] for x in sample_metrics if x[k] is not None]))
                if any(x[k] is not None for x in sample_metrics) else None)
            for k in mkeys
        }
        scored_recs.append({
            **rec,
            "domain": dom,
            "has_resolved_prot": has_resolved_prot,
            "top1_idx": win_idx,
            "top1": top1,
            "mean5": mean_s,
            "samples": sample_metrics,
        })

    # Verify exact multiplicity & draw count on produced records before committing!
    g315.exact_raw_rows(scored_recs, [str(r["pdb_id"]).lower() for r in panel], int(args.n_sample))

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        mkeys = ("complex_lddt", "rna_lddt", "prot_lddt", "iface_lddt", "c1_lddt", "rna_tm_score", "rna_c1_rmsd", "clash_lt2_per_atom", "o3p_covalent_bad_frac", "rg_ratio")
        out: Dict[str, Any] = {"n": len(sub)}
        for kind in ("top1", "mean5"):
            out[kind] = {
                m: (round(float(np.mean([float(r[kind][m]) for r in sub if r[kind][m] is not None])), 5)
                    if any(r[kind][m] is not None for r in sub) else None)
                for m in mkeys
            }
        out["top1"]["clash_gt_0005_frac"] = round(float(np.mean([float(r["top1"]["clash_gt_0005"]) for r in sub])), 5)
        out["all_draws_clash_gt_0005_frac"] = round(float(np.mean([float(s["clash_gt_0005"]) for r in sub for s in r["samples"]])), 5)
        od = {}
        for m in mkeys:
            bests = []
            for r in sub:
                vs = [float(s[m]) for s in r["samples"] if s[m] is not None]
                if vs:
                    if m == "rg_ratio":
                        bests.append(min(vs, key=lambda x: abs(x - 1.0)))
                    else:
                        bests.append(min(vs) if ("rmsd" in m or "clash" in m or "o3p" in m) else max(vs))
            od[m] = round(float(np.mean(bests)), 5) if bests else None
        out["oracle"] = od
        t1_bad = sum(int(r["top1"]["o3p_covalent_n_bad"]) for r in sub)
        t1_tot = sum(int(r["top1"]["o3p_covalent_n_bonds"]) for r in sub)
        out["o3p_covalent_micro_top1"] = {"bad": t1_bad, "total": t1_tot, "frac": round(t1_bad / t1_tot, 6) if t1_tot else None}
        return out

    summary = {
        "eval_version": EVAL_VERSION,
        "split": panel_info["split_name"],
        "manifest_sha256": panel_info["manifest_sha256"],
        "ban_1692_sha256": ban_sha,
        "run_config_sha256": arm["run_config_sha256"],
        "ckpt_sha256": arm["ckpt_sha256"],
        "ckpt_step": int(arm["ckpt_step"]),
        "host_sha256": EXPECTED_HOST_SHA,
        "arm_label": arm["arm_label"],
        "pred_dir": str(pred_dir.resolve()),
        "tag": args.tag,
        "n_sample": int(args.n_sample),
        "n_total": len(scored_recs),
        "ALL": _agg(scored_recs),
        "RNA": _agg([r for r in scored_recs if r["domain"] == "RNA"]),
        "RNP": _agg([r for r in scored_recs if r["domain"] == "RNP"]),
        "MIXED": _agg([r for r in scored_recs if r["domain"] == "MIXED"]),
    }
    out_p = args.out_dir / f"{args.tag}_eval.json"
    out_sha = _atomic_write_json(out_p, {"summary": summary, "records": scored_recs})
    print(f"[SCORE-V3 {args.tag} split={args.split}] SAVED -> {out_p} (sha256={out_sha[:16]}..., n={len(scored_recs)})", flush=True)
    if args.split == "f0" or args.print_summary:
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


def parse_and_validate_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", "--mode", dest="stage", choices=["infer", "score", "both"], default=None,
                    help="Defaults to `both` on f0, strictly `infer` (label-free) on f2!")
    ap.add_argument("--split", choices=["f0", "f2"], default="f0")
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--panel", type=Path, default=None, help="Defaults to locked f0 or f2 manifest.")
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--rfm_v3_manifest", type=Path, default=DEFAULT_OOF_MANIFEST)
    ap.add_argument("--routes_tsv", type=Path, default=DEFAULT_ROUTES_TSV)
    ap.add_argument("--rfm_v3_asm_json", type=Path, default=None)
    ap.add_argument("--rnet2_cache_dir", action="append", default=[],
                    help="Repeatable/comma-separated RNet2 cache dirs (f0 strictly locks to nodeA only; f2 mounts nodeA+f2).")
    ap.add_argument("--n_cycle", type=int, default=10)
    ap.add_argument("--n_sample", type=int, default=0, help="Locked: 5 on f0, 10 on f2 (cross-split swap rejected!).")
    ap.add_argument("--n_step", type=int, default=200)
    ap.add_argument("--row_chunk_prepare_cache", type=int, default=DEFAULT_ROW_CHUNK_PREPARE_CACHE)
    ap.add_argument("--max_tokens", type=int, default=0)
    ap.add_argument("--pdbs", type=str, default="", help="Optional comma-separated PDB subset for diagnostics.")
    ap.add_argument("--targets-first", "--targets_first", dest="targets_first", type=str, default="",
                    help="Comma-separated PDBs placed at the very front of execution order (e.g., 7u5d,7u5e).")
    ap.add_argument("--force_use_rfm", action="store_true", help="Enable step-0 zero-init RFM branch without ckpt.")
    ap.add_argument("--force_use_rnet2", action="store_true", help="Enable step-0 zero-init RNet2 branch without ckpt.")
    ap.add_argument("--allow_diag_step", action="store_true",
                    help="Allow intermediate diagnostic ckpt steps (e.g., 250/500/750); formal runs allow only {0, 1050}.")
    ap.add_argument("--authorize_f2_score", action="store_true",
                    help="Explicit authorization required before running `score`/`both` on f2_rank_fit.")
    ap.add_argument("--print_summary", action="store_true", help="Print GT summary on f2 (suppressed by default).")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args(argv)

    sc = SPLIT_CONTRACTS[args.split]
    # STRICT SPLIT <-> STAGE LOCK: f2 defaults strictly to label-free `infer`!
    if args.stage is None:
        args.stage = str(sc["default_stage"])
    if args.split == "f2" and args.stage in ("score", "both") and not bool(args.authorize_f2_score):
        raise ValueError(
            "HARD BLOCK [split=f2]: Refusing to score f2 without explicit --authorize_f2_score! "
            "Use default `--stage infer` for label-free f2 pool generation."
        )

    # STRICT SPLIT <-> DRAW BUDGET LOCK: f0 strictly 5, f2 strictly 10!
    locked_n = int(sc["locked_n_sample"])
    if int(args.n_sample) <= 0:
        args.n_sample = locked_n
    elif int(args.n_sample) != locked_n:
        raise ValueError(
            f"HARD BLOCK [split={args.split}]: n_sample={args.n_sample} violates locked split draw budget ({locked_n})!"
        )

    # Validate RNet2 cache dir split boundary immediately
    _resolve_rnet2_dirs(args)
    return args


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_and_validate_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("infer", "both"):
        stage_infer(args)
    if args.stage in ("score", "both"):
        stage_score(args)


if __name__ == "__main__":
    main()
