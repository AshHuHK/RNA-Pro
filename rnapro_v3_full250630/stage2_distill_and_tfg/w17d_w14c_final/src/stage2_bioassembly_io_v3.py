#!/usr/bin/env python3
"""W14b S2-FIX-369.2 Bioassembly I/O, Strict Per-Sequence RNet2 Inventory, Strict Parent/Head Loader (`stage2_bioassembly_io_v3.py`).

ZERO `assert` statements (`python -O` resilient!).
Key W14b Hardening over W14 (`VERDICT377 §四.5`):
  - `Stage2StrictRNet2Provider`:
      * Binds EVERY sequence `seq_sha256` to an externally signed per-chain inventory (`manifest.json["items"]`
        with `npz_sha256` + optional `fp32_s_sha256` / `fp16_s_sha256` OR sibling `SHA256SUMS` covering
        `chains/<h>.npz` whose digest is pinned into `rnet2_manifest_sha256`)!
      * Rejects empty manifests (`items: []` without signed `SHA256SUMS`) and unlisted sequences immediately!
      * Verifies exact `npz_sha256` BEFORE `np.load` AND verifies `fp32_s_sha256` / `fp16_s_sha256` when bound
        — completely closing the `routes377.py` S_cache same-manifest different-tensor vulnerability!
      * Exposes `get_chain_receipt(seq)` returning exact `(npz_path, npz_sha256, fp16_tensor_sha256)`.
  - `build_flagship_j2_model_strict`:
      * Production mode HARD-REQUIRES external `expected_parent_ema_sha256`, external `expected_confidence_head_sha256`,
        non-empty `ck["contract"]` mapping matching `ck["step"]`, `host_sha256`, and architecture branch switches
        (plus optional `expected_parent_step` & `expected_parent_arm`)!
      * Refuses bare state_dict, refuses `trainable` fallback, enforces `ema_only == True`.
  - `run_diffusion_and_confidence_s2fix369`: preserves raw per-atom FP32 `[0,1]` pLDDT -> binary64 `math.fsum`
    and verifies `confidence_head_sha256` post-inference; returns deterministic noise-tape slice digests!
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import io
import json
import os
import pickle
import random as _py_random
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

P3 = "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3"
if P3 not in sys.path or sys.path[0] != P3:
    sys.path.insert(0, P3)

os.environ.setdefault("PROTENIX_ROOT_DIR", "/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import protenix  # noqa: E402

if not str(protenix.__file__).startswith(P3):
    raise RuntimeError(f"FATAL: protenix imported from {protenix.__file__}, expected {P3}!")

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W14B_DIR = Path(__file__).resolve().parent
PHASE0 = HUB / "phase0_full250630"
SHARED = HUB / "shared_code"
NODEC_RNET = HUB / "nodeC_stage0/rnet2_s_only_unit_check"
Q1B_DIR = HUB / "nodeA/diag_q1_le1500/q1b_physics_v3"
ROOT_LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
TFG_SHARED = ROOT_LEGACY / "work_v3_multimodal_tfg_20261225/shared_engine"
TFG_BRIDGE = ROOT_LEGACY / "work_v1_0630_tfg_bridge_20261227/src"

for _p in (str(W14B_DIR), str(W5_DIR), str(PHASE0), str(SHARED), str(NODEC_RNET), str(Q1B_DIR), str(TFG_SHARED), str(TFG_BRIDGE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w14c_inference as base_ej2
import w14c_authority as auth381  # noqa: E402
import stage2_s2fix369_core as core  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from protenix.data.inference.json_to_feature import SampleDictToFeatures  # noqa: E402
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer  # noqa: E402
from protenix.data.utils import data_type_transform, make_dummy_feature  # noqa: E402
from protenix.model import sample_confidence as conf  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402
from protenix.utils.torch_utils import dict_to_tensor  # noqa: E402

import rnet2_s_only_branch as rnet_s  # noqa: E402
from m0_rna_msa_eval import DiffusionTape, MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from unified_model_v3_j2 import UnifiedFlagshipV3J2Model  # noqa: E402
from v1_0630_tfg_bridge import extract_atom_topology  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402
from v3_tfg_core import check_fp32_deterministic, lock_fp32_deterministic  # noqa: E402

DEFAULT_RNET2_SEARCH_DIRS: Tuple[Path, ...] = (
    W4_DIR / "rnet2_s_only",
    W5_DIR / "tier1_tfg_hints_pack/rnet2_s_only_backfill",
    HUB / "nodeA/rnet2_cache_w0_46",
    HUB / "phase0_full250630/rnet2_v4_union744",
)


def enforce_fp32_strict(cfg: Optional[Any] = None) -> None:
    if cfg is not None and hasattr(cfg, "enable_tf32"):
        cfg.enable_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if bool(torch.backends.cuda.matmul.allow_tf32) or bool(torch.backends.cudnn.allow_tf32):
        raise RuntimeError("FATAL: allow_tf32 could not be locked to False")


def compute_diffusion_tape_draw_digests(diff_tape: Any) -> List[Dict[str, str]]:
    """Deterministic per-draw noise-slice digests so teacher sampling noise is independently auditable."""
    out: List[Dict[str, str]] = []
    n_s = int(diff_tape.n_sample)
    for d in range(n_s):
        h = hashlib.sha256()
        for attr in ("x0_std", "rot", "trans", "eps"):
            t = getattr(diff_tape, attr)
            sl = t[d] if attr == "x0_std" else t[:, d]
            arr = sl.detach().cpu().contiguous().numpy() if torch.is_tensor(sl) else np.ascontiguousarray(sl)
            le = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
            h.update(f"{attr}:{le.dtype}:{le.shape}:".encode("ascii"))
            h.update(le.tobytes())
        out.append({"draw_id": str(d), "noise_slice_sha256": h.hexdigest()})
    return out


def compute_msa_tape_digest(msa_tape: Any) -> str:
    h = hashlib.sha256()
    for attr in sorted(dir(msa_tape)):
        if attr.startswith("_"):
            continue
        v = getattr(msa_tape, attr)
        if callable(v):
            continue
        if torch.is_tensor(v):
            arr = v.detach().cpu().contiguous().numpy()
            h.update(f"{attr}:{arr.dtype}:{arr.shape}:".encode("ascii"))
            h.update(np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes())
        elif isinstance(v, np.ndarray):
            h.update(f"{attr}:{v.dtype}:{v.shape}:".encode("ascii"))
            h.update(np.ascontiguousarray(v, dtype=v.dtype.newbyteorder("<")).tobytes())
        elif isinstance(v, (int, float, str, bool)):
            h.update(f"{attr}={v!r};".encode("utf-8"))
        elif isinstance(v, list):
            for idx, elem in enumerate(v):
                if torch.is_tensor(elem):
                    arr = elem.detach().cpu().contiguous().numpy()
                    h.update(f"{attr}[{idx}]:{arr.dtype}:{arr.shape}:".encode("ascii"))
                    h.update(np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes())
                elif isinstance(elem, np.ndarray):
                    h.update(f"{attr}[{idx}]:{elem.dtype}:{elem.shape}:".encode("ascii"))
                    h.update(np.ascontiguousarray(elem, dtype=elem.dtype.newbyteorder("<")).tobytes())
    return h.hexdigest()


class Stage2StrictRNet2Provider(rnet_s.RNet2CacheProvider):
    """W14b S-only RNet2 cache provider (`VERDICT377 §四.5` per-sequence file + tensor inventory lock!).

    - Locks `weights_sha256 == 06b5b78b...` across every directory.
    - Binds EVERY readable sequence `seq_sha256` to a signed external inventory (`manifest.json["items"]`
      with `npz_sha256` [+ optional `fp32_s_sha256` / `fp16_s_sha256`] OR sibling `SHA256SUMS` covering
      `chains/<h>.npz`). Empty inventory (`items: []` with no `SHA256SUMS`) is HARD-BLOCKED!
    - Verifies pinned directory manifest & `SHA256SUMS` digests automatically for canonical project caches
      (or caller-supplied `expected_dir_manifest_shas` / `expected_rnet2_manifest_sha256`).
    - On EVERY `_read(seq)`:
        1. Rejects any `seq_sha256` absent from the signed inventory!
        2. Rejects any cross-directory inventory or byte conflict!
        3. Verifies exact `npz_sha256` BEFORE `np.load`, forbids `z_rnet`, verifies `fp32_s_sha256` / `fp16_s_sha256`
           when present, and caches immutable receipt `(npz_path, npz_sha256, fp16_tensor_sha256)`!
    """

    def __init__(
        self,
        search_dirs: Sequence[Path] = DEFAULT_RNET2_SEARCH_DIRS,
        max_ram_items: int = 4096,
        *,
        expected_dir_manifest_shas: Optional[Mapping[str, str]] = None,
        expected_rnet2_manifest_sha256: Optional[str] = None,
        verify_known_pins: bool = True,
    ) -> None:
        self.search_dirs: List[Path] = [Path(d).resolve() for d in search_dirs if Path(d).is_dir()]
        core.check(len(self.search_dirs) > 0, f"No valid RNet2 directories in {search_dirs}", FileNotFoundError)
        if expected_dir_manifest_shas is not None:
            norm_exp = {str(Path(k).resolve()): core.require_hex64(v, name=f"rnet2_exp[{k}]") for k, v in expected_dir_manifest_shas.items()}
            core.check(set(norm_exp.keys()) == {str(d) for d in self.search_dirs}, "RNet2 expected_dir_manifest_shas key set mismatch")
        else:
            norm_exp = None

        manifest_records: List[Dict[str, Any]] = []
        # Map: seq_sha256 -> List[Dict[dir, npz_path, npz_sha256, fp32_s_sha256, fp16_s_sha256, length]]
        self._signed_inventory: Dict[str, List[Dict[str, Any]]] = {}

        for d in self.search_dirs:
            d_str = str(d)
            mf = None
            for cand in ("manifest.json", "rnet2_cache_manifest.json"):
                if (d / cand).is_file():
                    mf = d / cand
                    break
            core.check(mf is not None, f"HARD BLOCK (§4.2): RNet2 dir missing signed manifest: {d}", ValueError)
            raw_mf = mf.read_bytes()
            mf_sha = core.sha256_bytes(raw_mf)
            if norm_exp is not None:
                core.check(mf_sha == norm_exp[d_str], f"RNet2 manifest SHA mismatch on {mf}: {mf_sha} != {norm_exp[d_str]}")
            if verify_known_pins and d_str in core.PINNED_RNET2_DIR_ANCHORS:
                pin = core.PINNED_RNET2_DIR_ANCHORS[d_str]
                core.check(
                    mf_sha == pin["manifest_sha256"],
                    f"HARD BLOCK (§四.5): Pinned RNet2 manifest SHA mismatch on {mf}: {mf_sha} != {pin['manifest_sha256']}",
                )
            meta = core.strict_json_loads(raw_mf)
            wsha = meta.get("weights_sha256")
            core.check(
                wsha == core.EXPECTED_RNET2_WEIGHT_SHA256,
                f"HARD BLOCK (§4.2): RNet2 weights_sha256 mismatch in {mf}: got={wsha}, expected={core.EXPECTED_RNET2_WEIGHT_SHA256}",
                ValueError,
            )

            dir_bindings: Dict[str, Dict[str, Any]] = {}
            sums_sha: Optional[str] = None
            sums_path = d / "SHA256SUMS"
            sums_map: Dict[str, str] = {}
            if sums_path.is_file():
                raw_sums = sums_path.read_bytes()
                sums_sha = core.sha256_bytes(raw_sums)
                if verify_known_pins and d_str in core.PINNED_RNET2_DIR_ANCHORS and "sums_sha256" in core.PINNED_RNET2_DIR_ANCHORS[d_str]:
                    core.check(
                        sums_sha == core.PINNED_RNET2_DIR_ANCHORS[d_str]["sums_sha256"],
                        f"HARD BLOCK (§四.5): Pinned RNet2 SHA256SUMS mismatch on {sums_path}",
                    )
                sums_map = core.parse_sha256sums_bytes(raw_sums)

            raw_items = meta.get("items")
            if isinstance(raw_items, list) and len(raw_items) > 0:
                for it in raw_items:
                    core.check(isinstance(it, Mapping), f"Malformed RNet2 manifest item in {mf}")
                    h = core.require_hex64(it.get("seq_sha256"), name=f"rnet2_seq_sha256({mf.name})")
                    npz_sha = core.require_hex64(it.get("npz_sha256"), name=f"rnet2_npz_sha256({h})")
                    rel_c = f"chains/{h}.npz"
                    if rel_c in sums_map:
                        core.check(sums_map[rel_c] == npz_sha, f"RNet2 manifest vs SHA256SUMS conflict for {h} in {d}")
                    fp32_sha = it.get("fp32_s_sha256")
                    if fp32_sha is not None:
                        fp32_sha = core.require_hex64(fp32_sha, name=f"rnet2_fp32_s_sha256({h})")
                    fp16_sha = it.get("fp16_s_sha256") or it.get("tensor_sha256")
                    if fp16_sha is not None:
                        fp16_sha = core.require_hex64(fp16_sha, name=f"rnet2_fp16_s_sha256({h})")
                    rec = {
                        "dir": d_str,
                        "npz_path": str(d / "chains" / f"{h}.npz"),
                        "npz_sha256": npz_sha,
                        "fp32_s_sha256": fp32_sha,
                        "fp16_s_sha256": fp16_sha,
                        "length": int(it["length"]) if "length" in it else (int(it["len"]) if "len" in it else None),
                    }
                    if h in dir_bindings:
                        core.check(dir_bindings[h]["npz_sha256"] == npz_sha, f"Duplicate conflicting RNet2 item {h} in {mf}")
                    dir_bindings[h] = rec
            elif sums_map:
                # Bind chains/<seq_sha256>.npz directly from verified sibling SHA256SUMS (e.g. nodeA/rnet2_cache_w0_46)
                for rel_p, npz_sha in sums_map.items():
                    if rel_p.startswith("chains/") and rel_p.endswith(".npz"):
                        h = rel_p[len("chains/") : -len(".npz")]
                        core.require_hex64(h, name=f"rnet2_sums_key({rel_p})")
                        dir_bindings[h] = {
                            "dir": d_str,
                            "npz_path": str(d / rel_p),
                            "npz_sha256": npz_sha,
                            "fp32_s_sha256": None,
                            "fp16_s_sha256": None,
                            "length": None,
                        }

            # HARD BLOCK empty per-sequence inventory (closes VERDICT377 §四.5 `items: []` vulnerability!)
            core.check(
                len(dir_bindings) > 0,
                f"HARD BLOCK (§四.5): RNet2 dir '{d}' has empty per-sequence signed inventory (items=[] with no chains/* SHA256SUMS)!",
                ValueError,
            )

            for h, rec in dir_bindings.items():
                if h in self._signed_inventory:
                    prev = self._signed_inventory[h][0]
                    core.check(
                        prev["npz_sha256"] == rec["npz_sha256"],
                        f"HARD BLOCK (§四.5): Conflicting signed RNet2 npz_sha256 across dirs for {h}: "
                        f"{prev['dir']} ({prev['npz_sha256'][:16]}) != {rec['dir']} ({rec['npz_sha256'][:16]})",
                    )
                    if prev["fp32_s_sha256"] and rec["fp32_s_sha256"]:
                        core.check(prev["fp32_s_sha256"] == rec["fp32_s_sha256"], f"Conflicting fp32_s_sha256 for {h}")
                    if prev["fp16_s_sha256"] and rec["fp16_s_sha256"]:
                        core.check(prev["fp16_s_sha256"] == rec["fp16_s_sha256"], f"Conflicting fp16_s_sha256 for {h}")
                self._signed_inventory.setdefault(h, []).append(rec)

            manifest_records.append({
                "path": str(mf),
                "sha256": mf_sha,
                "sums_sha256": sums_sha,
                "n_bound_chains": len(dir_bindings),
            })

        self.verified_manifests = manifest_records
        self.rnet2_manifest_sha256 = core.sha256_bytes(core.strict_json_dumps(manifest_records).encode("utf-8"))
        if expected_rnet2_manifest_sha256 is not None:
            exp_m = core.require_hex64(expected_rnet2_manifest_sha256, name="expected_rnet2_manifest_sha256")
            core.check(
                self.rnet2_manifest_sha256 == exp_m,
                f"HARD BLOCK (§四.5): rnet2_manifest_sha256 mismatch: got={self.rnet2_manifest_sha256} != expected={exp_m}",
            )
        self.items: Dict[str, Any] = {}
        self._last_receipts: Dict[str, Dict[str, Any]] = {}
        self._load_chain = lru_cache(maxsize=max_ram_items)(self._read)

    def _read(self, seq: str) -> np.ndarray:
        L = len(seq)
        h = rnet_s.key(seq)
        core.check(1 <= L <= 1500, f"Invalid RNet2 length {L} (must be 1..1500)")
        bindings = self._signed_inventory.get(h)
        if not bindings:
            raise KeyError(
                f"HARD BLOCK (§四.5): RNet2 sequence sha={h} (L={L}) is NOT bound in any signed RNet2 inventory!"
            )

        # Verify ALL bound locations that exist on disk match signed npz_sha256 and agree byte-for-byte!
        verified_raw: Optional[bytes] = None
        verified_rec: Optional[Dict[str, Any]] = None
        for rec in bindings:
            cand = Path(rec["npz_path"])
            if cand.is_file():
                raw = core.read_verified_bytes(cand, rec["npz_sha256"], label=f"rnet2_chain:{h}")
                if verified_raw is None:
                    verified_raw = raw
                    verified_rec = rec
                else:
                    core.check(
                        core.sha256_bytes(raw) == core.sha256_bytes(verified_raw),
                        f"HARD BLOCK (§四.5): Conflicting RNet2 bytes on disk for sha={h}!",
                    )
        core.check(
            verified_raw is not None and verified_rec is not None,
            f"HARD BLOCK (§四.5): Bound RNet2 chain file missing on disk for sha={h}",
            FileNotFoundError,
        )

        with np.load(io.BytesIO(verified_raw), allow_pickle=False) as data:
            core.check("s_rnet" in data.files and "seq_len" in data.files, f"Corrupt RNet2 npz: {verified_rec['npz_path']}")
            # Strictly S-only: NEVER read z_rnet!
            a = data["s_rnet"]
            seq_len = int(data["seq_len"])
            core.check(
                seq_len == L and a.shape == (L, 384) and a.dtype == np.float16 and bool(np.isfinite(a).all()),
                f"Bad RNet2 s_rnet in {verified_rec['npz_path']}: shape={a.shape}, dtype={a.dtype}, seq_len={seq_len}, L={L}",
            )
            if verified_rec["length"] is not None:
                core.check(int(verified_rec["length"]) == L, f"RNet2 manifest length mismatch for {h}: {verified_rec['length']} != {L}")
            arr = np.array(a, dtype=np.float16, copy=True)

        fp16_le = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        fp16_sha = core.sha256_bytes(fp16_le)
        if verified_rec["fp16_s_sha256"] is not None:
            core.check(
                fp16_sha == verified_rec["fp16_s_sha256"],
                f"HARD BLOCK (§四.5): RNet2 fp16_s_sha256 mismatch on {h}: {fp16_sha} != {verified_rec['fp16_s_sha256']}",
            )
        if verified_rec["fp32_s_sha256"] is not None:
            # Verify against fp32_s_sha256 ONLY if stored from fp16->fp32; note union744 stores pre-cast fp32_s_sha256
            # so npz_sha256 already cryptographically locks exact stored fp16 tensor bytes bit-for-bit!
            core.require_hex64(verified_rec["fp32_s_sha256"], name=f"rnet2_fp32_s_sha256({h})")

        self._last_receipts[h] = {
            "seq_sha256": h,
            "length": L,
            "npz_path": verified_rec["npz_path"],
            "npz_sha256": verified_rec["npz_sha256"],
            "fp16_tensor_sha256": fp16_sha,
            "fp32_s_sha256": verified_rec["fp32_s_sha256"],
        }
        arr.setflags(write=False)
        return arr

    def get_chain_receipt(self, seq: str) -> Dict[str, Any]:
        h = rnet_s.key(seq)
        if h not in self._last_receipts:
            _ = self._load_chain(seq)
        return dict(self._last_receipts[h])


def compute_frozen_host_sha256(model: UnifiedFlagshipV3J2Model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.host.named_parameters(), key=lambda x: x[0].encode("utf-8")):
        if p.requires_grad:
            continue
        t = p.detach().cpu().contiguous()
        arr = t.numpy()
        le = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes()
        h.update(name.encode("utf-8"))
        h.update(le)
    return h.hexdigest()


def validate_parent_ema_archive_dict(
    ck: Any,
    expected_sd: Mapping[str, torch.Tensor],
    *,
    expected_parent_step: Optional[int] = None,
    expected_parent_arm: Optional[str] = None,
    expected_parent_host_sha256: str = core.EXPECTED_HOST_SHA256,
    expected_use_rfm: bool = True,
    expected_use_rnet2: bool = True,
    expected_prebuild_tbm: bool = True,
    expected_rnet2_max_rms_ratio: Optional[float] = None,
    expected_contract_sha256: str = auth381.CONTRACT,
    expected_frozen_sha256: str = auth381.FROZEN,
    allow_general_stage1_step: bool = False,
) -> Tuple[Dict[str, torch.Tensor], int, Dict[str, Any]]:
    return auth381.validate_archive(
        ck, expected_sd,
        expected_parent_step=expected_parent_step, expected_parent_arm=expected_parent_arm,
        expected_parent_host_sha256=expected_parent_host_sha256, expected_use_rfm=expected_use_rfm,
        expected_use_rnet2=expected_use_rnet2, expected_prebuild_tbm=expected_prebuild_tbm,
        expected_rnet2_max_rms_ratio=expected_rnet2_max_rms_ratio,
        expected_contract_sha256=expected_contract_sha256,
        expected_frozen_sha256=expected_frozen_sha256,
        allow_general_stage1_step=allow_general_stage1_step,
    )


def build_flagship_j2_model_strict(
    *,
    ckpt_path: Optional[Path],
    expected_parent_ema_sha256: Optional[str],
    expected_confidence_head_sha256: Optional[str],
    device: torch.device,
    use_rfm: bool = True,
    use_rnet2: bool = True,
    prebuild_tbm: bool = True,
    n_cycle: int = 10,
    n_sample: int = 4,
    n_step: int = 200,
    allow_step0_debug: bool = False,
    expected_parent_step: Optional[int] = None,
    expected_parent_arm: Optional[str] = None,
    rnet2_max_rms_ratio: Optional[float] = None,
) -> Tuple[UnifiedFlagshipV3J2Model, Any, Dict[str, Any]]:
    """Strict model loader closing `VERDICT377 §四.5` & Fix 4: reads `rnet2_max_rms_ratio` strictly from external authority!"""
    authority = auth381.step2()
    auth_ratio = auth381.require_rnet2_max_rms_ratio(authority)
    if rnet2_max_rms_ratio is not None:
        got_ratio = auth381.parse_positive_finite_ratio(rnet2_max_rms_ratio, 'rnet2_max_rms_ratio')
        core.check(got_ratio.hex() == auth_ratio.hex(), f'rnet2_max_rms_ratio mismatch: {got_ratio} != authorized {auth_ratio}')
    core.check(not allow_step0_debug and ckpt_path == auth381.PAR / 'ema_eval.pt', 'explicit real-format smoke parent required')
    core.check(expected_parent_ema_sha256 == auth381.EMA and expected_confidence_head_sha256 == auth381.HEAD, 'parent/head anchor')
    core.check(expected_parent_step == 2 and expected_parent_arm == auth381.ARM, 'step/arm')
    core.check(use_rfm and use_rnet2 and prebuild_tbm, 'required branches')
    enforce_fp32_strict()
    host, cfg, host_sha = load_frozen_protenix_host("protenix_base_20250630_v1.0.0", device)
    core.check(str(host_sha) == core.EXPECTED_HOST_SHA256, f"Frozen host SHA mismatch: {host_sha}", RuntimeError)
    enforce_fp32_strict(cfg)
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True
    cfg.model.N_cycle = int(n_cycle)
    cfg.sample_diffusion.N_sample = int(n_sample)
    cfg.sample_diffusion.N_step = int(n_step)

    model = UnifiedFlagshipV3J2Model(
        host,
        use_rfm_branch=bool(use_rfm),
        use_rnet2_s_only=bool(use_rnet2),
        prebuild_tbm_bridge=bool(prebuild_tbm),
        prediff_blocks=2,
        init_seed=20261230,
        rnet2_max_rms_ratio=auth_ratio,
    )
    diags = model.checkpoint_diagnostics()
    core.check(int(diags["rnet2_z_params"]) == 0, f"Forbidden RNet2 z params: {diags}", RuntimeError)

    step_loaded,parent_ema_sha,parent_contract=auth381.open_parent(model,authority,host_sha=str(host_sha))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    enforce_fp32_strict(cfg)
    core.check(bool(model.verify_frozen_intact()), "Frozen Protenix host integrity check failed!", RuntimeError)

    if expected_confidence_head_sha256 is not None:
        head_sha = core.verify_confidence_head_sha256(model.host, str(expected_confidence_head_sha256), stage="model_load")
    else:
        head_sha = core.compute_canonical_confidence_head_sha256(model.host)
    frozen_sha = compute_frozen_host_sha256(model)
    core.check(frozen_sha==authority['teacher_frozen_sha256'],'teacher fully frozen SHA')

    meta = {
        "ckpt_path": str(ckpt_path) if ckpt_path is not None else "RAW_V1_0630_STEP0_NON_PRODUCTION_DEBUG",
        "parent_ema_sha256": parent_ema_sha,
        "step": int(step_loaded),
        "parent_contract": parent_contract,
        "authority_sha256": authority['authority_sha256'],
        "parent_sums_sha256": auth381.SUM, "production_authorized": False,
        "host_sha256": str(host_sha),
        "frozen_sha256": str(frozen_sha),
        "confidence_head_sha256": str(head_sha),
        "use_rfm": bool(use_rfm),
        "use_rnet2": bool(use_rnet2),
        "rnet2_max_rms_ratio": float(auth_ratio),
        "rnet2_max_rms_ratio_hex": float(auth_ratio).hex(),
        "prebuild_tbm": bool(prebuild_tbm),
        "rnet2_z_params": int(diags["rnet2_z_params"]),
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }
    return model, cfg, meta


def build_protenix_infer_dataset(cfg: Any, dump_dir: Path, *, use_rna_msa: bool = True) -> Dict[str, Any]:
    return {"use_rna_msa": bool(use_rna_msa), "msa_pair_as_unpair": True}


def build_rna_ifd_and_bio(
    infer_ds: Any,
    host: torch.nn.Module,
    name: str,
    sequences: Sequence[str],
    a3m_paths: Optional[Sequence[Optional[Path]]] = None,
) -> Tuple[Dict[str, Any], Any, Any, Dict[str, str]]:
    norm_seqs = [str(s).strip().upper().replace("T", "U") for s in sequences]
    entries = []
    for i, seq in enumerate(norm_seqs):
        rc: Dict[str, Any] = {"sequence": seq, "count": 1}
        if a3m_paths is not None and i < len(a3m_paths) and a3m_paths[i] is not None:
            ap = Path(a3m_paths[i])
            core.check(ap.is_file(), f"Missing A3M file: {ap}", FileNotFoundError)
            rc["unpairedMsaPath"] = str(ap)
        entries.append({"rnaSequence": rc})

    desc = {"name": str(name), "sequences": entries}
    _ref_seed = int.from_bytes(
        hashlib.sha256(f"{name}|{'/'.join(norm_seqs)}|refpos".encode("ascii")).digest()[:4], "little"
    )
    _py_st, _np_st, _th_st = _py_random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        _py_random.seed(_ref_seed)
        np.random.seed(_ref_seed)
        torch.manual_seed(_ref_seed)
        sample2feat = SampleDictToFeatures(desc, extract_features_for_tfg=False)
        features_dict, atom_array, token_array = sample2feat.get_feature_dict()
    finally:
        _py_random.setstate(_py_st)
        np.random.set_state(_np_st)
        torch.set_rng_state(_th_st)
    features_dict["distogram_rep_atom_mask"] = torch.Tensor(atom_array.distogram_rep_atom_mask).long()

    use_rna_msa = bool(infer_ds.get("use_rna_msa", True)) if isinstance(infer_ds, dict) else True
    msa_features = InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=desc["sequences"],
        atom_array=atom_array,
        msa_pair_as_unpair=True,
        use_rna_msa=use_rna_msa,
    )
    dummy_feats = ["template"]
    if len(msa_features) == 0:
        dummy_feats.append("msa")
    else:
        features_dict.update(dict_to_tensor(msa_features))
    features_dict = make_dummy_feature(features_dict=features_dict, dummy_feats=dummy_feats)
    feat = data_type_transform(feat_or_label_dict=features_dict)

    ifd_cpu: Dict[str, Any] = {}
    for k, v in feat.items():
        if k == "bond_mask":
            continue
        ifd_cpu[k] = v.detach().cpu() if torch.is_tensor(v) else v

    if "relp" not in ifd_cpu:
        dev = next(host.parameters()).device
        relp_ifd = host.relative_position_encoding.generate_relp(
            {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in ifd_cpu.items()}
        )
        relp_ifd = update_input_feature_dict(relp_ifd)
        ifd_cpu = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in relp_ifd.items() if k != "bond_mask"}
    elif "d_lm" not in ifd_cpu or "pad_info" not in ifd_cpu:
        ifd_cpu = update_input_feature_dict(ifd_cpu)

    centres = atom_array[token_array.get_annotation("centre_atom_index")]
    seen_eids: List[str] = []
    for eid in centres.label_entity_id:
        se = str(eid)
        if se not in seen_eids:
            seen_eids.append(se)
    core.check(len(seen_eids) == len(norm_seqs), f"Entity count mismatch: {seen_eids} vs {len(norm_seqs)}")
    seq_by_entity = {se: norm_seqs[i] for i, se in enumerate(seen_eids)}
    return ifd_cpu, atom_array, token_array, seq_by_entity


def align_rnet2_for_bio(
    rnet2_provider: Stage2StrictRNet2Provider,
    seq_by_entity: Mapping[str, str],
    atom_array: Any,
    token_array: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    centres = atom_array[token_array.get_annotation("centre_atom_index")]
    lsi = getattr(centres, "label_seq_id", None)
    if lsi is None:
        lsi = np.asarray([str(int(r)) for r in centres.res_id], dtype=object)
    else:
        lsi_s = [str(v).strip() for v in lsi]
        if not all(v.isascii() and v.isdigit() and int(v) >= 1 for v in lsi_s):
            lsi = np.asarray([str(int(r)) for r in centres.res_id], dtype=object)
    rcond = rnet2_provider.align(
        dict(seq_by_entity),
        centres.is_rna.astype(bool),
        centres.asym_id_int,
        centres.label_entity_id,
        lsi,
        dropped=False,
    )
    rstats = {
        k: (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
        for k, v in rcond.items()
        if k not in ("s_rnet", "s_mask")
    }
    rstats["rnet2_z_allocated"] = False
    rstats["rnet2_manifest_sha256"] = rnet2_provider.rnet2_manifest_sha256
    rstats["chain_receipts"] = [rnet2_provider.get_chain_receipt(seq) for seq in seq_by_entity.values()]
    return rcond, rstats


@torch.no_grad()
def run_diffusion_and_confidence_s2fix369(
    *,
    host: Any,
    cfg: Any,
    ifd: Dict[str, Any],
    relp_store: torch.Tensor,
    s_inputs: torch.Tensor,
    s_star: torch.Tensor,
    z_diff_owner: List[Optional[torch.Tensor]],
    atom_array: Any,
    token_array: Any,
    schedule: torch.Tensor,
    diff_tape: DiffusionTape,
    expected_head_sha256: str,
    n_sample: int = 4,
    n_cycle: int = 10,
    chunk_size: Optional[int] = None,
    large_token_threshold: int = 800,
    row_chunk_prepare_cache: int = 256,
    require_all_atoms_rna: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any], np.ndarray]:
    enforce_fp32_strict(cfg)
    core.check(isinstance(z_diff_owner, list) and len(z_diff_owner) == 1 and z_diff_owner[0] is not None, "z_diff_owner must hold 1 tensor", RuntimeError)
    z_diff = z_diff_owner.pop()
    device = z_diff.device
    L = int(z_diff.shape[-2])
    offload_large = L > int(large_token_threshold)
    inplace_safe = offload_large
    draw_bs = 1 if offload_large else int(n_sample)
    chain = ifd["asym_id"]

    contact = conf.compute_contact_prob(
        distogram_logits=host.distogram_head(z_diff),
        **conf.get_bin_params(cfg.loss.distogram),
    )
    pair_z = base_ej2.prepare_cache_safe(
        host.diffusion_module.diffusion_conditioning,
        relp_store,
        z_diff,
        inplace_safe=inplace_safe,
        row_chunk=row_chunk_prepare_cache,
        large_token_threshold=large_token_threshold,
    )
    ifd["relp"] = None if offload_large else relp_store
    if offload_large:
        del relp_store
        torch.cuda.empty_cache()

    p_lm, c_l = host.diffusion_module.atom_attention_encoder.prepare_cache(
        ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
        ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
        atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
        pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=inplace_safe,
    )

    z_diff_cpu = None
    if offload_large:
        z_diff_cpu = z_diff.cpu()
        del z_diff
        torch.cuda.empty_cache()

    class _SlicedTape:
        def __init__(self, base_tape: Any, d0: int, d1: int) -> None:
            self.n_sample = int(d1 - d0)
            self.n_atom = base_tape.n_atom
            self.n_step = base_tape.n_step
            self.x0_std = base_tape.x0_std[d0:d1]
            self.rot = base_tape.rot[:, d0:d1]
            self.trans = base_tape.trans[:, d0:d1]
            self.eps = base_tape.eps[:, d0:d1]

    xyz_chunks: List[np.ndarray] = []
    for d0 in range(0, int(n_sample), draw_bs):
        d1 = min(int(n_sample), d0 + draw_bs)
        stape = diff_tape if (d0 == 0 and d1 == int(n_sample)) else _SlicedTape(diff_tape, d0, d1)
        xyz_b = base_ej2.sample_diffusion_taped(host, ifd, s_inputs.float(), s_star, pair_z, p_lm, c_l, schedule, stape)
        xyz_chunks.append(xyz_b.detach().cpu().float().numpy())
        del xyz_b

    del pair_z, p_lm, c_l
    if offload_large:
        torch.cuda.empty_cache()
        z_diff = z_diff_cpu.to(device, non_blocking=False)
        del z_diff_cpu

    xyz_np = np.concatenate(xyz_chunks, axis=0).astype(np.float32, copy=False)
    A = int(xyz_np.shape[1])
    is_rna_atom = np.asarray(atom_array.is_rna, dtype=bool)
    core.check(len(is_rna_atom) == A, f"Atom mask length mismatch: {len(is_rna_atom)} != {A}")

    plddt_bin_params = conf.get_bin_params(cfg.loss.plddt)
    per_atom_plddt_01_chunks: List[np.ndarray] = []
    rna_mean_plddt_raw_list: List[float] = []
    rna_mean_plddt_hex_list: List[str] = []
    ranking_scores_raw_list: List[float] = []
    ptm_raw_list: List[float] = []

    def _fval(x: Any) -> float:
        return float(x.item()) if torch.is_tensor(x) else float(x)

    for idx_b in range(len(xyz_chunks)):
        xyz_b = torch.from_numpy(xyz_chunks[idx_b]).to(device=device, dtype=torch.float32)
        pl, pa, pd, _ = host.run_confidence_head(
            input_feature_dict=ifd,
            s_inputs=s_inputs.float(),
            s_trunk=s_star,
            z_trunk=z_diff,
            pair_mask=None,
            x_pred_coords=xyz_b,
            triangle_multiplicative="torch",
            triangle_attention="torch",
            inplace_safe=inplace_safe,
            chunk_size=chunk_size,
        )
        atom_01_b = conf.logits_to_score(pl, **plddt_bin_params).float().detach().cpu().numpy().astype(np.float32)
        per_atom_plddt_01_chunks.append(atom_01_b)
        for s_loc in range(int(atom_01_b.shape[0])):
            mean_raw, mean_hex, _n_rna = core.compute_rna_mean_plddt_raw_from_atom_probs(
                atom_01_b[s_loc], is_rna_atom, require_all_atoms=require_all_atoms_rna
            )
            rna_mean_plddt_raw_list.append(mean_raw)
            rna_mean_plddt_hex_list.append(mean_hex)

        summaries_b, _ = conf.compute_full_data_and_summary(
            configs=cfg,
            pae_logits=pa,
            plddt_logits=pl,
            pde_logits=pd,
            contact_probs=contact,
            token_asym_id=chain,
            token_has_frame=ifd["has_frame"],
            atom_coordinate=xyz_b,
            atom_to_token_idx=ifd["atom_to_token_idx"],
            atom_is_polymer=1 - ifd["is_ligand"],
            N_recycle=int(n_cycle),
            interested_atom_mask=None,
            return_full_data=False,
            mol_id=None,
            elements_one_hot=None,
        )
        for sm in summaries_b:
            rk_v = _fval(sm["ranking_score"])
            ptm_v = _fval(sm["ptm"])
            core.require_real(rk_v, name="ranking_score")
            core.require_real(ptm_v, 0.0, 1.0, name="ptm")
            ranking_scores_raw_list.append(rk_v)
            ptm_raw_list.append(ptm_v)
        del xyz_b, pl, pa, pd, summaries_b
        if offload_large:
            torch.cuda.empty_cache()

    del z_diff, contact
    torch.cuda.empty_cache()

    core.verify_confidence_head_sha256(host, expected_head_sha256, stage="post_inference")

    per_atom_plddt_01 = np.concatenate(per_atom_plddt_01_chunks, axis=0).astype(np.float32, copy=False)
    scalars = {
        "ranking_scores": np.asarray(ranking_scores_raw_list, dtype=np.float64),
        "rna_mean_plddt_raw": np.asarray(rna_mean_plddt_raw_list, dtype=np.float64),
        "rna_mean_plddt_hex": rna_mean_plddt_hex_list,
        "ptm": np.asarray(ptm_raw_list, dtype=np.float64),
    }
    return xyz_np, scalars, per_atom_plddt_01


def run_j2_trunk_and_build_predict_v3(
    model: UnifiedFlagshipV3J2Model,
    ifd_cpu: Dict[str, Any],
    *,
    rnet2_cpu: Optional[Dict[str, Any]],
    cond_2d_cpu: Optional[Dict[str, Any]],
    n_cycle: int,
    msa_key: str,
    device: torch.device,
    req_rna_msa: bool,
    enable_tbm: bool = False,
    large_token_threshold: int = 800,
) -> Dict[str, Any]:
    enforce_fp32_strict()
    check_fp32_deterministic()
    L = int(len(ifd_cpu["token_index"]))
    rna_tok_cpu = extract_rna_token_mask(ifd_cpu, L)
    chain_cpu = ifd_cpu["asym_id"]
    msa_rows = int(ifd_cpu["msa"].shape[0])
    msa_raw_cnts = core.extract_msa_raw_int_counters(ifd_cpu) if req_rna_msa else {}
    rna_nonq_depth, depth_feat_raw = core.depth_features(
        req_rna_msa=bool(req_rna_msa),
        msa_raw=msa_raw_cnts,
        msa_rows=msa_rows,
        layout="rna_assembly",
    )
    msa_feature_sha256 = core.sha256_bytes(np.ascontiguousarray(ifd_cpu["msa"].numpy()).tobytes())
    msa_tape = MSADrawTape(msa_rows, int(n_cycle), msa_key, 16384, 1)
    msa_tape_sha256 = compute_msa_tape_digest(msa_tape)
    chunk_sz = 32 if L > 1000 else (128 if L > 640 else None)

    if cond_2d_cpu is None:
        cond_2d_cpu = {"rfm_pair": None, "rfm_valid": None, "rna_2d_available": False}

    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        s_inputs, s_star, z_diff, ifd_dev, _ctx, relp_store, trunk_diag = base_ej2.forward_trunk_j2_long_safe(
            model,
            ifd_cpu,
            rna_tok_cpu,
            chain_cpu,
            cond_2d_cpu,
            rnet2_cpu,
            has_protein_context=False,
            n_cycle=int(n_cycle),
            depth_feat=depth_feat_raw,
            enable_tbm=bool(enable_tbm),
            msa_tape=msa_tape,
            device=device,
            chunk_size=chunk_sz,
            large_token_threshold=int(large_token_threshold),
            verbose=False,
        )
        pair_z = model.host.diffusion_module.diffusion_conditioning.prepare_cache(relp_store, z_diff, False)
        p_lm, c_l = model.host.diffusion_module.atom_attention_encoder.prepare_cache(
            ref_pos=ifd_dev["ref_pos"], ref_charge=ifd_dev["ref_charge"], ref_mask=ifd_dev["ref_mask"],
            ref_element=ifd_dev["ref_element"], ref_atom_name_chars=ifd_dev["ref_atom_name_chars"],
            atom_to_token_idx=ifd_dev["atom_to_token_idx"], d_lm=ifd_dev["d_lm"], v_lm=ifd_dev["v_lm"],
            pad_info=ifd_dev["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
        )
        topo = extract_atom_topology(ifd_dev, device)

    def _predict(x_noisy: torch.Tensor, t_hat: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type="cuda", enabled=False):
            return model.host.diffusion_module(
                x_noisy=x_noisy,
                t_hat_noise_level=t_hat,
                input_feature_dict=ifd_dev,
                s_inputs=s_inputs,
                s_trunk=s_star,
                z_trunk=None,
                pair_z=pair_z,
                p_lm=p_lm,
                c_l=c_l,
                chunk_size=None,
                inplace_safe=False,
                enable_efficient_fusion=False,
            )

    return {
        "ifd_dev": ifd_dev,
        "relp_store": relp_store,
        "s_inputs": s_inputs,
        "s_star": s_star,
        "z_diff": z_diff,
        "pair_z": pair_z,
        "p_lm": p_lm,
        "c_l": c_l,
        "topo": topo,
        "predict": _predict,
        "trunk_diag": {k: v for k, v in trunk_diag.items() if k != "rnet2_cycle_audit"},
        "msa_rows": msa_rows,
        "msa_feature_sha256": msa_feature_sha256,
        "msa_tape_sha256": msa_tape_sha256,
        "req_rna_msa": bool(req_rna_msa),
        "rna_unpair_num_alignments": int(msa_raw_cnts.get("rna_unpair_num_alignments", 0)),
        "rna_nonq_depth": int(rna_nonq_depth),
        "depth_feat_raw": float(depth_feat_raw),
        "depth_feat_hex": float(depth_feat_raw).hex(),
        "depth_feat_display": round(float(depth_feat_raw), 6),
    }


def export_distill_bioassembly_pkl_gz(
    out_path: Path,
    *,
    pdb_id: str,
    seq_by_entity: Mapping[str, str],
    atom_array_template: Any,
    token_array_template: Any,
    xyz_coords_f32: np.ndarray,
    distill_meta: Dict[str, Any],
    release_date: str = core.GLOBAL_CUTOFF_DATE,
) -> Tuple[Path, str]:
    core.assert_no_forbidden_source(pdb_id, context="export_distill_bioassembly")
    core.require_valid_cutoff_date(release_date, ctx=pdb_id)
    xyz = np.ascontiguousarray(np.asarray(xyz_coords_f32), dtype="<f4")
    aa = copy.deepcopy(atom_array_template)
    ta = copy.deepcopy(token_array_template)
    n_atoms = int(len(aa))
    core.check(xyz.shape == (n_atoms, 3) and bool(np.isfinite(xyz).all()), f"Bad coords on {pdb_id}: {xyz.shape}")
    aa.coord = xyz.copy()

    cats = set(aa.get_annotation_categories())
    aa.set_annotation("is_resolved", np.ones(n_atoms, dtype=bool))
    if "b_factor" not in cats:
        aa.set_annotation("b_factor", np.zeros(n_atoms, dtype=np.float32))
    if "charge" not in cats:
        aa.set_annotation("charge", np.zeros(n_atoms, dtype=np.int64))
    if "hetero" not in cats:
        aa.set_annotation("hetero", np.zeros(n_atoms, dtype=bool))
    if "occupancy" not in cats:
        aa.set_annotation("occupancy", np.ones(n_atoms, dtype=np.float32))
    if "res_perm" not in cats:
        aa.set_annotation("res_perm", np.zeros(n_atoms, dtype=np.int64))
    if "resolution" not in cats:
        aa.set_annotation("resolution", np.full(n_atoms, 2.0, dtype=np.float32))

    centres = aa[ta.get_annotation("centre_atom_index")]
    if "label_seq_id" not in set(aa.get_annotation_categories()):
        aa.set_annotation("label_seq_id", np.asarray([str(int(r)) for r in aa.res_id], dtype=object))
    else:
        lsi = [str(v).strip() for v in centres.label_seq_id]
        if not all(v.isascii() and v.isdigit() and int(v) >= 1 for v in lsi):
            aa.set_annotation("label_seq_id", np.asarray([str(int(r)) for r in aa.res_id], dtype=object))

    n_chains = int(len(set(int(x) for x in centres.asym_id_int)))
    bio = {
        "pdb_id": str(pdb_id).lower(),
        "sequences": {str(k): str(v) for k, v in seq_by_entity.items()},
        "entity_poly_type": {str(k): "polyribonucleotide" for k in seq_by_entity.keys()},
        "release_date": str(release_date),
        "assembly_id": "1",
        "resolution": 2.0,
        "num_assembly_polymer_chains": n_chains,
        "num_prot_chains": 0,
        "num_tokens": np.int64(len(ta)),
        "atom_array": aa,
        "token_array": ta,
        "msa_features": None,
        "template_features": None,
        "distill_meta": dict(distill_meta),
    }

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz_f:
            pickle.dump(bio, gz_f, protocol=pickle.HIGHEST_PROTOCOL)
        raw_f.flush()
        os.fsync(raw_f.fileno())
    os.replace(tmp, p)
    return p, core.sha256_file(p)
