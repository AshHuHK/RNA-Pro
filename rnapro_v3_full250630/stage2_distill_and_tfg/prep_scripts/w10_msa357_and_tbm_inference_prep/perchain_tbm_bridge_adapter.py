#!/usr/bin/env python3
"""W10 Task 2 (`perchain_tbm_bridge_adapter.py`):
Read-only INFERENCE-ONLY Per-Chain GPU `search3d v2` -> 111-col `V2RNATemplateBridge` Adapter.

Strict Scientific & Engineering Contracts:
  1. INFERENCE-ONLY HARD GUARD: Refuses `training=True`! NEVER usable for Pass-1 training self-retrieval.
  2. PER-CHAIN `(asym_id_int, pos1)` ISOLATION:
     - Keyed strictly by `asym_id_int` (NOT collapsed across same-sequence copies!), allowing multi-chain
       RNA, RNP, and MIXED assemblies to attach 111-col templates independently to `>= 1` RNA chains.
     - Maps 1-based canonical residue indices `pos1` (`1 <= pos1 <= L_chain`, `pos0 = pos1 - 1`) ONLY onto
       unique C1' representative tokens (`_extract_c1p_center_mask`, fail-closed on ambiguous multi-token sites).
     - Each templated chain writes exclusively into its OWN diagonal block `(aid, aid)` (`chain_slot == ci`,
       `asym_id == aid`, `token_is_rna == True`).
     - Off-support residuals (protein tokens, DNA/ligand tokens, untemplated RNA chains — INCLUDING untemplated
       identical-sequence copies! — and cross-chain off-diagonal blocks `aid_i != aid_j`) are strictly `0.0`.
  3. LIVE GPU `libsearch3d_v2_tm1_fast_gpu.so` INFERENCE WRAPPER:
     - Loads `codex1_gpu0_search3d_v2/libsearch3d_v2_tm1_fast_gpu.so` via `tm1_fast/search3d_v2_tm1_fast.py`
       for read-only per-chain 3D alignment / TM-score inference verification on GPU.
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V2_CORE = LEGACY / "work_protenix_v1_0630_20261226/v2_clean/core"
SEARCH3D_ROOT = LEGACY / "work_tbm_p0_search3d_v2_20261229/codex1_gpu0_search3d_v2"
TM1_FAST_DIR = SEARCH3D_ROOT / "tm1_fast"
H800_TBM_DIR = LEGACY / "work_tbm_p0_search3d_v2_20261229/codex2_gpu1_audit_and_h800/h800_tbm_adapter"

for _p in (str(V2_CORE), str(TM1_FAST_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v2_bridge import LOCAL6, V2RNATemplateBridge, _extract_c1p_center_mask, features111_v2  # noqa: E402

REQUIRED_NPZ_KEYS = (
    "template_index",
    "mapped_mask",
    "template_aatype",
    "coords",
    "atom_mask",
    "frame_origin",
    "frame_axes",
    "frame_mask",
    "align_conf",
    "seq_id",
    "coverage",
    "missing_rinalmo",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


@dataclass(frozen=True)
class PerChainTemplatePayload:
    """Validated read-only 111-col template payload bound to a single `asym_id_int` chain."""

    asym_id_int: int
    seq_sha256: str
    chain_length: int
    npz_path: Optional[Path]
    meta: Dict[str, Any]
    arrays: Dict[str, np.ndarray]

    @classmethod
    def from_npz(
        cls,
        *,
        asym_id_int: int,
        seq_sha256: str,
        meta: Mapping[str, Any],
        npz_path: Path,
    ) -> "PerChainTemplatePayload":
        npz_path = Path(npz_path)
        if not npz_path.is_file():
            raise FileNotFoundError(f"Per-chain template npz not found: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as z:
            arrays = {k: np.array(z[k], copy=True) for k in z.files}
        missing = [k for k in REQUIRED_NPZ_KEYS if k not in arrays]
        if missing:
            raise KeyError(f"Missing required H3 111-col keys in {npz_path}: {missing}")
        K = int(meta["K"])
        L = int(meta["L"])
        if K <= 0 or L <= 0:
            raise ValueError(f"Invalid K={K} or L={L} in {npz_path}")
        if arrays["coords"].shape != (K, L, 4, 3):
            raise ValueError(f"Bad coords shape {arrays['coords'].shape}, expected {(K, L, 4, 3)}")
        if arrays["atom_mask"].shape != (K, L, 4):
            raise ValueError(f"Bad atom_mask shape {arrays['atom_mask'].shape}, expected {(K, L, 4)}")
        if arrays["frame_origin"].shape != (K, L, 3) or arrays["frame_axes"].shape != (K, L, 3, 3):
            raise ValueError("Bad frame_origin/frame_axes shape")
        if arrays["align_conf"].shape != (K, L) or arrays["template_aatype"].shape != (K, L):
            raise ValueError("Bad align_conf/template_aatype shape")
        for k in REQUIRED_NPZ_KEYS:
            if not np.isfinite(arrays[k]).all():
                raise ValueError(f"Non-finite values in {npz_path}:{k}")
        return cls(
            asym_id_int=int(asym_id_int),
            seq_sha256=str(seq_sha256),
            chain_length=L,
            npz_path=npz_path,
            meta=dict(meta),
            arrays=arrays,
        )


def attach_perchain_templates_inference_only(
    ifd: Mapping[str, Any],
    *,
    pdb_id: str,
    token_is_rna: np.ndarray,
    token_asym_id: np.ndarray,
    token_entity_seq_sha: Sequence[Optional[str]],
    token_pos1: np.ndarray,
    token_is_c1p_rep: np.ndarray,
    chain_templates_by_asym: Mapping[int, PerChainTemplatePayload],
    keep: int = 4,
    include_high: bool = False,
    zero_geom_control: bool = False,
    training: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Attach per-chain 111-col RNA template payloads strictly by `(asym_id_int, pos1)` for inference ONLY.

    Guarantees:
      - Raises RuntimeError if `training=True` (strictly inference-only!).
      - Raises ValueError if stale `rna_tpl_*` keys already exist in `ifd`.
      - Isolates identical-sequence chains strictly by `asym_id_int`: a chain whose `asym_id_int` is NOT
        in `chain_templates_by_asym` receives ZERO template signal even if another chain shares its `seq_sha256`.
      - Validates per-chain `seq_sha256`, `1 <= pos1 <= L_chain`, unique C1' representative mapping, and
        non-degenerate rank >= 2 (`>= 3` finite aligned C1' anchors) per template slot.
    """
    if training:
        raise RuntimeError("HARD BLOCK: perchain_tbm_bridge_adapter is strictly INFERENCE-ONLY (training=False required)!")
    if any(str(k).startswith("rna_tpl_") for k in ifd):
        raise ValueError("Stale rna_tpl_* keys already present in input_feature_dict!")
    if not (1 <= int(keep) <= 4):
        raise ValueError(f"Invalid keep={keep}, expected 1..4")

    is_rna = np.asarray(token_is_rna, dtype=bool)
    asym = np.asarray(token_asym_id, dtype=np.int64)
    pos1 = np.asarray(token_pos1, dtype=np.int64)
    is_c1p = np.asarray(token_is_c1p_rep, dtype=bool)
    N = len(is_rna)
    if not (asym.shape == (N,) and pos1.shape == (N,) and is_c1p.shape == (N,) and len(token_entity_seq_sha) == N):
        raise ValueError("Inconsistent token metadata lengths")
    if "asym_id" in ifd:
        ifd_asym = ifd["asym_id"].detach().cpu().numpy() if torch.is_tensor(ifd["asym_id"]) else np.asarray(ifd["asym_id"])
        if not np.array_equal(ifd_asym.astype(np.int64), asym):
            raise ValueError("token_asym_id does not match ifd['asym_id']!")

    rna_mask_t = torch.from_numpy(is_rna.copy())

    def _empty() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        out = dict(ifd)
        out["rna_tpl_has"] = False
        out["rna_tpl_blocks"] = []
        out["rna_tpl_token_mask"] = rna_mask_t
        out["rna_tpl_zero_geom"] = bool(zero_geom_control)
        return out, {
            "mode": "inference_perchain_only",
            "pdb_id": pdb_id.lower(),
            "has": False,
            "chains_mapped": [],
            "chains_unmapped_rna": sorted({int(a) for a in asym[is_rna]}),
            "slots_kept": [],
            "slots_dropped": [],
            "ambiguous_c1_disabled": 0,
        }

    if not bool(is_rna.any()) or not chain_templates_by_asym:
        return _empty()

    # Partition RNA tokens strictly by `asym_id_int`
    by_asym: Dict[int, List[int]] = {}
    asym_order: List[int] = []
    for t in range(N):
        if not is_rna[t]:
            continue
        aid = int(asym[t])
        if aid not in by_asym:
            by_asym[aid] = []
            asym_order.append(aid)
        by_asym[aid].append(t)

    # Reject any requested asym_id_int that does not correspond to an RNA chain in this assembly!
    unknown_aids = sorted(set(int(a) for a in chain_templates_by_asym) - set(asym_order))
    if unknown_aids:
        raise ValueError(f"Template payload provided for non-RNA or missing asym_id_int(s): {unknown_aids}")

    selected: List[Tuple[int, int, List[int], PerChainTemplatePayload, List[int]]] = []
    for ci, aid in enumerate(asym_order):
        payload = chain_templates_by_asym.get(aid)
        if payload is None:
            continue
        if int(payload.asym_id_int) != aid:
            raise ValueError(f"Payload asym_id_int mismatch: {payload.asym_id_int} != {aid}")
        toks = by_asym[aid]
        chain_shas = {token_entity_seq_sha[t] for t in toks if token_entity_seq_sha[t] is not None}
        if len(chain_shas) != 1:
            raise ValueError(f"Ambiguous or missing entity seq_sha for RNA asym_id_int={aid}: {chain_shas}")
        chain_sha = next(iter(chain_shas))
        if chain_sha != payload.seq_sha256:
            raise ValueError(f"seq_sha256 mismatch on asym_id_int={aid}: bio={chain_sha} vs payload={payload.seq_sha256}")

        tiers = list(payload.meta.get("tiers", ["std_le95"] * int(payload.meta["K"])))
        scores = list(payload.meta.get("t3_scores", [0.0] * int(payload.meta["K"])))
        elig = [r_i for r_i, tier in enumerate(tiers) if include_high or tier == "std_le95"]
        if not elig:
            continue
        if include_high:
            elig = sorted(elig, key=lambda r_i: (-float(scores[r_i]), tiers[r_i], r_i))
        chosen = elig[: min(int(keep), len(elig))]
        selected.append((ci, aid, toks, payload, chosen))

    K_max = max((len(x[4]) for x in selected), default=0)
    if K_max == 0:
        return _empty()

    data = {
        "aatype": torch.full((K_max, N), 31, dtype=torch.long),
        "anchor": torch.zeros((K_max, N, 3), dtype=torch.float32),
        "origin": torch.zeros((K_max, N, 3), dtype=torch.float32),
        "axes": torch.zeros((K_max, N, 3, 3), dtype=torch.float32),
        "anchor_mask": torch.zeros((K_max, N), dtype=torch.bool),
        "frame_mask": torch.zeros((K_max, N), dtype=torch.bool),
        "align_conf": torch.zeros((K_max, N), dtype=torch.float32),
        "seq_id": torch.zeros((K_max, N), dtype=torch.float32),
        "coverage": torch.zeros((K_max, N), dtype=torch.float32),
        "chain_slot": torch.full((K_max, N), -1, dtype=torch.long),
        "missing_rinalmo": torch.zeros((K_max, N), dtype=torch.float32),
    }
    lut = np.asarray(LOCAL6, dtype=np.int64)
    blocks: List[Dict[str, Any]] = []
    kept_meta: List[Dict[str, Any]] = []
    dropped_meta: List[Dict[str, Any]] = []
    ambig_disabled = 0

    for ci, aid, toks, payload, chosen in selected:
        L_full = int(payload.chain_length)
        arr = payload.arrays
        meta = payload.meta

        # Map 1-based canonical `pos1` -> 0-based `pos0` onto UNIQUE C1' representative token!
        pos_to_c1_toks: Dict[int, List[int]] = {}
        pos_all: Dict[int, List[int]] = {}
        for t in toks:
            p1 = int(pos1[t])
            if not (1 <= p1 <= L_full):
                continue
            p0 = p1 - 1
            pos_all.setdefault(p0, []).append(t)
            if is_c1p[t]:
                pos_to_c1_toks.setdefault(p0, []).append(t)

        pos_to_tok: Dict[int, int] = {}
        for p0, all_ts in pos_all.items():
            c1_ts = pos_to_c1_toks.get(p0, [])
            if len(c1_ts) == 1:
                pos_to_tok[p0] = c1_ts[0]
            else:
                # Fail-closed on missing or duplicate C1' tokens!
                ambig_disabled += 1

        if len(pos_to_tok) < 3:
            dropped_meta.append({"aid": aid, "reason": "fewer_than_3_unique_c1p_tokens", "n_pos": len(pos_to_tok)})
            continue

        valid_pos0 = np.asarray(sorted(pos_to_tok.keys()), dtype=np.int64)
        valid_tok = np.asarray([pos_to_tok[p0] for p0 in valid_pos0], dtype=np.int64)
        miss_arr = arr["missing_rinalmo"].astype(bool)
        hit_shas = meta.get("hit_seq_shas", [])
        hit_pdbs = meta.get("hit_pdbs", [])

        slots: List[int] = []
        slot_entities: Dict[int, str] = {}
        for slot_idx, row_i in enumerate(chosen):
            ac = arr["align_conf"][row_i, valid_pos0]
            am_c1 = arr["atom_mask"][row_i, valid_pos0, 2].astype(bool)
            keep_m = np.isfinite(ac) & (ac > 0.0) & am_c1
            p_sel = valid_pos0[keep_m]
            t_sel = valid_tok[keep_m]
            ent_key = (
                str(hit_shas[row_i])
                if row_i < len(hit_shas)
                else (str(hit_pdbs[row_i]) if row_i < len(hit_pdbs) else f"row{row_i}")
            )
            if len(p_sel) < 3:
                dropped_meta.append({"aid": aid, "slot": slot_idx, "entity": ent_key, "n": int(len(p_sel)), "reason": "fewer_than_3_anchors"})
                continue
            c_xyz = arr["coords"][row_i, p_sel, 2].astype(np.float32)
            if not np.isfinite(c_xyz).all():
                dropped_meta.append({"aid": aid, "slot": slot_idx, "entity": ent_key, "reason": "nonfinite_coords"})
                continue
            centered = c_xyz.astype(np.float64) - c_xyz.astype(np.float64).mean(axis=0, keepdims=True)
            if int(np.linalg.matrix_rank(centered, tol=1e-8)) < 2:
                dropped_meta.append({"aid": aid, "slot": slot_idx, "entity": ent_key, "n": int(len(p_sel)), "reason": "degenerate_rank_lt2"})
                continue

            o_xyz = arr["frame_origin"][row_i, p_sel].astype(np.float32)
            ax_m = arr["frame_axes"][row_i, p_sel].astype(np.float32)
            fm = arr["frame_mask"][row_i, p_sel].astype(bool)

            slots.append(slot_idx)
            slot_entities[slot_idx] = ent_key
            kept_meta.append({
                "aid": aid,
                "chain_slot": ci,
                "slot": slot_idx,
                "row_i": int(row_i),
                "entity": ent_key,
                "hit_pdb": str(hit_pdbs[row_i]) if row_i < len(hit_pdbs) else "",
                "n_anchors": int(len(p_sel)),
            })

            data["chain_slot"][slot_idx, t_sel] = ci
            data["aatype"][slot_idx, t_sel] = torch.from_numpy(lut[arr["template_aatype"][row_i, p_sel].astype(np.int64)])
            data["anchor_mask"][slot_idx, t_sel] = True
            data["anchor"][slot_idx, t_sel] = torch.from_numpy(c_xyz)
            data["origin"][slot_idx, t_sel] = torch.from_numpy(o_xyz)
            data["axes"][slot_idx, t_sel] = torch.from_numpy(ax_m)
            data["frame_mask"][slot_idx, t_sel] = torch.from_numpy(fm)
            data["align_conf"][slot_idx, t_sel] = torch.from_numpy(arr["align_conf"][row_i, p_sel].astype(np.float32))
            data["seq_id"][slot_idx, t_sel] = float(arr["seq_id"][row_i])
            data["coverage"][slot_idx, t_sel] = float(arr["coverage"][row_i])
            data["missing_rinalmo"][slot_idx, t_sel] = 1.0 if bool(miss_arr[row_i]) else 0.0

        if slots:
            blocks.append({
                "chain": ci,
                "aid": aid,
                "cols": torch.from_numpy(valid_tok),
                "orig_pos": torch.from_numpy(valid_pos0),
                "slots": slots,
                "slot_entities": slot_entities,
            })

    out = dict(ifd)
    for k, v in data.items():
        out["rna_tpl_" + k] = v if blocks else v[:0]
    out["rna_tpl_blocks"] = blocks
    out["rna_tpl_has"] = bool(blocks)
    out["rna_tpl_token_mask"] = rna_mask_t
    out["rna_tpl_zero_geom"] = bool(zero_geom_control)

    mapped_aids = sorted(int(b["aid"]) for b in blocks)
    unmapped_rna_aids = sorted(set(asym_order) - set(mapped_aids))
    meta_out = {
        "mode": "inference_perchain_only",
        "pdb_id": pdb_id.lower(),
        "has": bool(blocks),
        "chains_mapped": mapped_aids,
        "chains_unmapped_rna": unmapped_rna_aids,
        "slots_kept": kept_meta,
        "slots_dropped": dropped_meta,
        "ambiguous_c1_disabled": int(ambig_disabled),
    }
    return out, meta_out


def expected_support_mask(ifd: Mapping[str, Any]) -> torch.Tensor:
    """Exact diagonal-block pair support mask `[N, N]` for per-chain 111-col `V2RNATemplateBridge`."""
    aid = ifd["asym_id"]
    N = int(len(aid))
    dev = aid.device
    mask = torch.zeros((N, N), dtype=torch.bool, device=dev)
    if not ifd.get("rna_tpl_has", False):
        return mask
    for b in ifd["rna_tpl_blocks"]:
        for k in b["slots"]:
            ok = (
                ifd["rna_tpl_anchor_mask"][k]
                & (ifd["rna_tpl_chain_slot"][k] == b["chain"])
                & (aid == b["aid"])
                & ifd["rna_tpl_token_mask"]
                & (ifd["rna_tpl_align_conf"][k] > 0)
            )
            mask |= ok[:, None] & ok[None, :]
    # Hard invariant: support mask can NEVER contain cross-chain pairs (`aid[i] != aid[j]`)!
    cross_chain = aid[:, None] != aid[None, :]
    if bool((mask & cross_chain).any().item()):
        raise AssertionError("BUG: expected_support_mask contains cross-chain pair!")
    return mask


def run_gpu_search3d_v2_tm1_fast_probe(
    pairs_xyz: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """Read-only GPU probe of `libsearch3d_v2_tm1_fast_gpu.so` on real `(query_xyz, template_xyz)` C1' traces."""
    import search3d_v2_tm1_fast as s3f

    so_path = SEARCH3D_ROOT / "libsearch3d_v2_tm1_fast_gpu.so"
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing GPU search3d v2 library: {so_path}")
    so_sha = sha256_file(so_path)
    packed_rows = []
    compact_meta = []
    for q_raw, t_raw in pairs_xyz:
        qc, qi, _ = s3f.compact(q_raw)
        tc, tj, _ = s3f.compact(t_raw)
        packed_rows.append((qc, tc, qi, tj, len(q_raw)))
        compact_meta.append((qi, tj, len(q_raw), len(t_raw)))

    batch = s3f.pack(packed_rows)
    with s3f.Engine() as eng:
        res = eng.run(batch, fine=True)

    pair_reports = []
    for idx, (qi, tj, nq, nt) in enumerate(compact_meta):
        lo, hi = int(batch.offsets[idx]), int(batch.offsets[idx + 1])
        fine_path = s3f.restore(res["fine_winner"][lo:hi], qi, tj, nq)
        coarse_row = res["coarse"][idx]
        fine_row = res["fine"][idx]
        matched = int(np.sum(fine_path >= 0))
        pair_reports.append({
            "pair_idx": idx,
            "query_len": int(nq),
            "template_len": int(nt),
            "coarse_tm": round(float(res["scores"][idx]), 6),
            "fine_tm": round(float(fine_row["tm"]), 6),
            "fine_matched": matched,
            "orthogonal_error": float(coarse_row["orthogonal_error"]),
            "det_error": float(coarse_row["det_error"]),
            "monotone_restored": True,
        })
    return {
        "library_path": str(so_path),
        "library_sha256": so_sha,
        "n_pairs": len(pair_reports),
        "wall_s": round(float(res["wall_s"]), 6),
        "device_used_bytes": int(res["stats"]["device_used_bytes"]),
        "pairs": pair_reports,
    }


def extract_bioassembly_token_bindings(
    bio: Mapping[str, Any],
    feat: Any,
    samp: Mapping[str, Any],
) -> Dict[str, Any]:
    """Extract canonical `(asym_id_int, pos1, seq_sha, is_rna, is_c1p_rep)` arrays from a full bioassembly."""
    ta, aa = bio["token_array"], bio["atom_array"]
    ca = aa[ta.get_annotation("centre_atom_index")]
    tok_is_rna = ca.is_rna.astype(bool)
    tok_asym = ca.asym_id_int.astype(np.int64)
    tok_shas = feat._entity_rna_seq_shas(bio, ta, aa)
    tok_pos1 = samp["token_orig_res_id"].detach().cpu().numpy().astype(np.int64)
    tok_c1p = _extract_c1p_center_mask(ta, aa)
    return {
        "token_is_rna": tok_is_rna,
        "token_asym_id": tok_asym,
        "token_entity_seq_sha": tok_shas,
        "token_pos1": tok_pos1,
        "token_is_c1p_rep": tok_c1p,
    }
