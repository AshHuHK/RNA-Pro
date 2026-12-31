#!/usr/bin/env python3
"""Physically Zero-MSA RFMcoFold-v4 OOF / Eval 2D Prior Provider for RNA-Pro V3 Stage 1.

Supports:
  - Unified joint assembly `.npz` for ALL <= 1,500 PDBs (single-chain AND multi-chain!):
      * layout_len <= 1,024: full joint RFM-v4 prior (`window_mode == "full"`)
      * 1,025 <= layout_len <= 1,500: right-aligned 1024/512 sliding-window prior (`window_mode == "window_1024_512_right"`),
        preserving explicit `rfm_valid == False` on unobserved cross-corner pairs!
      * layout_len > 1,500: feature OFF (`forbidden_rfm_reads == 0`, 3D sample retained 100%).
  - Strict OOF binding in `train_oof` mode: verifies `teacher == f"fold{fold_by_pdb[p]}"` and file SHA-256.
  - Strict `msa_policy == "PHYSICALLY_DISABLED_ZERO_MSA_V4"` verification on every loaded `.npz`.
  - Structured degree/distance-preserving 2D corruption (`p_corrupt`) restricted strictly to observed `rfm_valid` pairs.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
DEV_WB = V2 / "dev_post_waveB"
for _p in (str(V2 / "core"), str(DEV_WB)):
    if _p not in sys.path:
        sys.path.append(_p)

from corrupted_2d_aug import corrupt_rfm_pair_degree_distance_preserving  # noqa: E402

EXPECTED_MSA_POLICY = "PHYSICALLY_DISABLED_ZERO_MSA_V4"


class _VerifiedV4NPZCache:
    """Byte-SHA verified LRU cache for RFM-v4 assembly `.npz` files."""

    def __init__(self, maxsize: int = 1024) -> None:
        self.maxsize = int(maxsize)
        self._store: Dict[Tuple[str, str], Tuple[Dict[str, np.ndarray], str]] = {}

    def get(self, path_str: str, expected_sha: str) -> Tuple[Dict[str, np.ndarray], str, bool]:
        key = (path_str, expected_sha)
        if key in self._store:
            val = self._store.pop(key)
            self._store[key] = val
            return val[0], val[1], True
        raw = Path(path_str).read_bytes()
        act_sha = hashlib.sha256(raw).hexdigest()
        if act_sha != expected_sha:
            raise ValueError(f"RFM-v4 NPZ SHA mismatch on {path_str}: {act_sha} != {expected_sha}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        if len(self._store) >= self.maxsize:
            self._store.pop(next(iter(self._store)))
        self._store[key] = (data, act_sha)
        return data, act_sha, False


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class RFMv4PriorProvider:
    """Physically zero-MSA RFMcoFold-v4 2D prior provider (`train_oof` or `eval_full`)."""

    def __init__(
        self,
        *,
        mode: str,  # "train_oof" | "eval_full"
        bindings_json: Path,
        folds_jsonl: Optional[Path] = None,
        audit_log_path: Optional[Path] = None,
        max_cache_items: int = 1024,
    ) -> None:
        if mode not in ("train_oof", "eval_full"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.bindings_json = Path(bindings_json)
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        self._npz_cache = _VerifiedV4NPZCache(maxsize=max_cache_items)

        assert self.bindings_json.is_file(), f"Missing RFM-v4 bindings json: {self.bindings_json}"
        self.bindings_sha256 = _file_sha256(self.bindings_json)
        obj = json.loads(self.bindings_json.read_text(encoding="utf-8"))
        self.bindings: Dict[str, Dict[str, Any]] = obj["bindings"] if "bindings" in obj else obj

        self.expected_route: Dict[str, str] = {}
        if self.mode == "train_oof":
            assert folds_jsonl is not None and Path(folds_jsonl).is_file(), "train_oof requires frozen folds.jsonl"
            self.folds_sha256 = _file_sha256(Path(folds_jsonl))
            for ln in Path(folds_jsonl).open():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                p = row["pdb_id"].lower()
                view = str(row.get("view", "full"))
                self.expected_route[p] = "OFF" if view == "OFF" else f"fold{int(row['fold'])}"
        else:
            self.folds_sha256 = "EVAL_FULL"

        if self.mode == "train_oof":
            from guard351 import exact_bindings, reference
            if self.folds_sha256 != reference()["folds"]:
                raise ValueError("Unexpected folds")
            exact_bindings(self.bindings, self.expected_route)
        self.read_counts: Counter = Counter()
        self.forbidden_rfm_reads: int = 0
        self.verification_failures: int = 0

    def _write_audit(self, entry: Dict[str, Any]) -> None:
        if self.audit_log_path is None:
            return
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_log_path.open("a", encoding="utf-8") as af:
            af.write(json.dumps(entry, sort_keys=True) + "\n")

    def build_cond(
        self,
        *,
        pdb_id: str,
        orig_n_rna_chains: int,
        n_tokens: int,
        token_is_rna: np.ndarray,
        token_asym_id: np.ndarray,
        token_entity_seq_sha: Sequence[Optional[str]],
        token_orig_res_pos: np.ndarray,
        enabled: bool = True,
        slot_tag: str = "",
        corrupt_rng: Optional[np.random.Generator] = None,
        p_corrupt: float = 0.0,
    ) -> Dict[str, Any]:
        p = pdb_id.lower()
        is_rna = np.asarray(token_is_rna, dtype=bool)
        if (not enabled) or (not bool(is_rna.any())):
            self.read_counts["disabled_or_dropped"] += 1
            return {
                "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                "prior_source": "disabled_or_dropped", "rfm_used": False,
                "corrupted": False, "swap_frac": 0.0,
            }

        if self.mode == "train_oof":
            exp_t = self.expected_route[p]
            if exp_t == "OFF":
                self.read_counts["gt1500_off_bypass"] += 1
                return {
                    "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                    "prior_source": "gt1500_off_bypass", "rfm_used": False,
                    "corrupted": False, "swap_frac": 0.0,
                }
        else:
            exp_t = "full"

        vb = self.bindings.get(p)
        if vb is None:
            if self.mode == "train_oof":
                raise ValueError(f"Eligible OOF prior missing for {p}")
            self.read_counts["missing_binding_bypass"] += 1
            return {
                "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                "prior_source": "missing_binding_bypass", "rfm_used": False,
                "corrupted": False, "swap_frac": 0.0,
            }

        if str(vb["teacher"]) != exp_t:
            self.forbidden_rfm_reads += 1
            raise RuntimeError(f"RFM-v4 OOF teacher mismatch on {p}: got {vb['teacher']} != expected {exp_t}")

        z, act_sha, cache_hit = self._npz_cache.get(str(vb["npz_path"]), str(vb["file_sha256"]))
        if not cache_hit:
            from guard351 import check_npz
            check_npz(z, vb)
        if str(z["msa_policy"].item()) != EXPECTED_MSA_POLICY:
            self.forbidden_rfm_reads += 1
            raise RuntimeError(f"MSA policy violation on {p}: {z['msa_policy'].item()}")
        if str(z["teacher"].item()) != exp_t:
            self.forbidden_rfm_reads += 1
            raise RuntimeError(f"NPZ internal teacher mismatch on {p}: {z['teacher'].item()} != {exp_t}")

        L = int(n_tokens)
        asym = np.asarray(token_asym_id, dtype=np.int64)
        orig_pos = np.asarray(token_orig_res_pos, dtype=np.int64)
        by_asym: Dict[int, List[int]] = defaultdict(list)
        asym_order: List[int] = []
        for t in range(L):
            if not is_rna[t]:
                continue
            aid = int(asym[t])
            if aid not in by_asym:
                asym_order.append(aid)
            by_asym[aid].append(t)

        rmap = json.loads(z["residue_map"].item())
        src_co = json.loads(z["chain_order"].item())
        src_by_ch: Dict[str, Dict[int, int]] = defaultdict(dict)
        for idx_s, (ch_id, pos1) in enumerate(rmap):
            src_by_ch[ch_id][int(pos1) - 1] = idx_s

        asym_to_src_ch = {int(aid_t): src_co[int(si)] for aid_t, si in zip(vb["target_asym_id_ints"], vb["src_indices_in_target_order"])}
        asym_to_exp_sha = {int(aid_t): str(cs) for aid_t, cs in zip(vb["target_asym_id_ints"], vb["target_chain_shas"])}
        asym_to_exp_len = {int(aid_t): int(cl) for aid_t, cl in zip(vb["target_asym_id_ints"], vb["target_chain_lengths"])}

        tok_to_src: Dict[int, int] = {}
        for aid in asym_order:
            if aid not in asym_to_src_ch:
                self.verification_failures += 1
                raise RuntimeError(f"v4 binding missing asym {aid} on {p}")
            cmap = src_by_ch[asym_to_src_ch[aid]]
            exp_csha = asym_to_exp_sha[aid]
            exp_clen = asym_to_exp_len[aid]
            for t in by_asym[aid]:
                if token_entity_seq_sha[t] != exp_csha:
                    self.verification_failures += 1
                    raise RuntimeError(f"v4 binding seq_sha mismatch on {p} aid={aid}")
                p0 = int(orig_pos[t])
                if not (0 <= p0 < exp_clen) or (p0 not in cmap):
                    self.verification_failures += 1
                    raise RuntimeError(f"v4 binding pos OOB on {p} aid={aid} pos={p0}")
                tok_to_src[t] = cmap[p0]

        pair_out = np.zeros((L, L, 24), dtype=np.float32)
        valid_out = np.zeros((L, L), dtype=np.float32)
        if len(tok_to_src) >= 4:
            dst_idx = np.asarray(sorted(tok_to_src.keys()), dtype=np.int64)
            src_idx = np.asarray([tok_to_src[t] for t in dst_idx], dtype=np.int64)
            if len(np.unique(src_idx)) >= 4:
                pair_out[np.ix_(dst_idx, dst_idx)] = z["rfm_pair"][np.ix_(src_idx, src_idx)].astype(np.float32)
                v_sub = z["rfm_valid"][np.ix_(src_idx, src_idx)].astype(np.float32)
                v_sub[src_idx[:, None] == src_idx[None, :]] = 0.0
                valid_out[np.ix_(dst_idx, dst_idx)] = v_sub
                np.fill_diagonal(valid_out, 0.0)

        if not valid_out.any():
            self.read_counts["lt4_or_empty_valid"] += 1
            return {
                "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                "prior_source": "lt4_or_empty_valid", "rfm_used": False,
                "corrupted": False, "swap_frac": 0.0,
            }

        wmode = str(vb.get("window_mode", "full"))
        src_tag = f"rfmv4_nomsa_{wmode}_{exp_t}"

        corrupted = False
        swap_frac = 0.0
        stem_swaps = 0.0
        if corrupt_rng is not None and p_corrupt > 0.0 and float(corrupt_rng.random()) < float(p_corrupt):
            tfrac = float(corrupt_rng.uniform(0.25, 0.50))
            pair_out, cst = corrupt_rfm_pair_degree_distance_preserving(
                pair_out, valid_out > 0.5, corrupt_rng, target_frac=tfrac
            )
            corrupted = True
            swap_frac = float(cst.get("swap_frac", 0.0))
            stem_swaps = float(cst.get("stem_swaps", 0.0))

        self.read_counts[src_tag] += 1
        self._write_audit({
            "slot": slot_tag, "pdb": p, "teacher": exp_t, "prior_source": src_tag,
            "rfm_used": True, "n_valid_pairs": int((valid_out > 0.5).sum()),
            "corrupted": corrupted, "swap_frac": round(swap_frac, 4),
            "path": str(vb["npz_path"]), "sha256": act_sha, "cache_hit": cache_hit,
        })
        return {
            "rfm_pair": torch.from_numpy(pair_out),
            "rfm_valid": torch.from_numpy(valid_out),
            "rna_2d_available": True,
            "prior_source": src_tag,
            "rfm_used": True,
            "corrupted": corrupted,
            "swap_frac": swap_frac,
            "stem_swaps": stem_swaps,
        }
