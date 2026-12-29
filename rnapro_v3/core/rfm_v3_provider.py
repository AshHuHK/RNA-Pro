#!/usr/bin/env python3
"""Physically Zero-MSA RFMcoFold-v3 OOF / Eval 2D Prior Provider for RNA-Pro V3.

Strictly binds 4090's clean zero-MSA `oof_v3_nomsa_export/oof_v3_chain_sha256_manifest.json` +
`rfm_v3_clean_nomsa/routes.tsv`:
  - Verifies `bound_vault_sha256sums_sha256 == 70d762e8...`, `routes_tsv_sha256`, and
    `msa_policy == "PHYSICALLY_DISABLED_ZERO_MSA_CACHE"`.
  - Verifies EVERY `.npz` file SHA-256 on first load (`_VerifiedNPZCache`) and asserts
    internal `msa_policy == "PHYSICALLY_DISABLED_ZERO_MSA_CACHE"`.
  - OFF PDBs (51 PDBs in `routes.tsv`) NEVER touch any RFM file on disk (`forbidden_rfm_reads == 0`).
  - Tier 1 (optional): verified joint multi-chain assembly binding if `verified_asm_json` is supplied.
  - Tier 2 (default): strict single-RNA-chain (`orig_n_rna_chains == 1`) OOF chain lookup.
    NEVER falls back to split single-chain RFM on multi-chain RNA assemblies!
  - Preserves exact structured 2D perturbation (`corrupt_rfm_pair_degree_distance_preserving`) on
    training slots when `p_corrupt > 0`.
"""
from __future__ import annotations
import os

import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

ROOT = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
DEV_WB = V2 / "dev_post_waveB"
for _p in (str(V2 / "core"), str(DEV_WB)):
    if _p not in sys.path:
        sys.path.append(_p)

from corrupted_2d_aug import corrupt_rfm_pair_degree_distance_preserving  # noqa: E402

EXPECTED_VAULT_SHA = "70d762e8aa5f07c9b4ebc7509a29a9a9687d1cc9c43f674be54578558a2bcdba"
EXPECTED_MSA_POLICY = "PHYSICALLY_DISABLED_ZERO_MSA_CACHE"
DEFAULT_ROUTES_TSV = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa/routes.tsv"
DEFAULT_OOF_MANIFEST = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_train_run/oof_v3_nomsa_export/oof_v3_chain_sha256_manifest.json"


class _VerifiedV3NPZCache:
    """Atomic byte-SHA verified LRU cache preserving ALL RFM-v3 metadata keys (including msa_policy & teacher)."""

    def __init__(self, maxsize: int = 1024) -> None:
        self.maxsize = int(maxsize)
        self._store: Dict[Tuple[str, Optional[str]], Tuple[Dict[str, np.ndarray], str]] = {}

    def get(self, path_str: str, expected_sha: Optional[str]) -> Tuple[Dict[str, np.ndarray], str, bool]:
        key = (path_str, expected_sha)
        if key in self._store:
            val = self._store.pop(key)
            self._store[key] = val
            return val[0], val[1], True
        raw = Path(path_str).read_bytes()
        act_sha = hashlib.sha256(raw).hexdigest()
        if expected_sha is not None and act_sha != expected_sha:
            raise ValueError(f"RFM-v3 NPZ SHA mismatch on {path_str}: {act_sha} != {expected_sha}")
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


class RFMv3PriorProvider:
    """Clean physically zero-MSA RFMcoFold-v3 2D prior provider (`train_oof` or `eval_train_full`)."""

    def __init__(
        self,
        *,
        mode: str = "train_oof",  # "train_oof" | "eval_train_full"
        oof_manifest_json: Path = DEFAULT_OOF_MANIFEST,
        routes_tsv: Path = DEFAULT_ROUTES_TSV,
        verified_asm_json: Optional[Path] = None,
        audit_log_path: Optional[Path] = None,
        max_cache_items: int = 1024,
    ) -> None:
        if mode not in ("train_oof", "eval_train_full"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode
        self.oof_manifest_json = Path(oof_manifest_json)
        self.routes_tsv = Path(routes_tsv)
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        self._npz_cache = _VerifiedV3NPZCache(maxsize=max_cache_items)

        assert self.oof_manifest_json.is_file(), f"Missing RFM-v3 OOF manifest: {self.oof_manifest_json}"
        assert self.routes_tsv.is_file(), f"Missing RFM-v3 routes.tsv: {self.routes_tsv}"
        self.manifest_sha256 = _file_sha256(self.oof_manifest_json)
        self.routes_sha256 = _file_sha256(self.routes_tsv)

        man = json.loads(self.oof_manifest_json.read_text(encoding="utf-8"))
        assert man.get("version") == "250630.v3_nomsa", f"Bad RFM-v3 version: {man.get('version')}"
        assert man.get("msa_policy") == EXPECTED_MSA_POLICY, f"Bad msa_policy: {man.get('msa_policy')}"
        assert man.get("bound_vault_sha256sums_sha256") == EXPECTED_VAULT_SHA, "Vault SHA mismatch!"
        assert man.get("routes_tsv_sha256") == self.routes_sha256, "routes.tsv SHA mismatch vs manifest!"
        assert int(man.get("off_pdbs_exported_count", -1)) == 0, "OFF PDBs unexpectedly exported!"

        self.pdb_route: Dict[str, str] = {}
        with self.routes_tsv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                self.pdb_route[row["pdb_id"].strip().lower()] = row["teacher"].strip()
        assert len(self.pdb_route) == 7146, f"Expected 7,146 routes, got {len(self.pdb_route)}"

        # Index chains by (teacher, seq_sha256)
        self.chain_by_teacher_sha: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for ckey, ent in man.get("chains", {}).items():
            t = str(ent["teacher"])
            s = str(ent["seq_sha256"])
            assert t in ("v3_fold0", "v3_fold1", "v3_train_full"), f"Unexpected teacher {t} in manifest!"
            key = (t, s)
            assert key not in self.chain_by_teacher_sha, f"Duplicate (teacher, seq_sha) in manifest: {key}"
            self.chain_by_teacher_sha[key] = {
                "ckey": ckey,
                "teacher": t,
                "seq_sha256": s,
                "len": int(ent["len"]),
                "path": str(ent["path"]),
                "sha256": str(ent["sha256"]),
            }

        self.verified_asm: Dict[str, Dict[str, Any]] = {}
        if verified_asm_json is not None and Path(verified_asm_json).is_file():
            self.verified_asm = json.loads(Path(verified_asm_json).read_text(encoding="utf-8"))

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
                "rfm_pair": None,
                "rfm_valid": None,
                "rna_2d_available": False,
                "prior_source": "disabled_or_dropped",
                "rfm_used": False,
                "corrupted": False,
                "swap_frac": 0.0,
            }

        if self.mode == "train_oof":
            dec = self.pdb_route.get(p, "OFF")
            if dec == "OFF" or dec not in ("v3_fold0", "v3_fold1", "v3_train_full"):
                self.read_counts["oof_off_bypass"] += 1
                self._write_audit({"slot": slot_tag, "pdb": p, "decision": dec, "prior_source": "oof_off_bypass", "rfm_used": False})
                return {
                    "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                    "prior_source": "oof_off_bypass", "rfm_used": False, "corrupted": False, "swap_frac": 0.0,
                }
        else:
            dec = "v3_train_full"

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

        pair_out = np.zeros((L, L, 24), dtype=np.float32)
        valid_out = np.zeros((L, L), dtype=np.float32)
        src_tag = "bypass"
        files_used: List[Dict[str, Any]] = []

        # Tier 1: Optional verified joint multi-chain assembly binding
        if p in self.verified_asm:
            vb = self.verified_asm[p]
            assert vb["teacher"] == dec, f"Asm binding teacher mismatch on {p}: {vb['teacher']} != {dec}"
            z, act_sha, cache_hit = self._npz_cache.get(str(vb["npz_path"]), str(vb["file_sha256"]))
            assert str(z["msa_policy"].item()) == EXPECTED_MSA_POLICY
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
                    raise RuntimeError(f"v3 asm binding missing asym {aid} on {p}")
                cmap = src_by_ch[asym_to_src_ch[aid]]
                exp_csha = asym_to_exp_sha[aid]
                exp_clen = asym_to_exp_len[aid]
                for t in by_asym[aid]:
                    if token_entity_seq_sha[t] != exp_csha:
                        self.verification_failures += 1
                        raise RuntimeError(f"v3 asm binding seq_sha mismatch on {p} aid={aid}")
                    p0 = int(orig_pos[t])
                    if not (0 <= p0 < exp_clen) or (p0 not in cmap):
                        self.verification_failures += 1
                        raise RuntimeError(f"v3 asm binding pos OOB on {p} aid={aid} pos={p0}")
                    tok_to_src[t] = cmap[p0]
            if len(tok_to_src) >= 4:
                dst_idx = np.asarray(sorted(tok_to_src.keys()), dtype=np.int64)
                src_idx = np.asarray([tok_to_src[t] for t in dst_idx], dtype=np.int64)
                pair_out[np.ix_(dst_idx, dst_idx)] = z["rfm_pair"][np.ix_(src_idx, src_idx)].astype(np.float32)
                valid_out[np.ix_(dst_idx, dst_idx)] = z["rfm_valid"][np.ix_(src_idx, src_idx)].astype(np.float32)
                np.fill_diagonal(valid_out, 0.0)
                if valid_out.any():
                    src_tag = f"rfmv3_nomsa_asm_{dec}"
                    files_used.append({"kind": "asm", "path": str(vb["npz_path"]), "sha256": act_sha, "cache_hit": cache_hit})

        # Tier 2: Strict single-RNA-chain verified RFM-v3 OOF cache (ZERO split-chain fallback on multi-chain!)
        elif orig_n_rna_chains == 1 and len(asym_order) == 1:
            aid = asym_order[0]
            toks = by_asym[aid]
            uniq_shas = {token_entity_seq_sha[t] for t in toks}
            if len(toks) >= 4 and len(uniq_shas) == 1 and (None not in uniq_shas) and ("" not in uniq_shas):
                sha = next(iter(uniq_shas))
                assert sha is not None
                ent = self.chain_by_teacher_sha.get((dec, sha))
                if ent is not None:
                    exp_len = int(ent["len"])
                    assert ent["teacher"] == dec and ent["seq_sha256"] == sha
                    if all(0 <= int(orig_pos[t]) < exp_len for t in toks):
                        z, act_sha, cache_hit = self._npz_cache.get(str(ent["path"]), str(ent["sha256"]))
                        assert str(z["msa_policy"].item()) == EXPECTED_MSA_POLICY, f"MSA policy violation in {ent['path']}!"
                        assert str(z["teacher"].item()) == dec, f"Teacher mismatch in {ent['path']}!"
                        assert z["rfm_pair"].shape[:2] == (exp_len, exp_len)
                        dst_i = np.asarray(toks, dtype=np.int64)
                        src_i = np.asarray([int(orig_pos[t]) for t in toks], dtype=np.int64)
                        pair_out[np.ix_(dst_i, dst_i)] = z["rfm_pair"][np.ix_(src_i, src_i)].astype(np.float32)
                        valid_out[np.ix_(dst_i, dst_i)] = z["rfm_valid"][np.ix_(src_i, src_i)].astype(np.float32)
                        np.fill_diagonal(valid_out, 0.0)
                        if valid_out.any():
                            src_tag = f"rfmv3_nomsa_chain_{dec}"
                            files_used.append({"kind": "chain", "path": str(ent["path"]), "sha256": act_sha, "cache_hit": cache_hit})
        elif orig_n_rna_chains >= 2:
            src_tag = "multichain_no_split_bypass"

        if not valid_out.any():
            self.read_counts[src_tag] += 1
            self._write_audit({"slot": slot_tag, "pdb": p, "decision": dec, "prior_source": src_tag, "rfm_used": False, "files": []})
            return {
                "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                "prior_source": src_tag, "rfm_used": False, "corrupted": False, "swap_frac": 0.0,
            }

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
            "slot": slot_tag, "pdb": p, "decision": dec, "prior_source": src_tag,
            "rfm_used": True, "n_valid_pairs": int((valid_out > 0.5).sum()),
            "corrupted": corrupted, "swap_frac": round(swap_frac, 4), "files": files_used,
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
