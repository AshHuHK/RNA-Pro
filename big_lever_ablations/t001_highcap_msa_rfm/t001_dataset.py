#!/usr/bin/env python3
"""T001 Paired Dataset, Clean Covalent O3'-P Extractor, Audited Native RNA MSA (50% Online Dropout),
and V4 Multi-Chain RFMcoFold 2D Provider (with Structured 2D Perturbation + Zero Split-Chain Fallback).

Implements 100% of B-Codex #1 §2 + B-Codex #2 §2 + agy_main §3 contracts:
  1. Clean Covalent `O3'-P` bonds directly from `atom_array.bonds` (RNA residues, both atoms resolved,
     deduplicated), with training-only `1.45 <= d_GT <= 1.78 A` filtering! Evaluation returns BOTH
     legacy consecutive-token pairs (`1,613` on D) AND covalent pairs (`1,622` on D) with ZERO `d_GT` filtering!
  2. Dual `MSAFeaturizer` (`rna_on` vs `rna_off`) using identical Protein MSA config and B-side audited
     `RT/rna_msa` whitelist (or Server A `d2025h2_rna_msa/` for D=2025H2 eval). Independent per-slot 50%
     online RNA MSA dropout identical on GPU 0 and GPU 1; `depth_feat` computed strictly from native
     `rna_unpair_num_alignments` (`max(0, int(count) - 1)` -> `min(1.0, log1p(n) / log1p(16384))`).
  3. `T001RFMPriorProvider` (GPU 1 ONLY; GPU 0 never constructs it and performs 0 RFM/Vienna reads!):
       - Verifies ALL cross-table SHA-256 digests (`oof_ledger_v3.tsv`, `verified_assembly_bindings_v3.json`,
         `chain_sha256_manifest_v3.json`, `oof_ledger_summary_v3.json`, `verified_assembly_bindings_v4_nodeB.json`,
         `export_audit_413.json`).
       - Uses 526 verified joint multi-chain assemblies (113 v3 + 413 v4_nodeB); NEVER falls back to
         split single-chain RFM on multi-chain assemblies (including the 6 over-cap >512 ones!).
       - Pure clean RFMcoFold 2D (default `allow_vienna_fallback=False`) + independent 2D dropout (`p_drop_2d=0.25`)
         + conditional `corrupted_2d_aug.py` (`p_corrupt=0.20`, `target_frac ~ U[0.25, 0.50]`).
       - Supports `mode="train_oof"`, `mode="inner_oof_eval"` (OOF decisions, no dropout/corrupt!),
         and `mode="dev_eval"` (`D=2025H2` wave3 flagship!).
  4. Emits per-slot `input_sha256` over cropped tokens, MSA tensor, RNA MSA toggle, and crop metadata so
     strict pairing between GPU 0 (`U-NoRFM`) and GPU 1 (`U-CleanRFM`) is cryptographically verifiable!
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2_DATA = ROOT / "work_phase2_20261225/p2_data"
DEV_WB = V2 / "dev_post_waveB"
DATA_PREP = ROOT / "work_nodeB/T001_highcap_msa_rfm/data_prep"
for _p in (str(V2 / "core"), str(P2_DATA), str(DEV_WB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from corrupted_2d_aug import corrupt_rfm_pair_degree_distance_preserving  # noqa: E402
from p2_assembly_dataset import (  # noqa: E402
    DataPipeline,
    Featurizer,
    MSAFeaturizer,
    Phase2BioassemblyFeaturizer,
    RT,
    StrictCutoffTemplateFeaturizer,
    data_type_transform,
    dict_to_tensor,
    extract_gap_free_o3p_and_rna_geom,
    make_dummy_feature,
    normalize_rna_seq,
    rna_seq_sha256,
)
from v2_dataset import _VerifiedNPZCache, crop_bioassembly_v2, det_rng  # noqa: E402

GLOBAL_CUTOFF_250630 = "2025-06-30"


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def extract_o3p_covalent_and_legacy(
    token_array: Any,
    atom_array: Any,
    *,
    training: bool,
    gt_min_d: float = 1.45,
    gt_max_d: float = 1.78,
) -> Dict[str, Any]:
    """Extract legacy consecutive-token O3'-P pairs AND exact covalent `atom_array.bonds` O3'-P pairs.

    In `training=True`, `train_o3p_pairs` filters covalent pairs strictly to `gt_min_d <= d_GT <= gt_max_d`
    (eliminating non-covalent chain breaks & 2'-5' linkages from bond supervision).
    In `training=False` (eval), NEVER filters by GT distance — returns BOTH legacy and covalent denominators!
    """
    base_geom = extract_gap_free_o3p_and_rna_geom(token_array, atom_array)
    legacy_pairs = base_geom["valid_o3p_pairs"].numpy().astype(np.int64).reshape(-1, 2)

    names = atom_array.atom_name
    resolved = atom_array.is_resolved.astype(bool)
    is_rna = atom_array.is_rna.astype(bool)
    coords = atom_array.coord.astype(np.float32)

    cov_set: Set[Tuple[int, int]] = set()
    if getattr(atom_array, "bonds", None) is not None:
        raw_bonds = atom_array.bonds.as_array()
        if raw_bonds.size > 0:
            for a, b in raw_bonds[:, :2]:
                i, j = int(a), int(b)
                ni, nj = str(names[i]).strip(), str(names[j]).strip()
                if nj == "O3'" and ni == "P":
                    i, j = j, i
                    ni, nj = nj, ni
                if ni == "O3'" and nj == "P" and is_rna[i] and is_rna[j] and resolved[i] and resolved[j]:
                    cov_set.add((i, j))

    cov_sorted = sorted(cov_set)
    cov_arr = np.asarray(cov_sorted, dtype=np.int64).reshape(-1, 2) if cov_sorted else np.zeros((0, 2), dtype=np.int64)

    if training and len(cov_arr) > 0:
        d_gt = np.linalg.norm(coords[cov_arr[:, 0]] - coords[cov_arr[:, 1]], axis=-1)
        ok_gt = np.isfinite(d_gt) & (d_gt >= float(gt_min_d)) & (d_gt <= float(gt_max_d))
        train_arr = cov_arr[ok_gt]
        n_filtered_out = int((~ok_gt).sum())
    else:
        train_arr = cov_arr
        n_filtered_out = 0

    return {
        "legacy_o3p_pairs": torch.from_numpy(legacy_pairs),
        "covalent_o3p_pairs": torch.from_numpy(cov_arr),
        "train_o3p_pairs": torch.from_numpy(train_arr),
        "n_legacy_o3p": int(len(legacy_pairs)),
        "n_covalent_o3p": int(len(cov_arr)),
        "n_train_o3p": int(len(train_arr)),
        "n_gt_filtered_out": n_filtered_out,
        "token_orig_res_pos": base_geom["token_orig_res_pos"],
        "token_seq_id": base_geom["token_seq_id"],
        "token_asym_id": base_geom["token_asym_id"],
        "token_is_rna": base_geom["token_is_rna"],
        "atom_indices": base_geom["atom_indices"],
    }


class T001RFMPriorProvider:
    """Zero-leakage RFMcoFold-250630 2D provider for GPU 1 (`U-CleanRFM`) with v4 526 multi-chain bindings
    and ZERO split-chain fallback on multi-chain assemblies."""

    def __init__(
        self,
        *,
        mode: str,  # "train_oof" | "inner_oof_eval" | "dev_eval"
        ledger_tsv: Path = V2 / "oof/oof_ledger_v3.tsv",
        verified_asm_v3_json: Path = V2 / "oof/verified_assembly_bindings_v3.json",
        verified_asm_v4_json: Path = DATA_PREP / "oof_multichain_413/verified_assembly_bindings_v4_nodeB.json",
        export_audit_413_json: Path = DATA_PREP / "oof_multichain_413/export_audit_413.json",
        teacher_meta_json: Path = V2 / "oof/oof_ledger_summary_v3.json",
        chain_manifest_json: Path = V2 / "oof/chain_sha256_manifest_v3.json",
        dev_chain_dir: Path = V1 / "dev_rfm_cache/chains",
        dev_assembly_index: Path = V1 / "dev_rfm_cache/assembly_index.json",
        audit_log_path: Optional[Path] = None,
    ) -> None:
        if mode not in ("train_oof", "inner_oof_eval", "dev_eval"):
            raise ValueError(f"Invalid mode: {mode}")
        self.mode = mode
        self.dev_chain_dir = Path(dev_chain_dir)
        self.audit_log_path = Path(audit_log_path) if audit_log_path else None
        self._npz_cache = _VerifiedNPZCache(maxsize=512)

        self.pdb_decision: Dict[str, str] = {}
        self.pdb_meta: Dict[str, Dict[str, Any]] = {}
        self.verified_asm: Dict[str, Dict[str, Any]] = {}
        self.signed_chains: Dict[str, Dict[str, Any]] = {}
        self.rejected_assemblies: Set[str] = set()
        self.dev_asm_map: Dict[str, str] = {}

        if mode in ("train_oof", "inner_oof_eval"):
            # Mandatory cross-table SHA verification (never skip original v3 cross-checks!)
            ledger_sha = _file_sha256(ledger_tsv)
            v3_sha = _file_sha256(verified_asm_v3_json)
            v4_sha = _file_sha256(verified_asm_v4_json)
            cm = json.loads(chain_manifest_json.read_text())
            tmeta = json.loads(teacher_meta_json.read_text())
            aud413 = json.loads(export_audit_413_json.read_text())

            assert cm["ledger_sha256"] == ledger_sha, "v3 chain_manifest ledger SHA mismatch!"
            assert cm["verified_asm_sha256"] == v3_sha, "v3 chain_manifest v3_asm SHA mismatch!"
            assert tmeta["ledger_sha256"] == ledger_sha and tmeta["verified_asm_sha256"] == v3_sha
            assert aud413["base_tables_sha256"]["oof_ledger_v3.tsv"] == ledger_sha
            assert aud413["base_tables_sha256"]["verified_assembly_bindings_v3.json"] == v3_sha
            assert aud413["outputs_sha256"]["verified_assembly_bindings_v4_nodeB.json"] == v4_sha

            with ledger_tsv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    p = row["pdb"].strip().lower()
                    dec = row["decision"].strip()
                    self.pdb_decision[p] = dec
                    self.pdb_meta[p] = {
                        "decision": dec,
                        "n_closure_blocks": int(row.get("n_closure_blocks", 0) or 0),
                        "closure_splits": row.get("closure_splits", ""),
                        "binding_status": row.get("binding_status", ""),
                    }
            self.rejected_assemblies = {str(x).lower() for x in cm.get("rejected_assemblies", [])}
            self.signed_chains = cm.get("chains", {})
            self.verified_asm = json.loads(verified_asm_v4_json.read_text())
            assert len(self.verified_asm) == 526, f"Expected 526 v4 bindings, got {len(self.verified_asm)}"

            # Verify EVERY v4 assembly binding matches ledger decision & is not rejected!
            for vp, vb in self.verified_asm.items():
                if vp in self.rejected_assemblies or self.pdb_decision.get(vp) != vb.get("teacher"):
                    raise ValueError(f"v4 binding {vp} inconsistent with oof_ledger_v3 / rejected set!")
            for rp in self.rejected_assemblies:
                if self.pdb_decision.get(rp, "VIENNA_OR_OFF") != "VIENNA_OR_OFF":
                    raise ValueError(f"Rejected assembly {rp} not OFF in ledger!")
        else:
            self.dev_asm_map = json.loads(dev_assembly_index.read_text())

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

        # Reject forbidden / VIENNA_OR_OFF BEFORE touching any RFM file on disk!
        if self.mode in ("train_oof", "inner_oof_eval"):
            dec = self.pdb_decision.get(p, "VIENNA_OR_OFF")
            if p in self.rejected_assemblies or dec not in ("fold0_teacher", "fold1_teacher", "wave3_flagship_unseen"):
                self.read_counts["oof_off_bypass"] += 1
                self._write_audit({"slot": slot_tag, "pdb": p, "decision": dec, "prior_source": "oof_off_bypass", "rfm_used": False})
                return {
                    "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                    "prior_source": "oof_off_bypass", "rfm_used": False, "corrupted": False, "swap_frac": 0.0,
                }
        else:
            dec = "wave3_dev"

        pair_out = np.zeros((L, L, 24), dtype=np.float32)
        valid_out = np.zeros((L, L), dtype=np.float32)
        src_tag = "bypass"
        files_used: List[Dict[str, Any]] = []

        # Tier 1: Verified Joint Multi-Chain / Assembly Binding (OOF: 526 v4 bindings; Dev: dev_asm_map)
        if self.mode in ("train_oof", "inner_oof_eval") and p in self.verified_asm:
            vb = self.verified_asm[p]
            assert vb["teacher"] == dec
            z, act_sha, cache_hit = self._npz_cache.get(str(vb["npz_path"]), str(vb["file_sha256"]))
            rmap = json.loads(z["residue_map"].item())
            src_co = json.loads(z["chain_order"].item())
            n_rmap = len(rmap)
            assert z["rfm_pair"].shape[:2] == (n_rmap, n_rmap) and z["rfm_valid"].shape == (n_rmap, n_rmap)
            assert "model_sha256" not in z or str(z["model_sha256"].item()) == str(vb["model_sha256"])

            src_by_ch: Dict[str, Dict[int, int]] = defaultdict(dict)
            for idx_s, (ch_id, pos1) in enumerate(rmap):
                src_by_ch[ch_id][int(pos1) - 1] = idx_s
            asym_to_src_ch = {
                int(aid_t): src_co[int(src_i)]
                for aid_t, src_i in zip(vb["target_asym_id_ints"], vb["src_indices_in_target_order"])
            }
            asym_to_exp_sha = {
                int(aid_t): str(csha)
                for aid_t, csha in zip(vb["target_asym_id_ints"], vb["target_chain_shas"])
            }
            asym_to_exp_len = {
                int(aid_t): int(clen)
                for aid_t, clen in zip(vb["target_asym_id_ints"], vb["target_chain_lengths"])
            }
            tok_to_src: Dict[int, int] = {}
            for aid in asym_order:
                if aid not in asym_to_src_ch:
                    self.verification_failures += 1
                    raise RuntimeError(f"v4 binding missing asym {aid} on {p}")
                src_ch = asym_to_src_ch[aid]
                exp_csha = asym_to_exp_sha[aid]
                exp_clen = asym_to_exp_len[aid]
                cmap = src_by_ch[src_ch]
                for t in by_asym[aid]:
                    if token_entity_seq_sha[t] != exp_csha:
                        self.verification_failures += 1
                        raise RuntimeError(f"v4 binding seq_sha mismatch on {p} aid={aid}")
                    p0 = int(orig_pos[t])
                    if not (0 <= p0 < exp_clen) or (p0 not in cmap):
                        self.verification_failures += 1
                        raise RuntimeError(f"v4 binding pos OOB on {p} aid={aid} pos={p0}")
                    tok_to_src[t] = cmap[p0]

            if len(tok_to_src) >= 4:
                dst_idx = np.asarray(sorted(tok_to_src.keys()), dtype=np.int64)
                src_idx = np.asarray([tok_to_src[t] for t in dst_idx], dtype=np.int64)
                pair_out[np.ix_(dst_idx, dst_idx)] = z["rfm_pair"][np.ix_(src_idx, src_idx)]
                valid_out[np.ix_(dst_idx, dst_idx)] = z["rfm_valid"][np.ix_(src_idx, src_idx)].astype(np.float32)
                np.fill_diagonal(valid_out, 0.0)
                if valid_out.any():
                    src_tag = f"rfm250630_asm_{dec}"
                    files_used.append({"kind": "asm", "path": str(vb["npz_path"]), "sha256": act_sha, "cache_hit": cache_hit})

        elif self.mode == "dev_eval" and p in self.dev_asm_map and Path(self.dev_asm_map[p]).is_file():
            z, act_sha, cache_hit = self._npz_cache.get(self.dev_asm_map[p], None)
            rmap = json.loads(z["residue_map"].item())
            co = json.loads(z["chain_order"].item())
            cs = json.loads(z["chain_shas"].item())
            src_by_ch = defaultdict(dict)
            for idx_s, (ch_id, pos1) in enumerate(rmap):
                src_by_ch[ch_id][int(pos1) - 1] = idx_s
            src_sha_map = dict(zip(co, cs))
            used_src: Set[str] = set()
            tok_to_src = {}
            for aid in asym_order:
                toks = by_asym[aid]
                tok_sha = next((token_entity_seq_sha[t] for t in toks if token_entity_seq_sha[t]), None)
                for ch in co:
                    if ch in used_src or (tok_sha is not None and src_sha_map.get(ch) != tok_sha):
                        continue
                    used_src.add(ch)
                    cmap = src_by_ch[ch]
                    for t in toks:
                        p0 = int(orig_pos[t])
                        if p0 in cmap:
                            tok_to_src[t] = cmap[p0]
                    break
            if len(tok_to_src) >= 4:
                dst_idx = np.asarray(sorted(tok_to_src.keys()), dtype=np.int64)
                src_idx = np.asarray([tok_to_src[t] for t in dst_idx], dtype=np.int64)
                pair_out[np.ix_(dst_idx, dst_idx)] = z["rfm_pair"][np.ix_(src_idx, src_idx)]
                valid_out[np.ix_(dst_idx, dst_idx)] = z["rfm_valid"][np.ix_(src_idx, src_idx)].astype(np.float32)
                np.fill_diagonal(valid_out, 0.0)
                if valid_out.any():
                    src_tag = "rfm250630_dev_asm"
                    files_used.append({"kind": "dev_asm", "path": self.dev_asm_map[p], "sha256": act_sha, "cache_hit": cache_hit})

        # Tier 2: Single-Chain Verified RFM Cache ONLY for original single-RNA-chain assemblies!
        # (STRICT B-Codex #1 §2.5: NEVER fall back to split single-chain RFM on multi-chain assemblies!)
        elif orig_n_rna_chains == 1 and len(asym_order) == 1:
            aid = asym_order[0]
            toks = by_asym[aid]
            uniq_shas = {token_entity_seq_sha[t] for t in toks}
            if len(toks) >= 4 and len(uniq_shas) == 1 and (None not in uniq_shas) and ("" not in uniq_shas):
                sha = next(iter(uniq_shas))
                assert sha is not None
                if self.mode in ("train_oof", "inner_oof_eval"):
                    ent = self.signed_chains.get(f"{dec}|{sha}")
                    if ent is not None:
                        exp_len = int(ent["len"])
                        assert ent["teacher"] == dec and ent["seq_sha256"] == sha
                        if all(0 <= int(orig_pos[t]) < exp_len for t in toks):
                            z, act_sha, cache_hit = self._npz_cache.get(str(ent["path"]), str(ent["file_sha256"]))
                            assert z["rfm_pair"].shape[:2] == (exp_len, exp_len)
                            dst_i = np.asarray(toks, dtype=np.int64)
                            src_i = np.asarray([int(orig_pos[t]) for t in toks], dtype=np.int64)
                            pair_out[np.ix_(dst_i, dst_i)] = z["rfm_pair"][np.ix_(src_i, src_i)]
                            valid_out[np.ix_(dst_i, dst_i)] = z["rfm_valid"][np.ix_(src_i, src_i)].astype(np.float32)
                            np.fill_diagonal(valid_out, 0.0)
                            if valid_out.any():
                                src_tag = f"rfm250630_chain_{dec}"
                                files_used.append({"kind": "chain", "path": str(ent["path"]), "sha256": act_sha, "cache_hit": cache_hit})
                else:
                    cp = self.dev_chain_dir / sha[:2] / f"{sha}.npz"
                    if cp.is_file():
                        z, act_sha, cache_hit = self._npz_cache.get(str(cp), None)
                        n_src = z["rfm_pair"].shape[0]
                        vp = [(t, int(orig_pos[t])) for t in toks if 0 <= int(orig_pos[t]) < n_src]
                        if len(vp) >= 4:
                            dst_i = np.asarray([x[0] for x in vp], dtype=np.int64)
                            src_i = np.asarray([x[1] for x in vp], dtype=np.int64)
                            pair_out[np.ix_(dst_i, dst_i)] = z["rfm_pair"][np.ix_(src_i, src_i)]
                            valid_out[np.ix_(dst_i, dst_i)] = z["rfm_valid"][np.ix_(src_i, src_i)].astype(np.float32)
                            np.fill_diagonal(valid_out, 0.0)
                            if valid_out.any():
                                src_tag = "rfm250630_dev_chain"
                                files_used.append({"kind": "dev_chain", "path": str(cp), "sha256": act_sha, "cache_hit": cache_hit})
        elif orig_n_rna_chains >= 2:
            src_tag = "multichain_overcap_bypass"

        if not valid_out.any():
            self.read_counts[src_tag] += 1
            self._write_audit({"slot": slot_tag, "pdb": p, "decision": dec, "prior_source": src_tag, "rfm_used": False, "files": []})
            return {
                "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                "prior_source": src_tag, "rfm_used": False, "corrupted": False, "swap_frac": 0.0,
            }

        # Optional general structured 2D perturbation (degree + distance + LW-transpose preserving 2-switch!)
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


class T001BioassemblyFeaturizer:
    """Paired T001 featurizer: Native Protein MSA/Template + Audited Native RNA MSA (50% online dropout)
    + Clean Covalent O3'-P + Optional Clean V4 RFMcoFold 2D."""

    def __init__(
        self,
        *,
        rfm_provider: Optional[T001RFMPriorProvider] = None,
        banned_template_pdbs: Iterable[str] = (),
        rna_msa_index_json: Optional[Path] = DATA_PREP / "rt_rna_msa_whitelist_index_nodeB.json",
        rna_msa_raw_dir: Optional[Path] = RT / "rna_msa/msas",
        enable_prot_msa: bool = True,
        enable_prot_template: bool = True,
        enable_rna_msa: bool = True,
        rna_msa_drop_prob: float = 0.50,
        rfm_drop_prob: float = 0.25,
        rfm_corrupt_prob: float = 0.20,
        stage: str = "train",
        ref_pos_augment: bool = True,
        global_cutoff_date: str = GLOBAL_CUTOFF_250630,
    ) -> None:
        self.rfm_provider = rfm_provider
        self.enable_prot_msa = bool(enable_prot_msa)
        self.enable_prot_template = bool(enable_prot_template)
        self.enable_rna_msa = bool(enable_rna_msa)
        self.rna_msa_drop_prob = float(rna_msa_drop_prob)
        self.rfm_drop_prob = float(rfm_drop_prob)
        self.rfm_corrupt_prob = float(rfm_corrupt_prob)
        self.stage = str(stage)
        self.ref_pos_augment = bool(ref_pos_augment)

        prot_seq_json = str(RT / "common/seq_to_pdb_index.json")
        prot_msa_dir = str(RT / "mmcif_msa_template")

        msa_base = dict(
            dataset_name="t001_highcap",
            prot_seq_or_filename_to_msadir_jsons=[prot_seq_json],
            prot_msadir_raw_paths=[prot_msa_dir],
            prot_pairing_dbs=["pairing"],
            prot_non_pairing_dbs=["pairing-non_pairing"],
            prot_indexing_methods=["sequence"],
            enable_prot_msa=self.enable_prot_msa,
        )
        self.msa_featurizer_rna_off = MSAFeaturizer(
            rna_seq_or_filename_to_msadir_jsons=[],
            rna_msadir_raw_paths=[],
            rna_indexing_methods=[],
            enable_rna_msa=False,
            **msa_base,
        )
        if self.enable_rna_msa:
            assert rna_msa_index_json is not None and Path(rna_msa_index_json).is_file(), f"Missing RNA MSA index: {rna_msa_index_json}"
            assert rna_msa_raw_dir is not None and Path(rna_msa_raw_dir).is_dir(), f"Missing RNA MSA dir: {rna_msa_raw_dir}"
            self.msa_featurizer_rna_on = MSAFeaturizer(
                rna_seq_or_filename_to_msadir_jsons=[str(rna_msa_index_json)],
                rna_msadir_raw_paths=[str(rna_msa_raw_dir)],
                rna_indexing_methods=["sequence"],
                enable_rna_msa=True,
                **msa_base,
            )
        else:
            self.msa_featurizer_rna_on = None

        if self.enable_prot_template:
            self.template_featurizer: Optional[StrictCutoffTemplateFeaturizer] = StrictCutoffTemplateFeaturizer(
                banned_template_pdbs=banned_template_pdbs,
                global_cutoff_date=global_cutoff_date,
                prot_template_mmcif_dir=str(RT / "mmcif"),
                prot_template_cache_dir=str(RT / "prot_template_cache"),
                prot_template_raw_paths=(prot_msa_dir,),
                prot_seq_or_filename_to_templatedir_jsons=(prot_seq_json,),
                prot_indexing_methods=("sequence",),
                stage=stage,
                enable_prot_template=True,
            )
        else:
            self.template_featurizer = None

    @staticmethod
    def load_bioassembly(pkl_path: Path) -> Dict[str, Any]:
        return Phase2BioassemblyFeaturizer.load_bioassembly(pkl_path)

    @staticmethod
    def _entity_rna_seq_shas(bioassembly_dict: Mapping[str, Any], token_array: Any, atom_array: Any) -> List[Optional[str]]:
        seqs = bioassembly_dict.get("sequences", {})
        cent_idx = token_array.get_annotation("centre_atom_index")
        ca = atom_array[cent_idx]
        is_rna = ca.is_rna.astype(bool)
        eids = ca.label_entity_id
        out: List[Optional[str]] = []
        for t in range(len(token_array)):
            if not is_rna[t]:
                out.append(None)
                continue
            s = seqs.get(str(eids[t]))
            out.append(rna_seq_sha256(s) if s else None)
        return out

    @staticmethod
    def _orig_n_rna_chains(bioassembly_dict: Mapping[str, Any]) -> int:
        ta = bioassembly_dict["token_array"]
        aa = bioassembly_dict["atom_array"]
        ca = aa[ta.get_annotation("centre_atom_index")]
        is_rna = ca.is_rna.astype(bool)
        if not is_rna.any():
            return 0
        return len(set(int(x) for x in ca.asym_id_int[is_rna]))

    def build_sample(
        self,
        bioassembly_dict: Mapping[str, Any],
        *,
        domain: str,
        slot_seed_tag: str,
        crop_size: int = 384,
        full_max_tokens: int = 512,
        training: bool = True,
        forbidden_centers: Optional[Set[int]] = None,
        rnp_interface_safe_crop: bool = False,
        force_rna_msa: Optional[bool] = None,
        include_gt_labels: bool = True,
    ) -> Dict[str, Any]:
        """Build strictly paired sample. When `include_gt_labels=False` (inference Stage 1), NEVER reads GT coords/masks!"""
        # 1. Crop with isolated crop RNG stream (100% identical between GPU 0 & GPU 1!)
        orig_n_rna_chains = self._orig_n_rna_chains(bioassembly_dict)
        crop_res = crop_bioassembly_v2(
            bioassembly_dict,
            domain=domain,
            crop_size=crop_size,
            full_max_tokens=full_max_tokens,
            crop_seed_tag=f"{slot_seed_tag}|crop",
            training=training,
            forbidden_centers=forbidden_centers,
            rnp_interface_safe_crop=rnp_interface_safe_crop,
        )
        ta = crop_res["token_array"]
        aa = crop_res["atom_array"]
        sel_idx = crop_res["selected_token_indices"] if crop_res["is_cropped"] else None
        pdb_id = str(bioassembly_dict.get("pdb_id", "")).lower()

        # 2. Isolated RNA MSA online dropout stream (100% identical between GPU 0 & GPU 1!)
        if force_rna_msa is not None:
            req_rna_msa = bool(force_rna_msa and self.enable_rna_msa)
        elif training and self.enable_rna_msa:
            req_rna_msa = bool(float(det_rng(f"{slot_seed_tag}|rna_msa_drop").random()) >= self.rna_msa_drop_prob)
        else:
            req_rna_msa = bool(self.enable_rna_msa)

        msa_obj = self.msa_featurizer_rna_on if (req_rna_msa and self.msa_featurizer_rna_on is not None) else self.msa_featurizer_rna_off
        msa_raw = DataPipeline.get_msa_raw_features(
            bioassembly_dict=bioassembly_dict,
            selected_indices=sel_idx,
            msa_featurizer=msa_obj,
        )
        raw_rna_cnt = int(msa_raw.get("rna_unpair_num_alignments", 0)) if (req_rna_msa and msa_raw) else 0
        rna_nonq_depth = max(0, raw_rna_cnt - 1) if req_rna_msa else 0
        depth_feat = min(1.0, math.log1p(float(rna_nonq_depth)) / math.log1p(16384.0)) if rna_nonq_depth > 0 else 0.0

        # 3. Strict Q-60d Protein Template with isolated prot_tpl RNG stream
        if self.template_featurizer is not None:
            self.template_featurizer._last_strict_audit.clear()
            of = self.template_featurizer.online_featurizer
            orig_shuf = getattr(of, "_shuffle_top_k_prefiltered", None)
            orig_max_hits = getattr(of, "_max_hits", None)
            py_st = __import__("random").getstate()
            np_st = np.random.get_state()
            try:
                if not training:
                    of._shuffle_top_k_prefiltered = None
                    of._max_hits = 4
                else:
                    t_seed_i = int(det_rng(f"{slot_seed_tag}|prot_tpl").integers(0, 2**31 - 1))
                    __import__("random").seed(t_seed_i)
                    np.random.seed(t_seed_i)
                tpl_raw = DataPipeline.get_template_raw_features(
                    bioassembly_dict=bioassembly_dict,
                    selected_indices=sel_idx,
                    template_featurizer=self.template_featurizer,
                )
            finally:
                of._shuffle_top_k_prefiltered = orig_shuf
                of._max_hits = orig_max_hits
                __import__("random").setstate(py_st)
                np.random.set_state(np_st)
        else:
            tpl_raw = {}

        # 4. Core Protenix Featurizer (+ Deterministic ref_pos_augment avoiding SciPy Rotation.random() OS entropy!)
        featurizer = Featurizer(
            cropped_token_array=ta,
            cropped_atom_array=aa,
            ref_pos_augment=False,
            lig_atom_rename=False,
        )
        ifd: Dict[str, Any] = featurizer.get_all_input_features()
        labels = featurizer.get_labels() if include_gt_labels else None
        if training and self.ref_pos_augment:
            rng_ref = det_rng(f"{slot_seed_tag}|ref_aug")
            rp = ifd["ref_pos"].numpy().astype(np.float64, copy=True)
            uids = np.asarray(aa.ref_space_uid, dtype=np.int64)
            for uid in np.unique(uids):
                m_u = uids == uid
                pts = rp[m_u]
                pts = pts - pts.mean(axis=0, keepdims=True)
                trans = rng_ref.uniform(-1.0, 1.0, size=3)
                rot = Rotation.random(random_state=rng_ref).as_matrix()
                rp[m_u] = (pts + trans) @ rot.T
            ifd["ref_pos"] = torch.from_numpy(rp.astype(np.float32))

        dummy_feats: List[str] = []
        if not msa_raw:
            dummy_feats.append("msa")
        else:
            ifd.update(dict_to_tensor(msa_raw))
        if not tpl_raw:
            dummy_feats.append("template")
        else:
            ifd.update(dict_to_tensor(tpl_raw))
        ifd = make_dummy_feature(features_dict=ifd, dummy_feats=dummy_feats)
        ifd = data_type_transform(feat_or_label_dict=ifd)
        if labels is not None:
            labels = data_type_transform(feat_or_label_dict=labels)

        # Extract token sequence coordinates (non-GT metadata needed for 2D alignment & clash neighbor exclusions)
        cent_idx = ta.get_annotation("centre_atom_index")
        ca = aa[cent_idx]
        token_is_rna = ca.is_rna.astype(bool)
        token_asym_id = ca.asym_id_int.astype(np.int64)
        lseq = getattr(ca, "label_seq_id", None)
        seq_id_tok = np.full(len(ta), -1, dtype=np.int64)
        if lseq is not None:
            for i_t, val in enumerate(lseq):
                sv = str(val).strip()
                if sv.isdigit():
                    seq_id_tok[i_t] = int(sv)
                else:
                    try:
                        iv = int(ca.res_id[i_t])
                        if iv > 0:
                            seq_id_tok[i_t] = iv
                    except Exception:
                        pass
        else:
            seq_id_tok = ca.res_id.astype(np.int64)
        token_orig_res_pos = np.where(seq_id_tok > 0, seq_id_tok - 1, -1).astype(np.int64)
        tok_seq_shas = self._entity_rna_seq_shas(bioassembly_dict, ta, aa)

        # 5. Optional Clean V4 RFMcoFold 2D Prior (GPU 1 ONLY; GPU 0 never reads RFM!)
        if self.rfm_provider is not None:
            use_2d = True
            if training and self.rfm_drop_prob > 0.0:
                use_2d = bool(float(det_rng(f"{slot_seed_tag}|rfm_2d_drop").random()) >= self.rfm_drop_prob)
            corrupt_rng = det_rng(f"{slot_seed_tag}|rfm_2d_corrupt") if (training and self.rfm_corrupt_prob > 0.0) else None
            cond_2d = self.rfm_provider.build_cond(
                pdb_id=pdb_id,
                orig_n_rna_chains=orig_n_rna_chains,
                n_tokens=len(ta),
                token_is_rna=token_is_rna,
                token_asym_id=token_asym_id,
                token_entity_seq_sha=tok_seq_shas,
                token_orig_res_pos=token_orig_res_pos,
                enabled=use_2d,
                slot_tag=slot_seed_tag,
                corrupt_rng=corrupt_rng,
                p_corrupt=self.rfm_corrupt_prob if training else 0.0,
            )
        else:
            cond_2d = {
                "rfm_pair": None, "rfm_valid": None, "rna_2d_available": False,
                "prior_source": "no_rfm_arm", "rfm_used": False, "corrupted": False, "swap_frac": 0.0,
            }

        # Deterministic shared-input SHA for strict cross-arm pairing audit!
        h_in = hashlib.sha256()
        h_in.update(f"{pdb_id}|{crop_res['crop_method']}|{int(req_rna_msa)}|{rna_nonq_depth}|{len(ta)}".encode("utf-8"))
        if sel_idx is not None:
            h_in.update(np.asarray(sel_idx, dtype=np.int64).tobytes())
        h_in.update(ifd["msa"].numpy().tobytes())
        h_in.update(ifd["profile"].numpy().tobytes())
        h_in.update(ifd["ref_pos"].numpy().tobytes())
        input_sha256 = h_in.hexdigest()[:16]

        out: Dict[str, Any] = {
            "pdb_id": pdb_id,
            "release_date": str(bioassembly_dict.get("release_date", "")),
            "input_feature_dict": ifd,
            "token_orig_res_id": torch.from_numpy(seq_id_tok.astype(np.int64)),
            "atom_ref_uid": torch.from_numpy(np.asarray(aa.ref_space_uid, dtype=np.int64)),
            "cond_2d": cond_2d,
            "req_rna_msa": bool(req_rna_msa),
            "rna_nonq_depth": int(rna_nonq_depth),
            "depth_feat": float(depth_feat),
            "is_cropped": bool(crop_res["is_cropped"]),
            "crop_method": str(crop_res["crop_method"]),
            "crop_center_token_idx": int(crop_res["crop_center_token_idx"]),
            "rnp_intervened": bool(crop_res.get("rnp_intervened", False)),
            "iface_retention_15A": crop_res.get("iface_retention_15A", None),
            "orig_has_protein": bool(crop_res["orig_has_protein"]),
            "orig_n_tokens": int(crop_res["orig_n_tokens"]),
            "orig_n_rna_chains": int(orig_n_rna_chains),
            "cropped_n_tokens": int(crop_res["cropped_n_tokens"]),
            "input_sha256": input_sha256,
        }
        if include_gt_labels and labels is not None:
            o3p_info = extract_o3p_covalent_and_legacy(ta, aa, training=training)
            out["gt_coords"] = labels["coordinate"].float()
            out["gt_atom_mask"] = labels["coordinate_mask"].float()
            out["train_o3p_pairs"] = o3p_info["train_o3p_pairs"]
            out["legacy_o3p_pairs"] = o3p_info["legacy_o3p_pairs"]
            out["covalent_o3p_pairs"] = o3p_info["covalent_o3p_pairs"]
            out["n_legacy_o3p"] = o3p_info["n_legacy_o3p"]
            out["n_covalent_o3p"] = o3p_info["n_covalent_o3p"]
            out["n_train_o3p"] = o3p_info["n_train_o3p"]
            out["n_gt_filtered_out"] = o3p_info["n_gt_filtered_out"]
            out["atom_indices"] = o3p_info["atom_indices"]
        return out
