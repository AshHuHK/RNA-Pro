#!/usr/bin/env python3
"""W11 Route-1 H2 Per-Chain TBM Core (`h2_perchain_tbm_core.py`).

Implements every Codex #2 `VERDICT361.md` (§4–§5) hard contract WITHOUT mutating any read-only directory:
  1. `FrozenRuleControlProvider`:
     - Reads ONLY `$HUB/nodeC_stage0/perchain_rna_tbm_v2/frozen_rule_control/` (`BUILD_ID=4c7dd91d...`),
       hard-blocking `tier_expanded`, `tier_strict`, or any `>0.95` near-homolog (`n_high > 0` / `near_95_98`).
     - Per-`(pdb, orig_asym_id_int, full_seq_sha256)` verified lookup (`payload_sha256` checked on every `.npz`!).
     - Assembly-level single `tbm_drop = 0.50` RNG + per-chain deterministic `1..K` slot draw — IDENTICAL across
       all 3 arms (`off`, `zero_geom`, `true_geom`)!
     - Post-crop unique C1' representative mapping (`_extract_c1p_center_mask`, fail-closed on ambiguous sites),
       strictly `>= 3` finite aligned anchors with `matrix_rank >= 2`, and UNIQUE `(pdb, orig_asym_id_int)`
       destination block aggregation (physically impossible to double-write and inflate `cap=0.015` -> `0.030`!).
  2. `features111_v2_col107_fixed(...)`:
     - Fixes legacy `v2_bridge.features111_v2` `col 107` bug: ALWAYS computes `u = d & good[:, None] & (length > 1e-6)`
       identically in BOTH `true_geom` and `zero_geom`, and when `zero_geom=True` zeroes ONLY `cols 0..38` (dgram)
       and `cols 104..106` (uv), guaranteeing **0 differing cells on `col 107`**!
  3. `H2PerChainRNATemplateBridge`:
     - Subclass of `V2RNATemplateBridge` locked to `use_mutual_consistency=False`, `max_rel_rms=0.015`,
       exact `15,301` private trainable parameters, using `features111_v2_col107_fixed`, asserting unique non-overlapping
       destination blocks and recording per-block post-cap `rel_rms`!
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V2_CORE = LEGACY / "work_protenix_v1_0630_20261226/v2_clean/core"

if str(V2_CORE) not in sys.path:
    sys.path.insert(0, str(V2_CORE))

from v2_bridge import LOCAL6, V2RNATemplateBridge, _det_rng, _extract_c1p_center_mask  # noqa: E402

FROZEN_RULE_ROOT = HUB / "nodeC_stage0/perchain_rna_tbm_v2/frozen_rule_control"
FROZEN_RULE_ROOTS_JSONL = HUB / "nodeC_stage0/perchain_rna_tbm_v2/roots/frozen_rule_control_roots.jsonl"
EXPECTED_BUILD_ID = "4c7dd91dc785e710dcef9d6e7d4616acbe7cf17b99ef6d2c3a096abcd1a91716"
EXPECTED_CATALOG_SHA = "5085487120dfb0ac289c7f6d11ae26a6049028dc35bce20e32de4141398fbe0a"
EXPECTED_INDEX_SHA = "f83f95397acf801ddd5ca2ad8e862510066ab2c7d10850a98fc0e1c9720831ff"
EXPECTED_BINDINGS_SHA = "3546358272911b2dd8cafccab600513b58305d8fcfd502c82972fa00a938ece7"
EXPECTED_POLICY_SHA = "ca973c59f8428a0cbb2687de183455cd536578ae98b35445f7fcc610c7fef47d"
EXPECTED_RNA_MSA_357_SHA = "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class FrozenRuleControlProvider:
    """Verified read-only per-chain provider strictly locked to Node C `frozen_rule_control` (`A原/A35`)."""

    def __init__(self, root: Path = FROZEN_RULE_ROOT, *, max_ram_items: int = 4096) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Missing frozen_rule_control root: {self.root}")
        bid = (self.root / "BUILD_ID").read_text(encoding="utf-8").strip()
        if bid != EXPECTED_BUILD_ID:
            raise ValueError(f"HARD BLOCK: BUILD_ID mismatch: {bid} != {EXPECTED_BUILD_ID}")
        self.build_id = bid

        acc = self.root / "accepted"
        man = json.loads((acc / "manifest.json").read_text(encoding="utf-8"))
        if man.get("tier") != "frozen_rule_control":
            raise ValueError(f"HARD BLOCK: Refusing non-frozen_rule_control tier `{man.get('tier')}`!")
        if man.get("catalog") != EXPECTED_CATALOG_SHA:
            raise ValueError(f"HARD BLOCK: Catalog SHA mismatch: {man.get('catalog')}")

        idx_bytes = (acc / "index.json").read_bytes()
        bnd_bytes = (acc / "bindings.json").read_bytes()
        pol_bytes = (self.root / "policy.json").read_bytes()
        if sha256_bytes(idx_bytes) != EXPECTED_INDEX_SHA or man.get("index") != EXPECTED_INDEX_SHA:
            raise ValueError("HARD BLOCK: index.json SHA mismatch!")
        if sha256_bytes(bnd_bytes) != EXPECTED_BINDINGS_SHA or man.get("bindings") != EXPECTED_BINDINGS_SHA:
            raise ValueError("HARD BLOCK: bindings.json SHA mismatch!")
        if sha256_bytes(pol_bytes) != EXPECTED_POLICY_SHA or man.get("policy") != EXPECTED_POLICY_SHA:
            raise ValueError("HARD BLOCK: policy.json SHA mismatch!")

        self.accepted_dir = acc
        self.index: Dict[str, Dict[str, Any]] = json.loads(idx_bytes)
        self.bindings: Dict[str, Dict[str, Any]] = json.loads(bnd_bytes)
        if self.index.keys() != self.bindings.keys():
            raise ValueError("index.json and bindings.json key mismatch!")

        # Hard-check zero >0.95 near-homologs across the entire pack!
        for k, m in self.index.items():
            if int(m.get("n_high", 0)) != 0:
                raise ValueError(f"HARD BLOCK: Forbidden high_id (>0.95) entry found in {k}!")
            if any(t != "std_le95" for t in m.get("tiers", [])):
                raise ValueError(f"HARD BLOCK: Forbidden tier in {k}: {m.get('tiers')}")
            if any(st != "frozen_rule" for st in m.get("sub_tiers", [])):
                raise ValueError(f"HARD BLOCK: Forbidden sub_tier in {k}: {m.get('sub_tiers')}")

        self._load_npz_cached = lru_cache(maxsize=max_ram_items)(self._load_npz_verified)

    def _load_npz_verified(self, relpath: str, expected_sha: str) -> Dict[str, np.ndarray]:
        p = (self.accepted_dir / relpath).resolve()
        if not p.is_relative_to(self.accepted_dir.resolve()) or not p.is_file() or p.is_symlink():
            raise FileNotFoundError(f"Invalid template payload path: {p}")
        raw = p.read_bytes()
        if sha256_bytes(raw) != expected_sha:
            raise ValueError(f"Payload SHA mismatch for {relpath}!")
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            out = {k: np.array(z[k], copy=True) for k in z.files}
        for v in out.values():
            v.setflags(write=False)
        return out

    def lookup_chain(self, pdb_id: str, asym_id_int: int, seq_sha256: str) -> Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, np.ndarray]]]:
        key = f"{pdb_id.lower()}_a{int(asym_id_int)}_{seq_sha256[:16]}"
        meta = self.index.get(key)
        bnd = self.bindings.get(key)
        if meta is None or bnd is None:
            return None
        if bnd["sha"] != seq_sha256 or meta["seq_sha256"] != seq_sha256 or int(meta["aid"]) != int(asym_id_int) or meta["pdb"] != pdb_id.lower():
            raise ValueError(f"Per-chain identity mismatch on {key}!")
        if int(meta["K"]) <= 0:
            return None
        arr = self._load_npz_cached(str(meta["relpath"]), str(meta["payload_sha256"]))
        return meta, bnd, arr

    def attach_perchain_h2(
        self,
        ifd: Mapping[str, Any],
        *,
        pdb_id: str,
        release_date: str,
        token_is_rna: np.ndarray,
        token_asym_id: np.ndarray,
        token_entity_seq_sha: Sequence[Optional[str]],
        token_orig_pos1: np.ndarray,
        token_is_c1p_rep: np.ndarray,
        slot_seed_tag: str,
        arm: str,
        tbm_drop: float = 0.50,
        training: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Attach per-chain 111-col templates with IDENTICAL sampling/drop/K across `off` / `zero_geom` / `true_geom`!

        Key invariants:
          - `arm in ("off", "zero_geom", "true_geom")`.
          - Assembly-level single `tbm_drop` draw uses independent seed `f"{slot_seed_tag}|h2_tbm_drop"`.
          - Per-chain `1..K` slot draw uses independent seed `f"{slot_seed_tag}|{pdb}|a{aid}|{sha[:12]}|h2_slots"`.
          - Unique `(pdb, orig_asym_id_int)` destination block aggregation; ZERO duplicate or overlapping blocks!
          - When `arm == "off"` or dropped or `K == 0`, returns clean bypass (`rna_tpl_has=False`) without
            mutating any host RNG!
        """
        if arm not in ("off", "zero_geom", "true_geom"):
            raise ValueError(f"Invalid H2 arm: {arm}")
        if any(str(k).startswith("rna_tpl_") for k in ifd):
            raise ValueError("Stale rna_tpl_* keys already present in input_feature_dict!")

        is_rna = np.asarray(token_is_rna, dtype=bool)
        asym = np.asarray(token_asym_id, dtype=np.int64)
        pos1 = np.asarray(token_orig_pos1, dtype=np.int64)
        is_c1p = np.asarray(token_is_c1p_rep, dtype=bool)
        N = len(is_rna)
        if not (asym.shape == (N,) and pos1.shape == (N,) and is_c1p.shape == (N,) and len(token_entity_seq_sha) == N):
            raise ValueError("Token metadata shape mismatch!")
        ifd_asym = ifd["asym_id"].detach().cpu().numpy() if torch.is_tensor(ifd["asym_id"]) else np.asarray(ifd["asym_id"])
        if not np.array_equal(ifd_asym.astype(np.int64), asym):
            raise ValueError("token_asym_id mismatch with ifd['asym_id']!")

        rna_mask_t = torch.from_numpy(is_rna.copy())
        zero_geom = (arm == "zero_geom")

        def _empty(dropped: bool, reason: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            out = dict(ifd)
            out["rna_tpl_has"] = False
            out["rna_tpl_blocks"] = []
            out["rna_tpl_token_mask"] = rna_mask_t
            out["rna_tpl_zero_geom"] = zero_geom
            return out, {
                "arm": arm,
                "pdb_id": pdb_id.lower(),
                "has": False,
                "dropped": bool(dropped),
                "reason": reason,
                "chains_mapped": [],
                "n_blocks": 0,
                "slots_kept": [],
                "slots_dropped": [],
                "ambiguous_c1_disabled": 0,
            }

        if arm == "off":
            return _empty(dropped=False, reason="arm_off")
        if not bool(is_rna.any()):
            return _empty(dropped=False, reason="no_rna_tokens")

        # Single assembly-level tbm_drop draw (independent of MSA/RFM/RNet2 RNG streams!)
        if training and tbm_drop > 0.0:
            drop_u = float(_det_rng(f"{slot_seed_tag}|h2_tbm_drop").random())
            if drop_u < float(tbm_drop):
                return _empty(dropped=True, reason="assembly_tbm_drop")

        # Partition RNA tokens strictly by unique `orig_asym_id_int`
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

        selected = []
        for ci, aid in enumerate(asym_order):
            toks = by_asym[aid]
            shas = {token_entity_seq_sha[t] for t in toks if token_entity_seq_sha[t] is not None}
            if len(shas) != 1:
                continue
            sha = next(iter(shas))
            hit = self.lookup_chain(pdb_id, aid, sha)
            if hit is None:
                continue
            meta, bnd, arr = hit
            if release_date and bnd["date"] != release_date:
                raise ValueError(f"Release date mismatch for {pdb_id}_a{aid}: {bnd['date']} != {release_date}")
            K_avail = int(meta["K"])
            elig = list(range(K_avail))
            if training:
                rng_s = _det_rng(f"{slot_seed_tag}|{pdb_id.lower()}|a{aid}|{sha[:12]}|h2_slots")
                n_draw = int(rng_s.integers(1, min(4, len(elig)) + 1))
                chosen = sorted(rng_s.choice(elig, size=n_draw, replace=False).tolist())
            else:
                chosen = elig[: min(4, len(elig))]
            selected.append((ci, aid, sha, toks, meta, arr, chosen))

        K_max = max((len(x[6]) for x in selected), default=0)
        if K_max == 0:
            return _empty(dropped=False, reason="all_chains_k0")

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
        seen_aids: set = set()
        seen_toks: set = set()
        kept_meta: List[Dict[str, Any]] = []
        dropped_meta: List[Dict[str, Any]] = []
        ambig_disabled = 0

        for ci, aid, sha, toks, meta, arr, chosen in selected:
            if aid in seen_aids:
                raise AssertionError(f"Duplicate asym_id_int block {aid}!")
            L_full = int(meta["L"])
            pos_to_c1: Dict[int, List[int]] = {}
            pos_all: Dict[int, List[int]] = {}
            for t in toks:
                p1 = int(pos1[t])
                if not (1 <= p1 <= L_full):
                    continue
                p0 = p1 - 1
                pos_all.setdefault(p0, []).append(t)
                if is_c1p[t]:
                    pos_to_c1.setdefault(p0, []).append(t)

            pos_to_tok: Dict[int, int] = {}
            for p0, all_ts in pos_all.items():
                c1_ts = pos_to_c1.get(p0, [])
                if len(c1_ts) == 1:
                    pos_to_tok[p0] = c1_ts[0]
                else:
                    ambig_disabled += 1

            if len(pos_to_tok) < 3:
                dropped_meta.append({"aid": aid, "reason": "fewer_than_3_c1p_after_crop"})
                continue

            valid_pos0 = np.asarray(sorted(pos_to_tok.keys()), dtype=np.int64)
            valid_tok = np.asarray([pos_to_tok[p0] for p0 in valid_pos0], dtype=np.int64)
            overlap = seen_toks.intersection(valid_tok.tolist())
            if overlap:
                raise AssertionError(f"Overlapping token indices across chain blocks: {overlap}")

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
                ent_key = str(hit_shas[row_i]) if row_i < len(hit_shas) else f"row{row_i}"
                if len(p_sel) < 3:
                    dropped_meta.append({"aid": aid, "slot": slot_idx, "entity": ent_key, "reason": "lt3_anchors"})
                    continue
                c_xyz = arr["coords"][row_i, p_sel, 2].astype(np.float32)
                if not np.isfinite(c_xyz).all():
                    dropped_meta.append({"aid": aid, "slot": slot_idx, "entity": ent_key, "reason": "nonfinite"})
                    continue
                centered = c_xyz.astype(np.float64) - c_xyz.astype(np.float64).mean(axis=0, keepdims=True)
                if int(np.linalg.matrix_rank(centered, tol=1e-8)) < 2:
                    dropped_meta.append({"aid": aid, "slot": slot_idx, "entity": ent_key, "reason": "collinear_rank_lt2"})
                    continue

                slots.append(slot_idx)
                slot_entities[slot_idx] = ent_key
                kept_meta.append({
                    "aid": aid, "chain_slot": ci, "slot": slot_idx, "row_i": int(row_i),
                    "hit_pdb": str(hit_pdbs[row_i]) if row_i < len(hit_pdbs) else "",
                    "n_anchors": int(len(p_sel)),
                })

                data["chain_slot"][slot_idx, t_sel] = ci
                data["aatype"][slot_idx, t_sel] = torch.from_numpy(lut[arr["template_aatype"][row_i, p_sel].astype(np.int64)])
                data["anchor_mask"][slot_idx, t_sel] = True
                data["anchor"][slot_idx, t_sel] = torch.from_numpy(c_xyz)
                data["origin"][slot_idx, t_sel] = torch.from_numpy(arr["frame_origin"][row_i, p_sel].astype(np.float32))
                data["axes"][slot_idx, t_sel] = torch.from_numpy(arr["frame_axes"][row_i, p_sel].astype(np.float32))
                data["frame_mask"][slot_idx, t_sel] = torch.from_numpy(arr["frame_mask"][row_i, p_sel].astype(bool))
                data["align_conf"][slot_idx, t_sel] = torch.from_numpy(arr["align_conf"][row_i, p_sel].astype(np.float32))
                data["seq_id"][slot_idx, t_sel] = float(arr["seq_id"][row_i])
                data["coverage"][slot_idx, t_sel] = float(arr["coverage"][row_i])
                data["missing_rinalmo"][slot_idx, t_sel] = 1.0 if bool(miss_arr[row_i]) else 0.0

            if slots:
                seen_aids.add(aid)
                seen_toks.update(valid_tok.tolist())
                blocks.append({
                    "chain": ci,
                    "aid": aid,
                    "cols": torch.from_numpy(valid_tok),
                    "orig_pos": torch.from_numpy(valid_pos0),
                    "slots": slots,
                    "slot_entities": slot_entities,
                })

        if not blocks:
            return _empty(dropped=False, reason="all_slots_dropped_postcrop")

        out = dict(ifd)
        for k, v in data.items():
            out["rna_tpl_" + k] = v
        out["rna_tpl_blocks"] = blocks
        out["rna_tpl_has"] = True
        out["rna_tpl_token_mask"] = rna_mask_t
        out["rna_tpl_zero_geom"] = zero_geom
        return out, {
            "arm": arm,
            "pdb_id": pdb_id.lower(),
            "has": True,
            "dropped": False,
            "reason": "active",
            "chains_mapped": sorted(seen_aids),
            "n_blocks": len(blocks),
            "slots_kept": kept_meta,
            "slots_dropped": dropped_meta,
            "ambiguous_c1_disabled": int(ambig_disabled),
        }


def features111_v2_col107_fixed(
    ifd: Mapping[str, Any],
    slot: int,
    block: Mapping[str, Any],
    *,
    zero_geom: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed 111-col features: zeroes ONLY `cols 0..38` (dgram) & `104..106` (uv), preserving `col 107` EXACTLY!"""
    dev = ifd["rna_tpl_align_conf"].device
    cols = block["cols"].to(dev)
    take = cols.clamp_min(0)

    def get(k: str) -> torch.Tensor:
        return ifd["rna_tpl_" + k][slot, take]

    with torch.autocast(device_type=cols.device.type, enabled=False):
        conf = get("align_conf").float()
        c = get("anchor").float()
        o = get("origin").float()
        e = get("axes").float()
        sid = get("seq_id").float()
        cov = get("coverage").float()
        ok = (
            (cols >= 0)
            & get("anchor_mask")
            & (get("chain_slot") == block["chain"])
            & (ifd["asym_id"][take] == block["aid"])
            & ifd["rna_tpl_token_mask"][take]
            & (conf > 0)
            & torch.isfinite(conf)
            & torch.isfinite(c).all(-1)
            & torch.isfinite(sid)
            & torch.isfinite(cov)
        )
        good = ok & get("frame_mask") & torch.isfinite(o).all(-1) & torch.isfinite(e).all((-1, -2))
        c = torch.where(ok[:, None], c, 0.0)
        o = torch.where(good[:, None], o, 0.0)
        e = torch.where(good[:, None, None], e, 0.0)
        conf = torch.where(ok, conf, 0.0)

        d = ok[:, None] & ok[None, :]
        m = len(take)

        # ALWAYS compute frame validity `u` identically for BOTH true_geom and zero_geom!
        sq = (c[:, None] - c[None, :]).square().sum(-1)
        breaks = torch.linspace(3.25, 50.75, 39, device=c.device, dtype=torch.float32).square()
        upper = torch.cat([breaks[1:], breaks.new_tensor([1e16])])
        bins_f = ((sq[..., None] > breaks) & (sq[..., None] <= upper)).float()

        rel = c[None] - o[:, None]
        uv = torch.einsum("iab,ijb->ija", e, rel)
        length = torch.linalg.vector_norm(uv, dim=-1)
        u = d & good[:, None] & (length > 1e-6) & torch.isfinite(length)
        uv = torch.where(u[..., None], uv / length.clamp_min(1e-6)[..., None], 0.0)
        u_f = u.float()

        if zero_geom:
            # Codex #2 VERDICT361 §4.5 FIX: zero ONLY 0..38 (dgram) and 104..106 (uv); col 107 (u_f) UNCHANGED!
            bins_f = torch.zeros_like(bins_f)
            uv = torch.zeros_like(uv)

        aa = F.one_hot(torch.where(ok, get("aatype"), 31), num_classes=32).float()
        id2 = sid[:, None].expand(m, m)
        cov2 = cov[:, None].expand(m, m)
        feat = torch.cat(
            [
                bins_f,                                      # 0..38 (39)
                d.unsqueeze(-1).float(),                     # 39    (1)
                aa[None].expand(m, -1, -1),                  # 40..71 (32)
                aa[:, None].expand(-1, m, -1),               # 72..103 (32)
                uv,                                          # 104..106 (3)
                u_f[..., None],                              # 107   (1) PRESERVED IDENTICALLY!
                (conf[:, None] * conf[None, :])[..., None],  # 108   (1)
                id2[..., None],                              # 109   (1)
                cov2[..., None],                             # 110   (1)
            ],
            dim=-1,
        )
        return torch.where(d[..., None], feat, 0.0), d, c, ok


class H2PerChainRNATemplateBridge(V2RNATemplateBridge):
    """Route-1 H2 111-col Per-Chain Bridge:
      - `use_mutual_consistency=False` (hard-enforced in Round-1 both open-bridge arms!)
      - Fixed `col 107` zero-geom (`features111_v2_col107_fixed`)
      - Hard-asserted UNIQUE non-overlapping `(orig_asym_id_int)` diagonal destination blocks (`cap=0.015` never doubles!)
    """

    def __init__(
        self,
        template_embedder: torch.nn.Module,
        *,
        seed: int = 20261230,
        scale_mode: str = "sqrt_m",
        max_rel_rms: float = 0.015,
    ) -> None:
        super().__init__(
            template_embedder,
            seed=seed,
            scale_mode=scale_mode,
            use_mutual_consistency=False,
            max_rel_rms=max_rel_rms,
        )
        assert self.use_mutual_consistency is False
        assert sum(p.numel() for p in self.parameters()) == 15301
        self.last_block_rel_rms: List[Dict[str, Any]] = []

    def compute_delta_fp32(
        self,
        t: torch.nn.Module,
        ifd: Dict[str, Any],
        z_pre: torch.Tensor,
        z_post: torch.Tensor,
        *,
        g_ctx: torch.Tensor,
        n_cycle: int,
        depth_feat: float,
        record_support_mask: bool = False,
    ) -> Optional[torch.Tensor]:
        if record_support_mask:
            self.last_support_mask = None
        self.last_block_rel_rms = []
        if not ifd.get("rna_tpl_has", False):
            return None
        assert self.use_mutual_consistency is False, "Round-1 H2 requires use_mutual_consistency=False!"
        self.calls += 1
        zero_geom = bool(ifd.get("rna_tpl_zero_geom", False))
        delta_total = torch.zeros_like(z_post, dtype=torch.float32)
        sup_mask = torch.zeros(z_post.shape[:2], dtype=torch.bool, device="cpu") if record_support_mask else None
        rel_rms_vals: List[float] = []
        any_written = False

        # Hard-verify UNIQUE per-chain destination blocks (no duplicate asym_id_int, no overlapping token indices!)
        seen_aids: set = set()
        seen_tok_idx: set = set()
        for blk in ifd["rna_tpl_blocks"]:
            aid_i = int(blk["aid"])
            if aid_i in seen_aids:
                raise AssertionError(f"HARD BLOCK: Duplicate block for asym_id_int={aid_i} would double cap=0.015!")
            seen_aids.add(aid_i)
            tlist = blk["cols"].detach().cpu().tolist()
            if seen_tok_idx.intersection(tlist):
                raise AssertionError(f"HARD BLOCK: Overlapping destination tokens across chain blocks!")
            seen_tok_idx.update(tlist)

        for block in ifd["rna_tpl_blocks"]:
            cols = block["cols"].to(z_post.device)
            take = cols.clamp_min(0)
            ix = (take[:, None], take[None, :])
            condition = t.linear_no_bias_z(t.layernorm_z(z_pre[ix]))

            slot_feats: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            active_slots: List[int] = []
            for k in block["slots"]:
                f, d, _, _ = features111_v2_col107_fixed(ifd, k, block, zero_geom=zero_geom)
                if not bool(d.diagonal().sum() >= 2):
                    continue
                slot_feats[k] = (f, d)
                active_slots.append(k)
            if not active_slots:
                continue

            num_b = None
            den_b = None
            den_raw = None
            count = None
            quality = []
            miss_ri_list = []
            for k in active_slots:
                f, d = slot_feats[k]
                v = self._encode(t, condition, f, d)
                with torch.autocast(device_type=z_post.device.type, enabled=False):
                    w = f[..., 108:109].float()
                    num_b = w * v.float() if num_b is None else (num_b + w * v.float())
                    den_b = w if den_b is None else (den_b + w)
                    den_raw = w if den_raw is None else (den_raw + w)
                    count = d[..., None].float() if count is None else (count + d[..., None].float())
                    quality.append((f[..., 109] * f[..., 110])[d].mean())
                    mr_t = ifd["rna_tpl_missing_rinalmo"][k, take][d.diagonal()].float()
                    miss_ri_list.append(mr_t.mean() if mr_t.numel() > 0 else den_raw.new_zeros(()))

            if not quality:
                continue

            with torch.autocast(device_type=z_post.device.type, enabled=False):
                gate_in = torch.stack(
                    [
                        den_raw.new_tensor(float(n_cycle) / 10.0),
                        torch.stack(quality).mean(),
                        den_raw.new_tensor(float(depth_feat)),
                        torch.stack(miss_ri_list).mean(),
                    ]
                )
                g_inner = 2.0 * torch.sigmoid(self.gate(gate_in))
                u = num_b / den_b.clamp_min(1e-6)
                m_avg = den_raw / count.clamp_min(1.0)
                if self.scale_mode == "sqrt_m":
                    outer_s = torch.where(count > 0.5, torch.sqrt(m_avg.clamp_min(0.0) + 1e-12), torch.zeros_like(m_avg))
                else:
                    outer_s = torch.where(count > 0.5, m_avg, torch.zeros_like(m_avg))

                residual = g_ctx.float() * outer_s * g_inner * self.W0(F.silu(u))
                rows, columns = torch.where(den_raw[..., 0] > 0)
                if rows.numel() == 0:
                    continue
                dest = (cols[rows], cols[columns])
                if sup_mask is not None:
                    sup_mask[dest[0].detach().cpu(), dest[1].detach().cpu()] = True
                delta_sup = residual[rows, columns]

                self.block_calls += 1
                z_sup_rms = torch.sqrt(z_post[dest].float().square().mean() + 1e-6).detach()
                d_sup_rms = torch.sqrt(delta_sup.square().mean() + 1e-12)
                rel_pre = d_sup_rms / z_sup_rms
                capped = False
                if self.max_rel_rms > 0.0 and float(rel_pre.detach().item()) > self.max_rel_rms:
                    self.cap_hits += 1
                    capped = True
                    scale_cap = (self.max_rel_rms * z_sup_rms) / d_sup_rms.clamp_min(1e-8)
                    delta_sup = delta_sup * scale_cap
                rel_post = float((torch.sqrt(delta_sup.square().mean() + 1e-12) / z_sup_rms).detach().item())
                assert rel_post <= self.max_rel_rms + 1e-5, f"Block rel_rms exceeded cap: {rel_post}"
                rel_rms_vals.append(rel_post)
                self.last_block_rel_rms.append({
                    "aid": int(block["aid"]),
                    "n_slots": len(active_slots),
                    "n_sup_pairs": int(rows.numel()),
                    "rel_pre": round(float(rel_pre.detach().item()), 6),
                    "rel_post": round(rel_post, 6),
                    "capped": capped,
                })

                # Guaranteed non-overlapping single write-back per unique chain block!
                delta_total = delta_total.index_put(dest, delta_sup)
                any_written = True

        if record_support_mask:
            self.last_support_mask = sup_mask if (sup_mask is not None and bool(sup_mask.any())) else None
        self.last_stats = {
            "rel_rms_mean": float(np.mean(rel_rms_vals)) if rel_rms_vals else 0.0,
            "rel_rms_max": float(np.max(rel_rms_vals)) if rel_rms_vals else 0.0,
            "cap_hit_rate": float(self.cap_hits) / float(max(1, self.block_calls)),
        }
        return delta_total if any_written else None
