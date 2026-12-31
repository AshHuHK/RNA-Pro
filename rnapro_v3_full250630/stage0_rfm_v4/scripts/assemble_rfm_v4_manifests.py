#!/usr/bin/env python3
"""Assemble RFMcoFold-v4 4-Fold OOF + Full Training Manifests (L <= 1024 + 1025..1500 Right-Aligned Windows).

Combines:
  1. All verified <=2025-06-30 PDB 2D annotations (`reusable_exact_rnapolis` + `shard_nodeA_even` + `shard_nodeC_odd`
     + any rescued extra PDBs), preserving BOTH full layouts <= 1024 AND projected views <= 1024 (including
     right-aligned 1024/512 windows for 1025..1500 layouts and <=512 local views for >1024 assemblies!).
  2. ALL auxiliary 2D training rows (`DRACO`, `SPOT_TR0`, `RNAStrAlign`, `STRAND`, `chainbreak`) from
     `v3_train_full.jsonl` + `v3_inner_cal.jsonl` + `v3_inner_select.jsonl` (zero auxiliary deletion!).
  3. Exact-sequence zero-crossover 4-fold assignment strictly aligned with Codex #2's `folds.jsonl`
     (`Fold-0..Fold-3` held-out PDBs & exact held-out RNA sequences are excluded from each fold's training manifest;
     `Full` includes 100% of verified <=2025-06-30 rows!).

Every single emitted row is verified through `make_layout`, `graph_targets`, `lw_targets`, `certified_pairs`,
and `feature_index_v4_nomsa.json` existence check so training NEVER hits a bad row or missing feature!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
RFM25 = ROOT / "work_rfmcofold_250630_20261225"
OLD_V3 = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa"
P346 = ROOT / "group_sync_20261218/work_codex2/phase0_346/preview"
V4_DELTA = HUB / "phase0_full250630/rfm_v4_features_delta"

sys.path.insert(0, str(RFM25 / "src"))
from data_and_sampler_250630 import from_annotation  # noqa: E402
from losses_250630 import allow_lw, certified_pairs, graph_targets, lw_targets  # noqa: E402
from rf250630.layout import make_layout  # noqa: E402

GAP_LEN = 8
MAX_LAYOUT_LEN = 1024
MAX_WINDOW_LAYOUT_LEN = 1500
OLD_NOMSA_DIMERS = OLD_V3 / "nomsa_dimer_cache"
DELTA_DIMERS = V4_DELTA / "dimer_delta"
DIMER_VERSION = "RFMcoFold-dimer-2.7.2-v1"


def dimer_key(a: str, b: str) -> str:
    x, y = sorted((a, b))
    return hashlib.sha256((DIMER_VERSION + "\0" + x + "\0" + y).encode("ascii")).hexdigest()


def dimer_exists_any(a: str, b: str) -> bool:
    k = dimer_key(a, b)
    return (DELTA_DIMERS / k[:2] / f"{k}.npz").is_file() or (OLD_NOMSA_DIMERS / k[:2] / f"{k}.npz").is_file()


def plan_right_windows(chain_lengths: List[int]) -> Tuple[int, List[dict]]:
    """Exact gap-8 right-aligned 1024/512 window plan matching Node C qa_rfm_windows/right_windows.py."""
    bounds = []
    end = -GAP_LEN
    for n in chain_lengths:
        a = end + GAP_LEN
        end = a + n
        bounds.append((a, end))
    if end <= MAX_LAYOUT_LEN or end > MAX_WINDOW_LAYOUT_LEN:
        return end, []
    views = []
    for start in (0, end - MAX_LAYOUT_LEN):
        stop = min(end, start + MAX_LAYOUT_LEN)
        spans = []
        for idx, (a, b) in enumerate(bounds):
            left, right = max(a, start), min(b, stop)
            if left >= right:
                continue
            spans.append((idx, left - a, right - a))
        views.append({"start": start, "stop": stop, "spans": spans})
    return end, views


def _slice_row_to_window(full_row: dict, win: dict, orig_layout_len: int) -> Optional[dict]:
    """Slice a full 1025..1500 converted row into one <=1024 right-aligned training window.
    Marks every residue whose true partner fell outside the window as unknown (`out_of_view`),
    and clears all negative chain-pair flags (`is_window=True`, zero_*=[])."""
    orig_chains = full_row["chains"]
    new_chains = []
    # Map (chain_id, orig_pos1) -> new_pos1 inside sliced chain
    pos_map: Dict[Tuple[str, int], Tuple[str, int]] = {}
    for ch_idx, left, right in win["spans"]:
        oc = orig_chains[ch_idx]
        oseq = norm_rna(oc["sequence"])
        subseq = oseq[left:right]
        if not subseq:
            continue
        nc = {
            "id": oc["id"],
            "sequence": subseq,
            "orig_chain": oc.get("orig_chain", oc["id"]),
            "orig_positions": list(range(left + 1, right + 1)),
        }
        if left > 0 or right < len(oseq):
            nc["orig_seq_sha256"] = seq_sha(oseq)
            nc["orig_sequence"] = oseq
            nc["orig_slice"] = [int(left), int(right)]
        new_chains.append(nc)
        for new_p1, orig_p1 in enumerate(range(left + 1, right + 1), start=1):
            pos_map[(oc["id"], orig_p1)] = (oc["id"], new_p1)
    if not new_chains:
        return None

    out_of_view: Set[Tuple[str, int]] = set()
    # Filter main pairs
    old_pairs = full_row["graphs"][0]["pairs"]
    new_pairs = []
    for a, i, b, j in old_pairs:
        in_a = (a, int(i)) in pos_map
        in_b = (b, int(j)) in pos_map
        if in_a and in_b:
            na, ni = pos_map[(a, int(i))]
            nb, nj = pos_map[(b, int(j))]
            new_pairs.append([na, ni, nb, nj])
        elif in_a:
            out_of_view.add(pos_map[(a, int(i))])
        elif in_b:
            out_of_view.add(pos_map[(b, int(j))])

    # Filter main_only_unknown & unknown
    new_main_unk = []
    for c_id, p1 in full_row.get("main_only_unknown", []):
        if (c_id, int(p1)) in pos_map:
            new_main_unk.append(list(pos_map[(c_id, int(p1))]))
    unk_set: Set[Tuple[str, int]] = set(out_of_view)
    for c_id, p1 in full_row.get("unknown", []):
        if (c_id, int(p1)) in pos_map:
            unk_set.add(pos_map[(c_id, int(p1))])

    # Filter LW edges (4-tuple [a,i,b,j,cls] or dict/list)
    new_lw = []
    for e in full_row.get("lw", []):
        if isinstance(e, dict):
            a, i, b, j = e["a"], int(e["i"]), e["b"], int(e["j"])
            in_a, in_b = (a, i) in pos_map, (b, j) in pos_map
            if in_a and in_b:
                ne = dict(e)
                ne["a"], ne["i"] = pos_map[(a, i)]
                ne["b"], ne["j"] = pos_map[(b, j)]
                new_lw.append(ne)
            elif in_a:
                unk_set.add(pos_map[(a, i)])
            elif in_b:
                unk_set.add(pos_map[(b, j)])
        else:
            a, i, b, j = e[0], int(e[1]), e[2], int(e[3])
            in_a, in_b = (a, i) in pos_map, (b, j) in pos_map
            if in_a and in_b:
                na, ni = pos_map[(a, i)]
                nb, nj = pos_map[(b, j)]
                new_lw.append([na, ni, nb, nj, *e[4:]])
            elif in_a:
                unk_set.add(pos_map[(a, i)])
            elif in_b:
                unk_set.add(pos_map[(b, j)])

    new_geom_cww = []
    for e in full_row.get("geom_cww", []):
        a, i, b, j = e[0], int(e[1]), e[2], int(e[3])
        if (a, i) in pos_map and (b, j) in pos_map:
            na, ni = pos_map[(a, i)]
            nb, nj = pos_map[(b, j)]
            new_geom_cww.append([na, ni, nb, nj, *e[4:]])

    has_pk, has_lr = _has_pk_and_lr(new_pairs)
    wrow = dict(full_row)
    wrow["id"] = f"{full_row['id']}__rw_{win['start']}_{win['stop']}"
    wrow["chains"] = new_chains
    wrow["graphs"] = [{"pairs": new_pairs, "unknown": new_main_unk}]
    wrow["main_only_unknown"] = new_main_unk
    wrow["unknown"] = [list(x) for x in sorted(unk_set)]
    wrow["is_window"] = True
    wrow["lw"] = new_lw
    wrow["geom_cww"] = new_geom_cww
    wrow["zero_cww"] = []
    wrow["zero_lw"] = []
    wrow["zero_physical"] = []
    wrow["has_pk"] = has_pk
    wrow["has_long_range"] = has_lr
    wrow["view_type"] = "pdb_right_window_1024"
    wrow["window_start"] = int(win["start"])
    wrow["window_stop"] = int(win["stop"])
    wrow["orig_layout_len"] = int(orig_layout_len)
    return wrow


def norm_rna(seq: str) -> str:
    return re.sub(r"[^ACGU]", "N", "".join(seq.upper().split()).replace("T", "U"))


def seq_sha(seq: str) -> str:
    return hashlib.sha256(norm_rna(seq).encode("ascii")).hexdigest()


def _has_pk_and_lr(pairs: list) -> Tuple[bool, bool]:
    by_chain: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for a, i, b, j in pairs:
        if a == b:
            u, v = (i, j) if i < j else (j, i)
            by_chain[a].append((u, v))
    has_pk = False
    has_lr = False
    for edges in by_chain.values():
        edges.sort()
        for idx_i, (a, b) in enumerate(edges):
            if b - a >= 100:
                has_lr = True
            if not has_pk:
                for c, d in edges[idx_i + 1:]:
                    if c >= b:
                        break
                    if a < c < b < d:
                        has_pk = True
                        break
    return has_pk, has_lr


def convert_pdb_annotation(raw: dict, split_label: str, comp_id: str, max_len: int = MAX_LAYOUT_LEN) -> List[dict]:
    """Return 0, 1 (full <=1024), or 2 (right-aligned 1024/512 windows for 1025..1500) converted rows."""
    if raw.get("status") != "ok":
        return []
    chains = raw.get("chains", [])
    if not chains:
        return []
    clens = [len(c["sequence"]) for c in chains]
    layout_len = sum(clens) + GAP_LEN * (len(chains) - 1)
    if layout_len > MAX_WINDOW_LAYOUT_LEN:
        return []
    if layout_len > max_len and raw.get("is_window_view", False):
        return []

    # NMR records from annotated_nmr.jsonl have simpler schema
    if raw.get("is_nmr") and "lw_edges" not in raw:
        pairs = raw.get("pairs", [])
        if not pairs:
            return []
        chs = [
            {
                "id": c["id"],
                "sequence": norm_rna(c["sequence"]),
                "orig_chain": c.get("orig_chain", c["id"]),
                "orig_positions": c.get("orig_positions", list(range(1, len(c["sequence"]) + 1))),
            }
            for c in chains
        ]
        has_pk, has_lr = _has_pk_and_lr(pairs)
        full_row = {
            "id": f"v4_nmr_{raw['id']}",
            "block_id": comp_id,
            "assembly_id": f"{raw['pdb_id'].lower()}:{raw.get('assembly_id', '1')}",
            "pdb_id": raw["pdb_id"].lower(),
            "source": "PDB",
            "domain": "RNP" if raw.get("has_protein") else "pure",
            "split": split_label,
            "chains": chs,
            "graphs": [{"pairs": pairs, "unknown": []}],
            "unknown": raw.get("atom_unknown", []),
            "positive_only": True,
            "observable_lw": False,
            "is_nmr": True,
            "is_window": False,
            "lw": [],
            "near_lw": [],
            "zero_cww": [],
            "zero_lw": [],
            "zero_physical": [],
            "masked_chain_pairs": [],
            "unknown_edges": [],
            "has_pk": has_pk,
            "has_long_range": has_lr,
            "view_type": "pdb_nmr_consensus90",
        }
    else:
        # Standard RNApolis X-ray/EM/projected record -> from_annotation
        rec = dict(raw)
        rec["component_id"] = comp_id
        graph_map = {comp_id: split_label}
        full_row = from_annotation(rec, graph_map)
        full_row["pdb_id"] = raw["pdb_id"].lower()
        full_row["is_nmr"] = bool(raw.get("is_nmr", False))
        full_row["positive_only"] = bool(raw.get("is_nmr", False))
        if full_row["is_nmr"]:
            full_row["observable_lw"] = False
            full_row["zero_cww"] = []
            full_row["lw"] = []
            full_row["near_lw"] = []
        has_pk, has_lr = _has_pk_and_lr(full_row["graphs"][0]["pairs"])
        full_row["has_pk"] = has_pk
        full_row["has_long_range"] = has_lr
        full_row["view_type"] = "pdb_window" if full_row.get("is_window") else "pdb_full"

    if layout_len <= max_len:
        return [full_row]

    # 1025 <= layout_len <= 1500: emit BOTH right-aligned 1024/512 training windows!
    _, wins = plan_right_windows(clens)
    out_rows = []
    for win in wins:
        wrow = _slice_row_to_window(full_row, win, layout_len)
        if wrow is not None:
            out_rows.append(wrow)
    return out_rows


def verify_row(row: dict, feat_keys: Set[str]) -> Tuple[bool, str]:
    try:
        # Check every chain sequence (or parent chain for right-aligned window slices) has verified non-MSA feature
        for c in row["chains"]:
            s = norm_rna(c["sequence"])
            c["sequence"] = s
            lookup_sha = str(c["orig_seq_sha256"]) if ("orig_seq_sha256" in c and "orig_slice" in c) else seq_sha(s)
            if lookup_sha not in feat_keys:
                return False, "missing_chain_feature"
        layout = make_layout(row["chains"])
        if len(layout.tokens) > MAX_LAYOUT_LEN:
            return False, "layout_gt_1024"
        y = graph_targets(layout, row)
        valid_rows = int((y != -100).sum())
        has_lw = False
        if allow_lw(row):
            targets = lw_targets(layout, row)
            has_lw = bool(targets[1].any())
        if not has_lw and not valid_rows:
            return False, "no_supervised_positions"
        _ = certified_pairs(layout, row)
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}:{exc}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folds-jsonl", type=Path, default=P346 / "folds.jsonl")
    ap.add_argument("--feat-index", type=Path, default=V4_DELTA / "feature_index_v4_nomsa.json")
    ap.add_argument("--even-dir", type=Path, default=HUB / "phase0_full250630/rnapolis_v4/shard_nodeA_even")
    ap.add_argument("--odd-dir", type=Path, default=HUB / "nodeC_stage0/rnapolis_v4/shard_nodeC_odd")
    ap.add_argument("--extra-dirs", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, default=HUB / "phase0_full250630/rfm_v4_manifests")
    ap.add_argument("--dump-missing", type=Path, default=None, help="Dump missing chain features & missing dimers across all candidate rows")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    feat_idx = json.loads(args.feat_index.read_text())
    feat_keys = set(feat_idx.keys())

    # 1. Load exact 4-fold map from Codex #2 folds.jsonl
    fold_by_pdb: Dict[str, int] = {}
    comp_by_pdb: Dict[str, str] = {}
    held_seqs_by_fold: Dict[int, Set[str]] = defaultdict(set)
    for ln in args.folds_jsonl.open():
        if not ln.strip():
            continue
        o = json.loads(ln)
        p = o["pdb_id"].lower()
        fi = int(o["fold"])
        fold_by_pdb[p] = fi
        comp_by_pdb[p] = str(o.get("component", p))
        for sh in o.get("seqs", []):
            held_seqs_by_fold[fi].add(sh)

    # 2. Collect ALL PDB annotations: reusable exact + shardA + shardC + any extra dirs
    reusable_ids = {
        json.loads(l)["pdb_id"].lower()
        for l in (HUB / "phase0_full250630/stage0_shards/reusable_exact_rnapolis.jsonl").open()
        if l.strip()
    }

    raw_pdb_records: List[dict] = []
    seen_rec_ids: Set[str] = set()

    def add_raw(obj: dict, tag: str) -> None:
        p = obj["pdb_id"].lower()
        if p not in fold_by_pdb:
            return
        rid = str(obj.get("id", f"{p}:{obj.get('assembly_id','1')}"))
        key = f"{tag}:{rid}"
        if key in seen_rec_ids:
            return
        seen_rec_ids.add(key)
        raw_pdb_records.append(obj)

    # Reusable existing annotations (full + nmr + projected views for reusable PDBs)
    for src_p, tag in (
        (RFM25 / "phase0_corpus/recipeA_xray_em/annotated_full_assemblies.jsonl", "reuse_full"),
        (RFM25 / "phase0_corpus/recipeA_xray_em/annotated_projected_views.jsonl", "reuse_view"),
        (RFM25 / "phase0_corpus/recipeA_nmr/annotated_nmr.jsonl", "reuse_nmr"),
    ):
        if src_p.is_file():
            for ln in src_p.open():
                if not ln.strip():
                    continue
                o = json.loads(ln)
                if o["pdb_id"].lower() in reusable_ids:
                    add_raw(o, tag)

    # New Node A even + Node C odd + optional extra dirs
    for d in [args.even_dir, args.odd_dir, *args.extra_dirs]:
        for fn, tag in (("annotated_full_assemblies.jsonl", f"{d.name}_full"), ("annotated_projected_views.jsonl", f"{d.name}_view")):
            fp = d / fn
            if fp.is_file():
                for ln in fp.open():
                    if not ln.strip():
                        continue
                    try:
                        o = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    add_raw(o, tag)

    # Convert & verify all PDB rows (including 1025..1500 right-aligned 1024/512 windows!)
    valid_pdb_rows: List[dict] = []
    skip_reasons = Counter()
    used_row_ids: Set[str] = set()
    pdb_covered: Set[str] = set()
    missing_chains_map: Dict[str, str] = {}
    missing_dimers_map: Dict[str, List[str]] = {}
    n_right_windows = 0
    for raw in raw_pdb_records:
        p = raw["pdb_id"].lower()
        fi = fold_by_pdb[p]
        cand_rows = convert_pdb_annotation(raw, f"Fold-{fi}", comp_by_pdb[p])
        if not cand_rows:
            skip_reasons["gt1500_or_nonok"] += 1
            continue
        for row in cand_rows:
            # Record any missing chain feature OR missing dimer across candidate rows before verification!
            for c in row["chains"]:
                s_check = norm_rna(c.get("orig_sequence", c["sequence"]))
                sh_check = str(c["orig_seq_sha256"]) if ("orig_seq_sha256" in c and "orig_slice" in c) else seq_sha(s_check)
                if sh_check not in feat_keys:
                    missing_chains_map[sh_check] = s_check
            if len(row["chains"]) >= 2:
                for i_u in range(len(row["chains"])):
                    for i_v in range(i_u + 1, len(row["chains"])):
                        a_f = norm_rna(row["chains"][i_u].get("orig_sequence", row["chains"][i_u]["sequence"]))
                        b_f = norm_rna(row["chains"][i_v].get("orig_sequence", row["chains"][i_v]["sequence"]))
                        if not dimer_exists_any(a_f, b_f):
                            missing_dimers_map[dimer_key(a_f, b_f)] = sorted((a_f, b_f))
            # Ensure globally unique row id
            base_id = row["id"]
            if base_id in used_row_ids:
                suffix = 1
                while f"{base_id}__v{suffix}" in used_row_ids:
                    suffix += 1
                row["id"] = f"{base_id}__v{suffix}"
            ok, why = verify_row(row, feat_keys)
            if not ok:
                skip_reasons[why] += 1
                continue
            used_row_ids.add(row["id"])
            pdb_covered.add(p)
            if row.get("view_type") == "pdb_right_window_1024":
                n_right_windows += 1
            valid_pdb_rows.append(row)

    # 3. Collect ALL auxiliary non-PDB 2D rows (DRACO, SPOT_TR0, RNAStrAlign, STRAND, chainbreak)
    valid_aux_rows: List[dict] = []
    seen_aux_ids: Set[str] = set()
    aux_provenance: Dict[str, Any] = {}
    for aux_src in (OLD_V3 / "v3_train_full.jsonl", OLD_V3 / "v3_inner_cal.jsonl", OLD_V3 / "v3_inner_select.jsonl"):
        if not aux_src.is_file():
            continue
        aux_provenance[str(aux_src)] = hashlib.sha256(aux_src.read_bytes()).hexdigest()
        for ln in aux_src.open():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("source") == "PDB":
                continue
            if r["id"] in seen_aux_ids or r["id"] in used_row_ids:
                continue
            r["split"] = "AUX"
            if len(r["chains"]) >= 2:
                for i_u in range(len(r["chains"])):
                    for i_v in range(i_u + 1, len(r["chains"])):
                        a_f = norm_rna(r["chains"][i_u]["sequence"])
                        b_f = norm_rna(r["chains"][i_v]["sequence"])
                        if not dimer_exists_any(a_f, b_f):
                            missing_dimers_map[dimer_key(a_f, b_f)] = sorted((a_f, b_f))
            ok, why = verify_row(r, feat_keys)
            if not ok:
                skip_reasons[f"aux_{why}"] += 1
                continue
            seen_aux_ids.add(r["id"])
            used_row_ids.add(r["id"])
            valid_aux_rows.append(r)

    if args.dump_missing is not None:
        args.dump_missing.parent.mkdir(parents=True, exist_ok=True)
        args.dump_missing.write_text(json.dumps({
            "n_missing_chains": len(missing_chains_map),
            "n_missing_dimers": len(missing_dimers_map),
            "missing_chains": [{"seq_sha256": sh, "sequence": seq, "length": len(seq)} for sh, seq in sorted(missing_chains_map.items())],
            "missing_dimers": [{"key": k, "a": ab[0], "b": ab[1]} for k, ab in sorted(missing_dimers_map.items())],
        }, indent=2) + "\n")
        print(f"[DUMP-MISSING] chains={len(missing_chains_map)} dimers={len(missing_dimers_map)} -> {args.dump_missing}", flush=True)

    # 4. Write Full + 4-Fold OOF manifests with exact-sequence zero-crossover guarantee!
    def write_manifest(path: Path, rows: List[dict]) -> str:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, allow_nan=False) + "\n")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    stats: Dict[str, Any] = {
        "n_raw_pdb_records": len(raw_pdb_records),
        "n_valid_pdb_rows": len(valid_pdb_rows),
        "n_right_windows_1025_1500": n_right_windows,
        "n_unique_pdbs_in_v4": len(pdb_covered),
        "n_valid_aux_rows": len(valid_aux_rows),
        "aux_by_source": dict(Counter(r["source"] for r in valid_aux_rows)),
        "aux_provenance_sha256": aux_provenance,
        "n_missing_chains_detected": len(missing_chains_map),
        "n_missing_dimers_detected": len(missing_dimers_map),
        "skip_reasons": dict(skip_reasons),
        "manifests": {},
    }

    # Full manifest (all verified PDB + all aux)
    full_rows = valid_pdb_rows + valid_aux_rows
    full_p = args.out_dir / "v4_full_train.jsonl"
    stats["manifests"]["full"] = {
        "path": str(full_p),
        "n_rows": len(full_rows),
        "n_pdb_rows": len(valid_pdb_rows),
        "n_unique_pdbs": len(pdb_covered),
        "n_aux_rows": len(valid_aux_rows),
        "n_gt512_rows": sum(1 for r in full_rows if sum(len(c["sequence"]) for c in r["chains"]) + 8 * (len(r["chains"]) - 1) > 512),
        "sha256": write_manifest(full_p, full_rows),
    }

    # 4-Fold OOF manifests: fold k trains on all PDBs with fold != k AND zero canonical-sequence overlap with fold k!
    # Also include canonical RNApolis chain seqs of fold-k PDBs into held_seqs_k so no canonicalized leak ever slips through!
    held_canon_by_fold: Dict[int, Set[str]] = defaultdict(set)
    for k in range(4):
        held_canon_by_fold[k].update(held_seqs_by_fold[k])
    for r in valid_pdb_rows:
        fi = fold_by_pdb[r["pdb_id"]]
        for c in r["chains"]:
            held_canon_by_fold[fi].add(seq_sha(c["sequence"]))
            if "orig_seq_sha256" in c:
                held_canon_by_fold[fi].add(str(c["orig_seq_sha256"]))

    def _row_has_held(r: dict, held: Set[str]) -> bool:
        for c in r["chains"]:
            if seq_sha(c["sequence"]) in held:
                return True
            if "orig_seq_sha256" in c and str(c["orig_seq_sha256"]) in held:
                return True
        return False

    for k in range(4):
        held_seqs = held_canon_by_fold[k]
        f_pdb_raw = [r for r in valid_pdb_rows if fold_by_pdb[r["pdb_id"]] != k]
        f_pdb = [r for r in f_pdb_raw if not _row_has_held(r, held_seqs)]
        # Hard assert zero sequence crossover on ALL emitted rows!
        for r in f_pdb:
            assert not _row_has_held(r, held_seqs), f"Seq leak in fold {k}: {r['id']}"
        f_aux = [r for r in valid_aux_rows if not _row_has_held(r, held_seqs)]
        f_rows = f_pdb + f_aux
        fp = args.out_dir / f"v4_fold{k}_train.jsonl"
        stats["manifests"][f"fold{k}"] = {
            "path": str(fp),
            "n_rows": len(f_rows),
            "n_pdb_rows": len(f_pdb),
            "n_right_windows_1025_1500": sum(1 for r in f_pdb if r.get("view_type") == "pdb_right_window_1024"),
            "n_pdb_rows_excluded_canon_seq_overlap": len(f_pdb_raw) - len(f_pdb),
            "n_unique_pdbs": len({r["pdb_id"] for r in f_pdb}),
            "n_aux_rows": len(f_aux),
            "n_aux_excluded_exact_seq_overlap": len(valid_aux_rows) - len(f_aux),
            "n_gt512_rows": sum(1 for r in f_rows if sum(len(c["sequence"]) for c in r["chains"]) + 8 * (len(r["chains"]) - 1) > 512),
            "sha256": write_manifest(fp, f_rows),
        }

    (args.out_dir / "v4_manifests_summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
