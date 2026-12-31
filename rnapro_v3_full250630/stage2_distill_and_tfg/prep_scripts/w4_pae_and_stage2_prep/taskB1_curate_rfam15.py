#!/usr/bin/env python3
"""Task B1-0 (`W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP`):
Curate 3,000 high-diversity single-family representative RNA chains (30 <= L <= 1,500)
STRICTLY from local Rfam 15.0 (`Rfam.seed.gz`, Release 15.0, Sep 2024).

Hard Zero-Leakage & Compliance Guarantees:
  - STRICTLY Rfam 15.0 ONLY (`/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/Rfam.seed.gz`
    + `RFMcoFold_deployment_20261202/assets/rfam15/{Rfam.cm,Rfam.clanin}`). NEVER touches Rfam 15.1!
  - Verifies `Release 15.0` string in `/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam/README`.
  - Excludes ALL exact sequence duplicates (`seq_sha256`) present in `keep8515` (`catalog.jsonl` 5,162 seqs
    UNION `feature_index_v4_nomsa.json` keys).
  - Strictly enforces `30 <= L <= 1,500` (ZERO `>1,500` chains, ZERO `<30` chains), `>=95%` canonical ACGU
    (T->U, non-ACGU -> N), 1 unique representative per unique Rfam 15.0 family, and unique `seq_sha256`.
  - Exports per-target Protenix-ready `.a3m` seed MSA (`rfam15_a3m/{rfam_ac}.a3m`) AND projected
    Stockholm `#=GC SS_cons` 2D base-pair constraints (`rfam15_ss_cons.jsonl`).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
RFAM_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam")
RFAM_SEED_GZ = RFAM_DIR / "Rfam.seed.gz"
RFAM_README = RFAM_DIR / "README"
RFAM_CM = ROOT / "RFMcoFold_deployment_20261202/assets/rfam15/Rfam.cm"
RFAM_CLANIN = ROOT / "RFMcoFold_deployment_20261202/assets/rfam15/Rfam.clanin"
CATALOG_8473 = ROOT / "group_sync_20261218/work_codex2/phase0_346/preview/catalog.jsonl"
FEAT_IDX_V4 = HUB / "phase0_full250630/rfm_v4_features_delta/feature_index_v4_nomsa.json"

OUT_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
A3M_DIR = OUT_DIR / "rfam15_a3m"

TARGET_POOL_SIZE = 3000
MIN_LEN = 30
MAX_LEN = 1500
MIN_ACGU_FRAC = 0.95
MAX_A3M_SEQS = 512

WUSS_PAIRS = {
    "<": ">",
    "(": ")",
    "[": "]",
    "{": "}",
}
# Add pseudoknot letter pairs A/a .. Z/z
for _ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    WUSS_PAIRS[_ch] = _ch.lower()
WUSS_CLOSERS = {v: k for k, v in WUSS_PAIRS.items()}
GAP_CHARS = frozenset({".", "-"})


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def normalize_rna(raw: str) -> Tuple[str, float, int]:
    """Return `(norm_seq_ACGU_N, acgu_frac, n_unknown_nt)` from ungapped sequence."""
    s = raw.upper().replace("T", "U")
    L = len(s)
    if L == 0:
        return "", 0.0, 0
    n_canon = sum(1 for c in s if c in ("A", "C", "G", "U"))
    norm = re.sub(r"[^ACGU]", "N", s)
    return norm, float(n_canon) / float(L), norm.count("N")


def load_keep8515_exclusions() -> Tuple[Set[str], Dict[str, Any]]:
    """Collect ALL unique RNA seq_sha256 from keep8515 catalog & v4 non-MSA feature index."""
    excl_cat: Set[str] = set()
    n_entries = 0
    with CATALOG_8473.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_entries += 1
            row = json.loads(line)
            for ch in row.get("rna_chains", []):
                norm, _, _ = normalize_rna(ch["sequence"])
                if norm:
                    excl_cat.add(sha256_str(norm))

    excl_v4: Set[str] = set()
    if FEAT_IDX_V4.is_file():
        idx = json.loads(FEAT_IDX_V4.read_text(encoding="utf-8"))
        excl_v4.update(idx.keys())

    union = excl_cat | excl_v4
    meta = {
        "catalog_path": str(CATALOG_8473),
        "catalog_sha256": sha256_file(CATALOG_8473),
        "catalog_n_entries": n_entries,
        "catalog_n_unique_rna_seqs": len(excl_cat),
        "v4_index_path": str(FEAT_IDX_V4),
        "v4_index_n_keys": len(excl_v4),
        "total_excluded_unique_rna_hashes": len(union),
    }
    return union, meta


def parse_wuss_pairs_projected(ss_cons: str, col_to_pos: Dict[int, int], L: int) -> Tuple[List[List[int]], str]:
    """Parse WUSS SS_cons into matched 0-based base pairs on representative sequence."""
    if not ss_cons:
        return [], "." * L
    stacks: Dict[str, List[int]] = defaultdict(list)
    raw_pairs: List[Tuple[int, int]] = []
    for col, ch in enumerate(ss_cons):
        if ch in WUSS_PAIRS:
            stacks[ch].append(col)
        elif ch in WUSS_CLOSERS:
            opener = WUSS_CLOSERS[ch]
            if stacks[opener]:
                c_i = stacks[opener].pop()
                raw_pairs.append((c_i, col))

    # Project to ungapped representative positions, enforce |i-j| >= 3 and 1-to-1 matching
    used: Set[int] = set()
    pairs: List[List[int]] = []
    for c_i, c_j in sorted(raw_pairs):
        if c_i in col_to_pos and c_j in col_to_pos:
            pi, pj = col_to_pos[c_i], col_to_pos[c_j]
            if pi > pj:
                pi, pj = pj, pi
            if pj - pi >= 3 and pi not in used and pj not in used:
                used.add(pi)
                used.add(pj)
                pairs.append([pi, pj])

    # Build clean nested dot-bracket (standard () for nested; omit crossing from () string but keep ALL in pairs)
    db = ["."] * L
    nested_stack: List[Tuple[int, int]] = []
    for pi, pj in pairs:
        # Check non-crossing against already-assigned () pairs
        cross = False
        for a, b in nested_stack:
            if (a < pi < b < pj) or (pi < a < pj < b):
                cross = True
                break
        if not cross:
            db[pi] = "("
            db[pj] = ")"
            nested_stack.append((pi, pj))
    return pairs, "".join(db)


def build_a3m_lines(
    rep_name: str,
    rep_aligned: str,
    rep_norm_seq: str,
    all_aligned: List[Tuple[str, str]],
    max_seqs: int = MAX_A3M_SEQS,
) -> Tuple[List[str], int]:
    """Build standard Protenix-ingestible A3M anchored to representative match columns."""
    match_cols = [i for i, c in enumerate(rep_aligned) if c not in GAP_CHARS]
    assert len(match_cols) == len(rep_norm_seq)
    match_set = set(match_cols)

    lines = [f">{rep_name}", rep_norm_seq]
    seen_seqs: Set[str] = {rep_norm_seq}
    n_seqs = 1

    for nm, aln in all_aligned:
        if nm == rep_name:
            continue
        if n_seqs >= max_seqs:
            break
        if len(aln) != len(rep_aligned):
            continue
        out_chars: List[str] = []
        non_gap_match = 0
        for col, c in enumerate(aln):
            if col in match_set:
                if c in GAP_CHARS:
                    out_chars.append("-")
                else:
                    uc = c.upper().replace("T", "U")
                    out_chars.append(uc if uc in ("A", "C", "G", "U") else "N")
                    non_gap_match += 1
            else:
                if c not in GAP_CHARS:
                    lc = c.lower().replace("t", "u")
                    out_chars.append(lc if lc in ("a", "c", "g", "u") else "n")
        if non_gap_match < max(10, int(0.5 * len(match_cols))):
            continue
        a3m_seq = "".join(out_chars)
        if a3m_seq in seen_seqs:
            continue
        seen_seqs.add(a3m_seq)
        lines.append(f">{nm}")
        lines.append(a3m_seq)
        n_seqs += 1
    return lines, n_seqs


def iter_stockholm_families(seed_gz: Path):
    """Stream Rfam 15.0 Stockholm records cleanly (latin-1 safe for author accents)."""
    ac = ""
    fid = ""
    desc = ""
    tp = ""
    cl = ""
    ss_parts: List[str] = []
    seq_parts: Dict[str, List[str]] = defaultdict(list)
    seq_order: List[str] = []

    with gzip.open(seed_gz, "rt", encoding="latin-1") as f:
        for raw_line in f:
            line = raw_line.rstrip("\r\n")
            if line == "//":
                if ac:
                    yield {
                        "rfam_ac": ac,
                        "rfam_id": fid,
                        "description": desc,
                        "rna_type": tp,
                        "clan": cl or "NO_CLAN",
                        "ss_cons": "".join(ss_parts),
                        "aligned": [(nm, "".join(seq_parts[nm])) for nm in seq_order],
                    }
                ac = fid = desc = tp = cl = ""
                ss_parts = []
                seq_parts = defaultdict(list)
                seq_order = []
                continue
            if not line or line.startswith("# STOCKHOLM"):
                continue
            if line.startswith("#=GF "):
                parts = line.split(None, 2)
                if len(parts) >= 3:
                    tag, val = parts[1], parts[2].strip()
                    if tag == "AC":
                        ac = val
                    elif tag == "ID":
                        fid = val
                    elif tag == "DE":
                        desc = val
                    elif tag == "TP":
                        tp = val
                    elif tag == "CL":
                        cl = val
            elif line.startswith("#=GC SS_cons"):
                parts = line.split(None, 2)
                if len(parts) == 3:
                    ss_parts.append(parts[2].strip())
            elif line.startswith("#"):
                continue
            else:
                parts = line.split(None, 1)
                if len(parts) == 2:
                    nm, seg = parts[0], parts[1].strip()
                    if nm not in seq_parts:
                        seq_order.append(nm)
                    seq_parts[nm].append(seg)


def main() -> None:
    t0 = time.monotonic()
    # Hard Release 15.0 provenance gate!
    readme_txt = RFAM_README.read_text(encoding="utf-8", errors="replace")
    assert "Release 15.0" in readme_txt, "HARD BLOCK: Rfam README does NOT say Release 15.0!"
    assert "15.1" not in str(RFAM_SEED_GZ) and "15.1" not in str(RFAM_CM), "HARD BLOCK: Rfam 15.1 forbidden!"
    assert RFAM_SEED_GZ.is_file() and RFAM_CM.is_file() and RFAM_CLANIN.is_file()

    excl_hashes, excl_meta = load_keep8515_exclusions()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    A3M_DIR.mkdir(parents=True, exist_ok=True)

    candidates: List[Dict[str, Any]] = []
    stats = Counter()

    for fam in iter_stockholm_families(RFAM_SEED_GZ):
        stats["total_rfam15_families"] += 1
        aligned = fam["aligned"]
        ss_cons = fam["ss_cons"]

        # Evaluate all candidate sequences in this family
        valid_members: List[Tuple[str, str, str, int, float, int, str]] = []
        lengths_all: List[int] = []
        for nm, aln in aligned:
            ungapped = "".join(c for c in aln if c not in GAP_CHARS)
            L = len(ungapped)
            if L > 0:
                lengths_all.append(L)
            if not (MIN_LEN <= L <= MAX_LEN):
                continue
            norm, acgu_frac, n_unk = normalize_rna(ungapped)
            if acgu_frac < MIN_ACGU_FRAC:
                continue
            h = sha256_str(norm)
            if h in excl_hashes:
                stats["skipped_keep8515_dup_member"] += 1
                continue
            valid_members.append((nm, aln, norm, L, acgu_frac, n_unk, h))

        if not valid_members:
            if any(L > MAX_LEN for L in lengths_all):
                stats["excluded_all_gt1500"] += 1
            elif any(L < MIN_LEN for L in lengths_all):
                stats["excluded_all_lt30"] += 1
            else:
                stats["excluded_other_or_dup"] += 1
            continue

        # Pick representative closest to family median valid length, preferring 100% pure ACGU
        med_len = sorted(m[3] for m in valid_members)[len(valid_members) // 2]
        valid_members.sort(key=lambda m: (m[5], -round(m[4], 6), abs(m[3] - med_len), m[0], m[6]))
        rep_nm, rep_aln, rep_seq, rep_L, rep_acgu, rep_unk, rep_sha = valid_members[0]

        # Project SS_cons onto representative ungapped coordinates
        col_to_pos: Dict[int, int] = {}
        pos = 0
        for col, c in enumerate(rep_aln):
            if c not in GAP_CHARS:
                col_to_pos[col] = pos
                pos += 1
        assert pos == rep_L
        ss_pairs, db_str = parse_wuss_pairs_projected(ss_cons, col_to_pos, rep_L)

        candidates.append({
            "rfam_ac": fam["rfam_ac"],
            "rfam_id": fam["rfam_id"],
            "description": fam["description"],
            "rna_type": fam["rna_type"],
            "clan": fam["clan"],
            "rep_seq_name": rep_nm,
            "rep_aligned": rep_aln,
            "all_aligned": aligned,
            "sequence": rep_seq,
            "seq_sha256": rep_sha,
            "length": rep_L,
            "acgu_frac": round(rep_acgu, 6),
            "n_unknown_nt": rep_unk,
            "n_seed_seqs": len(aligned),
            "n_ss_pairs": len(ss_pairs),
            "ss_pair_frac": round((2.0 * len(ss_pairs)) / float(rep_L), 5),
            "ss_pairs": ss_pairs,
            "ss_dotbracket": db_str,
            "mode": "full" if rep_L <= 1024 else "window_1024_512_right",
        })

    stats["eligible_families_pre_dedup"] = len(candidates)

    # Deduplicate by seq_sha256 across families (keep lexicographically first rfam_ac with richer SS/MSA)
    candidates.sort(key=lambda c: (-c["n_ss_pairs"], -c["n_seed_seqs"], c["rfam_ac"]))
    uniq_cands: List[Dict[str, Any]] = []
    seen_sha: Set[str] = set()
    for c in candidates:
        if c["seq_sha256"] in seen_sha:
            stats["cross_family_exact_seq_dup"] += 1
            continue
        seen_sha.add(c["seq_sha256"])
        uniq_cands.append(c)
    stats["eligible_unique_families"] = len(uniq_cands)

    # Stratified high-diversity selection of exact TARGET_POOL_SIZE = 3,000 families:
    # Tier 1: ALL long chains > 250 nt (includes ALL 5 chains in 1025..1500, ALL 33 in 513..1024, ALL 208 in 251..512!)
    selected_acs: Set[str] = set()
    selected: List[Dict[str, Any]] = []

    def _add(c: Dict[str, Any], tier: str) -> None:
        if c["rfam_ac"] not in selected_acs:
            c["selection_tier"] = tier
            selected_acs.add(c["rfam_ac"])
            selected.append(c)

    for c in sorted(uniq_cands, key=lambda x: (-x["length"], x["rfam_ac"])):
        if c["length"] > 250:
            _add(c, "tier1_long_gt250")

    # Tier 2: Guarantee >=1 representative from EVERY Rfam clan & EVERY RNA type!
    covered_clans: Set[str] = {c["clan"] for c in selected if c["clan"] != "NO_CLAN"}
    covered_types: Set[str] = {c["rna_type"] for c in selected}
    rem = [c for c in uniq_cands if c["rfam_ac"] not in selected_acs]
    rem.sort(key=lambda c: (
        0 if c["n_unknown_nt"] == 0 else 1,
        0 if c["n_ss_pairs"] >= 5 else 1,
        -min(c["n_seed_seqs"], 64),
        -c["n_ss_pairs"],
        c["rfam_ac"],
    ))
    for c in rem:
        need_clan = (c["clan"] != "NO_CLAN") and (c["clan"] not in covered_clans)
        need_type = c["rna_type"] not in covered_types
        if need_clan or need_type:
            _add(c, "tier2_clan_or_type_cover")
            if c["clan"] != "NO_CLAN":
                covered_clans.add(c["clan"])
            covered_types.add(c["rna_type"])

    # Tier 3: Fill remaining slots up to TARGET_POOL_SIZE with highest-quality diverse families
    # (balanced across pure ACGU, structured SS_cons, MSA depth, and length diversity!)
    rem2 = [c for c in uniq_cands if c["rfam_ac"] not in selected_acs]
    # Round-robin across RNA types to prevent any single huge type (like snoRNA/miRNA) from crowding out riboswitches/sRNA/cis-reg!
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in rem2:
        by_type[c["rna_type"]].append(c)
    for tp_k in by_type:
        by_type[tp_k].sort(key=lambda c: (
            0 if c["n_unknown_nt"] == 0 else 1,
            0 if c["n_ss_pairs"] >= 5 else 1,
            -min(c["n_seed_seqs"], 64),
            -c["length"],
            c["rfam_ac"],
        ))
    type_keys = sorted(by_type.keys())
    ptrs = {k: 0 for k in type_keys}
    while len(selected) < TARGET_POOL_SIZE:
        progressed = False
        for k in type_keys:
            if len(selected) >= TARGET_POOL_SIZE:
                break
            lst = by_type[k]
            if ptrs[k] < len(lst):
                _add(lst[ptrs[k]], "tier3_stratified_diverse")
                ptrs[k] += 1
                progressed = True
        if not progressed:
            break

    assert len(selected) == TARGET_POOL_SIZE, f"Expected {TARGET_POOL_SIZE}, got {len(selected)}"
    selected.sort(key=lambda c: (c["length"], c["rfam_ac"]))

    # Final hard invariants & export `.a3m`, `rfam15_distill_3000.jsonl`, `rfam15_ss_cons.jsonl`
    pool_jsonl = OUT_DIR / "rfam15_distill_3000.jsonl"
    ss_jsonl = OUT_DIR / "rfam15_ss_cons.jsonl"

    bins = Counter()
    type_counts = Counter()
    tier_counts = Counter()
    n_with_ss = 0
    a3m_depths: List[int] = []

    with pool_jsonl.open("w", encoding="utf-8") as fp_pool, ss_jsonl.open("w", encoding="utf-8") as fp_ss:
        for rec in selected:
            L = rec["length"]
            assert MIN_LEN <= L <= MAX_LEN
            assert rec["seq_sha256"] not in excl_hashes
            assert rec["acgu_frac"] >= MIN_ACGU_FRAC

            a3m_lines, n_a3m = build_a3m_lines(
                rec["rep_seq_name"], rec["rep_aligned"], rec["sequence"], rec["all_aligned"], max_seqs=MAX_A3M_SEQS
            )
            a3m_path = A3M_DIR / f"{rec['rfam_ac']}.a3m"
            a3m_path.write_text("\n".join(a3m_lines) + "\n", encoding="utf-8")
            a3m_depths.append(n_a3m)

            if L <= 100:
                bins["30..100"] += 1
            elif L <= 250:
                bins["101..250"] += 1
            elif L <= 512:
                bins["251..512"] += 1
            elif L <= 1024:
                bins["513..1024"] += 1
            else:
                bins["1025..1500"] += 1

            type_counts[rec["rna_type"]] += 1
            tier_counts[rec["selection_tier"]] += 1
            if rec["n_ss_pairs"] > 0:
                n_with_ss += 1

            pool_row = {
                "rfam_ac": rec["rfam_ac"],
                "rfam_id": rec["rfam_id"],
                "description": rec["description"],
                "rna_type": rec["rna_type"],
                "clan": rec["clan"],
                "rep_seq_name": rec["rep_seq_name"],
                "seq_sha256": rec["seq_sha256"],
                "sequence": rec["sequence"],
                "length": L,
                "mode": rec["mode"],
                "acgu_frac": rec["acgu_frac"],
                "n_unknown_nt": rec["n_unknown_nt"],
                "n_seed_seqs": rec["n_seed_seqs"],
                "n_a3m_seqs": n_a3m,
                "n_ss_pairs": rec["n_ss_pairs"],
                "ss_pair_frac": rec["ss_pair_frac"],
                "selection_tier": rec["selection_tier"],
                "a3m_relpath": f"rfam15_a3m/{rec['rfam_ac']}.a3m",
            }
            fp_pool.write(json.dumps(pool_row, ensure_ascii=False) + "\n")

            ss_row = {
                "rfam_ac": rec["rfam_ac"],
                "seq_sha256": rec["seq_sha256"],
                "length": L,
                "n_ss_pairs": rec["n_ss_pairs"],
                "ss_dotbracket": rec["ss_dotbracket"],
                "ss_pairs": rec["ss_pairs"],
            }
            fp_ss.write(json.dumps(ss_row, ensure_ascii=False) + "\n")

    # Verify zero duplicate rfam_ac and zero duplicate seq_sha256
    assert len({r["rfam_ac"] for r in selected}) == TARGET_POOL_SIZE
    assert len({r["seq_sha256"] for r in selected}) == TARGET_POOL_SIZE

    lens_sorted = sorted(r["length"] for r in selected)
    a3m_sorted = sorted(a3m_depths)
    summary = {
        "ticket": "W4_4090_PAE_RERANKER_AND_STAGE2_DISTILL_PREP",
        "rfam_release_verified": "15.0",
        "rfam15_1_touched": False,
        "provenance_sha256": {
            "Rfam.seed.gz": sha256_file(RFAM_SEED_GZ),
            "README": sha256_file(RFAM_README),
            "Rfam.cm": sha256_file(RFAM_CM),
            "Rfam.clanin": sha256_file(RFAM_CLANIN),
        },
        "keep8515_exclusion": excl_meta,
        "scan_stats": dict(stats),
        "selected_pool": {
            "n_targets": len(selected),
            "n_unique_families": len(selected),
            "n_unique_seq_sha256": len(selected),
            "n_unique_clans_covered": len({r["clan"] for r in selected if r["clan"] != "NO_CLAN"}),
            "n_unique_rna_types_covered": len(type_counts),
            "n_full_le1024": sum(1 for r in selected if r["length"] <= 1024),
            "n_window_1025_1500": sum(1 for r in selected if r["length"] > 1024),
            "n_gt1500": sum(1 for r in selected if r["length"] > 1500),
            "n_lt30": sum(1 for r in selected if r["length"] < 30),
            "n_pure_acgu_zero_N": sum(1 for r in selected if r["n_unknown_nt"] == 0),
            "n_with_ss_cons_pairs": n_with_ss,
            "length_min": lens_sorted[0],
            "length_median": lens_sorted[len(lens_sorted) // 2],
            "length_p90": lens_sorted[int(0.90 * len(lens_sorted))],
            "length_max": lens_sorted[-1],
            "a3m_depth_median": a3m_sorted[len(a3m_sorted) // 2],
            "a3m_depth_mean": round(sum(a3m_sorted) / float(len(a3m_sorted)), 2),
            "length_bins": dict(bins),
            "selection_tiers": dict(tier_counts),
            "top15_rna_types": type_counts.most_common(15),
        },
        "outputs": {
            "pool_jsonl": str(pool_jsonl),
            "ss_cons_jsonl": str(ss_jsonl),
            "a3m_dir": str(A3M_DIR),
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (OUT_DIR / "rfam15_curation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["selected_pool"], indent=2), flush=True)


if __name__ == "__main__":
    main()
