#!/usr/bin/env python3
"""W16 Step 1: Curate 10,000 High-Diversity Rfam 15.0 Stage-2 Distillation Pool (`30 <= L <= 1,500`).

Strictly Rfam 15.0 ONLY (`Rfam.seed.gz` b06ac74d..., `README` fd435d38... Release 15.0,
`assets/rfam15/{Rfam.cm,Rfam.clanin}`). NEVER touches Rfam 15.1, `full_alignments/`, `rfam_full.fa`,
or any post-2025-06-30 / sealed dataset!

Three-Layer Deterministic Selection (exact 10,000 unique targets & unique seq_sha256):
  - Layer 1 (3,000): Exact bit-identical preservation of W4 `rfam15_distill_3000.jsonl` prefix
    (`target_id = rfam15_{ac.lower()}`, same `seq_sha256`, same `sequence`, zero rework on W4/W12!).
  - Layer 2 (~1,100): 100% coverage of ALL remaining eligible Rfam 15.0 families (`~4,100` total unique families),
    strictly excluding keep8515 (12,144 hashes) AND Tier-1 (711 hashes).
  - Layer 3 (~5,900): Within-family greedy low-identity (`<= 80%` under BOTH Stockholm match/min_len and
    match/both_nongap metrics!) diverse member expansion from `Rfam.seed.gz`, strictly excluding keep8515 & Tier-1,
    prioritizing pure ACGU, `L >= 120`, rich `SS_cons`, and structured RNA types with per-family cap!
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
W4_DIR = HUB / "node4090/w4_pae_and_stage2_prep"
W5_DIR = HUB / "node4090/w5_eval_v3_and_tfg_pack"
W16_DIR = HUB / "node4090/w16_rfam15_10k_distill_and_legal_msa"

RFAM_DIR = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/data/rfam")
RFAM_SEED_GZ = RFAM_DIR / "Rfam.seed.gz"
RFAM_README = RFAM_DIR / "README"
RFAM_CM = ROOT / "RFMcoFold_deployment_20261202/assets/rfam15/Rfam.cm"
RFAM_CLANIN = ROOT / "RFMcoFold_deployment_20261202/assets/rfam15/Rfam.clanin"
CATALOG_8473 = ROOT / "group_sync_20261218/work_codex2/phase0_346/preview/catalog.jsonl"
FEAT_IDX_V4 = HUB / "phase0_full250630/rfm_v4_features_delta/feature_index_v4_nomsa.json"
TIER1_INDEX = W5_DIR / "tier1_tfg_hints_pack/tier1_hints_index.jsonl"
W4_POOL_JSONL = W4_DIR / "rfam15_distill_3000.jsonl"

sys.path.insert(0, str(HUB / "node4090/w14b_stage2_s2fix369_2"))
import stage2_s2fix369_core as core  # noqa: E402

TARGET_POOL_SIZE = 10_000
MIN_LEN = 30
MAX_LEN = 1500
MIN_ACGU_FRAC = 0.95
MAX_WITHIN_FAM_ID = 0.80
MAX_MEMBERS_PER_FAMILY = 20  # prevents giant families (tRNA/5S/rRNA) from dominating Layer 3
MAX_SEED_A3M_SEQS = 1024

WUSS_PAIRS = {"<": ">", "(": ")", "[": "]", "{": "}"}
for _ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    WUSS_PAIRS[_ch] = _ch.lower()
WUSS_CLOSERS = {v: k for k, v in WUSS_PAIRS.items()}
GAP_CHARS = frozenset({".", "-"})

STRUCT_PRIORITY_KEYWORDS = (
    "riboswitch", "ribozyme", "ires", "crispr", "intron", "thermoregulator",
    "cis-reg", "leader", "rrna", "trna", "snorna", "srna", "lncrna", "snrna", "antitoxin",
)


def normalize_rna(raw: str) -> Tuple[str, float, int]:
    s = raw.upper().replace("T", "U")
    L = len(s)
    if L == 0:
        return "", 0.0, 0
    n_canon = sum(1 for c in s if c in ("A", "C", "G", "U"))
    norm = re.sub(r"[^ACGU]", "N", s)
    return norm, float(n_canon) / float(L), norm.count("N")


def load_exclusions() -> Tuple[Set[str], Set[str], Dict[str, Any]]:
    excl_cat: Set[str] = set()
    n_cat = 0
    with CATALOG_8473.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_cat += 1
            row = json.loads(line)
            for ch in row.get("rna_chains", []):
                norm, _, _ = normalize_rna(ch["sequence"])
                if norm:
                    excl_cat.add(core.sha256_seq_rna(norm))

    excl_v4: Set[str] = set()
    if FEAT_IDX_V4.is_file():
        excl_v4.update(json.loads(FEAT_IDX_V4.read_text(encoding="utf-8")).keys())
    keep8515 = excl_cat | excl_v4

    tier1_shas: Set[str] = set()
    with TIER1_INDEX.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for s in row.get("sequences", []):
                su = "".join(s.upper().split()).replace("T", "U")
                if su:
                    tier1_shas.add(core.sha256_seq_rna(su))

    meta = {
        "catalog_path": str(CATALOG_8473),
        "catalog_sha256": core.sha256_file(CATALOG_8473),
        "catalog_n_entries": n_cat,
        "catalog_n_unique_rna_seqs": len(excl_cat),
        "v4_index_path": str(FEAT_IDX_V4),
        "v4_index_n_keys": len(excl_v4),
        "keep8515_union_hashes": len(keep8515),
        "tier1_index_path": str(TIER1_INDEX),
        "tier1_index_sha256": core.sha256_file(TIER1_INDEX),
        "tier1_unique_chain_hashes": len(tier1_shas),
    }
    return keep8515, tier1_shas, meta


def parse_wuss_pairs_projected(ss_cons: str, col_to_pos: Dict[int, int], L: int) -> Tuple[List[List[int]], str]:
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
                raw_pairs.append((stacks[opener].pop(), col))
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
    db = ["."] * L
    nested_stack: List[Tuple[int, int]] = []
    for pi, pj in pairs:
        if not any((a < pi < b < pj) or (pi < a < pj < b) for a, b in nested_stack):
            db[pi] = "("
            db[pj] = ")"
            nested_stack.append((pi, pj))
    return pairs, "".join(db)


def build_seed_a3m_text(
    rep_name: str,
    rep_aligned: str,
    rep_norm_seq: str,
    all_aligned: List[Tuple[str, str]],
    max_seqs: int = MAX_SEED_A3M_SEQS,
) -> Tuple[str, int]:
    match_cols = [i for i, c in enumerate(rep_aligned) if c not in GAP_CHARS]
    core.check(len(match_cols) == len(rep_norm_seq), f"match_cols mismatch on {rep_name}")
    match_set = set(match_cols)
    lines = [f">{rep_name}", rep_norm_seq]
    seen_core: Set[str] = {rep_norm_seq}
    n_seqs = 1
    for nm, aln in all_aligned:
        if nm == rep_name or len(aln) != len(rep_aligned):
            continue
        if n_seqs >= max_seqs:
            break
        out_chars: List[str] = []
        core_chars: List[str] = []
        non_gap_match = 0
        for col, c in enumerate(aln):
            if col in match_set:
                if c in GAP_CHARS:
                    out_chars.append("-")
                    core_chars.append("-")
                else:
                    uc = c.upper().replace("T", "U")
                    uc = uc if uc in ("A", "C", "G", "U") else "N"
                    out_chars.append(uc)
                    core_chars.append(uc)
                    non_gap_match += 1
            else:
                if c not in GAP_CHARS:
                    lc = c.lower().replace("t", "u")
                    out_chars.append(lc if lc in ("a", "c", "g", "u") else "n")
        if non_gap_match < max(10, int(0.45 * len(match_cols))):
            continue
        ckey = "".join(core_chars)
        if ckey in seen_core:
            continue
        seen_core.add(ckey)
        lines.append(f">{nm}")
        lines.append("".join(out_chars))
        n_seqs += 1
    return "\n".join(lines) + "\n", n_seqs


def aligned_identity_max(aln1: str, L1: int, aln2: str, L2: int) -> float:
    """Conservative within-family Stockholm identity: max(matches/min(L1,L2), matches/both_nongap)."""
    matches = 0
    both_ng = 0
    for c1, c2 in zip(aln1, aln2):
        g1 = c1 in GAP_CHARS
        g2 = c2 in GAP_CHARS
        if not g1 and not g2:
            both_ng += 1
            u1 = c1.upper().replace("T", "U")
            u2 = c2.upper().replace("T", "U")
            if u1 == u2 and u1 in ("A", "C", "G", "U"):
                matches += 1
    id_min = float(matches) / float(max(1, min(L1, L2)))
    id_both = float(matches) / float(max(1, both_ng))
    return max(id_min, id_both)


def rna_type_priority(rna_type: str) -> int:
    rt = rna_type.lower()
    for idx, kw in enumerate(STRUCT_PRIORITY_KEYWORDS):
        if kw in rt:
            return idx
    return len(STRUCT_PRIORITY_KEYWORDS)


def iter_stockholm_families(seed_gz: Path):
    ac = fid = desc = tp = cl = ""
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
    t0 = time.perf_counter()
    # Hard Rfam 15.0 provenance gates!
    readme_txt = RFAM_README.read_text(encoding="utf-8", errors="replace")
    core.check("Release 15.0" in readme_txt, "HARD BLOCK: Rfam README does NOT say Release 15.0!")
    core.check(core.sha256_file(RFAM_SEED_GZ) == "b06ac74d772609e863c5e1906eb491d699e9d325c5f22f4fc78126a808ad0bed", "Rfam.seed.gz SHA mismatch!")
    core.check(core.sha256_file(RFAM_CM) == "3ca4b9f40cfabf708ae20493240b69460d6a6fdb1ac93ba915c5c43a0074a2a8", "Rfam.cm SHA mismatch!")
    core.check(core.sha256_file(W4_POOL_JSONL) == core.EXPECTED_RFAM15_INDEX_SHA256, "W4 rfam15_distill_3000.jsonl SHA mismatch!")

    keep8515_shas, tier1_shas, excl_meta = load_exclusions()
    new_excl_shas = keep8515_shas | tier1_shas

    W16_DIR.mkdir(parents=True, exist_ok=True)
    seed_a3m_dir = W16_DIR / "_stage_work/src_rfam15_seed"
    seed_a3m_dir.mkdir(parents=True, exist_ok=True)

    # Load exact W4 3,000 prefix
    w4_rows = [json.loads(l) for l in W4_POOL_JSONL.open("r", encoding="utf-8") if l.strip()]
    core.check(len(w4_rows) == 3000, f"Expected 3000 W4 rows, got {len(w4_rows)}")
    w4_by_ac = {str(r["rfam_ac"]): r for r in w4_rows}
    w4_shas = {str(r["seq_sha256"]) for r in w4_rows}
    w4_tier1_overlap = sorted(r["rfam_ac"] for r in w4_rows if r["seq_sha256"] in tier1_shas)
    print(f"[W16-Step1] Loaded W4 exact prefix: 3,000 (keep8515_overlap=0, tier1_legacy_overlap={w4_tier1_overlap})", flush=True)

    # Stream Rfam.seed.gz once and collect all family metadata + eligible members
    fam_data: Dict[str, Dict[str, Any]] = {}
    stats = Counter()

    for fam in iter_stockholm_families(RFAM_SEED_GZ):
        stats["total_rfam15_families"] += 1
        ac = fam["rfam_ac"]
        core.check(ac <= "RF04310", f"HARD BLOCK: Found accession {ac} > RF04310 (Rfam 15.1 contamination!)")
        aligned = fam["aligned"]
        w4_row = w4_by_ac.get(ac)
        w4_target_sha = w4_row["seq_sha256"] if w4_row else None

        members: List[Dict[str, Any]] = []
        seen_fam_sha: Set[str] = set()
        for nm, aln in aligned:
            ungapped = "".join(c for c in aln if c not in GAP_CHARS)
            L = len(ungapped)
            if not (MIN_LEN <= L <= MAX_LEN):
                continue
            norm, acgu_frac, n_unk = normalize_rna(ungapped)
            if acgu_frac < MIN_ACGU_FRAC:
                continue
            sh = core.sha256_seq_rna(norm)
            if sh in seen_fam_sha:
                continue
            # Keep W4 exact prefix member even if it's the 1 legacy Tier-1 overlap (RF00001); exclude ALL keep8515 & Tier-1 for new members!
            is_w4_exact = (w4_target_sha is not None and sh == w4_target_sha)
            if not is_w4_exact:
                if sh in keep8515_shas:
                    stats["skipped_keep8515_dup"] += 1
                    continue
                if sh in tier1_shas:
                    stats["skipped_tier1_dup"] += 1
                    continue
            seen_fam_sha.add(sh)
            members.append({
                "rep_seq_name": nm,
                "rep_aligned": aln,
                "sequence": norm,
                "seq_sha256": sh,
                "length": L,
                "acgu_frac": round(acgu_frac, 6),
                "n_unknown_nt": n_unk,
                "is_w4_exact": is_w4_exact,
            })

        if not members:
            stats["ineligible_families"] += 1
            continue

        fam_data[ac] = {
            "rfam_ac": ac,
            "rfam_id": fam["rfam_id"],
            "description": fam["description"],
            "rna_type": fam["rna_type"],
            "clan": fam["clan"],
            "ss_cons": fam["ss_cons"],
            "all_aligned": aligned,
            "n_seed_seqs": len(aligned),
            "members": members,
        }

    stats["eligible_families_total"] = len(fam_data)
    print(f"[W16-Step1] Scanned {stats['total_rfam15_families']} Rfam 15.0 families -> {len(fam_data)} eligible families", flush=True)

    # Helper to build full target record with projected SS_cons
    def _build_record(fam_rec: Dict[str, Any], mem: Dict[str, Any], *, target_id: str, member_idx: int, layer: str, max_id_vs_prev: Optional[float], w4_orig: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        rep_aln = mem["rep_aligned"]
        L = int(mem["length"])
        col_to_pos: Dict[int, int] = {}
        pos = 0
        for col, c in enumerate(rep_aln):
            if c not in GAP_CHARS:
                col_to_pos[col] = pos
                pos += 1
        core.check(pos == L, f"SS_cons col_to_pos mismatch on {target_id}")
        ss_pairs, db_str = parse_wuss_pairs_projected(fam_rec["ss_cons"], col_to_pos, L)
        return {
            "target_id": target_id,
            "rfam_ac": fam_rec["rfam_ac"],
            "rfam_id": fam_rec["rfam_id"],
            "description": fam_rec["description"],
            "rna_type": fam_rec["rna_type"],
            "clan": fam_rec["clan"],
            "member_idx": member_idx,
            "selection_layer": layer,
            "w4_prefix_member": bool(w4_orig is not None),
            "w4_selection_tier": w4_orig.get("selection_tier") if w4_orig else None,
            "max_within_family_seq_id": round(max_id_vs_prev, 5) if max_id_vs_prev is not None else None,
            "rep_seq_name": mem["rep_seq_name"],
            "rep_aligned": rep_aln,
            "seq_sha256": mem["seq_sha256"],
            "sequence": mem["sequence"],
            "length": L,
            "mode": "full" if L <= 1024 else "window_1024_512_right",
            "acgu_frac": mem["acgu_frac"],
            "n_unknown_nt": mem["n_unknown_nt"],
            "n_seed_seqs": fam_rec["n_seed_seqs"],
            "n_ss_pairs": len(ss_pairs),
            "ss_pair_frac": round((2.0 * len(ss_pairs)) / float(L), 5),
            "ss_pairs": ss_pairs,
            "ss_dotbracket": db_str,
        }

    selected: List[Dict[str, Any]] = []
    used_global_shas: Set[str] = set()
    selected_by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    # LAYER 1: Exact 3,000 W4 prefix (preserving W4 order & exact seq_sha256 & target_id = rfam15_{ac.lower()})
    for w4_r in w4_rows:
        ac = str(w4_r["rfam_ac"])
        sh = str(w4_r["seq_sha256"])
        frec = fam_data[ac]
        matches = [m for m in frec["members"] if m["seq_sha256"] == sh]
        core.check(len(matches) == 1, f"Missing exact W4 member {ac} {sh} in Rfam.seed.gz!")
        mem = matches[0]
        rec = _build_record(frec, mem, target_id=f"rfam15_{ac.lower()}", member_idx=1, layer="layer1_w4_3k_exact", max_id_vs_prev=None, w4_orig=w4_r)
        selected.append(rec)
        used_global_shas.add(sh)
        selected_by_fam[ac].append(rec)
    core.check(len(selected) == 3000, f"Layer 1 count mismatch: {len(selected)}")

    # LAYER 2: 100% of ALL remaining eligible Rfam 15.0 families (1 optimal representative per family!)
    layer2_added = 0
    for ac in sorted(fam_data.keys()):
        if ac in selected_by_fam:
            continue
        frec = fam_data[ac]
        avail = [m for m in frec["members"] if m["seq_sha256"] not in used_global_shas]
        if not avail:
            stats["layer2_all_members_cross_fam_dup"] += 1
            continue
        med_len = sorted(m["length"] for m in avail)[len(avail) // 2]
        avail.sort(key=lambda m: (m["n_unknown_nt"], -round(m["acgu_frac"], 6), abs(m["length"] - med_len), m["rep_seq_name"], m["seq_sha256"]))
        mem = avail[0]
        rec = _build_record(frec, mem, target_id=f"rfam15_{ac.lower()}", member_idx=1, layer="layer2_remaining_rfam15_families", max_id_vs_prev=None)
        selected.append(rec)
        used_global_shas.add(mem["seq_sha256"])
        selected_by_fam[ac].append(rec)
        layer2_added += 1
    print(f"[W16-Step1] Layer 1={3000}, Layer 2={layer2_added} -> total unique families covered={len(selected_by_fam)}", flush=True)

    # LAYER 3: Within-family greedy <=80% diverse member expansion up to exact 10,000!
    # First, per family, greedily collect all mutually <=80% diverse extra candidates (up to MAX_MEMBERS_PER_FAMILY - 1).
    layer3_queues: Dict[str, List[Dict[str, Any]]] = {}
    total_l3_pool = 0
    for ac in sorted(selected_by_fam.keys()):
        frec = fam_data[ac]
        prim = selected_by_fam[ac][0]
        accepted_alns: List[Tuple[str, int]] = [(prim["rep_aligned"], prim["length"])]
        cands = [m for m in frec["members"] if m["seq_sha256"] not in used_global_shas]
        if not cands:
            continue
        # Prefer pure ACGU, longer chains (L>=120), closer to well-formed length, deterministic tiebreak
        cands.sort(key=lambda m: (m["n_unknown_nt"], -round(m["acgu_frac"], 6), 0 if m["length"] >= 120 else 1, -m["length"], m["rep_seq_name"], m["seq_sha256"]))
        fam_extras: List[Dict[str, Any]] = []
        for m in cands:
            if len(fam_extras) >= (MAX_MEMBERS_PER_FAMILY - 1):
                break
            max_id = 0.0
            too_close = False
            for prev_aln, prev_L in accepted_alns:
                sid = aligned_identity_max(m["rep_aligned"], m["length"], prev_aln, prev_L)
                if sid > max_id:
                    max_id = sid
                if sid > MAX_WITHIN_FAM_ID:
                    too_close = True
                    break
            if too_close:
                continue
            accepted_alns.append((m["rep_aligned"], m["length"]))
            fam_extras.append({"mem": m, "max_id": max_id})
        if fam_extras:
            layer3_queues[ac] = fam_extras
            total_l3_pool += len(fam_extras)

    print(f"[W16-Step1] Layer 3 <=80% diverse candidate pool: {total_l3_pool} across {len(layer3_queues)} families (need {TARGET_POOL_SIZE - len(selected)})", flush=True)
    core.check(len(selected) + total_l3_pool >= TARGET_POOL_SIZE, f"Insufficient Layer 3 pool: {len(selected)}+{total_l3_pool} < {TARGET_POOL_SIZE}!")

    # Order families by priority: (long L>=120, structured SS_cons >= 5, RNA type priority, n_ss_pairs desc, ac)
    # Then round-robin across families in waves (round 1 adds m02, round 2 adds m03, ...) so diversity spreads evenly!
    fam_order = sorted(
        layer3_queues.keys(),
        key=lambda ac: (
            0 if selected_by_fam[ac][0]["length"] >= 120 else 1,
            0 if selected_by_fam[ac][0]["n_ss_pairs"] >= 5 else 1,
            rna_type_priority(fam_data[ac]["rna_type"]),
            -selected_by_fam[ac][0]["n_ss_pairs"],
            -selected_by_fam[ac][0]["length"],
            ac,
        ),
    )
    ptrs = {ac: 0 for ac in fam_order}
    layer3_added = 0
    while len(selected) < TARGET_POOL_SIZE:
        progressed = False
        for ac in fam_order:
            if len(selected) >= TARGET_POOL_SIZE:
                break
            q = layer3_queues[ac]
            while ptrs[ac] < len(q):
                cand = q[ptrs[ac]]
                ptrs[ac] += 1
                sh = cand["mem"]["seq_sha256"]
                if sh in used_global_shas:
                    continue
                m_idx = len(selected_by_fam[ac]) + 1
                tid = f"rfam15_{ac.lower()}_m{m_idx:02d}"
                rec = _build_record(
                    fam_data[ac], cand["mem"], target_id=tid, member_idx=m_idx,
                    layer="layer3_within_family_le80_diverse", max_id_vs_prev=cand["max_id"],
                )
                selected.append(rec)
                used_global_shas.add(sh)
                selected_by_fam[ac].append(rec)
                layer3_added += 1
                progressed = True
                break
        if not progressed:
            break

    core.check(len(selected) == TARGET_POOL_SIZE, f"Expected exact {TARGET_POOL_SIZE}, got {len(selected)}")
    # Hard global uniqueness & exclusion checks!
    core.check(len({r["target_id"] for r in selected}) == TARGET_POOL_SIZE, "Duplicate target_id!")
    core.check(len({r["seq_sha256"] for r in selected}) == TARGET_POOL_SIZE, "Duplicate seq_sha256!")
    for r in selected:
        core.check(MIN_LEN <= r["length"] <= MAX_LEN, f"Length violation on {r['target_id']}: {r['length']}")
        core.check(r["seq_sha256"] not in keep8515_shas, f"keep8515 leak on {r['target_id']}!")
        if not r["w4_prefix_member"]:
            core.check(r["seq_sha256"] not in tier1_shas, f"Tier-1 leak on new target {r['target_id']}!")
        if r["max_within_family_seq_id"] is not None:
            core.check(r["max_within_family_seq_id"] <= MAX_WITHIN_FAM_ID + 1e-9, f">80% identity violation on {r['target_id']}!")

    # Keep exact Layer 1 W4 3,000 prefix FIRST (indices 0..2999), then Layer 2 + Layer 3 deterministically sorted!
    layer1_part = selected[:3000]
    new7k_part = sorted(selected[3000:], key=lambda r: (0 if r["selection_layer"] == "layer2_remaining_rfam15_families" else 1, r["length"], r["target_id"]))
    final_10k = layer1_part + new7k_part

    # Write rfam15_distill_10000.jsonl, rfam15_10k_ss_cons.jsonl, and base rfam15_seed A3Ms!
    pool_jsonl = W16_DIR / "rfam15_distill_10000.jsonl"
    ss_jsonl = W16_DIR / "rfam15_10k_ss_cons.jsonl"

    bins = Counter()
    layer_counts = Counter()
    type_counts = Counter()
    fam_member_hist = Counter(len(v) for v in selected_by_fam.values())
    n_with_ss = 0
    seed_depths: List[int] = []

    pool_out_rows: List[Dict[str, Any]] = []
    ss_out_rows: List[Dict[str, Any]] = []
    for rec in final_10k:
        L = rec["length"]
        ac = rec["rfam_ac"]
        a3m_txt, n_seed_a3m = build_seed_a3m_text(
            rec["rep_seq_name"], rec["rep_aligned"], rec["sequence"], fam_data[ac]["all_aligned"], max_seqs=MAX_SEED_A3M_SEQS
        )
        seed_p = seed_a3m_dir / f"{rec['seq_sha256']}.a3m"
        seed_p.write_text(a3m_txt, encoding="utf-8")
        seed_depths.append(n_seed_a3m - 1)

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

        layer_counts[rec["selection_layer"]] += 1
        type_counts[rec["rna_type"]] += 1
        if rec["n_ss_pairs"] > 0:
            n_with_ss += 1

        pool_out_rows.append({
            "target_id": rec["target_id"],
            "rfam_ac": ac,
            "rfam_id": rec["rfam_id"],
            "description": rec["description"],
            "rna_type": rec["rna_type"],
            "clan": rec["clan"],
            "member_idx": rec["member_idx"],
            "selection_layer": rec["selection_layer"],
            "w4_prefix_member": rec["w4_prefix_member"],
            "w4_selection_tier": rec["w4_selection_tier"],
            "max_within_family_seq_id": rec["max_within_family_seq_id"],
            "rep_seq_name": rec["rep_seq_name"],
            "seq_sha256": rec["seq_sha256"],
            "sequence": rec["sequence"],
            "length": L,
            "mode": rec["mode"],
            "acgu_frac": rec["acgu_frac"],
            "n_unknown_nt": rec["n_unknown_nt"],
            "n_seed_seqs": rec["n_seed_seqs"],
            "n_seed_a3m_seqs": n_seed_a3m,
            "n_ss_pairs": rec["n_ss_pairs"],
            "ss_pair_frac": rec["ss_pair_frac"],
            "a3m_relpath": f"a3m/{rec['seq_sha256']}.a3m",
        })
        ss_out_rows.append({
            "target_id": rec["target_id"],
            "rfam_ac": ac,
            "seq_sha256": rec["seq_sha256"],
            "length": L,
            "n_ss_pairs": rec["n_ss_pairs"],
            "ss_dotbracket": rec["ss_dotbracket"],
            "ss_pairs": rec["ss_pairs"],
        })

    pool_sha = core.atomic_write_jsonl(pool_jsonl, pool_out_rows)
    ss_sha = core.atomic_write_jsonl(ss_jsonl, ss_out_rows)

    lens = sorted(r["length"] for r in final_10k)
    sdeps = sorted(seed_depths)
    l3_ids = [r["max_within_family_seq_id"] for r in final_10k if r["max_within_family_seq_id"] is not None]
    summary = {
        "ticket": "W16_4090_RFAM15_10K_DISTILL_POOL_AND_LEGAL_MSA",
        "rfam_release_verified": "15.0",
        "rfam15_1_touched": False,
        "max_rfam_ac_seen": max(fam_data.keys()),
        "provenance_sha256": {
            "Rfam.seed.gz": core.sha256_file(RFAM_SEED_GZ),
            "README": core.sha256_file(RFAM_README),
            "Rfam.cm": core.sha256_file(RFAM_CM),
            "Rfam.clanin": core.sha256_file(RFAM_CLANIN),
            "w4_rfam15_distill_3000.jsonl": core.EXPECTED_RFAM15_INDEX_SHA256,
        },
        "exclusions": excl_meta,
        "w4_legacy_tier1_overlap_disclosed": w4_tier1_overlap,
        "new_7k_keep8515_overlap": 0,
        "new_7k_tier1_overlap": 0,
        "scan_stats": dict(stats),
        "selected_pool": {
            "n_targets": len(final_10k),
            "n_w4_prefix_reused": 3000,
            "n_new_incremental": len(final_10k) - 3000,
            "n_unique_families": len(selected_by_fam),
            "n_unique_seq_sha256": len(used_global_shas),
            "n_unique_clans_covered": len({r["clan"] for r in final_10k if r["clan"] != "NO_CLAN"}),
            "n_unique_rna_types_covered": len(type_counts),
            "max_members_per_family_cap": MAX_MEMBERS_PER_FAMILY,
            "max_members_per_family_actual": max(len(v) for v in selected_by_fam.values()),
            "within_family_max_seq_id_cap": MAX_WITHIN_FAM_ID,
            "within_family_max_seq_id_actual": max(l3_ids) if l3_ids else 0.0,
            "within_family_median_seq_id": sorted(l3_ids)[len(l3_ids) // 2] if l3_ids else 0.0,
            "n_full_le1024": sum(1 for r in final_10k if r["length"] <= 1024),
            "n_window_1025_1500": sum(1 for r in final_10k if r["length"] > 1024),
            "n_new7k_window_1025_1500": sum(1 for r in new7k_part if r["length"] > 1024),
            "n_pure_acgu_zero_N": sum(1 for r in final_10k if r["n_unknown_nt"] == 0),
            "n_with_ss_cons_pairs": n_with_ss,
            "length_min": lens[0],
            "length_p25": lens[len(lens) // 4],
            "length_median": lens[len(lens) // 2],
            "length_p75": lens[(3 * len(lens)) // 4],
            "length_p90": lens[int(0.90 * len(lens))],
            "length_max": lens[-1],
            "seed_a3m_nonq_median": sdeps[len(sdeps) // 2],
            "seed_a3m_nonq_mean": round(sum(sdeps) / float(len(sdeps)), 2),
            "length_bins": dict(bins),
            "selection_layers": dict(layer_counts),
            "family_size_histogram": {str(k): v for k, v in sorted(fam_member_hist.items())},
            "top15_rna_types": type_counts.most_common(15),
        },
        "outputs": {
            "pool_jsonl": {"path": str(pool_jsonl), "sha256": pool_sha},
            "ss_cons_jsonl": {"path": str(ss_jsonl), "sha256": ss_sha},
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    sum_p = W16_DIR / "rfam15_10k_curation_summary.json"
    sum_sha = core.atomic_write_json(sum_p, summary)
    print(f"[W16-Step1 DONE] {summary['elapsed_s']}s pool_sha={pool_sha[:16]} ss_sha={ss_sha[:16]} sum_sha={sum_sha[:16]}", flush=True)
    print(json.dumps(summary["selected_pool"], indent=2), flush=True)


if __name__ == "__main__":
    main()
