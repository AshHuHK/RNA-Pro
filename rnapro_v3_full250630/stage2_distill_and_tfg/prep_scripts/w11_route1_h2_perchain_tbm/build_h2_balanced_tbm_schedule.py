#!/usr/bin/env python3
"""W11 Task 1 (`build_h2_balanced_tbm_schedule.py`):
Domain-Quota x Balanced Fixed-Donor-Root Round-Robin Scheduler for Route-1 H2 Per-Chain TBM.

Strictly reads ONLY:
  - `$HUB/nodeC_stage0/perchain_rna_tbm_v2/frozen_rule_control/` (`BUILD_ID=4c7dd91d...`, `A原/A35`, ZERO `>0.95`!)
  - `$HUB/nodeC_stage0/perchain_rna_tbm_v2/roots/frozen_rule_control_roots.jsonl` (78 fixed donor roots)
  - `freeze01/{catalog.jsonl, folds.jsonl}`

Implements Codex #2 `VERDICT361.md` line 50 requirements:
  1. Domain quota across positive slots (`RNA_single=0.25`, `RNA_multi=0.20`, `RNP=0.35`, `MIXED=0.20`)
     plus explicit `K=0` negative bypass slots (`k0_neg_frac=0.20`) to continuously protect bypass invariance.
  2. Within each domain, balanced round-robin rotation over ALL positive fixed donor roots (unseen roots covered
     BEFORE repeating any root!), and uniform PDB rotation within each `(domain, root)` bucket.
  3. Same-sequence multi-copy assemblies share ONE assembly weight (`assembly_weight=1.0`), never inflating loss by
     copy count or pair count.
  4. Global `q/1a34` giant-cluster cap guardrail (`max_giant_root_frac=0.05`) breaking natural 82.5% monopoly and
     raising effective root concentration `(sum w)^2 / sum w^2` dramatically above natural `1.460` while achieving
     100% (`78/78`) fixed-donor-root coverage!
  5. Also generates a deterministic 3-step smoke schedule (`smoke_h2_3step_schedule/`) covering:
     - Step 1: multi-copy same-seq RNA (`9cpj`, K=[4,4]) + `K=0` bypass (`1bn0`) -> single-rank active + single-rank empty
     - Step 2: `K=0` RNA (`1f5g`) + `K=0` RNP (`3g9y`) -> BOTH-EMPTY step (zero bridge update, zero optimizer/EMA drift)
     - Step 3: positive RNP (`9de5`, K=[2], MSA nonq=17) + multi-copy same-seq RNA (`8yzl`, K=[2,2]) -> BOTH-ACTIVE replay step!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W11_DIR = HUB / "node4090/w11_route1_h2_perchain_tbm"
LEGACY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
P348 = LEGACY / "group_sync_20261218/work_codex2/phase0_348/freeze01"

if str(W11_DIR) not in sys.path:
    sys.path.insert(0, str(W11_DIR))

import h2_perchain_tbm_core as h2c  # noqa: E402
from v2_bridge import _det_rng  # noqa: E402


def _det_int(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF


def _domain_bucket(cat_row: Dict[str, Any]) -> str:
    dom = str(cat_row["domain"]).upper()
    if dom == "RNA":
        return "RNA_single" if int(cat_row["n_rna_chains"]) == 1 else "RNA_multi"
    return dom  # RNP or MIXED


def _effective_roots(counts: Counter) -> float:
    vals = [float(v) for v in counts.values() if v > 0]
    if not vals:
        return 0.0
    s1 = sum(vals)
    s2 = sum(v * v for v in vals)
    return (s1 * s1) / s2


def _pick_keep_tag(base_tag: str, tbm_drop: float = 0.50) -> str:
    """Find deterministic suffix so genuine `tbm_drop=0.50` keeps this smoke slot active (never altering drop=0.50!)."""
    for k in range(1000):
        cand = f"{base_tag}|k{k}"
        if float(_det_rng(f"{cand}|h2_tbm_drop").random()) >= tbm_drop:
            return cand
    raise RuntimeError("Unreachable")


def build_balanced_preview(
    *,
    provider: h2c.FrozenRuleControlProvider,
    cat_by_pdb: Dict[str, Dict[str, Any]],
    folds_by_pdb: Dict[str, int],
    roots_rows: List[Dict[str, Any]],
    n_steps: int = 500,
    slots_per_step: int = 4,
    k0_neg_frac: float = 0.20,
    max_giant_root_frac: float = 0.05,
    seed: int = 20261230,
) -> Dict[str, Any]:
    """Generate a deterministic `n_steps`-step domain-quota x root-balanced preview schedule."""
    rng = np.random.default_rng(seed)

    # Index positive chains per PDB from verified `frozen_rule_control` ONLY
    pos_chains_by_pdb: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in provider.index.values():
        if int(m["K"]) > 0:
            pos_chains_by_pdb[m["pdb"].lower()].append(m)

    # Build positive pools by (domain_bucket, fixed_donor_root) and negative K=0 pool by domain_bucket
    pos_by_dom_root: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    root_by_pdb: Dict[str, str] = {}
    all_pos_roots: set = set()
    neg_by_dom: Dict[str, List[str]] = defaultdict(list)

    for rr in roots_rows:
        pdb = str(rr["pdb"]).lower()
        if pdb not in cat_by_pdb:
            continue
        dom = _domain_bucket(cat_by_pdb[pdb])
        root = str(rr["all_accepted_template_links"])
        root_by_pdb[pdb] = root
        if rr["positive_aids"]:
            assert pdb in pos_chains_by_pdb, f"Positive root row missing from index: {pdb}"
            pos_by_dom_root[dom][root].append(pdb)
            all_pos_roots.add(root)
        else:
            neg_by_dom[dom].append(pdb)

    # Deterministic shuffling of PDB lists inside each (domain, root) & negative bucket
    for dom in sorted(pos_by_dom_root):
        for rt in sorted(pos_by_dom_root[dom]):
            pdbs = sorted(set(pos_by_dom_root[dom][rt]))
            rng.shuffle(pdbs)
            pos_by_dom_root[dom][rt] = pdbs
    for dom in sorted(neg_by_dom):
        pdbs = sorted(set(neg_by_dom[dom]))
        rng.shuffle(pdbs)
        neg_by_dom[dom] = pdbs

    assert len(all_pos_roots) == 78, f"Expected 78 positive fixed donor roots, got {len(all_pos_roots)}"

    total_slots = int(n_steps) * int(slots_per_step)
    n_neg_target = int(round(total_slots * float(k0_neg_frac)))
    n_pos_target = total_slots - n_neg_target
    giant_root = "q/1a34"
    giant_root_cap = max(1, int(np.floor(n_pos_target * float(max_giant_root_frac))))

    # Domain quotas for positive slots (sum == 1.0)
    dom_quotas = {"RNA_single": 0.25, "RNA_multi": 0.20, "RNP": 0.35, "MIXED": 0.20}
    dom_order = ["RNA_single", "RNA_multi", "RNP", "MIXED"]
    dom_targets = {d: int(round(n_pos_target * dom_quotas[d])) for d in dom_order}
    dom_targets["RNP"] += n_pos_target - sum(dom_targets.values())

    # Round-robin root lists per domain (prioritizing globally unseen roots first!)
    dom_roots_list = {d: sorted(pos_by_dom_root[d].keys()) for d in dom_order}
    for d in dom_order:
        rng.shuffle(dom_roots_list[d])
    dom_root_cursor = {d: 0 for d in dom_order}
    pdb_cursor: Dict[Tuple[str, str], int] = defaultdict(int)
    neg_cursor: Dict[str, int] = defaultdict(int)

    global_root_counts: Counter = Counter()
    dom_assigned_pos: Counter = Counter()
    pos_picks: List[Tuple[str, str, str]] = []  # (dom, root, pdb)

    # Phase A: Guarantee every single one of the 78 fixed donor roots is visited at least once BEFORE repeats!
    unseen_roots = sorted(all_pos_roots)
    rng.shuffle(unseen_roots)
    for rt in unseen_roots:
        # Pick eligible domain with highest remaining quota
        elig_doms = [d for d in dom_order if rt in pos_by_dom_root[d]]
        elig_doms.sort(key=lambda d: (-(dom_targets[d] - dom_assigned_pos[d]), d))
        d = elig_doms[0]
        pdbs = pos_by_dom_root[d][rt]
        pdb = pdbs[pdb_cursor[(d, rt)] % len(pdbs)]
        pdb_cursor[(d, rt)] += 1
        pos_picks.append((d, rt, pdb))
        global_root_counts[rt] += 1
        dom_assigned_pos[d] += 1

    # Phase B: Fill remaining positive slots per domain via round-robin across roots under global `q/1a34` cap!
    while len(pos_picks) < n_pos_target:
        # Choose domain furthest behind its target fraction
        rem_doms = [d for d in dom_order if dom_assigned_pos[d] < dom_targets[d]]
        if not rem_doms:
            rem_doms = list(dom_order)
        rem_doms.sort(key=lambda d: (dom_assigned_pos[d] / max(1, dom_targets[d]), d))
        d = rem_doms[0]
        rlist = dom_roots_list[d]
        chosen_rt = None
        # Prefer least-used globally eligible root in this domain (strongest cross-domain balancing!)
        cands = [rt for rt in rlist if not (rt == giant_root and global_root_counts[giant_root] >= giant_root_cap)]
        min_cnt = min(global_root_counts[rt] for rt in cands)
        tied = [rt for rt in cands if global_root_counts[rt] == min_cnt]
        idx_c = dom_root_cursor[d] % len(tied)
        dom_root_cursor[d] += 1
        chosen_rt = tied[idx_c]

        pdbs = pos_by_dom_root[d][chosen_rt]
        pdb = pdbs[pdb_cursor[(d, chosen_rt)] % len(pdbs)]
        pdb_cursor[(d, chosen_rt)] += 1
        pos_picks.append((d, chosen_rt, pdb))
        global_root_counts[chosen_rt] += 1
        dom_assigned_pos[d] += 1

    # Negative K=0 picks balanced across all 4 domains
    neg_picks: List[Tuple[str, str, str]] = []
    for i in range(n_neg_target):
        d = dom_order[i % len(dom_order)]
        pdbs = neg_by_dom[d]
        pdb = pdbs[neg_cursor[d] % len(pdbs)]
        neg_cursor[d] += 1
        neg_picks.append((d, root_by_pdb.get(pdb, "k0_none"), pdb))

    # Interleave positive and K=0 negative slots smoothly across the 500 steps
    all_items = [(True, x) for x in pos_picks] + [(False, x) for x in neg_picks]
    rng.shuffle(all_items)

    slots: List[Dict[str, Any]] = []
    steps_meta: List[Dict[str, Any]] = []
    pos_pdb_counts: Counter = Counter()
    pos_dom_counts: Counter = Counter()
    neg_dom_counts: Counter = Counter()
    n_multicopy_pos = 0

    slot_idx = 0
    for step in range(1, int(n_steps) + 1):
        step_items = all_items[(step - 1) * slots_per_step : step * slots_per_step]
        for local_i, (is_pos, (dom, rt, pdb)) in enumerate(step_items):
            rank_owner = local_i % 2
            local_mi = local_i // 2
            c = cat_by_pdb[pdb]
            tag = f"h2_bal_v1|s{step}|r{rank_owner}|m{local_mi}|{pdb}"
            pchains = pos_chains_by_pdb.get(pdb, [])
            if is_pos:
                pos_pdb_counts[pdb] += 1
                pos_dom_counts[dom] += 1
                if len(pchains) >= 2 and len({x["seq_sha256"] for x in pchains}) < len(pchains):
                    n_multicopy_pos += 1
            else:
                neg_dom_counts[dom] += 1
            slots.append({
                "slot_idx": slot_idx,
                "step": step,
                "rank_owner": rank_owner,
                "local_mi": local_mi,
                "stream": "main",
                "pdb_id": pdb,
                "domain": str(c["domain"]).upper(),
                "domain_bucket": dom,
                "fold": int(folds_by_pdb.get(pdb, -1)),
                "fixed_donor_root": rt,
                "is_positive_tbm": bool(is_pos),
                "n_pos_chains": len(pchains),
                "n_rna_chains": int(c["n_rna_chains"]),
                "n_tokens": int(c["n_tokens"]),
                "assembly_weight": 1.0,  # Same-sequence copies ALWAYS share ONE assembly weight!
                "release_date": str(c["release_date"]),
                "bioassembly_pkl": str(c["bioassembly_pkl"]),
                "n_cycle": 4,
                "slot_seed_tag": tag,
                "trunk_seed": _det_int(f"{tag}|trunk"),
                "diff_seed": _det_int(f"{tag}|diff"),
                "slot_sha256": hashlib.sha256(tag.encode()).hexdigest()[:16],
            })
            slot_idx += 1
        steps_meta.append({"step": step, "n_slots": slots_per_step})

    eff_roots = _effective_roots(global_root_counts)
    giant_share = float(global_root_counts[giant_root]) / float(max(1, n_pos_target))
    top10_roots = global_root_counts.most_common(10)
    unique_pos_pdbs = len(pos_pdb_counts)
    resampling_rate = float(n_pos_target) / float(max(1, unique_pos_pdbs))

    return {
        "schema": "route1_h2_balanced_tbm_schedule_v1",
        "frozen_rule_control_build_id": provider.build_id,
        "catalog_sha256": h2c.EXPECTED_CATALOG_SHA,
        "n_steps": int(n_steps),
        "slots_per_step": int(slots_per_step),
        "total_slots": total_slots,
        "n_positive_slots": n_pos_target,
        "n_k0_negative_slots": n_neg_target,
        "k0_negative_frac": round(n_neg_target / total_slots, 4),
        "max_giant_root_frac_guardrail": float(max_giant_root_frac),
        "summary_metrics": {
            "total_available_positive_fixed_donor_roots": len(all_pos_roots),
            "covered_positive_fixed_donor_roots": len(global_root_counts),
            "root_coverage_pct": round(100.0 * len(global_root_counts) / len(all_pos_roots), 2),
            "giant_root_1a34_slots": int(global_root_counts[giant_root]),
            "giant_root_1a34_share_of_positive": round(giant_share, 4),
            "natural_1a34_share_reference": 0.825,
            "effective_root_count_balanced": round(eff_roots, 3),
            "effective_root_count_natural_reference": 1.460,
            "unique_positive_pdbs_visited": unique_pos_pdbs,
            "positive_pdb_mean_resampling_rate": round(resampling_rate, 3),
            "multicopy_same_seq_positive_slots": n_multicopy_pos,
            "positive_slots_by_domain": dict(sorted(pos_dom_counts.items())),
            "negative_k0_slots_by_domain": dict(sorted(neg_dom_counts.items())),
            "top10_roots_by_positive_slots": top10_roots,
            "min_root_slots": min(global_root_counts.values()),
            "max_root_slots": max(global_root_counts.values()),
        },
        "slots": slots,
        "steps": steps_meta,
    }


def build_three_step_smoke_schedule(
    out_dir: Path,
    *,
    provider: h2c.FrozenRuleControlProvider,
    cat_by_pdb: Dict[str, Dict[str, Any]],
    folds_by_pdb: Dict[str, int],
    roots_by_pdb: Dict[str, str],
) -> Path:
    """Deterministic 3-step 2-GPU smoke schedule exercising ALL `§45` edge cases under genuine `tbm_drop=0.50`!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Step 1: Rank 0 = `9cpj` (multichain same-seq RNA, K=[4,4], kept by drop=0.50) | Rank 1 = `1bn0` (K=0 bypass)
    # Step 2: Rank 0 = `1f5g` (K=0 bypass)                                          | Rank 1 = `3g9y` (K=0 RNP bypass) -> BOTH-EMPTY!
    # Step 3: Rank 0 = `9de5` (RNP K=[2], MSA nonq=17, kept by drop=0.50)           | Rank 1 = `8yzl` (multichain same-seq RNA K=[2,2], kept!)
    spec = [
        (1, 0, "9cpj", True),
        (1, 1, "1bn0", False),
        (2, 0, "1f5g", False),
        (2, 1, "3g9y", False),
        (3, 0, "9de5", True),
        (3, 1, "8yzl", True),
    ]
    slots: List[Dict[str, Any]] = []
    for idx, (step, rank, pdb, must_keep) in enumerate(spec):
        c = cat_by_pdb[pdb]
        base_tag = f"h2_smoke3|s{step}|r{rank}|{pdb}"
        tag = _pick_keep_tag(base_tag, tbm_drop=0.50) if must_keep else f"{base_tag}|k0"
        pchains = [m for m in provider.index.values() if m["pdb"] == pdb and int(m["K"]) > 0]
        if must_keep:
            assert len(pchains) >= 1, f"Expected positive TBM chains on {pdb}"
        else:
            assert len(pchains) == 0, f"Expected K=0 on {pdb}, got {len(pchains)}"
        slots.append({
            "slot_idx": idx,
            "step": step,
            "rank_owner": rank,
            "local_mi": 0,
            "stream": "main",
            "pdb_id": pdb,
            "domain": str(c["domain"]).upper(),
            "domain_bucket": _domain_bucket(c),
            "fold": int(folds_by_pdb.get(pdb, -1)),
            "fixed_donor_root": roots_by_pdb.get(pdb, "k0_none"),
            "is_positive_tbm": bool(must_keep),
            "n_pos_chains": len(pchains),
            "n_rna_chains": int(c["n_rna_chains"]),
            "n_tokens": int(c["n_tokens"]),
            "assembly_weight": 1.0,
            "release_date": str(c["release_date"]),
            "bioassembly_pkl": str(c["bioassembly_pkl"]),
            "n_cycle": 2,
            "slot_seed_tag": tag,
            "trunk_seed": _det_int(f"{tag}|trunk"),
            "diff_seed": _det_int(f"{tag}|diff"),
            "slot_sha256": hashlib.sha256(tag.encode()).hexdigest()[:16],
        })
    steps_meta = [{"step": s, "n_slots": 2} for s in (1, 2, 3)]
    (out_dir / "h2_schedule.json").write_text(json.dumps({"slots": slots}, indent=2) + "\n")
    (out_dir / "h2_steps.jsonl").write_text("\n".join(json.dumps(x) for x in steps_meta) + "\n")
    (out_dir / "source.json").write_text(
        json.dumps(
            {
                "stage": "H2_SMOKE_3STEP",
                "frozen_rule_control_build_id": provider.build_id,
                "catalog_sha256": h2c.EXPECTED_CATALOG_SHA,
                "step1": "single_rank_active_multicopy_9cpj + k0_1bn0",
                "step2": "both_empty_k0_1f5g + k0_3g9y",
                "step3": "both_active_rnp_9de5 + multicopy_8yzl",
            },
            indent=2,
        )
        + "\n"
    )
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", type=Path, default=W11_DIR)
    ap.add_argument("--n_steps", type=int, default=500)
    ap.add_argument("--slots_per_step", type=int, default=4)
    ap.add_argument("--k0_neg_frac", type=float, default=0.20)
    ap.add_argument("--max_giant_root_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    provider = h2c.FrozenRuleControlProvider()
    cat_by_pdb = {json.loads(l)["pdb_id"].lower(): json.loads(l) for l in (P348 / "catalog.jsonl").open() if l.strip()}
    folds_by_pdb = {json.loads(l)["pdb_id"].lower(): int(json.loads(l)["fold"]) for l in (P348 / "folds.jsonl").open() if l.strip()}
    roots_rows = [json.loads(l) for l in h2c.FROZEN_RULE_ROOTS_JSONL.open() if l.strip()]
    roots_by_pdb = {str(r["pdb"]).lower(): str(r["all_accepted_template_links"]) for r in roots_rows}

    preview = build_balanced_preview(
        provider=provider,
        cat_by_pdb=cat_by_pdb,
        folds_by_pdb=folds_by_pdb,
        roots_rows=roots_rows,
        n_steps=args.n_steps,
        slots_per_step=args.slots_per_step,
        k0_neg_frac=args.k0_neg_frac,
        max_giant_root_frac=args.max_giant_root_frac,
        seed=args.seed,
    )
    prev_p = args.out_dir / "h2_balanced_schedule_preview.json"
    prev_p.write_text(json.dumps(preview, indent=2) + "\n")

    smoke_dir = build_three_step_smoke_schedule(
        args.out_dir / "smoke_h2_3step_schedule",
        provider=provider,
        cat_by_pdb=cat_by_pdb,
        folds_by_pdb=folds_by_pdb,
        roots_by_pdb=roots_by_pdb,
    )
    print(
        "[H2 BALANCED SCHEDULE BUILT]",
        json.dumps(
            {
                "preview_json": str(prev_p),
                "preview_sha256": h2c.sha256_file(prev_p),
                "smoke_schedule_dir": str(smoke_dir),
                **preview["summary_metrics"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
