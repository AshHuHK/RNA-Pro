#!/usr/bin/env python3
"""Build deterministic 20,000-slot Option-beta schedules (2,500 steps x 8 crops/step) for Flagship V1-0630.

Generates BOTH:
  1. Primary 5% Clean-1Hop schedule: 36% Pure RNA / 47% RNP / 12% MIXED / 5% ONEHOP_RBP (7200/9400/2400/1000)
  2. Fallback 0% 1-Hop schedule:     36% Pure RNA / 52% RNP / 12% MIXED / 0% ONEHOP_RBP (7200/10400/2400/0)

Guarantees (per AGY + Codex #1 §263 + Codex #2 §275):
  - Strictly uses train_abc_clean_v2.jsonl (7,413 clean rows) + onehop_5A_clean_pool_v1.jsonl (audited).
  - 0 overlap with D=2025H2 (all 519), banned_template_pdbs_250630 (1,399), or 525 rejected rows; E=2026 untouched.
  - Every 100-slot window has AT MOST 1 draw per block_g (and therefore ZERO duplicate block_g and ZERO duplicate
    PDBs inside every 8-slot optimizer step, AND cross-rank forbidden_centers is vacuously empty & stateless!).
  - Preserves T001 short-RNA NMR window cap (<=15 per 100 slots).
  - Constant n_cycle in {1,2,3,4} within every 8-slot optimizer step.
  - Interleaves Rank 0 (even mi 0,2,4,6) and Rank 1 (odd mi 1,3,5,7) by descending n_tokens within each 8-slot step
    to balance 2x H800 compute latency and prevent stragglers!
"""

import collections
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

V1 = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_protenix_v1_0630_20261226")
BASE = V1 / "v2_clean/dev_post_waveB/flagship_v1_0630_ddp"
ONEHOP_DIR = BASE / "onehop_audit"
SCHED_DIR = BASE / "schedules"
SCHED_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_one_schedule(
    *,
    tag: str,
    rna_rows: List[Dict[str, Any]],
    rnp_rows: List[Dict[str, Any]],
    mix_rows: List[Dict[str, Any]],
    onehop_rows: List[Dict[str, Any]],
    window_counts: Dict[str, int],  # must sum to 100
    n_windows: int = 200,  # 200 * 100 = 20,000 slots = 2,500 steps * 8
    seed: int = 20261228,
    max_window_short_nmr: int = 12,
) -> Path:
    assert sum(window_counts.values()) == 100
    total_micros = n_windows * 100
    assert total_micros % 8 == 0
    total_steps = total_micros // 8

    # Group rows by domain -> block_g -> list of rows
    def make_block_pool(rows):
        by_g = collections.defaultdict(list)
        for r in rows:
            by_g[r["block_g"]].append(r)
        # Sort deterministically
        out = {}
        for g in sorted(by_g.keys()):
            out[g] = sorted(by_g[g], key=lambda x: x["pdb_id"])
        return out

    pools = {
        "RNA": make_block_pool(rna_rows),
        "RNP": make_block_pool(rnp_rows),
        "MIXED": make_block_pool(mix_rows),
        "ONEHOP_RBP": make_block_pool(onehop_rows),
    }
    # For RNA short-NMR cap check
    def is_short_rna_nmr(r: Dict[str, Any]) -> bool:
        return (
            r["domain"] == "RNA"
            and str(r.get("method", "")).upper() == "NMR"
            and int(r.get("n_tokens", 0)) <= 384
        )

    rng = np.random.default_rng(seed)
    all_slots: List[Dict[str, Any]] = []

    # Track per-block_g & per-pdb visit counts to encourage balanced uniform coverage across windows
    g_visits = collections.Counter()
    pdb_visits = collections.Counter()

    # Pre-assign n_cycle per optimizer step (balanced 1..4)
    step_ncycles = []
    for s in range(total_steps):
        step_ncycles.append(int(rng.integers(1, 5)))

    for w in range(n_windows):
        used_g_in_win = set()
        used_pdb_in_win = set()
        short_nmr_in_win = 0
        win_items: List[Dict[str, Any]] = []

        # Sample domains in hardest-constraint order: MIXED -> RNP -> RNA -> ONEHOP_RBP
        for dom in ("MIXED", "RNP", "RNA", "ONEHOP_RBP"):
            need = int(window_counts[dom])
            if need == 0:
                continue
            by_g = pools[dom]
            avail_gs = [g for g in by_g.keys() if g not in used_g_in_win]
            assert len(avail_gs) >= need, f"Not enough unique block_g for {dom} in window {w}: {len(avail_gs)} < {need}"
            # Weight selection inversely by (1 + g_visits) with small jitter for balanced cluster coverage!
            weights = np.array([1.0 / (1.0 + g_visits[g]) for g in avail_gs], dtype=np.float64)
            weights /= weights.sum()
            chosen_idx = rng.choice(len(avail_gs), size=need, replace=False, p=weights)
            chosen_gs = [avail_gs[int(i)] for i in chosen_idx]

            # If RNA exceeds short_nmr cap, replace excess short-NMR-only blocks cleanly
            for g in chosen_gs:
                cands = [r for r in by_g[g] if r["pdb_id"] not in used_pdb_in_win]
                if dom == "RNA" and short_nmr_in_win >= max_window_short_nmr:
                    non_nmr = [r for r in cands if not is_short_rna_nmr(r)]
                    if non_nmr:
                        cands = non_nmr
                # Prefer least-visited PDB inside block_g (ensures maximum unique PDB diversity!)
                min_v = min(pdb_visits[r["pdb_id"]] for r in cands)
                least = [r for r in cands if pdb_visits[r["pdb_id"]] == min_v]
                r_pick = least[int(rng.integers(0, len(least)))]

                # If still short_nmr over cap, try swapping to an unused non-short-nmr RNA block
                if dom == "RNA" and is_short_rna_nmr(r_pick) and short_nmr_in_win >= max_window_short_nmr:
                    alt_gs = [
                        ag for ag in by_g.keys()
                        if ag not in used_g_in_win and ag not in chosen_gs
                        and any((not is_short_rna_nmr(x)) and (x["pdb_id"] not in used_pdb_in_win) for x in by_g[ag])
                    ]
                    if alt_gs:
                        ag = alt_gs[int(rng.integers(0, len(alt_gs)))]
                        acands = [x for x in by_g[ag] if (not is_short_rna_nmr(x)) and (x["pdb_id"] not in used_pdb_in_win)]
                        min_av = min(pdb_visits[x["pdb_id"]] for x in acands)
                        aleast = [x for x in acands if pdb_visits[x["pdb_id"]] == min_av]
                        r_pick = aleast[int(rng.integers(0, len(aleast)))]
                        g = ag

                used_g_in_win.add(g)
                used_pdb_in_win.add(r_pick["pdb_id"])
                g_visits[g] += 1
                pdb_visits[r_pick["pdb_id"]] += 1
                if is_short_rna_nmr(r_pick):
                    short_nmr_in_win += 1
                win_items.append(r_pick)

        assert len(win_items) == 100
        assert len(used_g_in_win) == 100, f"Window {w} has duplicate block_g!"
        assert short_nmr_in_win <= max_window_short_nmr, f"Window {w} exceeded short NMR cap: {short_nmr_in_win}"

        # Shuffle within the 100-slot window deterministically
        perm = rng.permutation(100)
        win_items = [win_items[int(i)] for i in perm]

        for local_i, r in enumerate(win_items):
            g_slot = w * 100 + local_i
            all_slots.append(r)

    # Now group into 2,500 steps of 8 slots and snake-order within each 8-slot step so Rank 0 (even) & Rank 1 (odd)
    # get balanced token-length workloads (0,3,4,7 vs 1,2,5,6 by descending effective token len)!
    final_slots: List[Dict[str, Any]] = []
    batch_g_dups = 0
    batch_pdb_dups = 0
    for s in range(total_steps):
        chunk = all_slots[8 * s : 8 * (s + 1)]
        # Verify uniqueness inside every 8-slot step (even across 100-slot window boundaries!)
        # Note: 100 is not divisible by 8 (100 % 8 == 4), so step s spanning a window boundary could theoretically
        # repeat a block_g across the boundary; fix cleanly by swapping within the next window if ever hit!
        gs = [r["block_g"] for r in chunk]
        if len(set(gs)) < 8:
            # Swap colliding item from the second half with a non-colliding item later in its window
            w_end = ((8 * s + 7) // 100 + 1) * 100
            seen = set()
            for idx_c in range(8):
                g_c = chunk[idx_c]["block_g"]
                if g_c in seen:
                    abs_i = 8 * s + idx_c
                    # Find swap partner inside same 100-slot window that doesn't collide
                    for cand_j in range(8 * (s + 1), min(len(all_slots), w_end)):
                        cand_g = all_slots[cand_j]["block_g"]
                        cand_p = all_slots[cand_j]["pdb_id"]
                        if cand_g not in set(r["block_g"] for r in chunk) and cand_p not in set(r["pdb_id"] for r in chunk):
                            all_slots[abs_i], all_slots[cand_j] = all_slots[cand_j], all_slots[abs_i]
                            chunk = all_slots[8 * s : 8 * (s + 1)]
                            break
                seen.add(chunk[idx_c]["block_g"])

        # Balance Rank 0 (even mi 0,2,4,6) vs Rank 1 (odd mi 1,3,5,7) via snake sort on effective token count.
        # CRITICAL (Codex #1 §265 + Codex #2 §277): NEVER sort across a 100-slot window boundary!
        # When (8*s)//100 != (8*s+7)//100 (i.e., 8*s % 100 == 96), sort each 4-slot half independently inside its own window!
        eff_len = lambda r: min(int(r.get("n_tokens", 384)), 512)
        if (8 * s) // 100 != (8 * s + 7) // 100:
            h0 = sorted(chunk[:4], key=lambda r: (-eff_len(r), r["pdb_id"]))
            h1 = sorted(chunk[4:], key=lambda r: (-eff_len(r), r["pdb_id"]))
            ordered_8 = [h0[0], h0[1], h0[3], h0[2], h1[0], h1[1], h1[3], h1[2]]
        else:
            chunk_sorted = sorted(chunk, key=lambda r: (-eff_len(r), r["pdb_id"]))
            ordered_8 = [
                chunk_sorted[0], chunk_sorted[1],
                chunk_sorted[3], chunk_sorted[2],
                chunk_sorted[4], chunk_sorted[5],
                chunk_sorted[7], chunk_sorted[6],
            ]
        if len({r["block_g"] for r in ordered_8}) < 8:
            batch_g_dups += 1
        if len({r["pdb_id"] for r in ordered_8}) < 8:
            batch_pdb_dups += 1

        nc = step_ncycles[s]
        for mi, r in enumerate(ordered_8):
            slot_idx = 8 * s + mi
            entry = {
                "slot_idx": slot_idx,
                "step": s + 1,
                "mi": mi,
                "rank_owner": mi % 2,
                "local_mi": mi // 2,
                "window": slot_idx // 100,
                "n_cycle": nc,
                "pdb_id": r["pdb_id"],
                "domain": r["domain"],
                "block_g": r["block_g"],
                "length_bucket": r.get("length_bucket", "1_le384" if int(r["n_tokens"]) <= 384 else ("2_385_512" if int(r["n_tokens"]) <= 512 else "3_gt512")),
                "method": r.get("method", "ONEHOP"),
                "n_tokens": int(r["n_tokens"]),
                "bioassembly_pkl": r["bioassembly_pkl"],
                "release_date": r["release_date"],
            }
            if r["domain"] == "ONEHOP_RBP":
                entry["target_entities"] = r["target_entities"]
                entry["anchor_cl40_id"] = r["anchor_cl40_id"]
                entry["anchor_cl40_rep"] = r["anchor_cl40_rep"]
            final_slots.append(entry)

    assert batch_g_dups == 0, f"Found {batch_g_dups} 8-slot steps with duplicate block_g!"
    assert batch_pdb_dups == 0, f"Found {batch_pdb_dups} 8-slot steps with duplicate pdb_id!"

    # Compute exact stats
    dom_cnt = collections.Counter(s["domain"] for s in final_slots)
    g_cnt = collections.Counter(s["block_g"] for s in final_slots)
    pdb_cnt = collections.Counter(s["pdb_id"] for s in final_slots)
    pdb_by_dom = {d: len({s["pdb_id"] for s in final_slots if s["domain"] == d}) for d in sorted(dom_cnt.keys())}
    g_by_dom = {d: len({s["block_g"] for s in final_slots if s["domain"] == d}) for d in sorted(dom_cnt.keys())}
    probs = np.array(list(g_cnt.values()), dtype=np.float64) / float(total_micros)
    n_eff_g = float(1.0 / np.sum(probs ** 2))
    short_nmr_cnt = sum(
        1 for s in final_slots
        if s["domain"] == "RNA" and str(s["method"]).upper() == "NMR" and int(s["n_tokens"]) <= 384
    )
    # Check load balance between Rank 0 and Rank 1
    r0_toks = [min(s["n_tokens"], 512) for s in final_slots if s["rank_owner"] == 0]
    r1_toks = [min(s["n_tokens"], 512) for s in final_slots if s["rank_owner"] == 1]

    plan_digest = hashlib.sha256(
        "\n".join(f"{s['slot_idx']}|{s['step']}|{s['rank_owner']}|{s['n_cycle']}|{s['pdb_id']}|{s['domain']}" for s in final_slots).encode()
    ).hexdigest()

    payload = {
        "version": "flagship_v1_0630_beta_2500x8_v1",
        "tag": tag,
        "stats": {
            "seed": seed,
            "total_steps": total_steps,
            "world_size": 2,
            "local_grad_accum": 4,
            "eff_batch": 8,
            "total_micros": total_micros,
            "window_counts": window_counts,
            "domains": dict(dom_cnt),
            "unique_pdb_total": len(pdb_cnt),
            "unique_pdb_by_domain": pdb_by_dom,
            "unique_g_total": len(g_cnt),
            "unique_g_by_domain": g_by_dom,
            "n_eff_g": round(n_eff_g, 2),
            "max_g": max(g_cnt.values()),
            "max_pdb": max(pdb_cnt.values()),
            "short_rna_nmr": short_nmr_cnt,
            "short_rna_nmr_frac_of_rna": round(short_nmr_cnt / max(1, dom_cnt["RNA"]), 4),
            "batch_g_duplicates": batch_g_dups,
            "batch_pdb_duplicates": batch_pdb_dups,
            "rank0_mean_eff_toks": round(float(np.mean(r0_toks)), 2),
            "rank1_mean_eff_toks": round(float(np.mean(r1_toks)), 2),
            "plan_sha256": plan_digest,
        },
        "max_window_short_nmr": max_window_short_nmr,
        "slots": final_slots,
    }
    out_path = SCHED_DIR / f"schedule_beta_2500x8_{tag}_s{seed}.json"
    with open(out_path, "w") as f:
        json.dump(payload, f)

    # Strict post-write JSON reload verification across ALL 200 100-slot windows & ALL 2,500 8-slot steps!
    reloaded = json.loads(out_path.read_text())
    rslots = reloaded["slots"]
    assert len(rslots) == total_micros
    for w_i in range(n_windows):
        ws = rslots[100 * w_i : 100 * (w_i + 1)]
        assert len({x["block_g"] for x in ws}) == 100, f"Post-write window {w_i} duplicate block_g!"
        assert len({x["pdb_id"] for x in ws}) == 100, f"Post-write window {w_i} duplicate pdb_id!"
        w_dom = collections.Counter(x["domain"] for x in ws)
        for dk, dv in window_counts.items():
            assert w_dom.get(dk, 0) == dv, f"Post-write window {w_i} domain {dk} mismatch: {w_dom.get(dk, 0)} != {dv}"
        w_nmr = sum(1 for x in ws if x["domain"] == "RNA" and str(x["method"]).upper() == "NMR" and int(x["n_tokens"]) <= 384)
        assert w_nmr <= max_window_short_nmr, f"Post-write window {w_i} short NMR {w_nmr} > {max_window_short_nmr}"
    for s_i in range(total_steps):
        ss = rslots[8 * s_i : 8 * (s_i + 1)]
        assert len({x["block_g"] for x in ss}) == 8, f"Post-write step {s_i+1} duplicate block_g!"
        assert len({x["pdb_id"] for x in ss}) == 8, f"Post-write step {s_i+1} duplicate pdb_id!"
        assert len({x["n_cycle"] for x in ss}) == 1, f"Post-write step {s_i+1} non-constant n_cycle!"
        assert sum(1 for x in ss if x["rank_owner"] == 0) == 4 and sum(1 for x in ss if x["rank_owner"] == 1) == 4
    print(f"\n=== BUILT & POST-WRITE VERIFIED {out_path.name} (200/200 windows & 2500/2500 steps 0 violations!) ===")
    print(json.dumps(payload["stats"], indent=2))
    return out_path


def main():
    clean_rows = [json.loads(l) for l in open(V1 / "v2_clean/manifests/train_abc_clean_v2.jsonl")]
    onehop_rows = [json.loads(l) for l in open(ONEHOP_DIR / "onehop_5A_clean_pool_v1.jsonl")]

    rna_rows = [r for r in clean_rows if r["domain"] == "RNA"]
    rnp_rows = [r for r in clean_rows if r["domain"] == "RNP"]
    mix_rows = [r for r in clean_rows if r["domain"] == "MIXED"]
    print(f"Loaded clean corpus: RNA={len(rna_rows)}, RNP={len(rnp_rows)}, MIXED={len(mix_rows)}, ONEHOP={len(onehop_rows)}")

    p5 = build_one_schedule(
        tag="onehop5pct_36_47_12_5",
        rna_rows=rna_rows, rnp_rows=rnp_rows, mix_rows=mix_rows, onehop_rows=onehop_rows,
        window_counts={"RNA": 36, "RNP": 47, "MIXED": 12, "ONEHOP_RBP": 5},
        n_windows=200, seed=20261228,
    )
    p0 = build_one_schedule(
        tag="fallback0pct_36_52_12_0",
        rna_rows=rna_rows, rnp_rows=rnp_rows, mix_rows=mix_rows, onehop_rows=onehop_rows,
        window_counts={"RNA": 36, "RNP": 52, "MIXED": 12, "ONEHOP_RBP": 0},
        n_windows=200, seed=20261228,
    )

    sha_lines = [f"{sha256_file(p)}  {p.name}\n" for p in (p5, p0)]
    with open(SCHED_DIR / "SHA256SUMS", "w") as f:
        f.writelines(sha_lines)


if __name__ == "__main__":
    main()
