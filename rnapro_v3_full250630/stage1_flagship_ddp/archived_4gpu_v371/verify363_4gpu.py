#!/usr/bin/env python3
"""Read-only Stage 1 4-GPU (B371) full consumption & log verifier.

Never writes into read-only freeze02_3500. Preserves two-owner frozen input checks
while validating 4-GPU B371 execution receipts and optional train_log.jsonl parity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from b371_layout import (
    APPROVED_FREEZE_SHA,
    APPROVED_TAPE_SHA,
    MAPPING_VERSION_B371,
    WORLD_SIZE_4GPU,
    expected_exec_fields,
)
from prefixcheck351_4gpu import approved, schedule


def check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def dg(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _strict_eq(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def _num(x: Any) -> bool:
    return type(x) in (int, float) and math.isfinite(x)


def verify_freeze_two_owner(slots: List[Dict[str, Any]], steps_by_step: Dict[int, Dict[str, Any]]) -> None:
    """Read-only check of the immutable two-owner freeze02_3500 input tape (preserves range(2))."""
    by_step: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for s in slots:
        check(s["rank_owner"] in (0, 1) and 1 <= s["step"] <= 3500 and 1 <= s["n_cycle"] <= 4, "frozen slot bounds")
        by_step[int(s["step"])].append(s)
    for step in range(1, 3501):
        st = steps_by_step[step]
        batch = by_step[step]
        check(all(int(x["n_cycle"]) == int(st["n_cycle"]) for x in batch), f"cycle mismatch step {step}")
        for owner in range(2):
            check(
                sorted(int(x["local_mi"]) for x in batch if int(x["rank_owner"]) == owner)
                == list(range(4 + int(st["aux_per_rank"]))),
                f"frozen two-owner rank shape step {step} owner {owner}",
            )


def consume_4gpu(
    receipts_path: Path,
    slots: List[Dict[str, Any]],
    steps_by_step: Dict[int, Dict[str, Any]],
    tape_sha: str,
    through: int = 3500,
    train_log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    check(type(through) is int and 1 <= through <= 3500, "through bounds")
    expected_slots = {int(s["slot_idx"]): s for s in slots if int(s["step"]) <= through}
    by_step_slots: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for s in expected_slots.values():
        by_step_slots[int(s["step"])].append(s)

    seen_receipts: Dict[int, Dict[str, Any]] = {}
    by_step_receipts: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    updates = defaultdict(set)
    aux_by_rank = [0, 0, 0, 0]
    main_by_rank = [0, 0, 0, 0]

    with receipts_path.open("rb") as f:
        for raw_ln in f:
            check(raw_ln.endswith(b"\n"), "partial receipt line")
            x = json.loads(raw_ln)
            idx = x["slot_idx"]
            check(type(idx) is int and idx in expected_slots and idx not in seen_receipts and x["tape_sha256"] == tape_sha, "dup/range/tape")
            s = expected_slots[idx]
            st = steps_by_step[int(s["step"])]
            exp = expected_exec_fields(s, st)
            for k, v in exp.items():
                check(k in x and _strict_eq(x[k], v), f"receipt mismatch {k} at slot {idx}")
            check(
                x["pdb_id"] == s["pdb_id"]
                and _strict_eq(x["optimizer_step"], int(s["step"]))
                and x["step_success"] is True
                and x["overflow"] is False
                and x["gradient_finite"] is True
                and type(x["supervised_count"]) is int
                and x["supervised_count"] > 0
                and _num(x["loss"]),
                f"receipt status at slot {idx}",
            )
            seen_receipts[idx] = x
            by_step_receipts[int(s["step"])].append(x)
            updates[s["stream"]].add(s["pdb_id"])
            if s["stream"] == "onehop":
                aux_by_rank[int(x["exec_rank"])] += 1
            else:
                main_by_rank[int(x["exec_rank"])] += 1

    check(len(seen_receipts) == len(expected_slots), f"unconsumed slots: {len(seen_receipts)} != {len(expected_slots)}")

    log_steps_verified = 0
    if train_log_path is not None:
        log_rows = [json.loads(ln) for ln in train_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        check(len(log_rows) == through, f"train_log length {len(log_rows)} != {through}")
        for step_num, log in enumerate(log_rows, 1):
            st = steps_by_step[step_num]
            sl_sorted = sorted(by_step_slots[step_num], key=lambda v: int(v["slot_idx"]))
            rc_sorted = sorted(by_step_receipts[step_num], key=lambda v: int(v["slot_idx"]))
            ms_sorted = sorted(log["micros"], key=lambda v: int(v["slot_idx"]))
            n = len(sl_sorted)
            for k, v in dict(
                step=step_num,
                n_slots_in_step=n,
                world_size=WORLD_SIZE_4GPU,
                mapping_version=MAPPING_VERSION_B371,
                n_cycle=int(st["n_cycle"]),
                aux_per_rank=int(st["aux_per_rank"]),
            ).items():
                check(_strict_eq(log.get(k), v), f"log mismatch step {step_num} {k}")
            check(len(rc_sorted) == len(ms_sorted) == n == 8 + 2 * int(st["aux_per_rank"]), f"step {step_num} count")
            for k in ("peak_alloc_gib_by_rank", "peak_resv_gib_by_rank", "wait_s_by_rank"):
                check(type(log[k]) is list and len(log[k]) == WORLD_SIZE_4GPU and all(_num(b) and b >= 0 for b in log[k]), f"step {step_num} {k}")
            loss_terms = []
            for r, m, s in zip(rc_sorted, ms_sorted, sl_sorted):
                exp = expected_exec_fields(s, st)
                for k, v in exp.items():
                    if k != "step":
                        check(_strict_eq(m.get(k), v), f"micro mismatch step {step_num} slot {s['slot_idx']} {k}")
                check(
                    r["pdb_id"] == s["pdb_id"] == m["pdb"]
                    and _strict_eq(m["loss"], r["loss"])
                    and _strict_eq(m["supervised_count"], r["supervised_count"]),
                    f"receipt vs micro mismatch step {step_num} slot {s['slot_idx']}",
                )
                loss_terms.append(float(m["loss"]) * float.fromhex(exp["multiplier_hex"]))
            check(_num(log["loss"]) and log["loss"] == round(math.fsum(loss_terms) / WORLD_SIZE_4GPU, 5), f"aggregate loss step {step_num}")
            log_steps_verified += 1

    return dict(
        executed_optimizer_updates_verified=True,
        world_size=WORLD_SIZE_4GPU,
        mapping_version=MAPPING_VERSION_B371,
        receipt_sha256=dg(receipts_path),
        verified_steps=through,
        verified_receipt_rows=len(seen_receipts),
        verified_log_steps=log_steps_verified,
        main_by_rank=main_by_rank,
        aux_by_rank=aux_by_rank,
        pdb_consumed={k: len(x) for k, x in sorted(updates.items())},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze-dir", type=Path, required=True)
    ap.add_argument("--receipts", type=Path, required=True)
    ap.add_argument("--train-log", type=Path, default=None)
    ap.add_argument("--through", type=int, default=3500)
    ap.add_argument("--tape-sha256", default=APPROVED_TAPE_SHA)
    ap.add_argument("--freeze-sha256", default=APPROVED_FREEZE_SHA)
    args = ap.parse_args()
    slots, source, steps_by_step = schedule(args.freeze_dir, args.tape_sha256)
    approved(args.freeze_dir, source, args.freeze_sha256)
    verify_freeze_two_owner(slots, steps_by_step)
    res = consume_4gpu(args.receipts, slots, steps_by_step, args.tape_sha256, through=args.through, train_log_path=args.train_log)
    print(json.dumps(res, indent=2, sort_keys=True))
