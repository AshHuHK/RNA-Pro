#!/usr/bin/env python3
"""Read-only external audit for Stage 1 4-GPU (B371) receipts against immutable freeze02_3500."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from b371_layout import (
    APPROVED_FREEZE_SHA,
    APPROVED_TAPE_SHA,
    MAPPING_VERSION_B371,
    WORLD_SIZE_4GPU,
    expected_exec_fields,
)


def require(v: bool, why: str) -> None:
    if not v:
        raise ValueError(why)


def dg(p: Path) -> str:
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rd(p: Path) -> Any:
    return json.loads(Path(p).read_bytes())


def objhash(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def schedule(folder: Path, tape: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[int, Dict[str, Any]]]:
    p = folder / "schedule.json"
    require(dg(p) == tape, "unapproved tape")
    data = rd(p)
    stats = data["stats"]
    source = rd(folder / "source.json")
    require(stats == rd(folder / "summary.json") and stats["source"] == source, "summary/source")
    for n in (
        "steps.jsonl",
        "folds.jsonl",
        "catalog.jsonl",
        "inputs.jsonl",
        "onehop_in.jsonl",
        "protein.jsonl",
        "index.tsv",
        "exposure.jsonl",
    ):
        require(dg(folder / n) == stats["inputs_sha256"][n], "input " + n)
    require(
        stats["inputs_sha256"]["folds.jsonl"] == "e33c61c9257737101d9b2b36729636451246e61fff1ab36479620d33e9902438",
        "keep8515",
    )
    v = rd(folder / "validation.json")
    slots = data["slots"] + data["onehop_slots"]
    require(
        v["tape_sha256"] == tape and v["steps"] == 3500 and v["zero_crossfold"] is True and v["slots_sha256"] == objhash(slots),
        "verify347",
    )
    require(stats.get("edition") == "freeze02_3500" and stats.get("tbm") is False and stats["total_steps"] == 3500, "wrong edition")
    require(len(data["slots"]) == 28000 and len(data["onehop_slots"]) == 2624 and stats["paired_steps"] == 1312, "slot budgets")
    for name in ("aux_exposure.jsonl", "onehop_final.jsonl", "onehop_final_attestation.json", "freeze01.json"):
        require(dg(folder / name) == stats["inputs_sha256"][name], "input " + name)
    steps_by_step: Dict[int, Dict[str, Any]] = {}
    for ln in (folder / "steps.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            steps_by_step[int(row["step"])] = row
    require(len(steps_by_step) == 3500, "steps.jsonl count")
    return slots, source, steps_by_step


def approved(folder: Path, source: Dict[str, Any], freeze: str) -> None:
    require(source["stage"] == "FROZEN_INPUT" and source["external_sha256"] == freeze, "PREVIEW or missing external approval")
    require(source["onehop_through"] == "2025-06-30" and source["fold_policy"] == "keep8515", "scope")
    require(dg(folder / "freeze01.json") == freeze and rd(folder / "freeze01.json")["approved"] is True, "freeze mismatch")


def _strict_eq(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b


def check_prefix(
    slots: List[Dict[str, Any]],
    steps_by_step: Dict[int, Dict[str, Any]],
    through: int,
    path: Path,
    tape: str,
) -> int:
    require(type(through) is int and 0 <= through <= 3500, "step bounds")
    expected = {s["slot_idx"]: s for s in slots if s["step"] <= through}
    seen = set()
    with Path(path).open("rb") as f:
        for line in f:
            require(line.endswith(b"\n"), "partial row")
            r = json.loads(line)
            i = r["slot_idx"]
            require(type(i) is int and i in expected and i not in seen and r["tape_sha256"] == tape, "unexpected, duplicate or stale slot")
            s = expected[i]
            st = steps_by_step[int(s["step"])]
            exp = expected_exec_fields(s, st)
            for k, v in exp.items():
                require(k in r and _strict_eq(r[k], v), f"4gpu receipt mismatch on {k}: got {r.get(k)!r}, want {v!r}")
            require(r["pdb_id"] == s["pdb_id"] and _strict_eq(r["optimizer_step"], int(s["step"])), "pdb/optimizer_step")
            require(
                r["step_success"] is True
                and r["overflow"] is False
                and r["gradient_finite"] is True
                and type(r["supervised_count"]) is int
                and r["supervised_count"] > 0
                and type(r["loss"]) in (int, float)
                and math.isfinite(r["loss"]),
                "step data",
            )
            seen.add(i)
    require(seen == set(expected), "missing prefix receipts")
    return len(seen)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--freeze-dir", type=Path, required=True)
    ap.add_argument("--tape-sha256", default=APPROVED_TAPE_SHA)
    ap.add_argument("--freeze-sha256", default=APPROVED_FREEZE_SHA)
    ap.add_argument("--through", type=int, default=0)
    ap.add_argument("--receipts", type=Path)
    a = ap.parse_args()
    slots, source, steps_by_step = schedule(a.freeze_dir, a.tape_sha256)
    approved(a.freeze_dir, source, a.freeze_sha256)
    require(a.receipts is not None or a.through == 0, "missing receipts path")
    n = check_prefix(slots, steps_by_step, a.through, a.receipts, a.tape_sha256) if a.receipts is not None else 0
    print(
        json.dumps(
            dict(
                world_size=WORLD_SIZE_4GPU,
                mapping_version=MAPPING_VERSION_B371,
                committed_prefix=a.through,
                receipt_rows=n,
                next_step=a.through + 1,
                full_run_verifier="verify363_4gpu.py",
            )
        )
    )
