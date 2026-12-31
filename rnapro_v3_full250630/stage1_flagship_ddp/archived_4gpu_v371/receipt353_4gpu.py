#!/usr/bin/env python3
"""Stage 1 4-GPU (B371) receipt preflight on rank 0 before any output write.

Keep only a fully checked prefix on in-place resume. Never replace a
nonempty file on a fresh launch. Preserve original bytes before truncation.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from b371_layout import expected_exec_fields
from prefixcheck351_4gpu import check_prefix


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _save(parent: Path, payload: bytes) -> Path:
    with tempfile.NamedTemporaryFile(dir=parent, prefix=".receipt353_4gpu.", delete=False) as f:
        p = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            p.unlink(missing_ok=True)
            raise
    return p


def _restore_point(path: Path, original: bytes) -> Path:
    backup = path.with_name(path.name + ".before_resume." + hashlib.sha256(original).hexdigest())
    if not backup.exists():
        tmp = _save(path.parent, original)
        try:
            os.link(tmp, backup)
        finally:
            tmp.unlink(missing_ok=True)
    require(backup.read_bytes() == original, "backup mismatch")
    return backup


def prepare(
    path: Path,
    *,
    resume: bool,
    step: int,
    slots: List[Dict[str, Any]],
    steps_by_step: Dict[int, Dict[str, Any]],
    tape: str,
    smoke: bool = False,
) -> Dict[str, Any]:
    path = Path(path)
    require(not path.is_symlink(), "symlinked receipts")
    if not path.exists():
        return dict(action="new_segment" if resume else "new", first_step=step + 1)
    original = path.read_bytes()
    if not original and not resume:
        return dict(action="empty")
    require(resume and not smoke, "existing receipts on fresh launch or smoke")
    require(0 < step <= 3500, "invalid resume step")
    kept: List[bytes] = []
    seen: Dict[int, Dict[str, Any]] = {}
    n_tail = 0
    n_dup = 0
    torn = False
    raw = original.splitlines(keepends=True)
    for j, line in enumerate(raw):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if j != len(raw) - 1 or line.endswith(b"\n"):
                raise
            torn = True
            continue
        idx = r["slot_idx"]
        require(type(idx) is int and 0 <= idx < len(slots) and slots[idx]["slot_idx"] == idx, "slot index")
        s = slots[idx]
        st = steps_by_step[int(s["step"])]
        exp = expected_exec_fields(s, st)
        require(
            r["tape_sha256"] == tape
            and r["pdb_id"] == s["pdb_id"]
            and all(k in r and type(r[k]) is type(v) and r[k] == v for k, v in exp.items()),
            "wrong tape or 4gpu slot identity",
        )
        if r["step"] > step:
            n_tail += 1
            continue
        if idx in seen:
            require(r == seen[idx], "conflicting duplicate")
            n_dup += 1
            continue
        seen[idx] = r
        kept.append(line if line.endswith(b"\n") else line + b"\n")
    candidate = b"".join(kept)
    tmp = _save(path.parent, candidate)
    try:
        n = check_prefix(slots, steps_by_step, step, tmp, tape)
        if candidate == original:
            return dict(action="checked", retained=n)
        backup = _restore_point(path, original)
        require(path.read_bytes() == original, "receipts changed during preflight")
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return dict(
            action="recovered",
            retained=n,
            backup=str(backup),
            discarded_tail=n_tail,
            identical_duplicates=n_dup,
            partial=torn,
        )
    finally:
        tmp.unlink(missing_ok=True)
