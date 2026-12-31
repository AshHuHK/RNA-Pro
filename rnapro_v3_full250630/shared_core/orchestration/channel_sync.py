#!/usr/bin/env python3
"""Generalized shared-SSD atomic turn-sync channel for 3-Node 6xH800 Collaboration.

Supports ANY 2-party channel on Lustre/HCUFS/GPFS without cross-node flock or inotify:
  - Cross-node: `hub` <-> `leader_C`, `hub` <-> `leader_D`
  - Intra-node: `leader_C` <-> `member_C`, `leader_D` <-> `member_D`

Usage:
  channel_sync.py init   --dir <ch_dir> --a <roleA> --b <roleB> --first <role> [--max-turns 200]
  channel_sync.py status --dir <ch_dir>
  channel_sync.py wait   --dir <ch_dir> --me <role> [--timeout 3600] [--poll 3.0]
  channel_sync.py done   --dir <ch_dir> --me <role> --section <N> --status CONTINUE|CONVERGED|NEED_USER_DECISION|STOPPED --summary "..." [--disputes "无"]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

TERMINAL_STATUSES = {"CONVERGED", "MAX_TURNS_REACHED", "NEED_USER_DECISION", "STOPPED"}


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_stats(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "bytes": 0, "lines": 0, "sha256": "", "mtime": 0.0}
    data = path.read_bytes()
    return {
        "exists": True,
        "bytes": len(data),
        "lines": data.count(b"\n") + (0 if data.endswith(b"\n") or not data else 1),
        "sha256": hashlib.sha256(data).hexdigest()[:16],
        "mtime": round(path.stat().st_mtime, 3),
    }


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def load_state(ch_dir: Path) -> Dict[str, Any]:
    st_path = ch_dir / "state.json"
    if not st_path.is_file():
        raise SystemExit(f"FATAL: channel not initialized ({st_path} missing)")
    return json.loads(st_path.read_text(encoding="utf-8"))


def other_role(st: Dict[str, Any], me: str) -> str:
    roles = st["roles"]
    if me not in roles:
        raise SystemExit(f"FATAL: role {me!r} not in channel roles {roles}")
    return roles[1] if roles[0] == me else roles[0]


def cmd_init(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    ch_dir.mkdir(parents=True, exist_ok=True)
    (ch_dir / "backups").mkdir(exist_ok=True)
    doc_path = ch_dir / "CHANNEL_LOG.md"
    if not doc_path.is_file():
        doc_path.write_text(f"# Channel Log: `{args.a}` <-> `{args.b}`\n\nInitialized at {utc_now()}.\n", encoding="utf-8")
    assert args.first in (args.a, args.b), f"--first must be one of {args.a}, {args.b}"
    st_info = file_stats(doc_path)
    st = {
        "version": 2,
        "channel_dir": str(ch_dir),
        "doc_path": str(doc_path),
        "roles": [args.a, args.b],
        "turn": args.first,
        "next_section": 1,
        "turns_completed": 0,
        "max_turns": int(args.max_turns),
        "status": "ACTIVE",
        "last_actor": None,
        "last_section": 0,
        "last_status": None,
        "last_summary": "",
        "last_disputes": "",
        "doc_lines": st_info["lines"],
        "doc_sha256": st_info["sha256"],
        "updated_at": utc_now(),
    }
    atomic_write_json(ch_dir / "state.json", st)
    print(json.dumps({"event": "initialized", "state": st}, ensure_ascii=False, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    st = load_state(Path(args.dir).resolve())
    print(json.dumps(st, ensure_ascii=False, indent=2))


def cmd_wait(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    t0 = time.monotonic()
    while True:
        st = load_state(ch_dir)
        _ = other_role(st, args.me)
        if st["status"] in TERMINAL_STATUSES:
            print(json.dumps({"event": "TERMINAL", "state": st}, ensure_ascii=False, indent=2))
            raise SystemExit(3)
        if st["turn"] == args.me:
            print(json.dumps({
                "event": "YOUR_TURN",
                "me": args.me,
                "doc_path": st["doc_path"],
                "next_section": st["next_section"],
                "last_actor": st["last_actor"],
                "last_section": st["last_section"],
                "last_summary": st["last_summary"],
                "last_disputes": st["last_disputes"],
                "when_done_run": (
                    f"python3 {Path(__file__).resolve()} done --dir {ch_dir} --me {args.me} "
                    f"--section {st['next_section']} --status CONTINUE --summary \"<1-2句总结>\" --disputes \"无\""
                ),
            }, ensure_ascii=False, indent=2))
            return
        if time.monotonic() - t0 >= float(args.timeout):
            print(json.dumps({"event": "TIMEOUT", "waiting_for": st["turn"], "next_section": st["next_section"]}, ensure_ascii=False, indent=2))
            raise SystemExit(2)
        time.sleep(float(args.poll))


def cmd_done(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    st = load_state(ch_dir)
    peer = other_role(st, args.me)
    if st["turn"] != args.me:
        raise SystemExit(f"FATAL: not your turn! Current turn={st['turn']!r}, you={args.me!r}")
    if int(args.section) != int(st["next_section"]):
        raise SystemExit(f"FATAL: expected section {st['next_section']}, got {args.section}")
    doc_path = Path(st["doc_path"])
    ds = file_stats(doc_path)
    if ds["sha256"] == st["doc_sha256"]:
        raise SystemExit(f"FATAL: {doc_path} was not updated before calling done!")
    bkp = ch_dir / "backups" / f"sec{args.section:03d}_{args.me}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
    shutil.copy2(doc_path, bkp)

    new_status = "ACTIVE"
    if args.status in ("CONVERGED", "NEED_USER_DECISION", "STOPPED"):
        new_status = args.status
    elif int(st["turns_completed"]) + 1 >= int(st["max_turns"]):
        new_status = "MAX_TURNS_REACHED"

    st.update({
        "turn": peer,
        "next_section": int(args.section) + 1,
        "turns_completed": int(st["turns_completed"]) + 1,
        "status": new_status,
        "last_actor": args.me,
        "last_section": int(args.section),
        "last_status": args.status,
        "last_summary": args.summary,
        "last_disputes": args.disputes,
        "doc_lines": ds["lines"],
        "doc_sha256": ds["sha256"],
        "updated_at": utc_now(),
        "last_backup": str(bkp),
    })
    atomic_write_json(ch_dir / "state.json", st)
    with (ch_dir / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "at": st["updated_at"], "actor": args.me, "section": int(args.section),
            "status": args.status, "summary": args.summary, "disputes": args.disputes, "doc_sha256": ds["sha256"],
        }, ensure_ascii=False) + "\n")
    print(json.dumps({"event": "handoff_recorded", "state": st}, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_i = sub.add_parser("init")
    p_i.add_argument("--dir", required=True)
    p_i.add_argument("--a", required=True)
    p_i.add_argument("--b", required=True)
    p_i.add_argument("--first", required=True)
    p_i.add_argument("--max-turns", type=int, default=200)
    p_s = sub.add_parser("status")
    p_s.add_argument("--dir", required=True)
    p_w = sub.add_parser("wait")
    p_w.add_argument("--dir", required=True)
    p_w.add_argument("--me", required=True)
    p_w.add_argument("--timeout", type=float, default=3600.0)
    p_w.add_argument("--poll", type=float, default=3.0)
    p_d = sub.add_parser("done")
    p_d.add_argument("--dir", required=True)
    p_d.add_argument("--me", required=True)
    p_d.add_argument("--section", type=int, required=True)
    p_d.add_argument("--status", required=True, choices=["CONTINUE", "CONVERGED", "NEED_USER_DECISION", "STOPPED"])
    p_d.add_argument("--summary", required=True)
    p_d.add_argument("--disputes", default="无")
    args = ap.parse_args()
    {"init": cmd_init, "status": cmd_status, "wait": cmd_wait, "done": cmd_done}[args.cmd](args)


if __name__ == "__main__":
    main()
