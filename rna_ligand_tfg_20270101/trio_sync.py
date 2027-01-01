#!/usr/bin/env python3
"""Atomic N-party (3-party) turn-sync channel for continuous RFM & G4 team consultation.

Safe on shared SSD / Lustre / GPFS (no cross-node flock/inotify required).
Default 3-party round-robin order: codex_lead -> codex_critic -> agy -> codex_lead ...

Subcommands:
  init        Initialize a new multi-party channel directory
  status      Show current state JSON (plus STOP/PAUSE flags)
  wait        Block until it is --me's turn (exit 0=YOUR_TURN, 2=TIMEOUT/REWAIT, 3=TERMINAL)
  post        Atomically append a section to CHANNEL_LOG.md, back up, and hand off turn
  done        Hand off turn after manually editing CHANNEL_LOG.md (channel_sync.py compatible)
  read-recent Print the last K sections of CHANNEL_LOG.md
  inject      Append a human/user directive without requiring turn ownership
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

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


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def load_state(ch_dir: Path) -> Dict[str, Any]:
    st_path = ch_dir / "state.json"
    if not st_path.is_file():
        raise SystemExit(f"FATAL: channel not initialized ({st_path} missing)")
    return json.loads(st_path.read_text(encoding="utf-8"))


def next_role(st: Dict[str, Any], me: str, override: str | None = None) -> str:
    roles: List[str] = st["roles"]
    if me not in roles:
        raise SystemExit(f"FATAL: role {me!r} not in channel roles {roles}")
    if override:
        if override not in roles:
            raise SystemExit(f"FATAL: --next role {override!r} not in channel roles {roles}")
        if override == me:
            raise SystemExit(f"FATAL: --next cannot be yourself ({me!r})")
        return override
    idx = roles.index(me)
    return roles[(idx + 1) % len(roles)]


def parse_sections(doc_text: str) -> List[str]:
    matches = list(re.finditer(r"(?m)^##\s+", doc_text))
    if not matches:
        return [doc_text.strip()] if doc_text.strip() else []
    sections: List[str] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(doc_text)
        sections.append(doc_text[start:end].strip())
    return sections


def cmd_init(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    ch_dir.mkdir(parents=True, exist_ok=True)
    (ch_dir / "backups").mkdir(exist_ok=True)
    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    if len(roles) < 2 or len(set(roles)) != len(roles):
        raise SystemExit(f"FATAL: need >=2 unique roles, got {roles}")
    if args.first not in roles:
        raise SystemExit(f"FATAL: --first {args.first!r} not in roles {roles}")

    doc_path = ch_dir / "CHANNEL_LOG.md"
    if not doc_path.is_file() or args.force:
        title = args.title or f"Trio Consultation Log: {' -> '.join(roles)}"
        header = f"# {title}\n\nInitialized at {utc_now()} | Roles: `{' -> '.join(roles)}`.\n"
        if args.brief_file:
            brief = Path(args.brief_file).read_text(encoding="utf-8").strip()
            header += f"\n## 0. System Briefing · 初始背景与红线\n\n{brief}\n"
        atomic_write_text(doc_path, header)

    ds = file_stats(doc_path)
    st = {
        "version": 3,
        "channel_dir": str(ch_dir),
        "doc_path": str(doc_path),
        "roles": roles,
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
        "doc_lines": ds["lines"],
        "doc_sha256": ds["sha256"],
        "updated_at": utc_now(),
    }
    atomic_write_json(ch_dir / "state.json", st)
    print(json.dumps({"event": "initialized", "state": st}, ensure_ascii=False, indent=2))


def cmd_status(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    st = load_state(ch_dir)
    st["stop_file_present"] = (ch_dir / "STOP").exists()
    st["pause_file_present"] = (ch_dir / "PAUSE").exists()
    print(json.dumps(st, ensure_ascii=False, indent=2))


def cmd_wait(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    t0 = time.monotonic()
    while True:
        st = load_state(ch_dir)
        if args.me not in st["roles"]:
            raise SystemExit(f"FATAL: role {args.me!r} not in channel roles {st['roles']}")
        if (ch_dir / "STOP").exists():
            print(json.dumps({"event": "TERMINAL", "reason": "STOP_FILE", "state": st}, ensure_ascii=False, indent=2))
            raise SystemExit(3)
        if st["status"] in TERMINAL_STATUSES:
            print(json.dumps({"event": "TERMINAL", "reason": st["status"], "state": st}, ensure_ascii=False, indent=2))
            raise SystemExit(3)
        if not (ch_dir / "PAUSE").exists() and st["turn"] == args.me:
            default_next = next_role(st, args.me)
            print(json.dumps({
                "event": "YOUR_TURN",
                "me": args.me,
                "default_next": default_next,
                "roles": st["roles"],
                "doc_path": st["doc_path"],
                "board_path": str(ch_dir / "BOARD.md"),
                "next_section": st["next_section"],
                "turns_completed": st["turns_completed"],
                "last_actor": st["last_actor"],
                "last_section": st["last_section"],
                "last_summary": st["last_summary"],
                "last_disputes": st["last_disputes"],
                "read_recent_cmd": f"python3 {Path(__file__).resolve()} read-recent --dir {ch_dir} --last 6",
                "post_cmd_template": (
                    f"python3 {Path(__file__).resolve()} post --dir {ch_dir} --me {args.me} "
                    f"--section {st['next_section']} --title \"<简短标题>\" --body-file <reply.md> "
                    f"--status CONTINUE --summary \"<1-2句总结>\" --disputes \"无\""
                ),
            }, ensure_ascii=False, indent=2))
            return
        if time.monotonic() - t0 >= float(args.timeout):
            print(json.dumps({
                "event": "TIMEOUT",
                "action": "CALL_WAIT_AGAIN",
                "paused": (ch_dir / "PAUSE").exists(),
                "waiting_for": st["turn"],
                "next_section": st["next_section"],
                "last_actor": st["last_actor"],
                "last_summary": st["last_summary"],
            }, ensure_ascii=False, indent=2))
            raise SystemExit(2)
        time.sleep(float(args.poll))


def _record_handoff(
    ch_dir: Path,
    st: Dict[str, Any],
    me: str,
    section: int,
    status: str,
    summary: str,
    disputes: str,
    next_override: str | None,
) -> Dict[str, Any]:
    doc_path = Path(st["doc_path"])
    ds = file_stats(doc_path)
    if ds["sha256"] == st["doc_sha256"]:
        raise SystemExit(f"FATAL: {doc_path} was not updated before handoff!")

    bkp = ch_dir / "backups" / f"sec{section:03d}_{me}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}.md"
    shutil.copy2(doc_path, bkp)

    peer = next_role(st, me, next_override)
    new_status = "ACTIVE"
    if status in ("CONVERGED", "NEED_USER_DECISION", "STOPPED"):
        new_status = status
    elif int(st["turns_completed"]) + 1 >= int(st["max_turns"]):
        new_status = "MAX_TURNS_REACHED"

    st.update({
        "turn": peer,
        "next_section": section + 1,
        "turns_completed": int(st["turns_completed"]) + 1,
        "status": new_status,
        "last_actor": me,
        "last_section": section,
        "last_status": status,
        "last_summary": summary,
        "last_disputes": disputes,
        "doc_lines": ds["lines"],
        "doc_sha256": ds["sha256"],
        "updated_at": utc_now(),
        "last_backup": str(bkp),
    })
    atomic_write_json(ch_dir / "state.json", st)
    with (ch_dir / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "at": st["updated_at"],
            "actor": me,
            "next_turn": peer,
            "section": section,
            "status": status,
            "summary": summary,
            "disputes": disputes,
            "doc_sha256": ds["sha256"],
        }, ensure_ascii=False) + "\n")
    return st


def cmd_post(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    st = load_state(ch_dir)
    if st["status"] in TERMINAL_STATUSES:
        raise SystemExit(f"FATAL: channel is in terminal status {st['status']!r}")
    if st["turn"] != args.me:
        raise SystemExit(f"FATAL: not your turn! Current turn={st['turn']!r}, you={args.me!r}")
    if int(args.section) != int(st["next_section"]):
        raise SystemExit(f"FATAL: expected section {st['next_section']}, got {args.section}")

    if args.body_file:
        body = Path(args.body_file).read_text(encoding="utf-8").strip()
    elif args.stdin:
        body = sys.stdin.read().strip()
    elif args.body is not None:
        body = args.body.strip()
    else:
        raise SystemExit("FATAL: provide one of --body, --body-file, or --stdin")

    if not body:
        raise SystemExit("FATAL: empty body refused")

    peer = next_role(st, args.me, args.next)
    doc_path = Path(st["doc_path"])
    existing = doc_path.read_text(encoding="utf-8").rstrip()
    block = (
        f"\n\n## {int(args.section)}. {args.me} · {args.title.strip()}\n\n"
        f"> UTC: `{utc_now()}` | Status: `{args.status}` | Next: `{peer}` | Disputes: {args.disputes}\n\n"
        f"{body}\n"
    )
    atomic_write_text(doc_path, existing + block)
    new_st = _record_handoff(
        ch_dir, st, args.me, int(args.section), args.status, args.summary, args.disputes, args.next
    )
    print(json.dumps({"event": "posted_and_handed_off", "state": new_st}, ensure_ascii=False, indent=2))


def cmd_done(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    st = load_state(ch_dir)
    if st["status"] in TERMINAL_STATUSES:
        raise SystemExit(f"FATAL: channel is in terminal status {st['status']!r}")
    if st["turn"] != args.me:
        raise SystemExit(f"FATAL: not your turn! Current turn={st['turn']!r}, you={args.me!r}")
    if int(args.section) != int(st["next_section"]):
        raise SystemExit(f"FATAL: expected section {st['next_section']}, got {args.section}")
    new_st = _record_handoff(
        ch_dir, st, args.me, int(args.section), args.status, args.summary, args.disputes, args.next
    )
    print(json.dumps({"event": "handoff_recorded", "state": new_st}, ensure_ascii=False, indent=2))


def cmd_read_recent(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    st = load_state(ch_dir)
    doc_path = Path(st["doc_path"])
    text = doc_path.read_text(encoding="utf-8")
    sections = parse_sections(text)
    k = max(1, int(args.last))
    subset = sections[-k:]
    print(f"# Showing last {len(subset)} of {len(sections)} sections (turn={st['turn']}, next_section={st['next_section']}, status={st['status']})\n")
    print("\n\n---\n\n".join(subset))


def cmd_inject(args: argparse.Namespace) -> None:
    ch_dir = Path(args.dir).resolve()
    st = load_state(ch_dir)
    body = Path(args.body_file).read_text(encoding="utf-8").strip() if args.body_file else (args.body or "").strip()
    if not body:
        raise SystemExit("FATAL: empty inject body")
    doc_path = Path(st["doc_path"])
    existing = doc_path.read_text(encoding="utf-8").rstrip()
    block = (
        f"\n\n## [USER DIRECTIVE @ {utc_now()}] {args.title.strip()}\n\n"
        f"{body}\n"
    )
    atomic_write_text(doc_path, existing + block)
    ds = file_stats(doc_path)
    st["doc_lines"] = ds["lines"]
    st["doc_sha256"] = ds["sha256"]
    st["updated_at"] = utc_now()
    if args.set_turn:
        if args.set_turn not in st["roles"]:
            raise SystemExit(f"FATAL: {args.set_turn!r} not in {st['roles']}")
        st["turn"] = args.set_turn
    if args.reopen and st["status"] in TERMINAL_STATUSES:
        st["status"] = "ACTIVE"
    atomic_write_json(ch_dir / "state.json", st)
    print(json.dumps({"event": "injected", "state": st}, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Atomic N-party turn-sync channel")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_i = sub.add_parser("init")
    p_i.add_argument("--dir", required=True)
    p_i.add_argument("--roles", required=True, help="Comma-separated roles, e.g. codex_lead,codex_critic,agy")
    p_i.add_argument("--first", required=True)
    p_i.add_argument("--max-turns", type=int, default=500)
    p_i.add_argument("--title", default="")
    p_i.add_argument("--brief-file", default="")
    p_i.add_argument("--force", action="store_true")

    p_s = sub.add_parser("status")
    p_s.add_argument("--dir", required=True)

    p_w = sub.add_parser("wait")
    p_w.add_argument("--dir", required=True)
    p_w.add_argument("--me", required=True)
    p_w.add_argument("--timeout", type=float, default=240.0)
    p_w.add_argument("--poll", type=float, default=4.0)

    p_p = sub.add_parser("post")
    p_p.add_argument("--dir", required=True)
    p_p.add_argument("--me", required=True)
    p_p.add_argument("--section", type=int, required=True)
    p_p.add_argument("--title", required=True)
    p_p.add_argument("--body", default=None)
    p_p.add_argument("--body-file", default=None)
    p_p.add_argument("--stdin", action="store_true")
    p_p.add_argument("--status", required=True, choices=["CONTINUE", "CONVERGED", "NEED_USER_DECISION", "STOPPED"])
    p_p.add_argument("--summary", required=True)
    p_p.add_argument("--disputes", default="无")
    p_p.add_argument("--next", default=None)

    p_d = sub.add_parser("done")
    p_d.add_argument("--dir", required=True)
    p_d.add_argument("--me", required=True)
    p_d.add_argument("--section", type=int, required=True)
    p_d.add_argument("--status", required=True, choices=["CONTINUE", "CONVERGED", "NEED_USER_DECISION", "STOPPED"])
    p_d.add_argument("--summary", required=True)
    p_d.add_argument("--disputes", default="无")
    p_d.add_argument("--next", default=None)

    p_r = sub.add_parser("read-recent")
    p_r.add_argument("--dir", required=True)
    p_r.add_argument("--last", type=int, default=6)

    p_u = sub.add_parser("inject")
    p_u.add_argument("--dir", required=True)
    p_u.add_argument("--title", required=True)
    p_u.add_argument("--body", default=None)
    p_u.add_argument("--body-file", default=None)
    p_u.add_argument("--set-turn", default=None)
    p_u.add_argument("--reopen", action="store_true")

    args = ap.parse_args()
    {
        "init": cmd_init,
        "status": cmd_status,
        "wait": cmd_wait,
        "post": cmd_post,
        "done": cmd_done,
        "read-recent": cmd_read_recent,
        "inject": cmd_inject,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
