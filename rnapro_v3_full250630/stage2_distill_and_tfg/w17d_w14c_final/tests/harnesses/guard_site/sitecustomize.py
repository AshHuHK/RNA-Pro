"""Subprocess-inclusive audit hook for W17b full regression under $J.

Activated automatically in parent and child Python processes whenever
AGY_AUDIT_ACTIVE=1 and this directory is on PYTHONPATH.
Fix 3 applied: rfam[\\s_/-]*15[._]?1(?![0-9]) blocks rfam15.1 while admitting w16_rfam15_10k.
Zero AST assert statements.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List


_FORBIDDEN_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"d[_-]?2025h2|e[_-]?2026|sealed[_-]?71|lockbox|mc[_-]?blindtest|"
    r"rfam[\s_/-]*15[._]?1(?![0-9])|sharc|tb[_-]?seq|"
    r"banned_template_pdbs_250630\.json|banned_template"
    r")(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


def _install() -> None:
    if os.environ.get("AGY_AUDIT_ACTIVE") != "1":
        return
    root_str = os.environ.get("AGY_ALLOWED_WRITE_ROOT", "").strip()
    log_dir_str = os.environ.get("AGY_AUDIT_LOG_DIR", "").strip()
    if not root_str or not log_dir_str:
        raise RuntimeError("AGY_AUDIT_ACTIVE=1 requires AGY_ALLOWED_WRITE_ROOT and AGY_AUDIT_LOG_DIR")
    allowed_root = Path(root_str).resolve()
    use_stderr_log = (log_dir_str == "STDERR")
    log_dir = None if use_stderr_log else Path(log_dir_str).resolve()
    debug_marker = os.environ.get("AGY_DEBUG_MARKER", "NON_PRODUCTION_DEBUG")

    forbidden_attempts: List[str] = []
    write_escapes: List[str] = []
    existing_dir_mkdir_probes: List[str] = []
    write_paths: List[str] = []
    non_debug_writes: List[str] = []
    spawned_cmds: List[Any] = []
    log_dir_resolved = log_dir

    def _record_write_path(p_str: str) -> None:
        if p_str in ("/dev/null",):
            return
        rp = Path(p_str).resolve()
        if not rp.is_relative_to(allowed_root):
            write_escapes.append(str(rp))
            raise PermissionError(f"AGY_AUDIT_GUARD: Write outside allowed root blocked: {rp}")
        write_paths.append(str(rp))
        if (log_dir_resolved is None or not rp.is_relative_to(log_dir_resolved)) and debug_marker not in rp.name:
            non_debug_writes.append(str(rp))

    def _check_forbidden(p_str: str) -> None:
        if _FORBIDDEN_RE.search(p_str):
            forbidden_attempts.append(p_str)
            raise PermissionError(f"AGY_AUDIT_GUARD: Forbidden sealed/banned path blocked: {p_str}")

    def _as_path_str(val: Any) -> str:
        if isinstance(val, (str, bytes, os.PathLike)):
            return os.fsdecode(val)
        return ""

    def audit_hook(event: str, args: tuple) -> None:
        if event == "open":
            p = _as_path_str(args[0]) if len(args) > 0 else ""
            if not p:
                return
            _check_forbidden(p)
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else ""
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            is_write = bool(flags & (os.O_WRONLY | os.O_CREAT | os.O_RDWR | os.O_TRUNC | os.O_APPEND)) or any(
                c in mode for c in ("w", "a", "x", "+")
            )
            if is_write:
                _record_write_path(p)
        elif event in ("os.mkdir", "os.makedirs"):
            p = _as_path_str(args[0]) if len(args) > 0 else ""
            if p:
                _check_forbidden(p)
                rp = Path(p).resolve()
                if not rp.is_relative_to(allowed_root):
                    if rp.is_dir():
                        existing_dir_mkdir_probes.append(str(rp))
                    else:
                        write_escapes.append(str(rp))
                        raise PermissionError(f"AGY_AUDIT_GUARD: Mkdir outside allowed root blocked: {rp}")
        elif event in ("os.rename", "os.replace", "os.symlink", "os.link"):
            for idx in (0, 1):
                if len(args) > idx:
                    p = _as_path_str(args[idx])
                    if p:
                        _check_forbidden(p)
            if len(args) > 1:
                dst = _as_path_str(args[1])
                if dst:
                    _record_write_path(dst)
        elif event == "subprocess.Popen":
            if len(args) > 0:
                spawned_cmds.append(str(args[0])[:300])

    sys.addaudithook(audit_hook)

    def _flush() -> None:
        rec: Dict[str, Any] = {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "argv": list(sys.argv),
            "python_optimize_O": not __debug__,
            "allowed_write_root": str(allowed_root),
            "forbidden_read_attempts": forbidden_attempts,
            "write_escape_attempts": write_escapes,
            "existing_dir_mkdir_probes": sorted(set(existing_dir_mkdir_probes)),
            "n_writes_within_allowed_root": len(write_paths),
            "unique_write_dirs": sorted({str(Path(x).parent) for x in write_paths})[:50],
            "non_debug_writes": sorted(set(non_debug_writes))[:100],
            "spawned_subprocess_count": len(spawned_cmds),
            "spawned_subprocesses": spawned_cmds[:50],
        }
        if use_stderr_log or log_dir is None:
            sys.stderr.write("AGY_AUDIT_STDERR_JSON:" + json.dumps(rec, sort_keys=True) + "\n")
            sys.stderr.flush()
            return
        log_dir.mkdir(parents=True, exist_ok=True)
        out = log_dir / f"proc_pid{os.getpid()}_ppid{os.getppid()}.json"
        tmp = log_dir / f".{out.name}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, out)

    atexit.register(_flush)


_install()
