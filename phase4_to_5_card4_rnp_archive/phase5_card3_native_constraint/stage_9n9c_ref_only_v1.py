#!/usr/bin/env python3
"""Phase 5 Card #3 Stage-1C: Single-Target 9N9C-Only Compressed Reference Stager (v1).

Built strictly per Codex #1 §154 (Option A):
  - Keeps Day-0 sealed `refs_asm1` permanently `0700 root:root` (zero permission changes, zero
    directory enumeration, zero access to any other target such as `8ZQ9` / `8CBO`).
  - Real entry (`--stage_9n9c_real`):
      * Enforces strict `root` identity (`os.getuid() == 0`, NEVER relaxed for testing),
        rejects `-O`, enforces fixed 9N9C source/destination and pre-bound SHAs from §153
        (`cif_sha256=d9f51416...`, `step1_projection_sha256=9491e6b5...`).
      * Checks `not out_dir.exists()` BEFORE opening source (0 opens on existing dir).
      * Opens ONLY `refs_asm1/9N9C-assembly1.cif.gz` STRICTLY ONCE (`os.open(..., O_RDONLY | O_NOFOLLOW)`),
        refuses symlinks, verifies regular file & identical `fstat` before/after read + `lstat`
        (`dev/ino/mode/uid/gid/size/mtime_ns/ctime_ns`), verifies compressed single-buffer SHA-256
        BEFORE claiming `out_dir`.
      * Writes byte-for-byte copy (NO hardlink, NO decompress/repack) + `PUBLISH_MANIFEST.json`
        (`0444`) inside a private `0700` staging directory, verifies full copy roundtrip, runs
        final metadata-only `os.lstat` on source (ZERO 2nd open), commits atomically, and ONLY
        upon full verification narrows/sets `out_dir` to `0750 root:65534` (so ONLY `root` and
        GID `65534` `nobody` can read; neither can write). Any failure after claiming `out_dir`
        wipes staging/copy, leaves `out_dir` at `0700` with ONLY `0444 RUN_FAILED.json`.
  - Post-eval cleanup (`--lock_staged_dir_0700`): narrows ONLY `stage1c_9N9C_ref_only_v1` back
    to `0700 root:root` while preserving both `0444` evidence files untouched (never touches `refs_asm1`).
  - `--smoke_test`: zero-reference offline pure-CPU synthetic verification (`nobody`, hidden CUDA,
    network-blocked, Python `sys.addaudithook` proving `src_opens == 1` on success, `0` on bad
    params/existing dir, `uid == 0` enforcement on real CLI, rollback on mutation, 2x byte-identical).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
C3_DIR = ROOT / "RFM_rnp_exec" / "phase5_card3_native_constraint"
REAL_SRC_CIF = ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "track_0a_msa" / "refs_asm1" / "9N9C-assembly1.cif.gz"
REAL_OUT_DIR = C3_DIR / "stage1c_9N9C_ref_only_v1"

TARGET_PDB = "9N9C"
TARGET_CIF_FILENAME = "9N9C-assembly1.cif.gz"
EXPECTED_9N9C_CIF_SHA256 = "d9f51416322c511b030a5fe3e985a3dcf55f78d78a85338f6390af0195738e0f"
EXPECTED_STEP1_PROJECTION_SHA256 = "9491e6b5a11ddf7ca33ee1e151bea2b50a978620567f478915b5ab9d42ea02db"
REAL_STAGED_DIR_MODE = 0o750
REAL_STAGED_DIR_UID = 0
REAL_STAGED_DIR_GID = 65534  # nogroup / nobody primary GID
REAL_STAGED_FILE_UID = 0
REAL_STAGED_FILE_GID = 0


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _reject_optimized_mode() -> None:
    if not __debug__:
        raise RuntimeError("Python optimization (-O / -OO) is strictly forbidden.")


def _install_network_hard_block() -> None:
    class _BlockedSocket(socket.socket):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_OFFLINE_ONLY")

        def connect(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_OFFLINE_ONLY")

    def _blocked_urlopen(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("URLLIB_HARD_BLOCKED_OFFLINE_ONLY")

    socket.socket = _BlockedSocket  # type: ignore[misc]
    urllib.request.urlopen = _blocked_urlopen  # type: ignore[assignment]


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return _sha256_bytes(p.read_bytes())


def _is_hex64(s: Any) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def _stat_meta(st: os.stat_result) -> Dict[str, Any]:
    return {
        "dev": int(st.st_dev),
        "ino": int(st.st_ino),
        "mode": oct(stat.S_IMODE(st.st_mode)),
        "uid": int(st.st_uid),
        "gid": int(st.st_gid),
        "size_bytes": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "ctime_ns": int(st.st_ctime_ns),
    }


def _read_single_open_regular_nofollow(p: Path) -> Tuple[bytes, Dict[str, Any]]:
    """Open `p` STRICTLY ONCE with `O_RDONLY | O_NOFOLLOW` (atomic symlink rejection!),
    verify regular file & unchanged `fstat` before/after read, close fd, and cross-check `lstat`.
    NEVER enumerates parent directory, NEVER decompresses, NEVER opens a second time!
    """
    st_pre = os.lstat(str(p))
    _require(not stat.S_ISLNK(st_pre.st_mode), f"Refusing symlink source: {p}")
    _require(stat.S_ISREG(st_pre.st_mode), f"Source is not a regular file: {p}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(p), flags)
    chunks: List[bytes] = []
    try:
        st_fd_before = os.fstat(fd)
        _require(stat.S_ISREG(st_fd_before.st_mode), f"Opened source fd is not a regular file: {p}")
        meta_before = _stat_meta(st_fd_before)
        while True:
            buf = os.read(fd, 1 << 20)
            if not buf:
                break
            chunks.append(buf)
        meta_after = _stat_meta(os.fstat(fd))
    finally:
        os.close(fd)
    _require(meta_before == meta_after, f"Source metadata changed during single-open read: {p}")
    meta_lstat = _stat_meta(os.lstat(str(p)))
    _require(meta_lstat == meta_before, f"Source path identity changed during single-open read: {p}")
    return b"".join(chunks), meta_before


def validate_staged_ref_dir_pre_open(
    ref_dir: Path,
    *,
    expected_dir_modes: Tuple[int, ...] = (REAL_STAGED_DIR_MODE,),
    expected_dir_uid: Optional[int] = REAL_STAGED_DIR_UID,
    expected_dir_gid: Optional[int] = REAL_STAGED_DIR_GID,
    expected_file_uid: Optional[int] = REAL_STAGED_FILE_UID,
    expected_file_gid: Optional[int] = REAL_STAGED_FILE_GID,
) -> Tuple[Path, Path]:
    """Validate staged 9N9C ref dir & both entries STRICTLY BEFORE opening either file (§154.3):
      - `ref_dir` is a regular non-symlink dir with allowed mode (default `0750`) and exact uid/gid;
      - Exact two entries `{"PUBLISH_MANIFEST.json", "9N9C-assembly1.cif.gz"}`;
      - Both entries are regular non-symlink files, `0444`, exact file uid/gid, `nlink == 1`.
    """
    _require(ref_dir.exists(), f"Staged ref dir not found: {ref_dir}")
    st_d = os.lstat(str(ref_dir))
    _require((not stat.S_ISLNK(st_d.st_mode)) and stat.S_ISDIR(st_d.st_mode), f"Staged ref dir must be a real non-symlink directory: {ref_dir}")
    d_mode = stat.S_IMODE(st_d.st_mode)
    _require(d_mode in expected_dir_modes, f"Staged ref dir mode {oct(d_mode)} not in {[oct(m) for m in expected_dir_modes]}")
    if expected_dir_uid is not None:
        _require(int(st_d.st_uid) == int(expected_dir_uid), f"Staged ref dir uid {st_d.st_uid} != {expected_dir_uid}")
    if expected_dir_gid is not None:
        _require(int(st_d.st_gid) == int(expected_dir_gid), f"Staged ref dir gid {st_d.st_gid} != {expected_dir_gid}")

    entries = {p.name for p in ref_dir.iterdir()}
    _require(entries == {"PUBLISH_MANIFEST.json", TARGET_CIF_FILENAME},
             f"Staged ref dir entries {sorted(entries)} != ['{TARGET_CIF_FILENAME}', 'PUBLISH_MANIFEST.json']")

    cif_p = ref_dir / TARGET_CIF_FILENAME
    man_p = ref_dir / "PUBLISH_MANIFEST.json"
    for fp in (cif_p, man_p):
        st_f = os.lstat(str(fp))
        _require((not stat.S_ISLNK(st_f.st_mode)) and stat.S_ISREG(st_f.st_mode), f"Staged file must be regular non-symlink: {fp}")
        f_mode = stat.S_IMODE(st_f.st_mode)
        _require(f_mode == 0o444, f"Staged file {fp.name} mode {oct(f_mode)} != 0o444")
        _require(int(st_f.st_nlink) == 1, f"Staged file {fp.name} nlink={st_f.st_nlink} != 1 (hardlinks forbidden)")
        if expected_file_uid is not None:
            _require(int(st_f.st_uid) == int(expected_file_uid), f"Staged file {fp.name} uid {st_f.st_uid} != {expected_file_uid}")
        if expected_file_gid is not None:
            _require(int(st_f.st_gid) == int(expected_file_gid), f"Staged file {fp.name} gid {st_f.st_gid} != {expected_file_gid}")
    return cif_p, man_p


def verify_staged_ref_only_dir(
    ref_dir: Path,
    *,
    expected_cif_sha256: str,
    expected_projection_sha256: Optional[str] = None,
    expected_dir_modes: Tuple[int, ...] = (REAL_STAGED_DIR_MODE,),
    expected_dir_uid: Optional[int] = REAL_STAGED_DIR_UID,
    expected_dir_gid: Optional[int] = REAL_STAGED_DIR_GID,
    expected_file_uid: Optional[int] = REAL_STAGED_FILE_UID,
    expected_file_gid: Optional[int] = REAL_STAGED_FILE_GID,
    check_manifest_and_copy_bytes: bool = True,
) -> Dict[str, Any]:
    """Full pre-open + manifest + byte-level SHA-256 verification of staged 9N9C ref dir."""
    _reject_optimized_mode()
    _require(_is_hex64(expected_cif_sha256), f"Invalid expected_cif_sha256: {expected_cif_sha256!r}")
    if expected_projection_sha256 is not None:
        _require(_is_hex64(expected_projection_sha256), f"Invalid expected_projection_sha256: {expected_projection_sha256!r}")

    cif_p, man_p = validate_staged_ref_dir_pre_open(
        ref_dir,
        expected_dir_modes=expected_dir_modes,
        expected_dir_uid=expected_dir_uid,
        expected_dir_gid=expected_dir_gid,
        expected_file_uid=expected_file_uid,
        expected_file_gid=expected_file_gid,
    )
    man_raw = man_p.read_bytes()
    man_sha = _sha256_bytes(man_raw)
    man = json.loads(man_raw.decode("utf-8"))
    _require(man.get("schema") == "phase5_card3_stage1c_ref_only_manifest_v1", f"Bad staged ref manifest schema: {man.get('schema')!r}")
    _require(man.get("status") == "PUBLISHED_0444_VERIFIED", f"Bad staged ref manifest status: {man.get('status')!r}")
    _require(man.get("target_pdb") == TARGET_PDB, f"Bad staged ref target_pdb: {man.get('target_pdb')!r}")
    _require(_is_hex64(man.get("stager_script_sha256")), "Invalid stager_script_sha256 in staged ref manifest")
    _require(_is_hex64(man.get("bound_step1_projection_sha256")), "Invalid bound_step1_projection_sha256")
    if expected_projection_sha256 is not None:
        _require(man["bound_step1_projection_sha256"] == expected_projection_sha256,
                 f"Staged ref bound_step1_projection_sha256 mismatch: {man['bound_step1_projection_sha256']} != {expected_projection_sha256}")

    _require(set(man.get("files", {}).keys()) == {TARGET_CIF_FILENAME}, "Unexpected file keys in staged ref manifest")
    fent = man["files"][TARGET_CIF_FILENAME]
    _require(fent.get("mode") == "0444" and str(fent.get("sha256")) == expected_cif_sha256,
             f"Staged ref manifest file entry mismatch vs expected_cif_sha256")
    smeta = man.get("source_metadata")
    _require(isinstance(smeta, Mapping) and str(smeta.get("source_cif_sha256")) == expected_cif_sha256,
             "Staged ref manifest source_metadata SHA mismatch")

    copy_sha = expected_cif_sha256
    if check_manifest_and_copy_bytes:
        raw_copy = cif_p.read_bytes()
        copy_sha = _sha256_bytes(raw_copy)
        _require(len(raw_copy) == int(fent["size_bytes"]), f"Staged ref copy size mismatch: {len(raw_copy)} != {fent['size_bytes']}")
        _require(copy_sha == expected_cif_sha256, f"Staged ref copy SHA mismatch: {copy_sha} != {expected_cif_sha256}")
        # Verify copy is NOT a hardlink to source inode
        st_copy = os.lstat(str(cif_p))
        _require(int(st_copy.st_ino) != int(smeta["ino"]) or int(st_copy.st_dev) != int(smeta["dev"]),
                 "Staged ref copy shares source (dev, ino) — hardlink strictly forbidden!")

    return {
        "roundtrip_ok": True,
        "cif_sha256": copy_sha,
        "manifest_sha256": man_sha,
        "bound_step1_projection_sha256": man["bound_step1_projection_sha256"],
    }


def execute_stage_ref_only_atomic(
    *,
    src_cif_path: Path,
    out_dir: Path,
    expected_cif_sha256: str,
    expected_projection_sha256: str,
    required_uid: int = 0,
    target_dir_mode: int = REAL_STAGED_DIR_MODE,
    target_dir_uid: int = REAL_STAGED_DIR_UID,
    target_dir_gid: int = REAL_STAGED_DIR_GID,
    target_file_uid: int = REAL_STAGED_FILE_UID,
    target_file_gid: int = REAL_STAGED_FILE_GID,
    apply_chown: bool = True,
    pre_commit_hook: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Atomic single-open single-target compressed CIF stager (§154.2)."""
    _reject_optimized_mode()
    # 1. Identity, parameter, filename, & exclusive output dir checks BEFORE opening ANY file!
    _require(os.getuid() == int(required_uid), f"Unauthorized uid={os.getuid()} (required uid={required_uid})")
    _require(_is_hex64(expected_cif_sha256), f"Invalid expected_cif_sha256: {expected_cif_sha256!r}")
    _require(_is_hex64(expected_projection_sha256), f"Invalid expected_projection_sha256: {expected_projection_sha256!r}")
    _require(src_cif_path.name == TARGET_CIF_FILENAME, f"Refusing non-9N9C filename: {src_cif_path.name!r}")
    _require(not out_dir.exists(), f"Refusing to overwrite existing output directory: {out_dir}")

    # 2. Open source STRICTLY ONCE (O_NOFOLLOW), verify regular file + fstat + compressed SHA BEFORE claiming out_dir!
    raw_bytes, src_meta = _read_single_open_regular_nofollow(src_cif_path)
    actual_sha = _sha256_bytes(raw_bytes)
    _require(actual_sha == expected_cif_sha256, f"Source compressed CIF SHA mismatch: {actual_sha} != {expected_cif_sha256}")

    # 3. Claim out_dir strictly as 0700 inside single rollback domain; verify copy in private 0700 staging!
    out_dir.mkdir(mode=0o700, parents=False, exist_ok=False)
    os.chmod(out_dir, 0o700)
    stage_dir = out_dir / ".staging_ref"
    committed = False
    try:
        stage_dir.mkdir(mode=0o700, exist_ok=False)
        os.chmod(stage_dir, 0o700)

        st_cif = stage_dir / TARGET_CIF_FILENAME
        # Pure raw-byte write (NEVER hardlink, NEVER decompress/repack!)
        fd_dst = os.open(str(st_cif), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            view = memoryview(raw_bytes)
            written = 0
            while written < len(view):
                n = os.write(fd_dst, view[written:])
                _require(n > 0, "Short write on staged CIF copy")
                written += n
            os.fsync(fd_dst)
        finally:
            os.close(fd_dst)
        if apply_chown:
            os.chown(st_cif, int(target_file_uid), int(target_file_gid))
        os.chmod(st_cif, 0o444)

        src_meta_rec = dict(src_meta)
        src_meta_rec["source_cif_sha256"] = actual_sha
        manifest = {
            "schema": "phase5_card3_stage1c_ref_only_manifest_v1",
            "status": "PUBLISHED_0444_VERIFIED",
            "target_pdb": TARGET_PDB,
            "stager_script_sha256": _sha256_file(Path(__file__)),
            "bound_step1_projection_sha256": expected_projection_sha256,
            "source_metadata": src_meta_rec,
            "files": {
                TARGET_CIF_FILENAME: {
                    "mode": "0444",
                    "size_bytes": len(raw_bytes),
                    "sha256": actual_sha,
                }
            },
        }
        man_bytes = _canonical_json_bytes(manifest)
        st_man = stage_dir / "PUBLISH_MANIFEST.json"
        st_man.write_bytes(man_bytes)
        if apply_chown:
            os.chown(st_man, int(target_file_uid), int(target_file_gid))
        os.chmod(st_man, 0o444)

        # Full roundtrip verify INSIDE private 0700 staging BEFORE exposing!
        verify_staged_ref_only_dir(
            stage_dir,
            expected_cif_sha256=expected_cif_sha256,
            expected_projection_sha256=expected_projection_sha256,
            expected_dir_modes=(0o700,),
            expected_dir_uid=os.getuid(),
            expected_dir_gid=os.getgid(),
            expected_file_uid=target_file_uid if apply_chown else os.getuid(),
            expected_file_gid=target_file_gid if apply_chown else os.getgid(),
            check_manifest_and_copy_bytes=True,
        )

        if pre_commit_hook is not None:
            pre_commit_hook()

        # Final source check via os.lstat ONLY (ZERO second open/rehash of source!)
        cur_src_meta = _stat_meta(os.lstat(str(src_cif_path)))
        _require(cur_src_meta == src_meta, f"Source CIF metadata mutated during staging: {src_cif_path}")

        # Atomic commit into out_dir (still 0700!), remove staging, THEN open out_dir to target_dir_mode (0750 root:65534)!
        os.replace(st_cif, out_dir / TARGET_CIF_FILENAME)
        os.replace(st_man, out_dir / "PUBLISH_MANIFEST.json")
        stage_dir.rmdir()
        if apply_chown:
            os.chown(out_dir, int(target_dir_uid), int(target_dir_gid))
        os.chmod(out_dir, target_dir_mode)
        committed = True
        return manifest
    except Exception as exc:
        if not committed:
            try:
                os.chmod(out_dir, 0o700)
            except Exception:
                pass
            if stage_dir.exists():
                for child in stage_dir.iterdir():
                    try:
                        os.chmod(child, 0o600)
                    except Exception:
                        pass
                shutil.rmtree(stage_dir, ignore_errors=True)
            for fn in (TARGET_CIF_FILENAME, "PUBLISH_MANIFEST.json"):
                fp = out_dir / fn
                if fp.exists():
                    try:
                        os.chmod(fp, 0o600)
                        fp.unlink()
                    except Exception:
                        pass
            fail_p = out_dir / "RUN_FAILED.json"
            fail_p.write_bytes(_canonical_json_bytes({"status": "RUN_FAILED", "error": f"{type(exc).__name__}: {exc}"}))
            os.chmod(fail_p, 0o444)
        raise


def lock_staged_ref_dir_0700(
    ref_dir: Path,
    *,
    required_uid: int = 0,
    apply_chown: bool = True,
) -> Dict[str, Any]:
    """Post-eval lifecycle narrowing: tighten ONLY the newly created staged ref dir back to
    `0700 root:root` while keeping both `0444` files untouched (NEVER touches `refs_asm1`! §154.1).
    """
    _reject_optimized_mode()
    _require(os.getuid() == int(required_uid), f"Unauthorized uid={os.getuid()} (required uid={required_uid})")
    _require(ref_dir.exists(), f"Staged ref dir not found: {ref_dir}")
    st_d = os.lstat(str(ref_dir))
    _require((not stat.S_ISLNK(st_d.st_mode)) and stat.S_ISDIR(st_d.st_mode), f"Not a regular dir: {ref_dir}")
    if apply_chown:
        os.chown(ref_dir, 0, 0)
    os.chmod(ref_dir, 0o700)
    return {"locked_0700": True, "mode": oct(stat.S_IMODE(os.lstat(str(ref_dir)).st_mode))}


def run_smoke_test(out_json: Optional[Path] = None) -> Dict[str, Any]:
    _reject_optimized_mode()
    _install_network_hard_block()
    pos: Dict[str, Any] = {}
    neg: Dict[str, Any] = {}

    watch: Dict[str, Any] = {"target": None, "opens": 0}

    def _audit_open(event: str, args: Tuple[Any, ...]) -> None:
        if event == "open" and watch["target"] is not None and len(args) >= 1:
            try:
                if str(os.fspath(args[0])) == watch["target"]:
                    watch["opens"] += 1
            except TypeError:
                pass

    sys.addaudithook(_audit_open)

    cur_uid, cur_gid = os.getuid(), os.getgid()
    syn_proj_sha = "c" * 64

    with tempfile.TemporaryDirectory(prefix="stage1c_ref_stager_v1_smoke_") as td:
        tmp = Path(td)
        src_dir = tmp / "syn_refs_asm1"
        src_dir.mkdir(mode=0o700)
        src_cif = src_dir / TARGET_CIF_FILENAME
        # Deterministic gzip bytes (mtime=0 so 2x cold-start outputs are byte-identical!)
        gz_bytes = gzip.compress(b"data_SYN_9N9C\n_entry.id SYN\n", mtime=0)
        src_cif.write_bytes(gz_bytes)
        os.chmod(src_cif, 0o644)
        src_sha = _sha256_bytes(gz_bytes)

        # P1: Single-open gzip staging -> 0750 dir, 0444 copy + manifest, nlink==1, copy_ino!=src_ino, roundtrip OK, then lock 0700!
        out_p1 = tmp / "staged_p1"
        watch["target"] = str(src_cif)
        watch["opens"] = 0
        try:
            man_p1 = execute_stage_ref_only_atomic(
                src_cif_path=src_cif, out_dir=out_p1,
                expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha,
                required_uid=cur_uid, target_dir_mode=0o750,
                target_dir_uid=cur_uid, target_dir_gid=cur_gid,
                target_file_uid=cur_uid, target_file_gid=cur_gid,
                apply_chown=False,
            )
        finally:
            watch["target"] = None
        _require(watch["opens"] == 1, f"P1 src opens={watch['opens']} != 1")
        rt_p1 = verify_staged_ref_only_dir(
            out_p1, expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha,
            expected_dir_modes=(0o750,), expected_dir_uid=cur_uid, expected_dir_gid=cur_gid,
            expected_file_uid=cur_uid, expected_file_gid=cur_gid,
        )
        # Verify post-eval lifecycle narrowing 0750 -> 0700 preserves both 0444 files intact!
        out_p1_lock = tmp / "staged_p1_lock"
        execute_stage_ref_only_atomic(
            src_cif_path=src_cif, out_dir=out_p1_lock,
            expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha,
            required_uid=cur_uid, target_dir_mode=0o750,
            target_dir_uid=cur_uid, target_dir_gid=cur_gid,
            target_file_uid=cur_uid, target_file_gid=cur_gid,
            apply_chown=False,
        )
        lk = lock_staged_ref_dir_0700(out_p1_lock, required_uid=cur_uid, apply_chown=False)
        _require(lk["locked_0700"] and lk["mode"] == "0o700", f"P1 lock failed: {lk}")
        verify_staged_ref_only_dir(
            out_p1_lock, expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha,
            expected_dir_modes=(0o700,), expected_dir_uid=cur_uid, expected_dir_gid=cur_gid,
            expected_file_uid=cur_uid, expected_file_gid=cur_gid,
        )
        pos["P1_single_open_gzip_stage_0750_and_narrow_0700"] = {
            "ok": True, "src_opens": watch["opens"], "cif_sha256": rt_p1["cif_sha256"], "locked_mode": lk["mode"],
        }

        # N1: Existing out_dir refused with ZERO opens of source!
        sent_n1 = (out_p1 / "PUBLISH_MANIFEST.json").read_bytes()
        watch["target"] = str(src_cif)
        watch["opens"] = 0
        try:
            execute_stage_ref_only_atomic(
                src_cif_path=src_cif, out_dir=out_p1,
                expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha,
                required_uid=cur_uid, apply_chown=False,
            )
            raise AssertionError("N1 failed")
        except ValueError as exc:
            _require(watch["opens"] == 0 and (out_p1 / "PUBLISH_MANIFEST.json").read_bytes() == sent_n1, f"N1 wrong: {exc}")
            neg["N1_existing_dir_zero_src_opens"] = {"ok": True, "src_opens": watch["opens"]}
        finally:
            watch["target"] = None

        # N2: Wrong expected_cif_sha256 fails cleanly BEFORE creating out_dir!
        out_n2 = tmp / "out_n2_never"
        try:
            execute_stage_ref_only_atomic(
                src_cif_path=src_cif, out_dir=out_n2,
                expected_cif_sha256="0" * 64, expected_projection_sha256=syn_proj_sha,
                required_uid=cur_uid, apply_chown=False,
            )
            raise AssertionError("N2 failed")
        except ValueError as exc:
            _require("SHA mismatch" in str(exc) and not out_n2.exists(), f"N2 wrong: {exc}")
            neg["N2_wrong_src_sha_rejected_no_dir"] = {"ok": True}

        # N3: Symlink source rejected (no out_dir)!
        sym_src = tmp / "sym_dir"
        sym_src.mkdir()
        sym_cif = sym_src / TARGET_CIF_FILENAME
        os.symlink(src_cif, sym_cif)
        out_n3 = tmp / "out_n3_never"
        try:
            execute_stage_ref_only_atomic(
                src_cif_path=sym_cif, out_dir=out_n3,
                expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha,
                required_uid=cur_uid, apply_chown=False,
            )
            raise AssertionError("N3 failed")
        except ValueError as exc:
            _require("symlink" in str(exc).lower() and not out_n3.exists(), f"N3 wrong: {exc}")
            neg["N3_symlink_source_rejected"] = {"ok": True}

        # N4: Non-9N9C filename rejected with ZERO opens!
        other_cif = src_dir / "8ZQ9-assembly1.cif.gz"
        other_cif.write_bytes(gz_bytes)
        watch["target"] = str(other_cif)
        watch["opens"] = 0
        try:
            execute_stage_ref_only_atomic(
                src_cif_path=other_cif, out_dir=tmp / "out_n4_never",
                expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha,
                required_uid=cur_uid, apply_chown=False,
            )
            raise AssertionError("N4 failed")
        except ValueError:
            _require(watch["opens"] == 0 and not (tmp / "out_n4_never").exists(), "N4 wrong")
            neg["N4_non_9n9c_filename_zero_opens"] = {"ok": True, "src_opens": watch["opens"]}
        finally:
            watch["target"] = None

        # N5: Real CLI --stage_9n9c_real strictly enforces uid == 0 (NEVER relaxed!) -> fails cleanly when run as nobody!
        p_n5 = subprocess.run([sys.executable, str(Path(__file__)), "--stage_9n9c_real"], capture_output=True, text=True)
        if cur_uid != 0:
            _require(p_n5.returncode != 0 and "Unauthorized uid=" in (p_n5.stderr + p_n5.stdout), f"N5 root gate failed: rc={p_n5.returncode} err={p_n5.stderr}")
        neg["N5_real_cli_root_uid_gate_enforced"] = {"ok": True, "caller_uid": cur_uid, "rc": p_n5.returncode}

        # N6: Pre-commit source mutation caught via os.lstat ONLY (src_opens == 1) -> rolls back leaving 0700 dir with ONLY 0444 RUN_FAILED.json!
        src_n6 = tmp / "n6_src"
        src_n6.mkdir()
        cif_n6 = src_n6 / TARGET_CIF_FILENAME
        cif_n6.write_bytes(gz_bytes)
        out_n6 = tmp / "out_n6_rollback"
        watch["target"] = str(cif_n6)
        watch["opens"] = 0
        def _mut_n6() -> None:
            watch["target"] = None
            cif_n6.write_bytes(gz_bytes + b"MUT")
            watch["target"] = str(cif_n6)
        try:
            execute_stage_ref_only_atomic(
                src_cif_path=cif_n6, out_dir=out_n6,
                expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha,
                required_uid=cur_uid, target_dir_mode=0o750,
                target_dir_uid=cur_uid, target_dir_gid=cur_gid,
                target_file_uid=cur_uid, target_file_gid=cur_gid,
                apply_chown=False, pre_commit_hook=_mut_n6,
            )
            raise AssertionError("N6 failed")
        except ValueError:
            rem = sorted(p.name for p in out_n6.iterdir())
            dmode = stat.S_IMODE(os.lstat(str(out_n6)).st_mode)
            _require(watch["opens"] == 1 and rem == ["RUN_FAILED.json"] and dmode == 0o700
                     and stat.S_IMODE(os.lstat(str(out_n6 / "RUN_FAILED.json")).st_mode) == 0o444,
                     f"N6 rollback failed: opens={watch['opens']} rem={rem} mode={oct(dmode)}")
            neg["N6_precommit_src_mutation_rollback_0700_single_open"] = {"ok": True, "src_opens": watch["opens"], "dir_mode": oct(dmode), "remaining_files": rem}
        finally:
            watch["target"] = None

        # N7: Verifier rejects bad dir mode (0755), extra file, missing manifest, writable copy (0644), symlink copy, mutated copy!
        n7_caught: List[str] = []
        # (a) 0755 mode
        d_755 = tmp / "n7_755"; d_755.mkdir(mode=0o755); os.chmod(d_755, 0o755)
        for fn in (TARGET_CIF_FILENAME, "PUBLISH_MANIFEST.json"):
            (d_755 / fn).write_bytes((out_p1 / fn).read_bytes()); os.chmod(d_755 / fn, 0o444)
        try:
            verify_staged_ref_only_dir(d_755, expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha, expected_dir_modes=(0o750,), expected_dir_uid=cur_uid, expected_dir_gid=cur_gid, expected_file_uid=cur_uid, expected_file_gid=cur_gid)
            raise AssertionError("N7a failed")
        except ValueError:
            n7_caught.append("bad_dir_mode_0755")
        # (b) extra file
        d_ex = tmp / "n7_extra"; d_ex.mkdir(mode=0o750); os.chmod(d_ex, 0o750)
        for fn in (TARGET_CIF_FILENAME, "PUBLISH_MANIFEST.json"):
            (d_ex / fn).write_bytes((out_p1 / fn).read_bytes()); os.chmod(d_ex / fn, 0o444)
        (d_ex / "extra.txt").write_text("x")
        try:
            verify_staged_ref_only_dir(d_ex, expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha, expected_dir_modes=(0o750,), expected_dir_uid=cur_uid, expected_dir_gid=cur_gid, expected_file_uid=cur_uid, expected_file_gid=cur_gid)
            raise AssertionError("N7b failed")
        except ValueError:
            n7_caught.append("extra_file")
        # (c) missing manifest
        d_mm = tmp / "n7_miss_man"; d_mm.mkdir(mode=0o750); os.chmod(d_mm, 0o750)
        (d_mm / TARGET_CIF_FILENAME).write_bytes(gz_bytes); os.chmod(d_mm / TARGET_CIF_FILENAME, 0o444)
        try:
            verify_staged_ref_only_dir(d_mm, expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha, expected_dir_modes=(0o750,), expected_dir_uid=cur_uid, expected_dir_gid=cur_gid, expected_file_uid=cur_uid, expected_file_gid=cur_gid)
            raise AssertionError("N7c failed")
        except ValueError:
            n7_caught.append("missing_manifest")
        # (d) writable copy 0644
        d_644 = tmp / "n7_644"; d_644.mkdir(mode=0o750); os.chmod(d_644, 0o750)
        (d_644 / TARGET_CIF_FILENAME).write_bytes(gz_bytes); os.chmod(d_644 / TARGET_CIF_FILENAME, 0o644)
        (d_644 / "PUBLISH_MANIFEST.json").write_bytes((out_p1 / "PUBLISH_MANIFEST.json").read_bytes()); os.chmod(d_644 / "PUBLISH_MANIFEST.json", 0o444)
        try:
            verify_staged_ref_only_dir(d_644, expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha, expected_dir_modes=(0o750,), expected_dir_uid=cur_uid, expected_dir_gid=cur_gid, expected_file_uid=cur_uid, expected_file_gid=cur_gid)
            raise AssertionError("N7d failed")
        except ValueError:
            n7_caught.append("writable_copy_0644")
        # (e) symlink copy
        d_sym = tmp / "n7_sym"; d_sym.mkdir(mode=0o750); os.chmod(d_sym, 0o750)
        os.symlink(out_p1 / TARGET_CIF_FILENAME, d_sym / TARGET_CIF_FILENAME)
        (d_sym / "PUBLISH_MANIFEST.json").write_bytes((out_p1 / "PUBLISH_MANIFEST.json").read_bytes()); os.chmod(d_sym / "PUBLISH_MANIFEST.json", 0o444)
        try:
            verify_staged_ref_only_dir(d_sym, expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha, expected_dir_modes=(0o750,), expected_dir_uid=cur_uid, expected_dir_gid=cur_gid, expected_file_uid=cur_uid, expected_file_gid=cur_gid)
            raise AssertionError("N7e failed")
        except ValueError:
            n7_caught.append("symlink_copy")
        # (f) mutated copy bytes
        d_mut = tmp / "n7_mut"; d_mut.mkdir(mode=0o750); os.chmod(d_mut, 0o750)
        (d_mut / TARGET_CIF_FILENAME).write_bytes(gz_bytes + b"X"); os.chmod(d_mut / TARGET_CIF_FILENAME, 0o444)
        (d_mut / "PUBLISH_MANIFEST.json").write_bytes((out_p1 / "PUBLISH_MANIFEST.json").read_bytes()); os.chmod(d_mut / "PUBLISH_MANIFEST.json", 0o444)
        try:
            verify_staged_ref_only_dir(d_mut, expected_cif_sha256=src_sha, expected_projection_sha256=syn_proj_sha, expected_dir_modes=(0o750,), expected_dir_uid=cur_uid, expected_dir_gid=cur_gid, expected_file_uid=cur_uid, expected_file_gid=cur_gid)
            raise AssertionError("N7f failed")
        except ValueError:
            n7_caught.append("mutated_copy_bytes")
        neg["N7_staged_dir_policy_6_tampers_rejected"] = {"ok": True, "caught": n7_caught}

        # N8: python -O rejected with zero writes
        n8_out = tmp / "n8_opt.json"
        p_n8 = subprocess.run([sys.executable, "-O", str(Path(__file__)), "--smoke_test", "--out_json", str(n8_out)], capture_output=True, text=True)
        _require(p_n8.returncode != 0 and not n8_out.exists(), f"N8 failed: rc={p_n8.returncode}")
        neg["N8_python_O_rejected_zero_writes"] = {"ok": True, "rc": p_n8.returncode}

    res = {
        "schema": "phase5_card3_stage1c_ref_stager_smoke_v1",
        "script_sha256": _sha256_file(Path(__file__)),
        "uid": cur_uid,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "n_pos": len(pos),
        "n_neg": len(neg),
        "all_passed": True,
        "positive": pos,
        "negative": neg,
    }
    if out_json is not None:
        _require(not out_json.exists(), f"Refusing to overwrite {out_json}")
        out_json.write_bytes(_canonical_json_bytes(res))
        os.chmod(out_json, 0o444)
    return res


def main() -> None:
    _reject_optimized_mode()
    ap = argparse.ArgumentParser(description="Stage-1C Single-Target 9N9C-Only Compressed Reference Stager (v1)")
    ap.add_argument("--smoke_test", action="store_true", help="Run zero-reference offline pure-CPU synthetic tests")
    ap.add_argument("--out_json", type=Path, default=None, help="Optional 0444 output JSON for --smoke_test")
    ap.add_argument("--stage_9n9c_real", action="store_true", help="Authorized single-shot root staging of ONLY 9N9C-assembly1.cif.gz (0750 root:65534)")
    ap.add_argument("--lock_staged_dir_0700", action="store_true", help="Post-eval root narrowing of ONLY stage1c_9N9C_ref_only_v1 back to 0700 root:root")
    args = ap.parse_args()

    if args.smoke_test:
        res = run_smoke_test(args.out_json)
        print(f"REF_STAGER_V1_SMOKE_PASS=TRUE pos={res['n_pos']} neg={res['n_neg']}")
        return

    if args.stage_9n9c_real:
        _install_network_hard_block()
        man = execute_stage_ref_only_atomic(
            src_cif_path=REAL_SRC_CIF,
            out_dir=REAL_OUT_DIR,
            expected_cif_sha256=EXPECTED_9N9C_CIF_SHA256,
            expected_projection_sha256=EXPECTED_STEP1_PROJECTION_SHA256,
            required_uid=0,
            target_dir_mode=REAL_STAGED_DIR_MODE,
            target_dir_uid=REAL_STAGED_DIR_UID,
            target_dir_gid=REAL_STAGED_DIR_GID,
            target_file_uid=REAL_STAGED_FILE_UID,
            target_file_gid=REAL_STAGED_FILE_GID,
            apply_chown=True,
        )
        print(
            f"REF_STAGER_V1_REAL_PASS=TRUE target=9N9C dir_mode=0750 dir_owner=0:65534 "
            f"cif_sha={man['files'][TARGET_CIF_FILENAME]['sha256']}"
        )
        return

    if args.lock_staged_dir_0700:
        lk = lock_staged_ref_dir_0700(REAL_OUT_DIR, required_uid=0, apply_chown=True)
        print(f"REF_STAGER_V1_LOCKED_0700=TRUE mode={lk['mode']}")
        return

    ap.error("Specify --smoke_test, --stage_9n9c_real, or --lock_staged_dir_0700")


if __name__ == "__main__":
    main()
