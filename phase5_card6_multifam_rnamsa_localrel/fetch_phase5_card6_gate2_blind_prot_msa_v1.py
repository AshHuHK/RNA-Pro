#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 2 (Step 2B Part 1) — Blind Multi-Entity Protein MSA Fetch via ColabFold API.

Strict Blindness & Proxy Contract:
  - Reads ONLY verified `COMMIT_GATE2_STEP2A_V2.json` -> `card6_gate2_blind_model_view_v2_nobody.json`
    (opaque `T01..T{N:02d}` ONLY; ZERO PDB IDs, ZERO release dates, ZERO cluster IDs, ZERO RNA seqs!).
  - Deduplicates unique canonical protein sequences across ALL protein entities (`1..4` per target)
    into `PSEQ_<sha256[:16]>` and maps each `(opaque_target_id, local_entity_idx)` -> `puid`.
  - Submits ONLY deduplicated raw canonical protein sequences (`>101\n{seq}\n`, `use_templates=False`)
    to `https://api.colabfold.com` (`mode=env`) strictly through Clash proxy `http://127.0.0.1:7890`
    (`NO_PROXY=localhost,127.0.0.1,::1`). Explicitly disclosed as contemporary/unpinned-cutoff DB!
  - Verifies extracted `uniref.a3m` and `bfd.mgnify30.metaeuk30.smag30.a3m` query line 1 equals
    the submitted canonical protein sequence verbatim (after stripping ColabFold `\x00` bytes),
    writes `pairing.a3m` (single query row) and `non_pairing.a3m` (query + deduplicated hits),
    and publishes `card6_gate2_blind_protein_msa_index_v1_nobody.json` atomically.

Modes:
  - `--mock_self_test --out_dir <dir>` (STRICTLY OFFLINE, network hard-blocked!)
  - `--run_live_colabfold --confirm_clash_proxy_only --commit_json <path> --out_dir <dir>`
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

LOCKED_PROXY_URL = "http://127.0.0.1:7890"
COLABFOLD_SERVER_URL = "https://api.colabfold.com"
ALLOWED_AA20 = set("ACDEFGHIKLMNPQRSTVWY")
_RE_ISO_DATE = re.compile(r"\b20[0-9]{2}-[0-9]{2}-[0-9]{2}\b")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_atomic_verified(path: Path, obj: Any) -> str:
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"ERR_OUTPUT_ALREADY_EXISTS_{path.name}")
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    exp = _sha256_bytes(data)
    fd, tmp_s = tempfile.mkstemp(prefix=".tmp_c6pmsa_", dir=str(path.parent))
    tmp_p = Path(tmp_s)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp_p, path)
    finally:
        tmp_p.unlink(missing_ok=True)
    if _sha256_file(path) != exp:
        raise RuntimeError("ERR_ATOMIC_VERIFY_MISMATCH")
    return exp


def validate_clash_proxy_env(env: Dict[str, str]) -> None:
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if env.get(k) != LOCKED_PROXY_URL:
            raise RuntimeError(f"ERR_PROXY_ENV_REQUIRED_{k}")
    allowed_no = {"localhost", "127.0.0.1", "::1"}
    for k in ("NO_PROXY", "no_proxy"):
        v = env.get(k, "")
        toks = {t.strip() for t in v.split(",") if t.strip()}
        if not toks.issubset(allowed_no):
            raise RuntimeError(f"ERR_NO_PROXY_BYPASS_FORBIDDEN_{k}")


def load_verified_blind_mv_from_commit(commit_json: Path) -> Tuple[Dict[str, Any], str, str]:
    """Verifies ALL THREE Step 2A commit artifacts on disk (COMMIT, blind_model_view, and
    reconciliation raw-byte SHA without ever parsing reconciliation JSON — preserving strict
    zero-PDB-ID blindness while enforcing tri-file completeness per Codex #1 §272.3 #1!)."""
    commit_sha = _sha256_file(commit_json)
    commit = json.loads(commit_json.read_text(encoding="utf-8"))
    if commit.get("schema") != "phase5_card6_gate2_step2a_commit_v2":
        raise RuntimeError("ERR_BAD_STEP2A_COMMIT_SCHEMA")
    rec_path = commit_json.parent / commit["reconciliation_file"]
    if (not rec_path.is_file()) or _sha256_file(rec_path) != commit["reconciliation_sha256"]:
        raise RuntimeError("ERR_RECONCILIATION_SHA_MISMATCH_VS_COMMIT")
    mv_path = commit_json.parent / commit["blind_model_view_file"]
    mv_bytes = mv_path.read_bytes()
    mv_sha = _sha256_bytes(mv_bytes)
    if mv_sha != commit["blind_model_view_sha256"]:
        raise RuntimeError("ERR_BLIND_MV_SHA_MISMATCH_VS_COMMIT")
    mv = json.loads(mv_bytes.decode("utf-8"))
    if mv.get("schema") != "phase5_card6_gate2_blind_model_view_v2" or mv.get("contains_source_pdb_ids_or_dates_or_clusters") is not False:
        raise RuntimeError("ERR_BLIND_MV_SCHEMA_INVALID")
    if int(mv.get("n_targets", -1)) != int(commit["N_enrolled"]):
        raise RuntimeError("ERR_BLIND_MV_NTARGETS_MISMATCH_VS_COMMIT")
    return mv, mv_sha, commit_sha


def extract_and_validate_colabfold_tar_gz(tar_gz_bytes: bytes, expected_query_seq: str) -> Tuple[str, str, int, List[str]]:
    """Extracts `uniref.a3m` + `bfd.mgnify30.metaeuk30.smag30.a3m` from ColabFold tar.gz, strips
    trailing null bytes, verifies query line 1 == `expected_query_seq` verbatim, and produces
    canonical `(pairing_a3m, non_pairing_a3m, n_seqs_incl_query, part_names)`."""
    parts: Dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(tar_gz_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            bn = Path(member.name).name
            if bn in ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"):
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                raw_txt = fobj.read().replace(b"\x00", b"").decode("utf-8", errors="strict")
                parts[bn] = raw_txt
    if "uniref.a3m" not in parts:
        raise RuntimeError("ERR_COLABFOLD_MISSING_UNIREF_A3M")

    part_order = [p for p in ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m") if p in parts]
    merged_records: List[Tuple[str, str]] = [(">query", expected_query_seq)]
    seen_seqs = {expected_query_seq}

    for pname in part_order:
        lines = [ln.strip() for ln in parts[pname].splitlines() if ln.strip() and not ln.startswith("#")]
        recs: List[Tuple[str, str]] = []
        cur_h: Optional[str] = None
        cur_s: List[str] = []
        for ln in lines:
            if ln.startswith(">"):
                if cur_h is not None:
                    recs.append((cur_h, "".join(cur_s)))
                cur_h = ln
                cur_s = []
            else:
                cur_s.append(ln)
        if cur_h is not None:
            recs.append((cur_h, "".join(cur_s)))
        if not recs:
            raise RuntimeError(f"ERR_COLABFOLD_EMPTY_PART_{pname}")
        q_seq = recs[0][1]
        if q_seq != expected_query_seq:
            raise RuntimeError(f"ERR_COLABFOLD_QUERY_SEQ_MISMATCH_{pname}")
        for hdr, seq in recs[1:]:
            if not seq:
                continue
            # Validate exact aligned match column count == len(expected_query_seq)
            n_match = sum(1 for ch in seq if ch == "-" or ("A" <= ch <= "Z"))
            if n_match != len(expected_query_seq):
                raise RuntimeError(f"ERR_COLABFOLD_ALIGNED_LEN_MISMATCH_{pname}")
            if seq not in seen_seqs:
                seen_seqs.add(seq)
                merged_records.append((hdr, seq))

    pairing_a3m = f">query\n{expected_query_seq}\n"
    non_pairing_a3m = "".join(f"{h}\n{s}\n" for h, s in merged_records)
    return pairing_a3m, non_pairing_a3m, len(merged_records), sorted(part_order)


def fetch_single_colabfold_msa_via_clash(seq: str, *, poll_interval_s: float = 5.0, max_wait_s: float = 900.0) -> Tuple[str, bytes, float]:
    """Submits ONE raw canonical protein sequence (`>101\n{seq}\n`) to `https://api.colabfold.com`
    (`mode=env`) strictly through Clash proxy `127.0.0.1:7890`."""
    validate_clash_proxy_env(dict(os.environ))
    if not seq or not set(seq).issubset(ALLOWED_AA20):
        raise RuntimeError("ERR_NONCANONICAL_PROT_SEQ_SUBMIT")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": LOCKED_PROXY_URL, "https": LOCKED_PROXY_URL}))
    headers = {"User-Agent": "RFMcoFold-Card6-BlindMSA/1.0"}
    t0 = time.monotonic()

    form = urllib.parse.urlencode({"q": f">101\n{seq}\n", "mode": "env"}).encode("utf-8")
    req = urllib.request.Request(f"{COLABFOLD_SERVER_URL}/ticket/msa", data=form, headers=headers, method="POST")
    with opener.open(req, timeout=60.0) as resp:
        sub_obj = json.loads(resp.read().decode("utf-8"))
    job_id = sub_obj.get("id")
    status = sub_obj.get("status")
    if not job_id or status in ("ERROR", "MAINTENANCE"):
        raise RuntimeError(f"ERR_COLABFOLD_SUBMIT_FAILED_{status}")

    while status not in ("COMPLETE",):
        if (time.monotonic() - t0) > max_wait_s:
            raise RuntimeError(f"ERR_COLABFOLD_POLL_TIMEOUT_{job_id}")
        time.sleep(poll_interval_s)
        preq = urllib.request.Request(f"{COLABFOLD_SERVER_URL}/ticket/{job_id}", headers=headers, method="GET")
        with opener.open(preq, timeout=60.0) as resp:
            pobj = json.loads(resp.read().decode("utf-8"))
        status = pobj.get("status")
        if status in ("ERROR", "MAINTENANCE", "UNKNOWN"):
            raise RuntimeError(f"ERR_COLABFOLD_JOB_FAILED_{status}_{job_id}")

    dreq = urllib.request.Request(f"{COLABFOLD_SERVER_URL}/result/download/{job_id}", headers=headers, method="GET")
    with opener.open(dreq, timeout=180.0) as resp:
        tar_bytes = resp.read()
    elapsed = round(time.monotonic() - t0, 3)
    return str(job_id), tar_bytes, elapsed


def run_mock_self_test(out_dir: Path) -> Dict[str, Any]:
    # Hard-block sockets in mock mode!
    class _BS(socket.socket):
        def __init__(self, *a: Any, **kw: Any) -> None:
            raise RuntimeError("NETWORK_HARD_BLOCKED_IN_PROT_MSA_MOCK")
    socket.socket = _BS  # type: ignore[assignment]

    p1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLI"
    p2 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w:gz") as tf:
        for name, txt in [
            ("uniref.a3m", f"#header\n>101\n{p1}\n>hit1\nMKTAYIAKQRQISFVKSHFSRQLEERLGLV\n\x00"),
            ("bfd.mgnify30.metaeuk30.smag30.a3m", f">101\n{p1}\n>hit1_dup\nMKTAYIAKQRQISFVKSHFSRQLEERLGLV\n>hit2\nMKTAYIAKQRQISFVKSHFSRQLEERLGLL\n\x00"),
        ]:
            raw = txt.encode("utf-8")
            ti = tarfile.TarInfo(name=name); ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
    pair_a3m, unp_a3m, n_seqs, parts = extract_and_validate_colabfold_tar_gz(bio.getvalue(), p1)
    assert n_seqs == 3 and parts == ["bfd.mgnify30.metaeuk30.smag30.a3m", "uniref.a3m"]
    assert pair_a3m == f">query\n{p1}\n"

    # Negative test: mismatched query sequence MUST fail closed!
    mismatch_caught = False
    try:
        extract_and_validate_colabfold_tar_gz(bio.getvalue(), p2)
    except RuntimeError as e:
        mismatch_caught = "QUERY_SEQ_MISMATCH" in str(e)
    assert mismatch_caught is True

    # Negative test: proxy bypass MUST fail closed!
    bypass_caught = False
    try:
        validate_clash_proxy_env({"HTTP_PROXY": LOCKED_PROXY_URL, "HTTPS_PROXY": LOCKED_PROXY_URL, "http_proxy": LOCKED_PROXY_URL, "https_proxy": LOCKED_PROXY_URL, "NO_PROXY": "localhost,api.colabfold.com"})
    except RuntimeError:
        bypass_caught = True
    assert bypass_caught is True

    res = {
        "schema": "phase5_card6_gate2_blind_prot_msa_mock_v1",
        "evaluation_state": "NOT_YET_EXECUTED",
        "n_merged_unique_seqs": n_seqs,
        "parts_verified": parts,
        "query_mismatch_rejected": mismatch_caught,
        "proxy_bypass_rejected": bypass_caught,
        "ALL_CARD6_PROT_MSA_MOCK_PASS": True,
    }
    out_p = out_dir / "card6_gate2_blind_prot_msa_mock_v1_nobody.json"
    sha = _write_json_atomic_verified(out_p, res)
    return {"PASS": True, "out_path": str(out_p), "sha256": sha}


def run_live_colabfold(commit_json: Path, out_dir: Path) -> Dict[str, Any]:
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")
    validate_clash_proxy_env(dict(os.environ))
    mv, mv_sha, commit_sha = load_verified_blind_mv_from_commit(commit_json)

    unique_prot_seq: Dict[str, str] = {}
    unique_prot_full_sha: Dict[str, str] = {}
    target_entity_to_puid: Dict[str, str] = {}
    for mtgt in mv["targets"]:
        tid = mtgt["opaque_target_id"]
        for e in mtgt["entities"]:
            if e["norm_poly_type"] != "proteinChain":
                continue
            seq = e["canonical_seq"]
            sh = _sha256_bytes(seq.encode("utf-8"))
            puid = "PSEQ_" + sh[:16]
            unique_prot_seq[puid] = seq
            unique_prot_full_sha[puid] = sh
            target_entity_to_puid[f"{tid}|L{int(e['local_entity_idx'])}"] = puid

    unique_records: Dict[str, Any] = {}
    for idx, puid in enumerate(sorted(unique_prot_seq.keys()), start=1):
        seq = unique_prot_seq[puid]
        print(f"  [{idx}/{len(unique_prot_seq)}] Submitting blind {puid} (L={len(seq)}) to ColabFold via Clash...", flush=True)
        job_id, tar_bytes, elapsed_s = fetch_single_colabfold_msa_via_clash(seq)
        pair_a3m, unp_a3m, n_seqs, parts = extract_and_validate_colabfold_tar_gz(tar_bytes, seq)
        pdir = out_dir / puid
        pdir.mkdir()
        p_pair = pdir / "pairing.a3m"
        p_unp = pdir / "non_pairing.a3m"
        p_pair.write_text(pair_a3m, encoding="utf-8")
        p_unp.write_text(unp_a3m, encoding="utf-8")
        unique_records[puid] = {
            "puid": puid,
            "seq_len": len(seq),
            "seq_sha256": unique_prot_full_sha[puid],
            "colabfold_job_id": job_id,
            "elapsed_s": elapsed_s,
            "raw_tar_gz_bytes": len(tar_bytes),
            "raw_tar_gz_sha256": _sha256_bytes(tar_bytes),
            "extracted_a3m_parts": parts,
            "files": {
                "pairing.a3m": {
                    "relpath": f"{puid}/pairing.a3m",
                    "bytes": p_pair.stat().st_size,
                    "n_sequences_incl_query": 1,
                    "sha256": _sha256_file(p_pair),
                },
                "non_pairing.a3m": {
                    "relpath": f"{puid}/non_pairing.a3m",
                    "bytes": p_unp.stat().st_size,
                    "n_sequences_incl_query": n_seqs,
                    "sha256": _sha256_file(p_unp),
                },
            },
        }
        print(f"    -> COMPLETE {puid} job={job_id} depth={n_seqs} elapsed={elapsed_s}s", flush=True)

    index_obj = {
        "schema": "phase5_card6_gate2_blind_protein_msa_index_v1",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "step2a_commit_sha256": commit_sha,
        "blind_model_view_sha256": mv_sha,
        "server_url": COLABFOLD_SERVER_URL,
        "server_mode": "colabfold_mmseqs2_env_unpaired_no_templates",
        "use_templates": False,
        "proxy_policy": "http://127.0.0.1:7890 (NO_PROXY=localhost,127.0.0.1,::1)",
        "third_party_submission_disclosure": (
            f"Submitted ONLY {len(unique_prot_seq)} deduplicated raw canonical protein sequences "
            "(zero PDB IDs, zero release dates, zero cluster IDs, zero RNA sequences, use_templates=False) "
            "to https://api.colabfold.com via Clash. Remote protein MSA DB is contemporary/unpinned-cutoff "
            "and permanently disclosed as non-cutoff-isolated contemporary background."
        ),
        "n_unique_proteins": len(unique_prot_seq),
        "target_local_entity_to_puid": target_entity_to_puid,
        "unique_proteins": unique_records,
    }
    # Sanity-check zero ISO date strings in index
    if _RE_ISO_DATE.search(json.dumps(index_obj, sort_keys=True)) is not None:
        raise RuntimeError("ERR_ISO_DATE_LEAK_IN_PROT_MSA_INDEX")
    idx_path = out_dir / "card6_gate2_blind_protein_msa_index_v1_nobody.json"
    idx_sha = _write_json_atomic_verified(idx_path, index_obj)
    return {
        "CARD6_BLIND_PROT_MSA_V1_OK": True,
        "n_unique_proteins": len(unique_prot_seq),
        "index_path": str(idx_path),
        "index_sha256": idx_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock_self_test", action="store_true")
    ap.add_argument("--run_live_colabfold", action="store_true")
    ap.add_argument("--confirm_clash_proxy_only", action="store_true")
    ap.add_argument("--commit_json", type=str, default=None)
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()
    if bool(args.mock_self_test) == bool(args.run_live_colabfold):
        raise RuntimeError("ERR_EXACTLY_ONE_MODE_REQUIRED")
    out_dir = Path(args.out_dir)
    if args.mock_self_test:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(json.dumps(run_mock_self_test(out_dir), indent=2))
        return
    if not (args.confirm_clash_proxy_only and args.commit_json):
        raise RuntimeError("ERR_LIVE_FLAGS_REQUIRED")
    print(json.dumps(run_live_colabfold(Path(args.commit_json), out_dir), indent=2))


if __name__ == "__main__":
    main()
