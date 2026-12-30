#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 2 Blind Input & OS-Isolated Dual-Vault Builder (`v1`)
(Implements 100% of `PHASE6_CARD7_PRELOCK_V1_3.md` Section 3.1!)

Strict Blindness, Sanitization & OS-Isolation Contract:
  1. **Two Physically Isolated Directories**:
     - `blind_dir` (`0555`, files `0444`, readable by `nobody`):
       * ONLY opaque `T01..T{N:02d}` sequences, exact token/topology hashes, pre-locked cross-family
         different-EMDB mismap derangement (`TXX -> TYY`, computed via frozen `card7_edm_5arm_runner_core_v3`),
         and **sanitized** `TXX_work_half1.map.gz` (rebuilt minimal MRC2014 header + deterministic gzip via
         frozen `rnp_cryoem_relpose_realmap_v3`, stripping filename/timestamp/comments/extended header/labels!).
       * ZERO PDB IDs, ZERO EMDB IDs, ZERO titles, ZERO family/cluster names, ZERO `half_map_2` metadata!
     - `sealed_vault_dir` (`0500 0:0`, files `0400 0:0`, STRICTLY UNREADABLE BY `nobody`):
       * `card7_gate2_sealed_key_v1_root.json` (`TXX -> (pdb_id, emdb_id, component_id, release_date, URLs, SHAs)`).
       * `TXX_heldout_half2.map.gz`: raw compressed byte-stream saved directly to `0400 0:0` with
         **ZERO DECOMPRESSION AND ZERO VOXEL READ** before single-shot Gate 3C unseal!
  2. **Deterministic Opaque ID Ordering**:
     - Shuffles `T01..T{N:02d}` deterministically using `sha256(gate1_receipt_sha256 | pdb_id | emdb_id)`
       so `TXX` carries zero correlation with PDB ID, EMDB ID, resolution, or release date.
  3. **Strict URL Allowlist & Clash Proxy**:
     - Live downloads strictly routed through `http://127.0.0.1:7890`, ONLY permitting official EMDB
       half-map URLs (`https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-*/other/*` or
       `https://files.rcsb.org/pub/emdb/structures/EMD-*/other/*`).
     - Offline unit test hard-blocks ALL sockets (`ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

CARD7_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase6_card7_rnp_cryoem_relpose")
CLASH_PROXY = "http://127.0.0.1:7890"

PINNED_REALMAP_V3_PY = CARD7_DIR / "rnp_cryoem_relpose_realmap_v3.py"
PINNED_REALMAP_V3_SHA256 = "5c7274d184abedd29e0510bf47970585662e664022934d25694051c407179224"

PINNED_CORE_V3_PY = CARD7_DIR / "card7_edm_5arm_runner_core_v3.py"
PINNED_CORE_V3_SHA256 = "af9d14124e8c35e9ebfccf918c36214f271dee47ba87186f69ed88cc9638350d"

_RE_EMDB_HALFMAP_URL = re.compile(
    r"^https://(ftp\.ebi\.ac\.uk/pub/databases/emdb|files\.rcsb\.org/pub/emdb|files\.wwpdb\.org/pub/emdb)"
    r"/structures/EMD-\d+/other/[A-Za-z0-9_.\-]+\.(map|mrc)(\.gz)?$"
)


class Gate2Card7Error(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_offline_network_block() -> None:
    class _BlockedSocket:
        def __init__(self, *args, **kwargs):
            raise Gate2Card7Error("ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK")

    def _blocked_fn(*args, **kwargs):
        raise Gate2Card7Error("ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK")

    socket.socket = _BlockedSocket  # type: ignore[assignment]
    socket.create_connection = _blocked_fn  # type: ignore[assignment]
    urllib.request.urlopen = _blocked_fn  # type: ignore[assignment]


def assert_emdb_halfmap_url(url: str) -> None:
    if not isinstance(url, str) or not _RE_EMDB_HALFMAP_URL.fullmatch(url):
        raise Gate2Card7Error(f"ERR_URL_FORBIDDEN_BY_EMDB_HALFMAP_ALLOWLIST: {url!r}")


def _load_pinned_mod(path: Path, expected_sha: str, name: str) -> Any:
    if sha256_file(path) != expected_sha.lower():
        raise Gate2Card7Error(f"ERR_PINNED_SHA_MISMATCH_{name}")
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise Gate2Card7Error(f"ERR_PINNED_IMPORT_{name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_clash_stream_downloader() -> Callable[[Sequence[str], Path], Tuple[str, str, int]]:
    """
    Streams raw bytes via Clash proxy directly to `dest_path` WITHOUT ever decompressing or
    parsing the stream! Returns `(used_url, raw_sha256, nbytes)`.
    """
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": CLASH_PROXY, "https": CLASH_PROXY})
    )

    def _download(urls: Sequence[str], dest_path: Path) -> Tuple[str, str, int]:
        last_err: Optional[Exception] = None
        for url in urls:
            assert_emdb_halfmap_url(url)
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "card7-gate2-v1/1.0"})
                    h = hashlib.sha256()
                    nbytes = 0
                    tmp_p = dest_path.with_suffix(dest_path.suffix + ".part")
                    with opener.open(req, timeout=180) as resp, tmp_p.open("wb") as out_f:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            out_f.write(chunk)
                            h.update(chunk)
                            nbytes += len(chunk)
                    if nbytes < 1024:
                        tmp_p.unlink(missing_ok=True)
                        raise Gate2Card7Error(f"ERR_DOWNLOAD_TOO_SMALL:{nbytes}")
                    os.replace(tmp_p, dest_path)
                    return url, h.hexdigest(), nbytes
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
        raise Gate2Card7Error(f"ERR_ALL_EMDB_MIRRORS_FAILED: {urls} -> {last_err}")

    return _download


def assign_opaque_target_ids(reps: Sequence[Dict[str, Any]], gate1_receipt_sha256: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Deterministic cryptographic permutation independent of PDB/EMDB/resolution/date order."""
    keyed = []
    for r in reps:
        pid = str(r["pdb_id"]).upper()
        emd = str(r["best_verified_emdb"]["emdb_id"]).upper()
        sort_h = hashlib.sha256(f"{gate1_receipt_sha256}|{pid}|{emd}".encode("utf-8")).hexdigest()
        keyed.append((sort_h, pid, emd, r))
    keyed.sort(key=lambda x: (x[0], x[1], x[2]))
    return [(f"T{idx:02d}", item[3]) for idx, item in enumerate(keyed, start=1)]


def select_half1_and_half2_filenames(half_files: Sequence[str]) -> Tuple[str, str]:
    """
    Deterministically assigns working (`half_map_1`) vs held-out (`half_map_2`) from the 2 official
    distinct EMDB half-map filenames (prefers explicit `half_map_1`/`half1`/`_a` vs `half_map_2`/`half2`/`_b`,
    else deterministic lexicographic sort).
    """
    if len(half_files) != 2 or len(set(half_files)) != 2:
        raise Gate2Card7Error(f"ERR_HALF_MAP_LIST_INVALID: {half_files!r}")
    s = sorted(str(f).strip() for f in half_files)
    if any(not x for x in s):
        raise Gate2Card7Error("ERR_EMPTY_HALF_MAP_FILENAME")
    f0_lo, f1_lo = s[0].lower(), s[1].lower()
    if ("half_map_1" in f0_lo and "half_map_2" in f1_lo) or ("half1" in f0_lo and "half2" in f1_lo):
        return s[0], s[1]
    if ("half_map_1" in f1_lo and "half_map_2" in f0_lo) or ("half1" in f1_lo and "half2" in f0_lo):
        return s[1], s[0]
    return s[0], s[1]


def verify_blind_dir_zero_leakage(
    blind_manifest_text: str,
    forbidden_tokens: Sequence[str],
) -> None:
    upper_txt = blind_manifest_text.upper()
    if "EMD-" in upper_txt or "HALF_MAP_2" in upper_txt or "HELDOUT" in upper_txt:
        raise Gate2Card7Error("ERR_BLIND_MANIFEST_METADATA_LEAK_KEYWORD")
    for tok in forbidden_tokens:
        t_u = str(tok).strip().upper()
        if len(t_u) >= 4 and re.search(rf"(?<![A-Z0-9]){re.escape(t_u)}(?![A-Z0-9])", upper_txt):
            raise Gate2Card7Error(f"ERR_BLIND_MANIFEST_LEAKED_IDENTIFIER:{t_u}")


def build_gate2_blind_and_sealed_vaults(
    gate1_report: Dict[str, Any],
    *,
    gate1_receipt_sha256: str,
    prot_seqs_by_pdb: Dict[str, str],
    rna_seqs_by_pdb: Dict[str, str],
    blind_dir: Path,
    sealed_vault_dir: Path,
    downloader: Callable[[Sequence[str], Path], Tuple[str, str, int]],
    origin_policy: str = "strict_declared",
    freeze_permissions: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if blind_dir.exists() and any(blind_dir.iterdir()):
        raise Gate2Card7Error("ERR_BLIND_DIR_NOT_EMPTY")
    if sealed_vault_dir.exists() and any(sealed_vault_dir.iterdir()):
        raise Gate2Card7Error("ERR_SEALED_VAULT_DIR_NOT_EMPTY")

    reps = list(gate1_report.get("track1_enrolled_representatives") or [])
    if len(reps) == 0:
        raise Gate2Card7Error("ERR_GATE1_EMPTY_ESTIMAND_ZERO_TARGETS")

    mrc_mod = _load_pinned_mod(PINNED_REALMAP_V3_PY, PINNED_REALMAP_V3_SHA256, "realmap_v3_g2")
    core_mod = _load_pinned_mod(PINNED_CORE_V3_PY, PINNED_CORE_V3_SHA256, "core_v3_g2")

    blind_dir.mkdir(parents=True, exist_ok=True)
    sealed_vault_dir.mkdir(parents=True, exist_ok=True)

    paired = assign_opaque_target_ids(reps, gate1_receipt_sha256)

    # Pre-lock deterministic cross-family, different-EMDB mismap derangement via frozen core_v3!
    der_inputs = [
        {
            "target_id": tid,
            "family_id": str(r["unified_component_id"]),
            "emdb_id": str(r["best_verified_emdb"]["emdb_id"]).upper(),
            "total_tokens": int(r["exact_protenix_tokens"]),
        }
        for tid, r in paired
    ]
    der_res = core_mod.plan_cross_family_mismap_derangement(der_inputs)

    blind_targets: List[Dict[str, Any]] = []
    sealed_records: List[Dict[str, Any]] = []
    forbidden_leak_tokens: List[str] = []

    with tempfile.TemporaryDirectory(prefix="c7_g2_raw_h1_") as tmp_h1_s:
        tmp_h1_dir = Path(tmp_h1_s)
        for tid, r in paired:
            pid = str(r["pdb_id"]).upper()
            emd = str(r["best_verified_emdb"]["emdb_id"]).upper()
            cid = str(r["unified_component_id"])
            forbidden_leak_tokens.extend([pid, emd, cid])

            h1_file, h2_file = select_half1_and_half2_filenames(r["best_verified_emdb"]["half_map_files"])
            h1_urls = [
                f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/{emd}/other/{h1_file}",
                f"https://files.rcsb.org/pub/emdb/structures/{emd}/other/{h1_file}",
            ]
            h2_urls = [
                f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/{emd}/other/{h2_file}",
                f"https://files.rcsb.org/pub/emdb/structures/{emd}/other/{h2_file}",
            ]

            # 1. Stream working half1 to temp -> load & SANITIZE into blind_dir via frozen realmap_v3!
            raw_h1_p = tmp_h1_dir / f"{tid}_raw_h1.map.gz"
            h1_used_url, h1_raw_sha, h1_raw_bytes = downloader(h1_urls, raw_h1_p)
            vol_h1 = mrc_mod.load_mrc_file(raw_h1_p, origin_policy=origin_policy)
            san_h1_name = f"{tid}_work_half1.map.gz"
            san_h1_p = blind_dir / san_h1_name
            mrc_mod.write_sanitized_minimal_mrc_gz(vol_h1, san_h1_p)
            raw_h1_p.unlink(missing_ok=True)
            san_h1_sha = sha256_file(san_h1_p)

            # 2. Stream held-out half2 RAW COMPRESSED BYTES directly into sealed_vault_dir!
            #    STRICT ZERO-DECOMPRESSION / ZERO-VOXEL-READ INVARIANT BEFORE GATE 3C UNSEAL!
            sealed_h2_name = f"{tid}_heldout_half2.map.gz"
            sealed_h2_p = sealed_vault_dir / sealed_h2_name
            h2_used_url, h2_raw_sha, h2_raw_bytes = downloader(h2_urls, sealed_h2_p)

            p_seq = prot_seqs_by_pdb[pid]
            r_seq = rna_seqs_by_pdb[pid]
            if sha256_bytes(p_seq.encode("utf-8")) != r["ba1_prot_seq_sha256"]:
                raise Gate2Card7Error(f"ERR_PROT_SEQ_SHA_MISMATCH:{tid}")
            if sha256_bytes(r_seq.encode("utf-8")) != r["ba1_rna_seq_sha256"]:
                raise Gate2Card7Error(f"ERR_RNA_SEQ_SHA_MISMATCH:{tid}")

            blind_targets.append({
                "target_id": tid,
                "ba1_prot_seq": p_seq,
                "ba1_rna_seq": r_seq,
                "exact_protenix_tokens": int(r["exact_protenix_tokens"]),
                "localrel_v3_topology_sha256": str(r["localrel_v3_topology_sha256"]),
                "work_half1_filename": san_h1_name,
                "work_half1_sanitized_sha256": san_h1_sha,
                "work_half1_sanitized_bytes": int(san_h1_p.stat().st_size),
                "mismap_partner_target_id": (
                    der_res["assignment"][tid] if der_res["status"] == "OK" else None
                ),
            })

            sealed_records.append({
                "target_id": tid,
                "pdb_id": pid,
                "emdb_id": emd,
                "unified_component_id": cid,
                "release_date": str(r["release_date"]),
                "resolution_fsc0143_exact": str(r["best_verified_emdb"]["resolution_fsc0143_exact"]),
                "work_half1_source_url": h1_used_url,
                "work_half1_raw_sha256": h1_raw_sha,
                "work_half1_raw_bytes": h1_raw_bytes,
                "work_half1_sanitized_sha256": san_h1_sha,
                "heldout_half2_filename": sealed_h2_name,
                "heldout_half2_source_url": h2_used_url,
                "heldout_half2_raw_compressed_sha256": h2_raw_sha,
                "heldout_half2_raw_compressed_bytes": h2_raw_bytes,
                "heldout_half2_voxels_read_before_gate3c": False,
            })

    blind_manifest = {
        "schema": "phase6_card7_stage3_gate2_blind_manifest_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_targets": len(blind_targets),
        "track1_confirmatory_status": gate1_report["track1_summary"]["confirmatory_status"],
        "mismap_derangement_status": der_res["status"],
        "mismap_derangement_assignment": der_res["assignment"],
        "mismap_derangement_total_log_cost": der_res["total_log_cost"],
        "residual_fingerprint_disclosure": "Sanitized MRC strips filename/timestamp/comments/extended-header/labels; residual voxel-grid/shape fingerprint risk remains explicitly disclosed.",
        "targets": blind_targets,
    }
    blind_txt = json.dumps(blind_manifest, indent=2, sort_keys=True) + "\n"
    verify_blind_dir_zero_leakage(blind_txt, forbidden_leak_tokens)
    blind_man_p = blind_dir / "card7_gate2_blind_manifest_v1.json"
    blind_man_p.write_text(blind_txt, encoding="utf-8")
    blind_man_sha = sha256_file(blind_man_p)

    sealed_key = {
        "schema": "phase6_card7_stage3_gate2_sealed_key_v1_root",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "gate1_receipt_sha256": gate1_receipt_sha256,
        "blind_manifest_sha256": blind_man_sha,
        "n_targets": len(sealed_records),
        "heldout_half2_voxels_read_before_gate3c": False,
        "mismap_derangement": der_res,
        "records": sealed_records,
    }
    sealed_key_p = sealed_vault_dir / "card7_gate2_sealed_key_v1_root.json"
    sealed_key_p.write_text(json.dumps(sealed_key, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sealed_key_sha = sha256_file(sealed_key_p)

    if freeze_permissions:
        for f in blind_dir.iterdir():
            os.chmod(f, 0o444)
        os.chmod(blind_dir, 0o555)
        for f in sealed_vault_dir.iterdir():
            os.chmod(f, 0o400)
        os.chmod(sealed_vault_dir, 0o500 if os.geteuid() == 0 else 0o000)

    return {
        "n_targets": len(blind_targets),
        "blind_manifest_path": str(blind_man_p),
        "blind_manifest_sha256": blind_man_sha,
        "sealed_key_path": str(sealed_key_p),
        "sealed_key_sha256": sealed_key_sha,
        "mismap_derangement_status": der_res["status"],
        "heldout_half2_voxels_read_before_gate3c": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_gate2_live", action="store_true")
    ap.add_argument("--confirm_gate2_clash_only", action="store_true")
    ap.add_argument("--gate1_json", type=str, required=True)
    ap.add_argument("--expected_gate1_sha256", type=str, required=True)
    ap.add_argument("--seqs_json", type=str, required=True)
    ap.add_argument("--blind_dir", type=str, required=True)
    ap.add_argument("--sealed_vault_dir", type=str, required=True)
    args = ap.parse_args()

    if not (args.run_gate2_live and args.confirm_gate2_clash_only):
        raise Gate2Card7Error("ERR_LIVE_GATE2_REQUIRES_BOTH_RUN_AND_CONFIRM_FLAGS")
    if os.geteuid() != 0:
        raise Gate2Card7Error("ERR_LIVE_GATE2_MUST_RUN_AS_ROOT_TO_SEAL_0500_VAULT")

    g1_p = Path(args.gate1_json)
    g1_sha = sha256_file(g1_p)
    if g1_sha != args.expected_gate1_sha256.lower():
        raise Gate2Card7Error("ERR_GATE1_JSON_SHA_MISMATCH")
    g1_rep = json.loads(g1_p.read_text(encoding="utf-8"))
    seqs = json.loads(Path(args.seqs_json).read_text(encoding="utf-8"))

    res = build_gate2_blind_and_sealed_vaults(
        g1_rep,
        gate1_receipt_sha256=g1_sha,
        prot_seqs_by_pdb=seqs["prot_seqs_by_pdb"],
        rna_seqs_by_pdb=seqs["rna_seqs_by_pdb"],
        blind_dir=Path(args.blind_dir),
        sealed_vault_dir=Path(args.sealed_vault_dir),
        downloader=build_clash_stream_downloader(),
        freeze_permissions=True,
    )
    print(f"CARD7_STAGE3_GATE2_LIVE_DONE n={res['n_targets']} blind_sha={res['blind_manifest_sha256']} sealed_sha={res['sealed_key_sha256']}")


if __name__ == "__main__":
    main()
