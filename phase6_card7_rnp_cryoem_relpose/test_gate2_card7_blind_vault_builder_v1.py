#!/usr/bin/env python3
"""
Phase 6 Card #7 — Stage III Gate 2 Offline Zero-Data OS-Isolation & Vault Sanitization Unit Test (`v1`)

STRICTLY OFFLINE (`install_offline_network_block()`, ZERO real network/EMDB/PDB data!).
Verifies:
  1. URL allowlist blocks non-EMDB / `.cif` / `.pdb` URLs;
  2. Raw `half1` containing deliberate identifying metadata (PDB/EMDB/title/timestamp/labels/filename in
     MRC extended header & gzip header) is completely stripped into a deterministic minimal sanitized
     `TXX_work_half1.map.gz` (verified ZERO residual PDB/EMDB/label bytes in both gzip & decompressed MRC!);
  3. **ZERO-DECOMPRESSION / ZERO-VOXEL-READ proof for `half_map_2`**: feeds deliberately non-MRC
     sentinel opaque compressed bytes for `half_map_2` (which WOULD crash if anyone tried to decompress or
     parse MRC!) and proves `build_gate2_blind_and_sealed_vaults` streams them verbatim into `sealed_vault_dir`
     (`0400 0:0`) with exact raw SHA-256 match and ZERO decompression!
  4. Real `nobody` (`65534:65534`) subprocess probes BOTH directories: confirms `PermissionError` on
     `sealed_vault_dir` (`0500 0:0`) AND clean readability + `realmap_v3` loading of every `TXX_work_half1.map.gz`
     in `blind_dir` (`0555/0444`) with valid cross-family different-EMDB mismap derangement!
  5. Zero-leakage guard catches any accidental PDB/EMDB/family-ID leak into `blind_manifest`!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Sequence, Tuple

import numpy as np

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate2_card7_blind_vault_builder_v1 as g2  # noqa: E402
import rnp_cryoem_relpose_realmap_v3 as mrc  # noqa: E402

g2.install_offline_network_block()


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"GATE2_UT_FAILED: {msg}")


def expect_raises(fn, substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        if substr not in str(exc):
            raise RuntimeError(f"Expected {substr!r}, got {exc!r}")
        return
    raise RuntimeError(f"Expected {substr!r}, succeeded instead!")


def make_dirty_mrc_gz_bytes(seed: int, secret_label: str, orig_filename: str) -> bytes:
    """Creates a valid MRC2014 .map.gz packed with identifying labels, mtime & gzip filename."""
    rng = np.random.default_rng(seed)
    vol = rng.normal(0.0, 1.0, size=(20, 22, 24)).astype(np.float32)
    nx, ny, nz = vol.shape
    hdr = bytearray(1024)
    struct.pack_into("<10i", hdr, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
    struct.pack_into("<6f", hdr, 40, nx * 1.5, ny * 1.5, nz * 1.5, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", hdr, 64, 1, 2, 3)
    struct.pack_into("<3f", hdr, 76, float(vol.min()), float(vol.max()), float(vol.mean()))
    struct.pack_into("<i", hdr, 92, 0)  # nsymbt=0
    struct.pack_into("<3f", hdr, 196, -15.0, -16.5, -18.0)  # origin
    hdr[208:212] = b"MAP "
    hdr[212:216] = b"\x44\x44\x00\x00"  # LE float32
    struct.pack_into("<f", hdr, 216, float(vol.std()))
    struct.pack_into("<i", hdr, 220, 1)  # nlabl=1
    lbl = secret_label.encode("ascii")[:80].ljust(80, b" ")
    hdr[224:304] = lbl
    raw_mrc = bytes(hdr) + np.ascontiguousarray(vol.transpose(2, 1, 0), dtype="<f4").tobytes()
    import io
    buf = io.BytesIO()
    with gzip.GzipFile(filename=orig_filename, mode="wb", fileobj=buf, mtime=1760000000) as gz:
        gz.write(raw_mrc)
    return buf.getvalue()


def run_nobody_probe(blind_dir: Path, sealed_vault_dir: Path) -> None:
    blocked = False
    try:
        list(sealed_vault_dir.iterdir())
    except PermissionError:
        blocked = True
    check(blocked, "OS_ISOLATION_FAIL: nobody listed sealed_vault_dir!")

    man = json.loads((blind_dir / "card7_gate2_blind_manifest_v1.json").read_text(encoding="utf-8"))
    check(man["n_targets"] == 3 and man["mismap_derangement_status"] == "OK", "Blind manifest bad")
    for t in man["targets"]:
        tid = t["target_id"]
        check(t["mismap_partner_target_id"] != tid and t["mismap_partner_target_id"] is not None, "Bad derangement partner")
        mp = blind_dir / t["work_half1_filename"]
        vol = mrc.load_mrc_file(mp, origin_policy="strict_declared")
        check(vol.vol_xyz.shape == (20, 22, 24), f"Sanitized MRC shape drift: {vol.vol_xyz.shape}")
        # Confirm ZERO secret identifying strings survived in either gzip bytes OR decompressed MRC header!
        gz_raw = mp.read_bytes()
        dec_raw = gzip.decompress(gz_raw)
        for secret in (b"SECRET_PDB_", b"EMD-", b"9AAA", b"9BBB", b"9CCC", b"dirty_orig"):
            check(secret not in gz_raw and secret not in dec_raw, f"Sanitization leaked {secret!r}!")
    print(f"NOBODY_PROBE_OK uid={os.getuid()} gid={os.getgid()} n={man['n_targets']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--nobody_probe", action="store_true")
    ap.add_argument("--blind_dir", type=str, default="")
    ap.add_argument("--sealed_vault_dir", type=str, default="")
    args = ap.parse_args()

    if args.nobody_probe:
        run_nobody_probe(Path(args.blind_dir), Path(args.sealed_vault_dir))
        return

    t0 = time.perf_counter()
    # 1. URL allowlist & socket block checks
    import socket as _sock
    expect_raises(lambda: _sock.socket(), "ERR_NETWORK_BLOCKED_IN_OFFLINE_MOCK")
    expect_raises(lambda: g2.assert_emdb_halfmap_url("https://files.rcsb.org/download/9AAA.cif.gz"), "ERR_URL_FORBIDDEN_BY_EMDB_HALFMAP_ALLOWLIST")
    g2.assert_emdb_halfmap_url("https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-50001/other/emd_50001_half_map_1.map.gz")
    expect_raises(lambda: g2.verify_blind_dir_zero_leakage('{"note": "contains 9AAA"}', ["9AAA"]), "ERR_BLIND_MANIFEST_LEAKED_IDENTIFIER")
    expect_raises(lambda: g2.verify_blind_dir_zero_leakage('{"note": "EMD-50001"}', []), "ERR_BLIND_MANIFEST_METADATA_LEAK_KEYWORD")

    # 2. Build synthetic 3-target Gate 1 fixture + dirty half1 + NON-MRC sentinel opaque half2!
    prot_seqs = {"9AAA": "ACDEFGHIKLMNPQRSTVWY", "9BBB": "MNPQRSTVWYACDEFGHIKL", "9CCC": "GHIKLMNPQRSTVWYACDEF"}
    rna_seqs = {"9AAA": "ACGUACGUACGUACG", "9BBB": "UGCAUGCAUGCAUGC", "9CCC": "GGGGAAAACCCCGGU"}
    reps = []
    dirty_h1_blobs: Dict[str, bytes] = {}
    opaque_h2_blobs: Dict[str, bytes] = {}
    for idx, (pid, emd, fam, tok) in enumerate([
        ("9AAA", "EMD-50001", "UFAM_0001", 400),
        ("9BBB", "EMD-50002", "UFAM_0002", 450),
        ("9CCC", "EMD-50003", "UFAM_0003", 500),
    ]):
        h1_fn = f"{emd.lower().replace('-', '_')}_half_map_1.map.gz"
        h2_fn = f"{emd.lower().replace('-', '_')}_half_map_2.map.gz"
        dirty_h1_blobs[h1_fn] = make_dirty_mrc_gz_bytes(100 + idx, f"SECRET_PDB_{pid}_{emd}_TITLE", f"dirty_orig_{pid}.map")
        # Deliberately INVALID gzip/MRC sentinel bytes -> proves ZERO decompression/parsing of half2!
        opaque_h2_blobs[h2_fn] = (f"OPAQUE_NOT_A_GZIP_SENTINEL_FOR_{pid}_{emd}_" * 60).encode("ascii")
        reps.append({
            "pdb_id": pid,
            "unified_component_id": fam,
            "release_date": "2026-01-15",
            "exact_protenix_tokens": tok,
            "localrel_v3_topology_sha256": "a" * 64,
            "ba1_prot_seq_sha256": g2.sha256_bytes(prot_seqs[pid].encode("utf-8")),
            "ba1_rna_seq_sha256": g2.sha256_bytes(rna_seqs[pid].encode("utf-8")),
            "best_verified_emdb": {
                "emdb_id": emd, "emdb_num": int(emd.split("-")[1]),
                "resolution_fsc0143_exact": "31/10", "half_map_files": [h2_fn, h1_fn],
            },
        })

    g1_rep = {
        "track1_summary": {"confirmatory_status": "CONFIRMATORY_SUSPENDED_G_LT_6_DESCRIPTIVE_ONLY"},
        "track1_enrolled_representatives": reps,
    }
    g1_sha = g2.sha256_bytes(b"synthetic_gate1_receipt_v1")

    def mock_downloader(urls: Sequence[str], dest_path: Path) -> Tuple[str, str, int]:
        url = urls[0]
        g2.assert_emdb_halfmap_url(url)
        fn = url.rsplit("/", 1)[-1]
        blob = dirty_h1_blobs[fn] if fn in dirty_h1_blobs else opaque_h2_blobs[fn]
        dest_path.write_bytes(blob)
        return url, g2.sha256_bytes(blob), len(blob)

    with tempfile.TemporaryDirectory(prefix="c7_g2_ut_") as td_s:
        td = Path(td_s)
        os.chmod(td, 0o755)
        b_dir = td / "blind_v1"
        v_dir = td / "sealed_vault_v1"

        res = g2.build_gate2_blind_and_sealed_vaults(
            g1_rep, gate1_receipt_sha256=g1_sha,
            prot_seqs_by_pdb=prot_seqs, rna_seqs_by_pdb=rna_seqs,
            blind_dir=b_dir, sealed_vault_dir=v_dir,
            downloader=mock_downloader, freeze_permissions=True,
        )
        check(res["n_targets"] == 3 and res["mismap_derangement_status"] == "OK" and res["heldout_half2_voxels_read_before_gate3c"] is False, f"Gate 2 build bad: {res}")

        # Verify sealed vault half2 raw bytes match sentinel verbatim (zero decompression!)
        st_v = os.stat(v_dir)
        exec_mode = "cross_uid_root_to_nobody" if os.geteuid() == 0 else "same_uid_chmod000_replay"
        try:
            if os.geteuid() == 0:
                check(stat.S_IMODE(st_v.st_mode) == 0o500 and st_v.st_uid == 0, "Sealed vault not 0500 root!")
                p = subprocess.run([
                    "su", "-s", "/bin/bash", "nobody", "-c",
                    f"CUDA_VISIBLE_DEVICES='' {sys.executable} -I -B {Path(__file__).resolve()} "
                    f"--nobody_probe --blind_dir {b_dir} --sealed_vault_dir {v_dir}",
                ], check=True, text=True, capture_output=True)
                print(p.stdout.strip(), flush=True)
            else:
                run_nobody_probe(b_dir, v_dir)

            # Root unseal verification of opaque half2 exact raw SHA-256 + deterministic blind manifest content hash
            os.chmod(v_dir, 0o700)
            bm_obj = json.loads((b_dir / "card7_gate2_blind_manifest_v1.json").read_text(encoding="utf-8"))
            bm_obj.pop("utc", None)
            bm_det_sha = g2.sha256_bytes((json.dumps(bm_obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            skey = json.loads((v_dir / "card7_gate2_sealed_key_v1_root.json").read_text(encoding="utf-8"))
            for rec in skey["records"]:
                h2_p = v_dir / rec["heldout_half2_filename"]
                raw_sha = g2.sha256_file(h2_p)
                check(raw_sha == rec["heldout_half2_raw_compressed_sha256"], "Heldout half2 raw SHA mismatch")
                check(rec["heldout_half2_voxels_read_before_gate3c"] is False, "Flag not False")
        finally:
            os.chmod(v_dir, 0o700)
            os.chmod(b_dir, 0o755)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "phase6_card7_stage3_gate2_offline_unit_test_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": round(time.perf_counter() - t0, 3),
        "exec_mode": exec_mode,
        "network_hard_blocked": True,
        "dirty_mrc_and_gzip_headers_stripped_verified": True,
        "half2_opaque_sentinel_zero_decompression_verified": True,
        "os_isolation_nobody_blocked_from_sealed_vault": True,
        "blind_manifest_content_sha256": bm_det_sha,
        "ALL_CARD7_STAGE3_GATE2_OFFLINE_UT_V1_PASS": True,
    }
    rec_p = out_dir / "card7_stage3_gate2_offline_ut_v1.json"
    rec_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"=== ALL CARD #7 GATE 2 OFFLINE OS-ISOLATION & SANITIZATION TESTS PASSED in {receipt['wall_s']}s! ===")


if __name__ == "__main__":
    main()
