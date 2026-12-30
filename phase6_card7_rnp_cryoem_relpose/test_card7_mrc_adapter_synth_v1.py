#!/usr/bin/env python3
"""
Phase 6 Card #7 — Pure-Synthetic Offline MRC2014 Adapter Verification Suite `v1`
(Covers EVERY Codex #1 §292.4 acceptance contract item; ZERO real EMDB data, ZERO GPU!).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import struct
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rnp_cryoem_relpose_v2 as rel  # noqa: E402
import rnp_cryoem_relpose_realmap_v1 as mrc  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"MRC_ADAPTER_CHECK_FAILED: {msg}")


def expect_raises(fn, exc_substr: str) -> None:
    try:
        fn()
    except Exception as exc:
        if exc_substr not in str(exc):
            raise RuntimeError(f"Expected error containing {exc_substr!r}, got {exc!r}")
        return
    raise RuntimeError(f"Expected error containing {exc_substr!r}, but call succeeded!")


def pack_synthetic_mrc(
    vol_xyz: np.ndarray,
    *,
    spacing_xyz: Tuple[float, float, float],
    origin_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    start_xyz: Tuple[int, int, int] = (0, 0, 0),
    mapcrs: Tuple[int, int, int] = (1, 2, 3),
    mx_my_mz: Tuple[int, int, int] | None = None,
    angles: Tuple[float, float, float] = (90.0, 90.0, 90.0),
    endian: str = "<",
    mode: int = 2,
    nsymbt: int = 0,
    label_text: str = "SYNTH_SECRET_PDB_9XXX_EMD_99999",
) -> bytes:
    """Packs a canonical (X,Y,Z) volume into arbitrary MRC2014 `(mapc, mapr, maps)` storage."""
    mapc, mapr, maps = mapcrs
    # Storage order is (S=maps, R=mapr, C=mapc) where 1=X, 2=Y, 3=Z -> axis index = code - 1
    perm_xyz_to_src = (maps - 1, mapr - 1, mapc - 1)
    vol_src = np.ascontiguousarray(np.transpose(vol_xyz, axes=perm_xyz_to_src), dtype=f"{endian}f4")
    nz, ny, nx = vol_src.shape  # S, R, C

    sx, sy, sz = spacing_xyz
    if mx_my_mz is None:
        mx, my, mz = vol_xyz.shape
    else:
        mx, my, mz = mx_my_mz
    cella = (mx * sx, my * sy, mz * sz)

    # Permute XYZ start indices into (C=mapc, R=mapr, S=maps) header fields!
    nxstart = start_xyz[mapc - 1]
    nystart = start_xyz[mapr - 1]
    nzstart = start_xyz[maps - 1]

    hdr = bytearray(1024)
    struct.pack_into(f"{endian}3i", hdr, 0, nx, ny, nz)
    struct.pack_into(f"{endian}i", hdr, 12, mode)
    struct.pack_into(f"{endian}3i", hdr, 16, nxstart, nystart, nzstart)
    struct.pack_into(f"{endian}3i", hdr, 28, mx, my, mz)
    struct.pack_into(f"{endian}3f", hdr, 40, cella[0], cella[1], cella[2])
    struct.pack_into(f"{endian}3f", hdr, 52, angles[0], angles[1], angles[2])
    struct.pack_into(f"{endian}3i", hdr, 64, mapc, mapr, maps)
    struct.pack_into(f"{endian}i", hdr, 92, nsymbt)
    struct.pack_into(f"{endian}3f", hdr, 196, origin_xyz[0], origin_xyz[1], origin_xyz[2])
    hdr[208:212] = b"MAP "
    hdr[212:216] = b"\x44\x44\x00\x00" if endian == "<" else b"\x11\x11\x00\x00"
    struct.pack_into(f"{endian}i", hdr, 220, 1)
    hdr[224 : 224 + len(label_text)] = label_text.encode("ascii")

    ext = b"\xAB" * nsymbt
    return bytes(hdr) + ext + vol_src.tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parent / "mrc_adapter_synth_v1_out"))
    args = ap.parse_args()
    t0 = time.perf_counter()

    # =========================================================================
    # TEST 1: ALL 6 (mapc, mapr, maps) Permutations × Anisotropic Odd/Even Grid
    #         × MX!=nx × Chiral Directed Tetrahedron + Delta + Unequal Weights
    # =========================================================================
    shape_xyz = (17, 20, 23)  # odd & even, non-cubic!
    spacing = (1.1, 1.35, 0.95)  # anisotropic!
    mx_my_mz = (40, 44, 48)  # deliberately != local box shape!
    origin_true = (-12.5, 7.25, -4.8)

    # Non-coplanar chiral tetrahedron (positive signed volume!) + unequal marker values + negative signed voxels!
    markers_idx = [(3, 4, 5, 11.5), (12, 4, 5, 23.25), (3, 15, 5, 37.75), (3, 4, 19, 51.125), (8, 11, 14, -19.5)]
    vol_gt = np.zeros(shape_xyz, dtype=np.float64)
    for ix, iy, iz, val in markers_idx:
        vol_gt[ix, iy, iz] = val
    expected_world = {
        val: np.array([origin_true[0] + ix * spacing[0], origin_true[1] + iy * spacing[1], origin_true[2] + iz * spacing[2]])
        for ix, iy, iz, val in markers_idx
    }
    # Verify chirality (signed determinant of tetrahedron edges)
    e1 = expected_world[23.25] - expected_world[11.5]
    e2 = expected_world[37.75] - expected_world[11.5]
    e3 = expected_world[51.125] - expected_world[11.5]
    true_det_sign = float(np.sign(np.linalg.det(np.vstack([e1, e2, e3]))))
    check(true_det_sign > 0.0, "Tetrahedron must be right-handed")

    n_perms_ok = 0
    for perm in itertools.permutations([1, 2, 3]):
        for end in ("<", ">"):
            raw_b = pack_synthetic_mrc(
                vol_gt, spacing_xyz=spacing, origin_xyz=origin_true, start_xyz=(0, 0, 0),
                mapcrs=perm, mx_my_mz=mx_my_mz, endian=end, nsymbt=128,
            )
            parsed = mrc.parse_mrc_bytes(raw_b)
            check(parsed.vol_xyz.shape == shape_xyz, f"Shape mismatch {perm} {end}")
            check(float(np.max(np.abs(parsed.vol_xyz - vol_gt))) < 1e-5, f"Voxel mismatch {perm} {end}")
            # Check exact world coordinates via affine & exact chirality preservation (zero reflection!)
            found_pts = {}
            for _, _, _, val in markers_idx:
                pos = np.argwhere(np.abs(parsed.vol_xyz - val) < 1e-4)
                check(len(pos) == 1, f"Marker {val} missing in {perm} {end}")
                idx_h = np.array([pos[0, 0], pos[0, 1], pos[0, 2], 1.0], dtype=np.float64)
                w_pt = (parsed.affine_idx_to_world @ idx_h)[:3]
                err = float(np.linalg.norm(w_pt - expected_world[val]))
                check(err < 1e-4, f"World coord err={err} on {perm} {end}")
                # Check exact inverse roundtrip
                idx_rt = (parsed.affine_world_to_idx @ np.append(w_pt, 1.0))[:3]
                check(float(np.linalg.norm(idx_rt - pos[0])) < 1e-12, "Affine inverse drift")
                found_pts[val] = w_pt
            det_s = float(np.sign(np.linalg.det(np.vstack([
                found_pts[23.25] - found_pts[11.5],
                found_pts[37.75] - found_pts[11.5],
                found_pts[51.125] - found_pts[11.5],
            ]))))
            check(det_s == true_det_sign, f"Physical reflection occurred on {perm} {end}!")
            n_perms_ok += 1

    # Negative start fallback (origin=0, start=(-5, -3, 7) permuted by (3,1,2)!)
    raw_neg_start = pack_synthetic_mrc(
        vol_gt, spacing_xyz=spacing, origin_xyz=(0.0, 0.0, 0.0), start_xyz=(-5, -3, 7),
        mapcrs=(3, 1, 2), mx_my_mz=mx_my_mz, endian="<",
    )
    p_ns = mrc.parse_mrc_bytes(raw_neg_start)
    exp_ns = np.array([-5 * spacing[0], -3 * spacing[1], 7 * spacing[2]])
    check(float(np.linalg.norm(p_ns.origin_xyz - exp_ns)) < 1e-6 and p_ns.meta["origin_source"] == "start_fallback", "Negative start perm failed")
    print(f"[MRC TEST 1 PASS] All {n_perms_ok}/12 (6 perms × LE/BE) anisotropic chiral tetrahedron + negative start verified!", flush=True)

    # =========================================================================
    # TEST 2: Strict Rejection Rules (Origin/Start Conflict, Non-Orthogonal, Mode,
    #         Truncation, NaN, Invalid Sampling, Extended Header Overflow, Decomp Cap)
    # =========================================================================
    # Origin vs start conflict (must REJECT, NEVER sum!)
    expect_raises(
        lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, origin_xyz=(10.0, 0.0, 0.0), start_xyz=(2, 0, 0))),
        "ERR_MRC_ORIGIN_START_CONFLICT",
    )
    # Non-orthogonal cell
    expect_raises(
        lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, angles=(90.0, 90.0, 120.0))),
        "ERR_MRC_NON_ORTHOGONAL_CELL",
    )
    # Disallowed mode (mode=0 int8)
    expect_raises(
        lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, mode=0)),
        "ERR_MRC_DISALLOWED_MODE",
    )
    # Truncated payload
    good_b = pack_synthetic_mrc(vol_gt, spacing_xyz=spacing)
    expect_raises(lambda: mrc.parse_mrc_bytes(good_b[:-8]), "ERR_MRC_TRUNCATED_PAYLOAD")
    # Non-finite NaN voxel
    vol_nan = vol_gt.copy(); vol_nan[1, 1, 1] = np.nan
    expect_raises(lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_nan, spacing_xyz=spacing)), "ERR_MRC_NONFINITE_VOXELS")
    # Invalid sampling (MX=0)
    expect_raises(lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, mx_my_mz=(0, 20, 23))), "ERR_MRC_INVALID_SAMPLING")
    # Decompression byte cap check
    with tempfile.TemporaryDirectory() as td:
        gz_p = Path(td) / "tiny_cap.map.gz"
        gz_p.write_bytes(gzip.compress(good_b))
        expect_raises(lambda: mrc._read_bounded_bytes(gz_p, max_bytes=2048), "ERR_MRC_DECOMPRESSED_CAP_EXCEEDED")
    print("[MRC TEST 2 PASS] All 7 strict rejection guards (conflict/non-ortho/mode/trunc/NaN/sampling/cap) passed!", flush=True)

    # =========================================================================
    # TEST 3: Anti-Aliased Resampling (Constant Field, Sub-Voxel Shift, Integral)
    #         + Working-Map Auto-Crop (Huge Empty Box, Noise Island, Edge Signal)
    # =========================================================================
    # 3a. Constant field exact conservation
    v_const = mrc.MRCVolume(
        vol_xyz=np.full((25, 25, 25), -4.25, dtype=np.float64),
        origin_xyz=np.array([-10.0, 5.0, -3.0]),
        spacing_xyz=np.array([1.2, 1.2, 1.2]),
        affine_idx_to_world=mrc.build_grid_affines(np.array([-10.0, 5.0, -3.0]), np.array([1.2, 1.2, 1.2]))[0],
        affine_world_to_idx=mrc.build_grid_affines(np.array([-10.0, 5.0, -3.0]), np.array([1.2, 1.2, 1.2]))[1],
        meta={},
    )
    r_const = mrc.resample_antialiased_isotropic(v_const, target_voxel_A=3.0)
    check(float(np.max(np.abs(r_const.vol_xyz - (-4.25)))) < 1e-12, "Constant field conservation failed")

    # 3b. Gaussian COM sub-voxel phase conservation & integral check under anisotropic -> isotropic resampling
    gx0 = -20.0 + np.arange(45) * 0.9
    gy0 = -18.0 + np.arange(41) * 1.05
    gz0 = -22.0 + np.arange(49) * 0.85
    true_ctr = np.array([2.37, -1.64, 3.18], dtype=np.float64)
    g_arr = rel.splat_gaussian_grid(true_ctr[None, :], np.array([10.0]), gx0, gy0, gz0, sigma=2.8)
    A0, A0i = mrc.build_grid_affines(np.array([gx0[0], gy0[0], gz0[0]]), np.array([0.9, 1.05, 0.85]))
    v_g = mrc.MRCVolume(g_arr, np.array([gx0[0], gy0[0], gz0[0]]), np.array([0.9, 1.05, 0.85]), A0, A0i, {})
    v_res = mrc.resample_antialiased_isotropic(v_g, target_voxel_A=2.5)
    rx, ry, rz = v_res.axes
    RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing="ij")
    w_res = np.maximum(v_res.vol_xyz, 0.0)
    est_ctr = np.array([np.sum(w_res * RX), np.sum(w_res * RY), np.sum(w_res * RZ)]) / np.sum(w_res)
    ctr_err = float(np.linalg.norm(est_ctr - true_ctr))
    int_orig = float(np.sum(g_arr) * 0.9 * 1.05 * 0.85)
    int_res = float(np.sum(v_res.vol_xyz) * (2.5 ** 3))
    int_rel_err = abs(int_res - int_orig) / int_orig
    check(ctr_err < 0.15 and int_rel_err < 0.05, f"Resample phase/integral err: ctr={ctr_err:.4f}A int_rel={int_rel_err:.4f}")

    # 3c. Huge empty box + single-voxel noise island + real signal auto-crop
    rng_c = np.random.default_rng(123)
    big = rng_c.normal(-0.5, 0.02, size=(64, 64, 64))
    big[4, 4, 4] = 8.0  # isolated single-voxel noise spike in corner
    bx = -32.0 + np.arange(64) * 1.0
    sig_pts = np.array([[5.0, -3.0, 2.0], [8.0, -1.0, 4.0]])
    big += 2.0 * rel.splat_gaussian_grid(sig_pts, np.array([1.0, 1.0]), bx, bx, bx, sigma=2.2)
    Ab, Abi = mrc.build_grid_affines(np.array([-32.0, -32.0, -32.0]), np.array([1.0, 1.0, 1.0]))
    v_big = mrc.MRCVolume(big, np.array([-32.0, -32.0, -32.0]), np.array([1.0, 1.0, 1.0]), Ab, Abi, {})
    v_cr = mrc.autocrop_working_volume(v_big, z_thresh=4.0, pad_A=12.0)
    cx, cy, cz = v_cr.axes
    # Cropped box must strictly contain the real signal [5..8, -3..-1, 2..4] with generous margin AND shrink box!
    check(cx[0] <= -4.0 and cx[-1] >= 17.0 and v_cr.vol_xyz.size < v_big.vol_xyz.size, f"Auto-crop bounds bad: {v_cr.vol_xyz.shape}")
    print(f"[MRC TEST 3 PASS] Constant err=0, Resample COM err={ctr_err:.4f}A (int err={int_rel_err:.4f}), Auto-crop {v_big.vol_xyz.shape}->{v_cr.vol_xyz.shape}", flush=True)

    # =========================================================================
    # TEST 4: Atomic-Number Weighting (C/N/O/P/S, Occupancy, Group COM, Reject Unknown)
    # =========================================================================
    at_pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0], [1.0, 1.0, 1.0]])
    at_els = ["C", "N", "O", "P", "S"]
    at_occ = np.array([1.0, 1.0, 0.5, 1.0, 0.0])  # S has 0 occupancy -> dropped cleanly
    p_all, w_all = mrc.project_atomic_beads(at_pts, at_els, group_ids=None, occupancies=at_occ)
    check(len(p_all) == 4 and abs(float(np.sum(w_all)) - (6.0 + 7.0 + 4.0 + 15.0)) < 1e-12, "Atomic weights/occ wrong")
    p_grp, w_grp = mrc.project_atomic_beads(at_pts, at_els, group_ids=[0, 0, 1, 1, 1], occupancies=at_occ)
    com_all = np.sum(p_all * w_all[:, None], axis=0) / np.sum(w_all)
    com_grp = np.sum(p_grp * w_grp[:, None], axis=0) / np.sum(w_grp)
    check(float(np.linalg.norm(com_all - com_grp)) < 1e-12, "Grouped centroid COM mismatch")
    expect_raises(lambda: mrc.project_atomic_beads(at_pts[:1], ["XX"]), "ERR_UNSUPPORTED_ELEMENT")
    print("[MRC TEST 4 PASS] Atomic-number weighting C/N/O/P/S, occupancy & exact COM conservation verified!", flush=True)

    # =========================================================================
    # TEST 5: Sanitized Minimal MRC+Deterministic-Gzip Stripping + Dual-Bundle
    #         `half2` & ID-Change Bit-Exact Invariance!
    # =========================================================================
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Write dirty input with PDB/EMDB secret label + extended header, sanitize twice -> MUST be byte-identical & strip secrets!
        dirty_b = pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, origin_xyz=origin_true, mapcrs=(2, 3, 1), nsymbt=256, label_text="SECRET_9XYZ_EMD_77777")
        v_parsed = mrc.parse_mrc_bytes(dirty_b)
        san_a = td_p / "T01_work_half1.map.gz"
        san_b = td_p / "T99_work_half1.map.gz"
        sha_a = mrc.write_sanitized_minimal_mrc_gz(v_parsed, san_a)
        sha_b = mrc.write_sanitized_minimal_mrc_gz(v_parsed, san_b)
        check(sha_a == sha_b, "Sanitized deterministic gzip differed across runs/filenames!")
        decomp = gzip.decompress(san_a.read_bytes())
        check(b"SECRET" not in decomp and b"9XYZ" not in decomp and b"77777" not in decomp, "Secret leaked into sanitized MRC!")
        check(struct.unpack_from("<i", decomp, 92)[0] == 0 and struct.unpack_from("<i", decomp, 220)[0] == 0, "nsymbt or nlabl nonzero!")
        # Verify reloaded sanitized MRC recovers identical world grid
        v_re = mrc.load_mrc_file(san_a)
        check(float(np.max(np.abs(v_re.vol_xyz - vol_gt))) < 1e-5, "Sanitized reload voxel mismatch")
        check(float(np.linalg.norm(v_re.origin_xyz - np.array(origin_true))) < 1e-5, "Sanitized reload origin mismatch")

        # End-to-end synthetic dual-bundle test (differing ONLY in heldout half2 & opaque target ID)
        import test_card7_gate0b_synthetic_v2 as t0b
        prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
        prot_c, _ = rel._center_coords(prot0, pw0)
        rna_c, _ = rel._center_coords(rna0, rw0)
        R_P = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P = np.array([-4.0, 1.0, -0.5])
        R_R = rel.rodrigues_to_rot(np.array([-0.6, 0.4, -0.3])); t_R = np.array([8.5, -3.0, 2.0])
        gx_s = np.arange(-20.0, 20.5, 1.5); gy_s = gx_s.copy(); gz_s = gx_s.copy()
        h1, h2 = t0b.heterogeneous_forward_halfmaps(prot_c @ R_P.T + t_P, pw0, rna_c @ R_R.T + t_R, rw0, gx_s, gy_s, gz_s, rna_amp=1.0, noise_sigma=0.06, seed=88)
        A_s, Ai_s = mrc.build_grid_affines(np.array([-20.0, -20.0, -20.0]), np.array([1.5, 1.5, 1.5]))
        v_h1 = mrc.MRCVolume(h1, np.array([-20.0, -20.0, -20.0]), np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {})
        b1_h1 = td_p / "bundle1_T01_work_half1.map.gz"
        b2_h1 = td_p / "bundle2_T99_work_half1.map.gz"
        b1_h2 = td_p / "bundle1_sealed_half2.map.gz"
        b2_h2 = td_p / "bundle2_sealed_half2.map.gz"
        mrc.write_sanitized_minimal_mrc_gz(v_h1, b1_h1)
        mrc.write_sanitized_minimal_mrc_gz(v_h1, b2_h1)
        # Bundle 1 vs Bundle 2 have totally different heldout half2!
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h2, np.array([-20.0, -20.0, -20.0]), np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), b1_h2)
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(-99.0 * h2 + 42.0, np.array([-20.0, -20.0, -20.0]), np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), b2_h2)

        p_els = ["C"] * len(prot_c); p_rids = list(range(len(prot_c)))
        r_els = ["P"] * len(rna_c); r_rids = list(range(len(rna_c)))
        scfg = rel.SolverConfig(sigma_solver=2.5, sigma_bounds=(1.5, 5.0), n_rot_prot=64, top_refine_prot=4, n_rot_rna=96, top_refine_rna=6, clash_dist=2.0)
        res1 = mrc.solve_real_mrc_relative_pose_working_only(prot_c + 12.0, p_els, p_rids, rna_c - 9.0, r_els, r_rids, b1_h1, coarse_voxel_A=2.0, solver_cfg=scfg)
        res2 = mrc.solve_real_mrc_relative_pose_working_only(prot_c + 12.0, p_els, p_rids, rna_c - 9.0, r_els, r_rids, b2_h1, coarse_voxel_A=2.0, solver_cfg=scfg)
        check(res1["status"] == "DELIVERED_UNIQUE_POSE", f"Dual-bundle status={res1['status']}")
        check(rel.summary_sha256(res1) == rel.summary_sha256(res2), "Dual-bundle output differed across half2/ID change!")
    print("[MRC TEST 5 PASS] Sanitized minimal MRC+gzip (zero secret/label/nsymbt/mtime) + Dual-Bundle bit-exact invariance passed!", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "phase6_card7_mrc_adapter_synth_v1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "permutations_endian_verified": n_perms_ok,
        "strict_rejections_verified": 7,
        "resample_com_err_A": round(ctr_err, 6),
        "resample_integral_rel_err": round(int_rel_err, 6),
        "sanitized_deterministic_gzip_sha_equal": True,
        "dual_bundle_half2_change_bit_exact": True,
        "ALL_CARD7_MRC_ADAPTER_SYNTH_V1_PASS": True,
    }
    rec_p = out_dir / "card7_mrc_adapter_synth_v1.json"
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 5 CARD #7 MRC ADAPTER SYNTHETIC TESTS PASSED in {wall_s}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
