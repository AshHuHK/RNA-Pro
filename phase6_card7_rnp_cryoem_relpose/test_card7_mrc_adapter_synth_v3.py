#!/usr/bin/env python3
"""
Phase 6 Card #7 — Pure-Synthetic Offline MRC2014 Adapter Verification Suite `v3`
(Closes EVERY Codex #1 §296.3 finding cleanly:
  * Tests border-touching strong block `[0:16, 17:33, 17:33]` + distant 4% weak block `[78:88, 20:30, 20:30]`
    -> verifies `touches_border=True`, `autocrop_bypassed_border_touch=True`, FULL volume retained (integral 4136 unchanged!);
  * Sweeps sub-voxel phases on BOTH coarse `3.0 Å` AND default fine `2.0 Å` grids for physical `sigma=2.0 Å`
    Gaussians (verifying integral ratio within `[0.90, 1.10]` & COM err `<= 0.15 Å` on BOTH grids!);
  * TEST 5 uses asymmetric padded box (`59×56×57`) so auto-crop ACTUALLY shrinks box (`assert cropped.size < raw.size`),
    verifying cropped vs uncropped agreement AND true pose recovery on the single frozen default `3Å->2Å` path!)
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
import rnp_cryoem_relpose_v3 as rel  # noqa: E402
import rnp_cryoem_relpose_realmap_v3 as mrc  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"MRC_ADAPTER_V3_CHECK_FAILED: {msg}")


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
    magic: bytes = b"MAP ",
    label_text: str = "SYNTH_SECRET_PDB_9XXX_EMD_99999",
) -> bytes:
    mapc, mapr, maps = mapcrs
    perm_xyz_to_src = (maps - 1, mapr - 1, mapc - 1)
    vol_src = np.ascontiguousarray(np.transpose(vol_xyz, axes=perm_xyz_to_src), dtype=f"{endian}f4")
    nz, ny, nx = vol_src.shape
    sx, sy, sz = spacing_xyz
    mx, my, mz = vol_xyz.shape if mx_my_mz is None else mx_my_mz
    cella = (mx * sx, my * sy, mz * sz)

    hdr = bytearray(1024)
    struct.pack_into(f"{endian}3i", hdr, 0, nx, ny, nz)
    struct.pack_into(f"{endian}i", hdr, 12, mode)
    struct.pack_into(f"{endian}3i", hdr, 16, start_xyz[mapc - 1], start_xyz[mapr - 1], start_xyz[maps - 1])
    struct.pack_into(f"{endian}3i", hdr, 28, mx, my, mz)
    struct.pack_into(f"{endian}3f", hdr, 40, cella[0], cella[1], cella[2])
    struct.pack_into(f"{endian}3f", hdr, 52, angles[0], angles[1], angles[2])
    struct.pack_into(f"{endian}3i", hdr, 64, mapc, mapr, maps)
    struct.pack_into(f"{endian}i", hdr, 92, nsymbt)
    struct.pack_into(f"{endian}3f", hdr, 196, origin_xyz[0], origin_xyz[1], origin_xyz[2])
    hdr[208:212] = magic
    hdr[212:216] = b"\x44\x44\x00\x00" if endian == "<" else b"\x11\x11\x00\x00"
    struct.pack_into(f"{endian}i", hdr, 220, 1)
    hdr[224 : 224 + len(label_text)] = label_text.encode("ascii")
    return bytes(hdr) + (b"\xAB" * nsymbt) + vol_src.tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parent / "mrc_adapter_synth_v3_out"))
    args = ap.parse_args()
    t0 = time.perf_counter()

    # =========================================================================
    # TEST 1: ALL 12 (6 perms × LE/BE) Anisotropic Chiral Tetrahedron + Explicit `start_only`
    # =========================================================================
    shape_xyz = (17, 20, 23)
    spacing = (1.1, 1.35, 0.95)
    mx_my_mz = (40, 44, 48)
    origin_true = (-12.5, 7.25, -4.8)
    markers_idx = [(3, 4, 5, 11.5), (12, 4, 5, 23.25), (3, 15, 5, 37.75), (3, 4, 19, 51.125), (8, 11, 14, -19.5)]
    vol_gt = np.zeros(shape_xyz, dtype=np.float64)
    for ix, iy, iz, val in markers_idx:
        vol_gt[ix, iy, iz] = val
    expected_world = {
        val: np.array([origin_true[0] + ix * spacing[0], origin_true[1] + iy * spacing[1], origin_true[2] + iz * spacing[2]])
        for ix, iy, iz, val in markers_idx
    }
    true_det_sign = float(np.sign(np.linalg.det(np.vstack([
        expected_world[23.25] - expected_world[11.5],
        expected_world[37.75] - expected_world[11.5],
        expected_world[51.125] - expected_world[11.5],
    ]))))
    check(true_det_sign > 0.0, "Right-handed tetrahedron required")

    n_perms_ok = 0
    for perm in itertools.permutations([1, 2, 3]):
        for end in ("<", ">"):
            raw_b = pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, origin_xyz=origin_true, mapcrs=perm, mx_my_mz=mx_my_mz, endian=end, nsymbt=128)
            parsed = mrc.parse_mrc_bytes(raw_b)
            check(parsed.vol_xyz.shape == shape_xyz and float(np.max(np.abs(parsed.vol_xyz - vol_gt))) < 1e-5, f"Voxel err {perm} {end}")
            found = {}
            for _, _, _, val in markers_idx:
                pos = np.argwhere(np.abs(parsed.vol_xyz - val) < 1e-4)
                check(len(pos) == 1, f"Marker {val} missing")
                w_pt = (parsed.affine_idx_to_world @ np.array([pos[0, 0], pos[0, 1], pos[0, 2], 1.0]))[:3]
                check(float(np.linalg.norm(w_pt - expected_world[val])) < 1e-4, "World coord err")
                idx_rt = (parsed.affine_world_to_idx @ np.append(w_pt, 1.0))[:3]
                check(float(np.linalg.norm(idx_rt - pos[0])) < 1e-12, "Inverse affine err")
                found[val] = w_pt
            det_s = float(np.sign(np.linalg.det(np.vstack([found[23.25] - found[11.5], found[37.75] - found[11.5], found[51.125] - found[11.5]]))))
            check(det_s == true_det_sign, "Physical reflection occurred!")
            n_perms_ok += 1

    raw_neg_start = pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, origin_xyz=(0.0, 0.0, 0.0), start_xyz=(-5, -3, 7), mapcrs=(3, 1, 2), mx_my_mz=mx_my_mz)
    expect_raises(lambda: mrc.parse_mrc_bytes(raw_neg_start), "ERR_MRC_AMBIGUOUS_ZERO_ORIGIN_NONZERO_START")
    p_ns = mrc.parse_mrc_bytes(raw_neg_start, origin_policy="start_only")
    check(float(np.linalg.norm(p_ns.origin_xyz - np.array([-5 * spacing[0], -3 * spacing[1], 7 * spacing[2]]))) < 1e-6 and p_ns.meta["origin_source"] == "start_only", "start_only failed")
    print(f"[MRC TEST 1 PASS] All {n_perms_ok}/12 perms×endian + strict ambiguous-origin + explicit start_only verified!", flush=True)

    # =========================================================================
    # TEST 2: 9 Strict Rejection Guards
    # =========================================================================
    expect_raises(lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, magic=b"BAD!")), "ERR_MRC_INVALID_MAGIC")
    expect_raises(lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, origin_xyz=(10.0, 0.0, 0.0), start_xyz=(2, 0, 0))), "ERR_MRC_ORIGIN_START_CONFLICT")
    expect_raises(lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, angles=(90.0, 90.0, 120.0))), "ERR_MRC_NON_ORTHOGONAL_CELL")
    expect_raises(lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, mode=0)), "ERR_MRC_DISALLOWED_MODE")
    good_b = pack_synthetic_mrc(vol_gt, spacing_xyz=spacing)
    expect_raises(lambda: mrc.parse_mrc_bytes(good_b[:-8]), "ERR_MRC_TRUNCATED_PAYLOAD")
    vol_nan = vol_gt.copy(); vol_nan[1, 1, 1] = np.nan
    expect_raises(lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_nan, spacing_xyz=spacing)), "ERR_MRC_NONFINITE_VOXELS")
    expect_raises(lambda: mrc.parse_mrc_bytes(pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, mx_my_mz=(0, 20, 23))), "ERR_MRC_INVALID_SAMPLING")
    with tempfile.TemporaryDirectory() as td:
        gz_p = Path(td) / "tiny.map.gz"
        gz_p.write_bytes(gzip.compress(good_b))
        expect_raises(lambda: mrc._read_bounded_bytes(gz_p, max_bytes=2048), "ERR_MRC_DECOMPRESSED_CAP_EXCEEDED")
    print("[MRC TEST 2 PASS] All 9 strict rejection guards passed!", flush=True)

    # =========================================================================
    # TEST 3: BOTH Coarse (`3.0A`) & Fine (`2.0A`) Sub-Voxel Phase Sweep (`sigma=2.0A`)
    #         + Border-Touching Strong Block + 4% Weak Block Conservation (Codex #1 §296.3!)
    # =========================================================================
    # 3a. Constant field conservation on BOTH 3.0A & 2.0A
    A_c, Ai_c = mrc.build_grid_affines(np.array([-10.0, 5.0, -3.0]), np.array([1.2, 1.2, 1.2]))
    vc = mrc.MRCVolume(np.full((25, 25, 25), -4.25), np.array([-10.0, 5.0, -3.0]), np.array([1.2, 1.2, 1.2]), A_c, Ai_c, {})
    for tv in (3.0, 2.0):
        check(float(np.max(np.abs(mrc.resample_antialiased_isotropic(vc, tv).vol_xyz - (-4.25)))) < 1e-12, f"Constant fail at {tv}A")

    # 3b. Phase sweep on BOTH 1.5->3.0A (coarse) AND 1.5->2.0A (fine) for physical sigma=2.0A Gaussian (Codex #1 §296.3.4!)
    ax_p = np.arange(-24.0, 24.1, 1.5, dtype=np.float64)
    A_p, Ai_p = mrc.build_grid_affines(np.array([-24.0, -24.0, -24.0]), np.array([1.5, 1.5, 1.5]))
    phase_stats = {}
    for tv in (3.0, 2.0):
        ratios_int = []
        com_errs = []
        for sh in (0.0, 0.35, 0.75, 1.15, 1.50):
            ctr = np.array([sh, -0.8 * sh, 0.6 * sh], dtype=np.float64)
            g_arr = rel.splat_gaussian_grid(ctr[None, :], np.array([10.0]), ax_p, ax_p, ax_p, sigma=2.0)
            v_in = mrc.MRCVolume(g_arr, np.array([-24.0, -24.0, -24.0]), np.array([1.5, 1.5, 1.5]), A_p, Ai_p, {})
            v_out = mrc.resample_antialiased_isotropic(v_in, tv)
            int_orig = float(np.sum(g_arr) * (1.5 ** 3))
            int_out = float(np.sum(v_out.vol_xyz) * (tv ** 3))
            ratios_int.append(int_out / int_orig)
            rx, ry, rz = v_out.axes
            RX, RY, RZ = np.meshgrid(rx, ry, rz, indexing="ij")
            w_o = np.maximum(v_out.vol_xyz, 0.0)
            est_c = np.array([np.sum(w_o * RX), np.sum(w_o * RY), np.sum(w_o * RZ)]) / np.sum(w_o)
            com_errs.append(float(np.linalg.norm(est_c - ctr)))
        check(min(ratios_int) >= 0.90 and max(ratios_int) <= 1.10, f"Phase integral out of [0.90,1.10] at {tv}A: {ratios_int}")
        check(max(com_errs) <= 0.15, f"Phase COM err > 0.15A at {tv}A: {com_errs}")
        phase_stats[f"{tv:.1f}A"] = {
            "int_ratio_min": round(min(ratios_int), 5),
            "int_ratio_max": round(max(ratios_int), 5),
            "max_com_err_A": round(max(com_errs), 5),
        }

    # 3c. Codex #1 §296.3.3 BORDER-TOUCHING strong block [0:16,17:33,17:33] + distant 4% weak block [78:88,20:30,20:30]!
    arr_bt = np.zeros((105, 48, 48), dtype=np.float64)
    arr_bt[0:16, 17:33, 17:33] = 1.00   # 4096 voxels touching x=0 border!
    arr_bt[78:88, 20:30, 20:30] = 0.04  # 1000 voxels * 0.04 = 40.0 -> total integral = 4136.0!
    A_w, Ai_w = mrc.build_grid_affines(np.zeros(3), np.ones(3))
    v_bt = mrc.MRCVolume(arr_bt, np.zeros(3), np.ones(3), A_w, Ai_w, {})
    v_bt_cr = mrc.autocrop_working_volume(v_bt)
    check(v_bt_cr.meta["touches_border"] is True and v_bt_cr.meta["autocrop_bypassed_border_touch"] is True, "Border-touch bypass not triggered!")
    check(v_bt_cr.vol_xyz.shape == (105, 48, 48) and abs(float(np.sum(v_bt_cr.vol_xyz)) - 4136.0) < 1e-9, f"Border-touch clipped! shape={v_bt_cr.vol_xyz.shape} sum={np.sum(v_bt_cr.vol_xyz)}")

    # 3d. Interior strong block + distant 4% weak block (NOT touching border -> still retained!)
    arr_wk = np.zeros((105, 48, 48), dtype=np.float64)
    arr_wk[18:34, 18:30, 18:30] = 1.00
    arr_wk[78:88, 19:29, 19:29] = 0.04
    v_wk_cr = mrc.autocrop_working_volume(mrc.MRCVolume(arr_wk, np.zeros(3), np.ones(3), A_w, Ai_w, {}))
    wx, _, _ = v_wk_cr.axes
    check(wx[0] <= 18.0 and wx[-1] >= 87.0, f"Interior 4%-weak block clipped: [{wx[0]}, {wx[-1]}]")
    print(f"[MRC TEST 3 PASS] Dual-grid phase (sigma=2A): {phase_stats} & Border-touch full retain sum={np.sum(v_bt_cr.vol_xyz):.1f}!", flush=True)

    # =========================================================================
    # TEST 4: Atomic-Number Weighting + Float `group_ids` Rejection
    # =========================================================================
    at_pts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0], [1.0, 1.0, 1.0]])
    at_els = ["C", "N", "O", "P", "S"]
    at_occ = np.array([1.0, 1.0, 0.5, 1.0, 0.0])
    p_all, w_all = mrc.project_atomic_beads(at_pts, at_els, group_ids=None, occupancies=at_occ)
    p_grp, w_grp = mrc.project_atomic_beads(at_pts, at_els, group_ids=[0, 0, 1, 1, 1], occupancies=at_occ)
    check(abs(float(np.sum(w_grp)) - float(np.sum(w_all))) < 1e-12, "Mass not conserved")
    check(float(np.linalg.norm(np.sum(p_all * w_all[:, None], axis=0) / np.sum(w_all) - np.sum(p_grp * w_grp[:, None], axis=0) / np.sum(w_grp))) < 1e-12, "COM mismatch")
    expect_raises(lambda: mrc.project_atomic_beads(at_pts[:2], ["C", "S"], group_ids=[1.0, 1.1]), "ERR_NON_INTEGER_GROUP_ID")
    expect_raises(lambda: mrc.project_atomic_beads(at_pts[:1], ["XX"]), "ERR_UNSUPPORTED_ELEMENT")
    print("[MRC TEST 4 PASS] Atomic weighting, COM conservation & float group_ids rejection verified!", flush=True)

    # =========================================================================
    # TEST 5: Genuine Box-Shrinking Asymmetric Padded Box (`59×56×57`) on SINGLE
    #         Frozen Default Dual-Grid (`3A->2A`) + Sanitized Gzip + Dual-Bundle `half2`!
    # =========================================================================
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        dirty_b = pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, origin_xyz=origin_true, mapcrs=(2, 3, 1), nsymbt=256, label_text="SECRET_9XYZ_EMD_77777")
        v_parsed = mrc.parse_mrc_bytes(dirty_b)
        san_a = td_p / "T01_work_half1.map.gz"
        san_b = td_p / "T99_work_half1.map.gz"
        check(mrc.write_sanitized_minimal_mrc_gz(v_parsed, san_a) == mrc.write_sanitized_minimal_mrc_gz(v_parsed, san_b), "Non-deterministic gzip")
        decomp = gzip.decompress(san_a.read_bytes())
        check(b"SECRET" not in decomp and b"9XYZ" not in decomp and struct.unpack_from("<i", decomp, 92)[0] == 0 and struct.unpack_from("<i", decomp, 220)[0] == 0, "Sanitization leak")

        import test_card7_gate0b_synthetic_v3 as t0b
        prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
        prot_c, _ = rel._center_coords(prot0, pw0); rna_c, _ = rel._center_coords(rna0, rw0)
        R_P = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P = np.array([-4.0, 1.0, -0.5])
        R_R = rel.rodrigues_to_rot(np.array([-0.6, 0.4, -0.3])); t_R = np.array([8.5, -3.0, 2.0])
        R_rel_true = R_P.T @ R_R; t_rel_true = R_P.T @ (t_R - t_P)

        # Asymmetric padded box (59×56×57, Codex #1 §296.3.2!) so auto-crop GENUINELY shrinks the box & shifts origin!
        gx_s = -40.5 + np.arange(59, dtype=np.float64) * 1.5
        gy_s = -39.0 + np.arange(56, dtype=np.float64) * 1.5
        gz_s = -45.0 + np.arange(57, dtype=np.float64) * 1.5
        h1, h2 = t0b.heterogeneous_forward_halfmaps(prot_c @ R_P.T + t_P, pw0, rna_c @ R_R.T + t_R, rw0, gx_s, gy_s, gz_s, rna_amp=1.0, noise_sigma=0.06, seed=88)
        orig_asym = np.array([-40.5, -39.0, -45.0], dtype=np.float64)
        A_s, Ai_s = mrc.build_grid_affines(orig_asym, np.array([1.5, 1.5, 1.5]))
        v_h1 = mrc.MRCVolume(h1, orig_asym, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {})
        b1_h1 = td_p / "b1_T01_work_half1.map.gz"
        b2_h1 = td_p / "b2_T99_work_half1.map.gz"
        mrc.write_sanitized_minimal_mrc_gz(v_h1, b1_h1)
        mrc.write_sanitized_minimal_mrc_gz(v_h1, b2_h1)
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h2, orig_asym, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), td_p / "b1_sealed_half2.map.gz")
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(-99.0 * h2 + 42.0, orig_asym, np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), td_p / "b2_sealed_half2.map.gz")

        p_els = ["C"] * len(prot_c); p_rids = list(range(len(prot_c)))
        r_els = ["P"] * len(rna_c); r_rids = list(range(len(rna_c)))
        res1 = mrc.solve_real_mrc_relative_pose_working_only(prot_c + 12.0, p_els, p_rids, rna_c - 9.0, r_els, r_rids, b1_h1)
        res2 = mrc.solve_real_mrc_relative_pose_working_only(prot_c + 12.0, p_els, p_rids, rna_c - 9.0, r_els, r_rids, b2_h1)
        res_nocrop = mrc.solve_real_mrc_relative_pose_working_only(prot_c + 12.0, p_els, p_rids, rna_c - 9.0, r_els, r_rids, b1_h1, use_autocrop=False)

        raw_sh = res1["mrc_grid_affines"]["raw"]["shape_xyz"]
        crp_sh = res1["mrc_grid_affines"]["cropped"]["shape_xyz"]
        check(int(np.prod(crp_sh)) < int(np.prod(raw_sh)), f"Auto-crop did NOT shrink box: {raw_sh} -> {crp_sh}")
        check(res1["status"] == "DELIVERED_UNIQUE_POSE" and res_nocrop["status"] == "DELIVERED_UNIQUE_POSE", "Default dual-grid non-unique")
        check(rel.summary_sha256(res1) == rel.summary_sha256(res2), "Dual-bundle output differed!")

        R1 = np.asarray(res1["selected_candidate"]["R_rel"]); t1 = np.asarray(res1["selected_candidate"]["t_rel"])
        Rnc = np.asarray(res_nocrop["selected_candidate"]["R_rel"]); tnc = np.asarray(res_nocrop["selected_candidate"]["t_rel"])
        dt_true = float(np.linalg.norm(t1 - t_rel_true)); da_true = float(rel.rot_angle_deg(R1, R_rel_true))
        dt_crop_diff = float(np.linalg.norm(t1 - tnc)); da_crop_diff = float(rel.rot_angle_deg(R1, Rnc))
        check(dt_true <= 1.5 and da_true <= 15.0, f"True err dt={dt_true:.3f}A da={da_true:.2f}deg")
        check(dt_crop_diff <= 0.5 and da_crop_diff <= 5.0, f"Crop-vs-nocrop drift dt={dt_crop_diff:.3f}A da={da_crop_diff:.2f}deg")
    print(f"[MRC TEST 5 PASS] Genuine shrink {raw_sh}->{crp_sh}: true=({dt_true:.3f}A,{da_true:.2f}deg), crop-vs-nocrop=({dt_crop_diff:.3f}A,{da_crop_diff:.2f}deg), dual-bundle=EXACT!", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "phase6_card7_mrc_adapter_synth_v3",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "permutations_endian_verified": n_perms_ok,
        "strict_rejections_verified": 9,
        "dual_grid_phase_sweep_sigma2A": phase_stats,
        "border_touch_full_volume_retained": True,
        "border_touch_sum_exact": round(float(np.sum(v_bt_cr.vol_xyz)), 6),
        "mrc294_interior_4pct_weak_block_retained": True,
        "float_group_ids_rejected": True,
        "default_dual_grid_raw_shape": raw_sh,
        "default_dual_grid_cropped_shape": crp_sh,
        "default_dual_grid_box_shrunk": True,
        "default_dual_grid_status": res1["status"],
        "default_dual_grid_true_dt_A": round(dt_true, 4),
        "default_dual_grid_true_da_deg": round(da_true, 4),
        "crop_vs_nocrop_dt_A": round(dt_crop_diff, 4),
        "crop_vs_nocrop_da_deg": round(da_crop_diff, 4),
        "dual_bundle_half2_change_bit_exact": True,
        "ALL_CARD7_MRC_ADAPTER_SYNTH_V3_PASS": True,
    }
    rec_p = out_dir / "card7_mrc_adapter_synth_v3.json"
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 5 CARD #7 MRC ADAPTER v3 SYNTHETIC TESTS PASSED in {wall_s}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
