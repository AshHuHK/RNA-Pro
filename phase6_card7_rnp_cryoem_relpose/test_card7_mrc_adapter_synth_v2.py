#!/usr/bin/env python3
"""
Phase 6 Card #7 — Pure-Synthetic Offline MRC2014 Adapter Verification Suite `v2`
(Closes EVERY Codex #1 §294.3 finding cleanly:
  * Rejects invalid `MAP ` magic & un-declared `(origin==0, start!=0)` ambiguity;
  * Rejects float/non-integer `group_ids` before indexing;
  * Preserves `mrc294` weak 4%-peak secondary block under auto-crop;
  * Verifies constant-background resampling integral on center/face/corner impulses (no 8.36x blow-up!);
  * Exercises SINGLE frozen default dual-grid `solve_real_mrc_relative_pose_working_only` with ZERO
    test-only grid/config overrides + pre-crop vs post-crop pose invariance + dual-bundle `half2` invariance!)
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
import rnp_cryoem_relpose_realmap_v2 as mrc  # noqa: E402


def check(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise RuntimeError(f"MRC_ADAPTER_V2_CHECK_FAILED: {msg}")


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
    ap.add_argument("--out_dir", type=str, default=str(Path(__file__).resolve().parent / "mrc_adapter_synth_v2_out"))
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

    # Ambiguous (origin==0, start!=0) MUST REJECT under default `strict_declared`, and PASS only under explicit `start_only`!
    raw_neg_start = pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, origin_xyz=(0.0, 0.0, 0.0), start_xyz=(-5, -3, 7), mapcrs=(3, 1, 2), mx_my_mz=mx_my_mz)
    expect_raises(lambda: mrc.parse_mrc_bytes(raw_neg_start), "ERR_MRC_AMBIGUOUS_ZERO_ORIGIN_NONZERO_START")
    p_ns = mrc.parse_mrc_bytes(raw_neg_start, origin_policy="start_only")
    exp_ns = np.array([-5 * spacing[0], -3 * spacing[1], 7 * spacing[2]])
    check(float(np.linalg.norm(p_ns.origin_xyz - exp_ns)) < 1e-6 and p_ns.meta["origin_source"] == "start_only", "start_only failed")
    print(f"[MRC TEST 1 PASS] All {n_perms_ok}/12 perms×endian + strict ambiguous-origin rejection + explicit start_only verified!", flush=True)

    # =========================================================================
    # TEST 2: 9 Strict Rejection Guards (incl. Invalid MAP magic & Ambiguous Origin!)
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
    print("[MRC TEST 2 PASS] All 9 strict rejection guards (magic/ambig/conflict/non-ortho/mode/trunc/NaN/sampling/cap) passed!", flush=True)

    # =========================================================================
    # TEST 3: Constant-Cval Resampling (Center/Face/Corner Impulse Integral!)
    #         + `mrc294` Weak 4%-Peak Secondary Block Retention Under Auto-Crop!
    # =========================================================================
    # 3a. Constant field exact conservation
    A_c, Ai_c = mrc.build_grid_affines(np.array([-10.0, 5.0, -3.0]), np.array([1.2, 1.2, 1.2]))
    r_const = mrc.resample_antialiased_isotropic(mrc.MRCVolume(np.full((25, 25, 25), -4.25), np.array([-10.0, 5.0, -3.0]), np.array([1.2, 1.2, 1.2]), A_c, Ai_c, {}), 3.0)
    check(float(np.max(np.abs(r_const.vol_xyz - (-4.25)))) < 1e-12, "Constant field conservation failed")

    # 3b. Center / Face / Corner unit impulse integral check (Codex #1 §294.3: no 8.36x nearest-padding blow-up!)
    A_i, Ai_i = mrc.build_grid_affines(np.zeros(3), np.ones(3))
    imp_ints = {}
    for lbl, idx in [("center", (15, 15, 15)), ("face", (0, 15, 15)), ("corner", (0, 0, 0))]:
        arr = np.zeros((31, 31, 31), dtype=np.float64)
        arr[idx] = 1.0
        r_imp = mrc.resample_antialiased_isotropic(mrc.MRCVolume(arr, np.zeros(3), np.ones(3), A_i, Ai_i, {}), 3.0)
        imp_ints[lbl] = float(np.sum(r_imp.vol_xyz) * (3.0 ** 3))
    # With zero background padding, corner/face integrals MUST stay <= 1.25 (not 2.13 / 8.36!)
    check(0.8 <= imp_ints["center"] <= 1.2 and imp_ints["face"] <= 1.2 and imp_ints["corner"] <= 1.2, f"Boundary impulse blow-up: {imp_ints}")

    # 3c. `mrc294` weak 4%-peak secondary block retention (105×48×48, strong x=18..33, weak 4% x=78..87!)
    arr_weak = np.zeros((105, 48, 48), dtype=np.float64)
    arr_weak[18:34, 18:30, 18:30] = 1.00
    arr_weak[78:88, 19:29, 19:29] = 0.04  # 1000-voxel weak 4% secondary block!
    A_w, Ai_w = mrc.build_grid_affines(np.zeros(3), np.ones(3))
    v_weak = mrc.MRCVolume(arr_weak, np.zeros(3), np.ones(3), A_w, Ai_w, {})
    v_weak_cr = mrc.autocrop_working_volume(v_weak)
    wx, _, _ = v_weak_cr.axes
    check(wx[0] <= 18.0 and wx[-1] >= 87.0, f"mrc294 weak 4% block CLIPPED! cropped x=[{wx[0]}, {wx[-1]}]")
    print(f"[MRC TEST 3 PASS] Impulse integrals={ {k: round(v, 3) for k, v in imp_ints.items()} } (no blow-up!) & mrc294 4%-weak block RETAINED x=[{wx[0]:.0f},{wx[-1]:.0f}]!", flush=True)

    # =========================================================================
    # TEST 4: Atomic-Number Weighting + Float `group_ids` Rejection (Codex #1 §294.3!)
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
    # TEST 5: SINGLE Frozen Default Dual-Grid Path (`3.0A -> 2.0A`, ZERO Override!)
    #         + Pre-Crop vs Post-Crop Pose Invariance + Sanitized Gzip + Dual-Bundle `half2`!
    # =========================================================================
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        dirty_b = pack_synthetic_mrc(vol_gt, spacing_xyz=spacing, origin_xyz=origin_true, mapcrs=(2, 3, 1), nsymbt=256, label_text="SECRET_9XYZ_EMD_77777")
        v_parsed = mrc.parse_mrc_bytes(dirty_b)
        san_a = td_p / "T01_work_half1.map.gz"
        san_b = td_p / "T99_work_half1.map.gz"
        check(mrc.write_sanitized_minimal_mrc_gz(v_parsed, san_a) == mrc.write_sanitized_minimal_mrc_gz(v_parsed, san_b), "Non-deterministic sanitized gzip")
        decomp = gzip.decompress(san_a.read_bytes())
        check(b"SECRET" not in decomp and b"9XYZ" not in decomp and struct.unpack_from("<i", decomp, 92)[0] == 0 and struct.unpack_from("<i", decomp, 220)[0] == 0, "Sanitization leak")

        import test_card7_gate0b_synthetic_v3 as t0b
        prot0, pw0, rna0, rw0 = t0b.make_asymmetric_protein_and_rna()
        prot_c, _ = rel._center_coords(prot0, pw0); rna_c, _ = rel._center_coords(rna0, rw0)
        R_P = rel.rodrigues_to_rot(np.array([0.3, -0.5, 0.4])); t_P = np.array([-4.0, 1.0, -0.5])
        R_R = rel.rodrigues_to_rot(np.array([-0.6, 0.4, -0.3])); t_R = np.array([8.5, -3.0, 2.0])
        R_rel_true = R_P.T @ R_R; t_rel_true = R_P.T @ (t_R - t_P)

        # Build larger 1.5A box with empty solvent margin to test BOTH default cropped AND uncropped invariance!
        gx_s = np.arange(-27.0, 27.5, 1.5); gy_s = gx_s.copy(); gz_s = gx_s.copy()
        h1, h2 = t0b.heterogeneous_forward_halfmaps(prot_c @ R_P.T + t_P, pw0, rna_c @ R_R.T + t_R, rw0, gx_s, gy_s, gz_s, rna_amp=1.0, noise_sigma=0.06, seed=88)
        A_s, Ai_s = mrc.build_grid_affines(np.array([-27.0, -27.0, -27.0]), np.array([1.5, 1.5, 1.5]))
        v_h1 = mrc.MRCVolume(h1, np.array([-27.0, -27.0, -27.0]), np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {})
        b1_h1 = td_p / "b1_T01_work_half1.map.gz"
        b2_h1 = td_p / "b2_T99_work_half1.map.gz"
        mrc.write_sanitized_minimal_mrc_gz(v_h1, b1_h1)
        mrc.write_sanitized_minimal_mrc_gz(v_h1, b2_h1)
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(h2, np.array([-27.0, -27.0, -27.0]), np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), td_p / "b1_sealed_half2.map.gz")
        mrc.write_sanitized_minimal_mrc_gz(mrc.MRCVolume(-99.0 * h2 + 42.0, np.array([-27.0, -27.0, -27.0]), np.array([1.5, 1.5, 1.5]), A_s, Ai_s, {}), td_p / "b2_sealed_half2.map.gz")

        p_els = ["C"] * len(prot_c); p_rids = list(range(len(prot_c)))
        r_els = ["P"] * len(rna_c); r_rids = list(range(len(rna_c)))
        # EXACT FROZEN DEFAULT PATH (ZERO custom grid/config overrides!)
        res1 = mrc.solve_real_mrc_relative_pose_working_only(prot_c + 12.0, p_els, p_rids, rna_c - 9.0, r_els, r_rids, b1_h1)
        res2 = mrc.solve_real_mrc_relative_pose_working_only(prot_c + 12.0, p_els, p_rids, rna_c - 9.0, r_els, r_rids, b2_h1)
        res_nocrop = mrc.solve_real_mrc_relative_pose_working_only(prot_c + 12.0, p_els, p_rids, rna_c - 9.0, r_els, r_rids, b1_h1, use_autocrop=False)
        check(res1["status"] == "DELIVERED_UNIQUE_POSE" and res_nocrop["status"] == "DELIVERED_UNIQUE_POSE", f"Default dual-grid status={res1['status']}/{res_nocrop['status']}")
        check(rel.summary_sha256(res1) == rel.summary_sha256(res2), "Dual-bundle output differed!")
        check(set(res1["mrc_grid_affines"].keys()) == {"raw", "cropped", "coarse_3A", "fine_2A"}, "Missing affines")
        # Check BOTH cropped & uncropped recover true relative pose AND agree within 0.5A / 5deg!
        R1 = np.asarray(res1["selected_candidate"]["R_rel"]); t1 = np.asarray(res1["selected_candidate"]["t_rel"])
        Rnc = np.asarray(res_nocrop["selected_candidate"]["R_rel"]); tnc = np.asarray(res_nocrop["selected_candidate"]["t_rel"])
        dt_true = float(np.linalg.norm(t1 - t_rel_true)); da_true = float(rel.rot_angle_deg(R1, R_rel_true))
        dt_crop_diff = float(np.linalg.norm(t1 - tnc)); da_crop_diff = float(rel.rot_angle_deg(R1, Rnc))
        check(dt_true <= 1.5 and da_true <= 15.0, f"Default dual-grid true err dt={dt_true:.3f}A da={da_true:.2f}deg")
        check(dt_crop_diff <= 0.5 and da_crop_diff <= 5.0, f"Pre vs post crop pose drift dt={dt_crop_diff:.3f}A da={da_crop_diff:.2f}deg")
    print(f"[MRC TEST 5 PASS] Default dual-grid (3A->2A, ZERO overrides): true=({dt_true:.3f}A,{da_true:.2f}deg), crop-vs-nocrop=({dt_crop_diff:.3f}A,{da_crop_diff:.2f}deg), dual-bundle=EXACT!", flush=True)

    wall_s = round(time.perf_counter() - t0, 3)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "phase6_card7_mrc_adapter_synth_v2",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_s": wall_s,
        "permutations_endian_verified": n_perms_ok,
        "strict_rejections_verified": 9,
        "impulse_integrals_constant_cval": {k: round(v, 5) for k, v in imp_ints.items()},
        "mrc294_weak_4pct_block_retained": True,
        "float_group_ids_rejected": True,
        "default_dual_grid_status": res1["status"],
        "default_dual_grid_true_dt_A": round(dt_true, 4),
        "default_dual_grid_true_da_deg": round(da_true, 4),
        "crop_vs_nocrop_dt_A": round(dt_crop_diff, 4),
        "crop_vs_nocrop_da_deg": round(da_crop_diff, 4),
        "dual_bundle_half2_change_bit_exact": True,
        "ALL_CARD7_MRC_ADAPTER_SYNTH_V2_PASS": True,
    }
    rec_p = out_dir / "card7_mrc_adapter_synth_v2.json"
    rec_p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n=== ALL 5 CARD #7 MRC ADAPTER v2 SYNTHETIC TESTS PASSED in {wall_s}s! ===")
    print(f"Receipt: {rec_p} (sha256={hashlib.sha256(rec_p.read_bytes()).hexdigest()[:16]}...)")


if __name__ == "__main__":
    main()
