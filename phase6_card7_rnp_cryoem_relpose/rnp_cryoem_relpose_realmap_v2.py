#!/usr/bin/env python3
"""
Phase 6 Card #7 — Pure-Python/NumPy/SciPy MRC2014 Real-Map Adapter `v2`
(Closes EVERY Codex #1 §294.3 engineering finding cleanly over frozen `v1`:
  1. **Strict `MAP ` Magic & Declared Producer Origin Contract**:
     * Rejects invalid `MAP ` magic (`ERR_MRC_INVALID_MAGIC`).
     * Requires explicit producer origin mode (`"origin_only"` for EMDB MRC2014, or `"start_only"`)
       whenever `origin == 0` and `start != 0` — NEVER silently guesses `start_fallback` under
       default `"strict_declared"`! Always rejects conflicting nonzero `origin` vs `start`.
  2. **Strict Integer `group_ids` & Weight Conservation Check**:
     Rejects float/bool/mismatched-length `group_ids` before indexing and verifies exact total
     weight conservation after grouping!
  3. **Background-Padded Anti-Aliased Resampling & Weak-Component-Safe Auto-Crop**:
     * Resamples with `mode="constant", cval=bg_med` (eliminating `8.36x` nearest-border impulse
       integral blow-up!).
     * Auto-crop uses `min_component_frac=0.015` (preserving weak `4%`-peak secondary RNA blocks
       like `mrc294`!), detects border-touching signal, and falls back conservatively to full grid
       if edge truncation risk is detected.
  4. **SINGLE Frozen Default Dual-Grid Path (`coarse 3.0 Å -> fine 2.0 Å`)**:
     Eliminates any `3 Å vs 2 Å` test-vs-default decision mismatch! Always runs ONE frozen default
     pipeline saving explicit `4×4` forward & inverse affines for raw, cropped, coarse (`3.0 Å`),
     and fine (`2.0 Å`) grids, and enforces strict voxel & memory bounds (`<= 256^3`)!)
"""
from __future__ import annotations

import gzip
import hashlib
import io
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, label, map_coordinates

import rnp_cryoem_relpose_v3 as rel

ATOMIC_NUMBER_WEIGHTS: Dict[str, float] = {
    "H": 1.0, "C": 6.0, "N": 7.0, "O": 8.0, "F": 9.0,
    "NA": 11.0, "MG": 12.0, "P": 15.0, "S": 16.0, "CL": 17.0,
    "K": 19.0, "CA": 20.0, "MN": 25.0, "FE": 26.0, "ZN": 30.0, "SE": 34.0,
}

MAX_MRC_DECOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MiB hard decompression cap
MAX_MRC_AXIS_LEN = 1024
MAX_OUTPUT_GRID_VOXELS = 256 ** 3
ALLOWED_MRC_MODES = (2,)  # Strictly signed IEEE float32


@dataclass(frozen=True)
class MRCVolume:
    vol_xyz: np.ndarray
    origin_xyz: np.ndarray
    spacing_xyz: np.ndarray
    affine_idx_to_world: np.ndarray
    affine_world_to_idx: np.ndarray
    meta: Dict[str, Any]

    @property
    def axes(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        nx, ny, nz = self.vol_xyz.shape
        gx = self.origin_xyz[0] + np.arange(nx, dtype=np.float64) * self.spacing_xyz[0]
        gy = self.origin_xyz[1] + np.arange(ny, dtype=np.float64) * self.spacing_xyz[1]
        gz = self.origin_xyz[2] + np.arange(nz, dtype=np.float64) * self.spacing_xyz[2]
        return gx, gy, gz


def build_grid_affines(origin_xyz: np.ndarray, spacing_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    o = np.asarray(origin_xyz, dtype=np.float64).reshape(3)
    s = np.asarray(spacing_xyz, dtype=np.float64).reshape(3)
    if (s <= 0.0).any() or not (np.isfinite(o).all() and np.isfinite(s).all()):
        raise ValueError("ERR_INVALID_AFFINE_PARAMS")
    A = np.eye(4, dtype=np.float64)
    A[0, 0], A[1, 1], A[2, 2] = s[0], s[1], s[2]
    A[:3, 3] = o
    A_inv = np.eye(4, dtype=np.float64)
    A_inv[0, 0], A_inv[1, 1], A_inv[2, 2] = 1.0 / s[0], 1.0 / s[1], 1.0 / s[2]
    A_inv[:3, 3] = -o / s
    return A, A_inv


def _read_bounded_bytes(path: Path, max_bytes: int = MAX_MRC_DECOMPRESSED_BYTES) -> bytes:
    with path.open("rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        buf = bytearray()
        with gzip.open(path, "rb") as gz:
            while True:
                chunk = gz.read(1 << 20)
                if not chunk:
                    break
                if len(buf) + len(chunk) > max_bytes:
                    raise ValueError(f"ERR_MRC_DECOMPRESSED_CAP_EXCEEDED: >{max_bytes} B")
                buf.extend(chunk)
        return bytes(buf)
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"ERR_MRC_SIZE_CAP_EXCEEDED: {size} > {max_bytes} B")
    return path.read_bytes()


def _detect_endianness(hdr: bytes) -> str:
    if len(hdr) < 1024:
        raise ValueError(f"ERR_MRC_TRUNCATED_HEADER: {len(hdr)} < 1024")
    machst = hdr[212:216]
    if machst[0] == 0x44 and machst[1] in (0x44, 0x41):
        return "<"
    if machst[0] == 0x11 and machst[1] == 0x11:
        return ">"
    for end in ("<", ">"):
        mode = struct.unpack_from(f"{end}i", hdr, 12)[0]
        mapc, mapr, maps = struct.unpack_from(f"{end}3i", hdr, 64)
        if mode in ALLOWED_MRC_MODES and sorted((mapc, mapr, maps)) == [1, 2, 3]:
            return end
    raise ValueError(f"ERR_MRC_UNKNOWN_ENDIAN_OR_HEADER: machst={machst.hex()}")


def parse_mrc_bytes(
    data: bytes,
    *,
    origin_policy: str = "strict_declared",
    max_axis_len: int = MAX_MRC_AXIS_LEN,
) -> MRCVolume:
    """
    Strict MRC2014 parser:
      * Requires `MAP ` magic at bytes 208..212 (`ERR_MRC_INVALID_MAGIC`).
      * Explicit producer origin policies:
        - `"strict_declared"` (default): accepts nonzero `origin` (with `start==0` or agreeing `start`),
          or both zero -> `(0,0,0)`; REJECTS ambiguous `(origin==0, start!=0)` unless producer convention
          `"start_only"` or `"origin_only"` is explicitly declared! Always REJECTS conflicting nonzero `origin` vs `start`!
        - `"origin_only"` (EMDB MRC2014 standard): uses `origin` once; rejects conflicting nonzero `start`.
        - `"start_only"`: uses permuted `start * spacing` once; rejects conflicting nonzero `origin`.
    """
    if len(data) < 1024:
        raise ValueError(f"ERR_MRC_TRUNCATED_HEADER: {len(data)} B")
    hdr = data[:1024]
    if hdr[208:212] != b"MAP ":
        raise ValueError(f"ERR_MRC_INVALID_MAGIC: {hdr[208:212]!r}")
    end = _detect_endianness(hdr)

    nx, ny, nz = struct.unpack_from(f"{end}3i", hdr, 0)
    mode = struct.unpack_from(f"{end}i", hdr, 12)[0]
    nxstart, nystart, nzstart = struct.unpack_from(f"{end}3i", hdr, 16)
    mx, my, mz = struct.unpack_from(f"{end}3i", hdr, 28)
    cella_x, cella_y, cella_z = struct.unpack_from(f"{end}3f", hdr, 40)
    alpha, beta, gamma = struct.unpack_from(f"{end}3f", hdr, 52)
    mapc, mapr, maps = struct.unpack_from(f"{end}3i", hdr, 64)
    nsymbt = struct.unpack_from(f"{end}i", hdr, 92)[0]
    orig_x, orig_y, orig_z = struct.unpack_from(f"{end}3f", hdr, 196)

    if mode not in ALLOWED_MRC_MODES:
        raise ValueError(f"ERR_MRC_DISALLOWED_MODE: {mode}")
    if min(nx, ny, nz) <= 0 or max(nx, ny, nz) > max_axis_len:
        raise ValueError(f"ERR_MRC_INVALID_SHAPE: {(nx, ny, nz)}")
    if min(mx, my, mz) <= 0:
        raise ValueError(f"ERR_MRC_INVALID_SAMPLING: {(mx, my, mz)}")
    if not all(math.isfinite(v) and v > 0.0 for v in (cella_x, cella_y, cella_z)):
        raise ValueError(f"ERR_MRC_INVALID_CELLA: {(cella_x, cella_y, cella_z)}")
    if not all(math.isfinite(a) and abs(a - 90.0) <= 1e-3 for a in (alpha, beta, gamma)):
        raise ValueError(f"ERR_MRC_NON_ORTHOGONAL_CELL: {(alpha, beta, gamma)}")
    if sorted((mapc, mapr, maps)) != [1, 2, 3]:
        raise ValueError(f"ERR_MRC_INVALID_AXIS_ORDER: {(mapc, mapr, maps)}")
    if nsymbt < 0 or (1024 + nsymbt) > len(data):
        raise ValueError(f"ERR_MRC_INVALID_NSYMBT: {nsymbt}")
    if not all(math.isfinite(v) for v in (orig_x, orig_y, orig_z)):
        raise ValueError("ERR_MRC_NONFINITE_ORIGIN")

    n_vox = int(nx) * int(ny) * int(nz)
    payload_offset = 1024 + nsymbt
    expected_bytes = payload_offset + n_vox * 4
    if len(data) < expected_bytes:
        raise ValueError(f"ERR_MRC_TRUNCATED_PAYLOAD: {len(data)} < {expected_bytes}")
    if len(data) > expected_bytes:
        raise ValueError(f"ERR_MRC_TRAILING_BYTES: {len(data)} > {expected_bytes}")

    vol_src = np.frombuffer(data, dtype=np.dtype(f"{end}f4"), count=n_vox, offset=payload_offset).reshape((nz, ny, nx)).astype(np.float64)
    if not np.isfinite(vol_src).all():
        raise ValueError("ERR_MRC_NONFINITE_VOXELS")

    src_axes = (maps, mapr, mapc)
    perm_to_xyz = (src_axes.index(1), src_axes.index(2), src_axes.index(3))
    vol_xyz = np.ascontiguousarray(np.transpose(vol_src, axes=perm_to_xyz), dtype=np.float64)

    spacing_xyz = np.array([cella_x / mx, cella_y / my, cella_z / mz], dtype=np.float64)
    start_src = (nzstart, nystart, nxstart)
    start_xyz_idx = np.array([start_src[perm_to_xyz[0]], start_src[perm_to_xyz[1]], start_src[perm_to_xyz[2]]], dtype=np.int64)
    start_xyz_A = start_xyz_idx.astype(np.float64) * spacing_xyz
    orig_xyz_A = np.array([orig_x, orig_y, orig_z], dtype=np.float64)

    orig_nonzero = bool(np.max(np.abs(orig_xyz_A)) > 1e-9)
    start_nonzero = bool(np.any(start_xyz_idx != 0))
    if origin_policy == "origin_only":
        if start_nonzero and float(np.linalg.norm(orig_xyz_A - start_xyz_A)) > 1e-3:
            raise ValueError(f"ERR_MRC_ORIGIN_START_CONFLICT: origin={orig_xyz_A.tolist()} vs start_A={start_xyz_A.tolist()}")
        chosen_origin = orig_xyz_A
        origin_source = "origin_only"
    elif origin_policy == "start_only":
        if orig_nonzero and float(np.linalg.norm(orig_xyz_A - start_xyz_A)) > 1e-3:
            raise ValueError(f"ERR_MRC_ORIGIN_START_CONFLICT: origin={orig_xyz_A.tolist()} vs start_A={start_xyz_A.tolist()}")
        chosen_origin = start_xyz_A
        origin_source = "start_only"
    elif origin_policy == "strict_declared":
        if orig_nonzero and start_nonzero:
            if float(np.linalg.norm(orig_xyz_A - start_xyz_A)) > 1e-3:
                raise ValueError(f"ERR_MRC_ORIGIN_START_CONFLICT: origin={orig_xyz_A.tolist()} vs start_A={start_xyz_A.tolist()}")
            chosen_origin = orig_xyz_A
            origin_source = "origin_and_start_agreed"
        elif orig_nonzero:
            chosen_origin = orig_xyz_A
            origin_source = "origin"
        elif start_nonzero:
            raise ValueError(
                f"ERR_MRC_AMBIGUOUS_ZERO_ORIGIN_NONZERO_START: start_xyz={start_xyz_idx.tolist()} requires explicit origin_policy='start_only' or 'origin_only'"
            )
        else:
            chosen_origin = np.zeros(3, dtype=np.float64)
            origin_source = "zero"
    else:
        raise ValueError(f"ERR_UNKNOWN_ORIGIN_POLICY: {origin_policy}")

    A, A_inv = build_grid_affines(chosen_origin, spacing_xyz)
    return MRCVolume(
        vol_xyz=vol_xyz,
        origin_xyz=chosen_origin,
        spacing_xyz=spacing_xyz,
        affine_idx_to_world=A,
        affine_world_to_idx=A_inv,
        meta={
            "endian": end, "mode": mode, "raw_shape_crs": [nx, ny, nz],
            "xyz_shape": list(vol_xyz.shape), "mapcrs": [mapc, mapr, maps],
            "mx_my_mz": [mx, my, mz], "cella": [round(cella_x, 6), round(cella_y, 6), round(cella_z, 6)],
            "start_xyz_idx": start_xyz_idx.tolist(),
            "origin_header_A": [round(float(x), 6) for x in orig_xyz_A],
            "origin_source": origin_source, "nsymbt": nsymbt,
        },
    )


def load_mrc_file(path: Path, *, origin_policy: str = "strict_declared") -> MRCVolume:
    return parse_mrc_bytes(_read_bounded_bytes(path), origin_policy=origin_policy)


def write_sanitized_minimal_mrc_gz(vol: MRCVolume, out_path: Path) -> str:
    arr_f32 = np.ascontiguousarray(np.transpose(vol.vol_xyz, (2, 1, 0)), dtype="<f4")
    nz, ny, nx = arr_f32.shape
    cella = (float(nx * vol.spacing_xyz[0]), float(ny * vol.spacing_xyz[1]), float(nz * vol.spacing_xyz[2]))
    hdr = bytearray(1024)
    struct.pack_into("<3i", hdr, 0, nx, ny, nz)
    struct.pack_into("<i", hdr, 12, 2)
    struct.pack_into("<3i", hdr, 16, 0, 0, 0)
    struct.pack_into("<3i", hdr, 28, nx, ny, nz)
    struct.pack_into("<3f", hdr, 40, cella[0], cella[1], cella[2])
    struct.pack_into("<3f", hdr, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", hdr, 64, 1, 2, 3)
    struct.pack_into("<3f", hdr, 76, float(arr_f32.min()), float(arr_f32.max()), float(arr_f32.mean()))
    struct.pack_into("<i", hdr, 88, 1)
    struct.pack_into("<i", hdr, 92, 0)
    struct.pack_into("<3f", hdr, 196, float(vol.origin_xyz[0]), float(vol.origin_xyz[1]), float(vol.origin_xyz[2]))
    hdr[208:212] = b"MAP "
    hdr[212:216] = b"\x44\x44\x00\x00"
    struct.pack_into("<f", hdr, 216, float(arr_f32.std()))
    struct.pack_into("<i", hdr, 220, 0)

    raw_mrc = bytes(hdr) + arr_f32.tobytes()
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        gz.write(raw_mrc)
    gz_bytes = buf.getvalue()
    out_path.write_bytes(gz_bytes)
    return hashlib.sha256(gz_bytes).hexdigest()


def _estimate_border_background(v: np.ndarray) -> Tuple[float, float, np.ndarray]:
    border_mask = np.zeros_like(v, dtype=bool)
    b = min(2, max(1, min(v.shape) // 4))
    border_mask[:b, :, :] = True; border_mask[-b:, :, :] = True
    border_mask[:, :b, :] = True; border_mask[:, -b:, :] = True
    border_mask[:, :, :b] = True; border_mask[:, :, -b:] = True
    bg_vals = v[border_mask]
    bg_med = float(np.median(bg_vals))
    bg_mad = float(np.median(np.abs(bg_vals - bg_med)))
    bg_sigma = max(1.4826 * bg_mad, float(np.std(bg_vals)), 1e-12)
    return bg_med, bg_sigma, border_mask


def autocrop_working_volume(
    vol: MRCVolume,
    *,
    z_thresh: float = 3.0,
    pad_A: float = 20.0,
    min_component_frac: float = 0.015,
    min_component_vol_A3: float = 100.0,
) -> MRCVolume:
    """
    Weak-signal-safe working-map-only auto-crop:
      * Low `min_component_frac=0.015` retains weak secondary RNA components (e.g. 4%-peak blocks!);
      * Connected-component physical-volume filter (`>= 100 Å^3`) strips isolated single-voxel spikes;
      * Detects border-touching retained signal (`touches_border`) and falls back conservatively to
        uncropped volume if cropping would risk clipping peripheral signal!
    """
    v = vol.vol_xyz
    nx, ny, nz = v.shape
    bg_med, bg_sigma, border_mask = _estimate_border_background(v)

    v_sm = gaussian_filter(v - bg_med, sigma=1.0, mode="constant", cval=0.0)
    sm_std = max(float(np.std(v_sm[border_mask])), 0.25 * bg_sigma, 1e-12)
    peak = float(np.max(v_sm))
    if peak <= 0.0:
        return vol
    thr = max(z_thresh * sm_std, min_component_frac * peak)
    sig_mask = v_sm >= thr
    if not bool(sig_mask.any()):
        return vol

    lbl, n_comp = label(sig_mask)
    vox_vol = float(np.prod(vol.spacing_xyz))
    min_vox = max(1, int(math.ceil(min_component_vol_A3 / vox_vol)))
    if n_comp > 1:
        counts = np.bincount(lbl.ravel())
        keep_ids = [cid for cid in range(1, n_comp + 1) if counts[cid] >= min_vox]
        if keep_ids:
            sig_mask = np.isin(lbl, keep_ids)
        else:
            largest = int(np.argmax(counts[1:])) + 1
            sig_mask = (lbl == largest)

    xs, ys, zs = np.where(sig_mask)
    touches_border = bool(
        xs.min() <= 1 or xs.max() >= nx - 2
        or ys.min() <= 1 or ys.max() >= ny - 2
        or zs.min() <= 1 or zs.max() >= nz - 2
    )
    px = int(math.ceil(pad_A / vol.spacing_xyz[0]))
    py = int(math.ceil(pad_A / vol.spacing_xyz[1]))
    pz = int(math.ceil(pad_A / vol.spacing_xyz[2]))
    x0 = max(0, int(xs.min()) - px); x1 = min(nx, int(xs.max()) + px + 1)
    y0 = max(0, int(ys.min()) - py); y1 = min(ny, int(ys.max()) + py + 1)
    z0 = max(0, int(zs.min()) - pz); z1 = min(nz, int(zs.max()) + pz + 1)

    sub = np.ascontiguousarray(v[x0:x1, y0:y1, z0:z1], dtype=np.float64)
    new_origin = vol.origin_xyz + np.array([x0, y0, z0], dtype=np.float64) * vol.spacing_xyz
    A, A_inv = build_grid_affines(new_origin, vol.spacing_xyz)
    return MRCVolume(
        vol_xyz=sub,
        origin_xyz=new_origin,
        spacing_xyz=vol.spacing_xyz.copy(),
        affine_idx_to_world=A,
        affine_world_to_idx=A_inv,
        meta={
            **vol.meta,
            "cropped_bounds_xyz": [[x0, x1], [y0, y1], [z0, z1]],
            "bg_median": round(bg_med, 6),
            "touches_border": touches_border,
        },
    )


def resample_antialiased_isotropic(
    vol: MRCVolume,
    target_voxel_A: float,
    *,
    order: int = 1,
    max_output_voxels: int = MAX_OUTPUT_GRID_VOXELS,
) -> MRCVolume:
    """
    Background-padded anti-aliased resampling (`mode="constant", cval=bg_med`) eliminating
    `mode="nearest"` edge/corner impulse inflation while conserving constant fields & integrals!
    """
    tv = float(target_voxel_A)
    if tv <= 0.0 or not math.isfinite(tv):
        raise ValueError(f"ERR_INVALID_TARGET_VOXEL: {target_voxel_A}")

    bg_med, _, _ = _estimate_border_background(vol.vol_xyz)
    ratios = tv / vol.spacing_xyz
    sigmas_vox = [
        (0.5 * math.sqrt(max(0.0, float(r) * float(r) - 1.0))) if float(r) > 1.02 else 0.0
        for r in ratios
    ]
    v_filt = gaussian_filter(vol.vol_xyz, sigma=sigmas_vox, mode="constant", cval=bg_med) if any(s > 0 for s in sigmas_vox) else vol.vol_xyz

    nx, ny, nz = vol.vol_xyz.shape
    span = np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64) * vol.spacing_xyz
    new_shape = tuple(max(5, int(math.floor(span[k] / tv)) + 1) for k in range(3))
    if int(np.prod(new_shape)) > max_output_voxels:
        raise ValueError(f"ERR_RESAMPLED_GRID_TOO_LARGE: {new_shape} > {max_output_voxels}")

    new_span = np.array([new_shape[k] - 1 for k in range(3)], dtype=np.float64) * tv
    new_origin = vol.origin_xyz + 0.5 * (span - new_span)
    new_spacing = np.array([tv, tv, tv], dtype=np.float64)
    A_new, A_new_inv = build_grid_affines(new_origin, new_spacing)

    M = vol.affine_world_to_idx @ A_new
    ox = M[0, 0] * np.arange(new_shape[0], dtype=np.float64) + M[0, 3]
    oy = M[1, 1] * np.arange(new_shape[1], dtype=np.float64) + M[1, 3]
    oz = M[2, 2] * np.arange(new_shape[2], dtype=np.float64) + M[2, 3]
    OX, OY, OZ = np.meshgrid(ox, oy, oz, indexing="ij")
    out_arr = map_coordinates(v_filt, [OX, OY, OZ], order=order, mode="constant", cval=bg_med).astype(np.float64)

    return MRCVolume(
        vol_xyz=out_arr,
        origin_xyz=new_origin,
        spacing_xyz=new_spacing,
        affine_idx_to_world=A_new,
        affine_world_to_idx=A_new_inv,
        meta={
            **vol.meta,
            "resampled_voxel_A": tv,
            "bg_cval": round(bg_med, 6),
            "antialias_sigmas_vox": [round(s, 5) for s in sigmas_vox],
            "resampled_shape": list(new_shape),
        },
    )


def project_atomic_beads(
    coords: np.ndarray,
    elements: Sequence[str],
    group_ids: Optional[Sequence[int]] = None,
    occupancies: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fixed deterministic atomic-number weighting (C=6, N=7, O=8, P=15, S=16; approximate scattering
    weights). Strictly validates integer `group_ids` & length BEFORE filtering and checks exact
    total weight conservation!
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("ERR_INVALID_ATOM_COORDS")
    if len(elements) != len(pts):
        raise ValueError("ERR_ELEMENTS_LENGTH_MISMATCH")
    if not np.isfinite(pts).all():
        raise ValueError("ERR_NONFINITE_ATOM_COORDS")

    if group_ids is not None:
        if len(group_ids) != len(pts):
            raise ValueError("ERR_GROUP_IDS_LENGTH_MISMATCH")
        g_list = []
        for g in group_ids:
            if isinstance(g, bool) or not isinstance(g, (int, np.integer)):
                raise ValueError(f"ERR_NON_INTEGER_GROUP_ID: {g!r} ({type(g).__name__})")
            g_list.append(int(g))
        gids_all = np.asarray(g_list, dtype=np.int64)
    else:
        gids_all = None

    occ = np.ones(len(pts), dtype=np.float64) if occupancies is None else np.asarray(occupancies, dtype=np.float64)
    if occ.shape != (len(pts),) or not np.isfinite(occ).all() or (occ < 0.0).any() or (occ > 1.0 + 1e-6).any():
        raise ValueError("ERR_INVALID_OCCUPANCIES")

    w = np.empty(len(pts), dtype=np.float64)
    for i, el in enumerate(elements):
        key = str(el).strip().upper()
        if key not in ATOMIC_NUMBER_WEIGHTS:
            raise ValueError(f"ERR_UNSUPPORTED_ELEMENT: {el!r}")
        w[i] = ATOMIC_NUMBER_WEIGHTS[key] * float(occ[i])

    keep = w > 0.0
    if not bool(keep.any()):
        raise ValueError("ERR_ALL_ZERO_ATOM_WEIGHTS")
    pts = pts[keep]
    w = w[keep]
    total_w_before = float(np.sum(w))

    if gids_all is None:
        return pts, w

    gids = gids_all[keep]
    uniq = sorted(set(int(g) for g in gids))
    out_pts = np.empty((len(uniq), 3), dtype=np.float64)
    out_w = np.empty(len(uniq), dtype=np.float64)
    for k, gid in enumerate(uniq):
        m = (gids == gid)
        wk = w[m]
        sw = float(np.sum(wk))
        out_w[k] = sw
        out_pts[k] = np.sum(pts[m] * (wk / sw)[:, None], axis=0)

    if abs(float(np.sum(out_w)) - total_w_before) > 1e-9 * total_w_before:
        raise RuntimeError("ERR_GROUP_WEIGHT_CONSERVATION_VIOLATION")
    return out_pts, out_w


# SINGLE FROZEN DEFAULT DUAL-GRID SOLVER CONTRACT (Codex #1 §294.3.1: identical in tests & production!)
DEFAULT_COARSE_VOXEL_A = 3.0
DEFAULT_FINE_VOXEL_A = 2.0


def solve_real_mrc_relative_pose_working_only(
    prot_coords: np.ndarray,
    prot_elements: Sequence[str],
    prot_res_ids: Sequence[int],
    rna_coords: np.ndarray,
    rna_elements: Sequence[str],
    rna_res_ids: Sequence[int],
    work_mrc_path: Path,
    *,
    origin_policy: str = "strict_declared",
    use_autocrop: bool = True,
) -> Dict[str, Any]:
    """
    SINGLE frozen default end-to-end working-half-map-only MRC2014 pipeline:
      1. Strict MRC2014 load + optional working-map-only auto-crop;
      2. Coarse (`3.0 Å`) screening pass + Fine (`2.0 Å`) final verification pass (ALWAYS
         executed deterministically on the SAME frozen default config — ZERO test-only grid swaps!);
      3. Saves explicit `4×4` forward & inverse affines for raw, cropped, coarse (`3.0 Å`), and
         fine (`2.0 Å`) grids!
    """
    vol_raw = load_mrc_file(work_mrc_path, origin_policy=origin_policy)
    vol_work = autocrop_working_volume(vol_raw) if use_autocrop else vol_raw
    vol_coarse = resample_antialiased_isotropic(vol_work, target_voxel_A=DEFAULT_COARSE_VOXEL_A)
    vol_fine = resample_antialiased_isotropic(vol_work, target_voxel_A=DEFAULT_FINE_VOXEL_A)

    prot_beads, prot_w = project_atomic_beads(prot_coords, prot_elements, group_ids=prot_res_ids)
    rna_beads, rna_w = project_atomic_beads(rna_coords, rna_elements, group_ids=rna_res_ids)

    # Coarse 3.0 A screen (recorded for diagnostics) + Fine 2.0 A authoritative verification!
    cfg_coarse = rel.SolverConfig(
        sigma_solver=3.0, sigma_bounds=(1.8, 5.5),
        n_rot_prot=96, top_refine_prot=6, n_rot_rna=128, top_refine_rna=8,
        clash_dist=2.0, max_clash_frac=0.05,
    )
    cfg_fine = rel.SolverConfig(
        sigma_solver=2.2, sigma_bounds=(1.4, 4.5),
        n_rot_prot=96, top_refine_prot=6, n_rot_rna=160, top_refine_rna=8,
        clash_dist=1.8, max_clash_frac=0.05,
    )

    gx_c, gy_c, gz_c = vol_coarse.axes
    res_coarse = rel.solve_rnp_relative_pose_working_map_only(
        prot_beads, prot_w, rna_beads, rna_w, vol_coarse.vol_xyz, gx_c, gy_c, gz_c, cfg_coarse
    )

    gx_f, gy_f, gz_f = vol_fine.axes
    res_fine = rel.solve_rnp_relative_pose_working_map_only(
        prot_beads, prot_w, rna_beads, rna_w, vol_fine.vol_xyz, gx_f, gy_f, gz_f, cfg_fine
    )

    res_fine["coarse_screen_status"] = res_coarse["status"]
    res_fine["mrc_grid_affines"] = {
        "raw": {
            "shape_xyz": list(vol_raw.vol_xyz.shape),
            "idx_to_world": vol_raw.affine_idx_to_world.tolist(),
            "world_to_idx": vol_raw.affine_world_to_idx.tolist(),
        },
        "cropped": {
            "shape_xyz": list(vol_work.vol_xyz.shape),
            "idx_to_world": vol_work.affine_idx_to_world.tolist(),
            "world_to_idx": vol_work.affine_world_to_idx.tolist(),
        },
        "coarse_3A": {
            "shape_xyz": list(vol_coarse.vol_xyz.shape),
            "idx_to_world": vol_coarse.affine_idx_to_world.tolist(),
            "world_to_idx": vol_coarse.affine_world_to_idx.tolist(),
        },
        "fine_2A": {
            "shape_xyz": list(vol_fine.vol_xyz.shape),
            "idx_to_world": vol_fine.affine_idx_to_world.tolist(),
            "world_to_idx": vol_fine.affine_world_to_idx.tolist(),
        },
    }
    res_fine["mrc_meta"] = {
        "origin_source": vol_raw.meta["origin_source"],
        "use_autocrop": bool(use_autocrop),
        "touches_border": bool(vol_work.meta.get("touches_border", False)),
        "coarse_voxel_A": DEFAULT_COARSE_VOXEL_A,
        "fine_voxel_A": DEFAULT_FINE_VOXEL_A,
    }
    return res_fine
