#!/usr/bin/env python3
"""
Phase 6 Card #7 — Pure-Python/NumPy/SciPy MRC2014 Real-Map Adapter `v1`
(Strict Codex #1 §292.4 Compliance: Zero external mrcfile guesses, explicit endian/mode/
orthogonality/origin-vs-start validation, signed float32 preservation, anti-aliased
dual-grid resampling with explicit index<->world affines, working-map-only auto-crop,
minimal sanitized MRC+deterministic-gzip serializer, atomic-number weighting C/N/O/P/S).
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

import rnp_cryoem_relpose_v2 as rel

# Approximate Coulomb/electron scattering weights by atomic number (documented approximation)
ATOMIC_NUMBER_WEIGHTS: Dict[str, float] = {
    "H": 1.0,
    "C": 6.0,
    "N": 7.0,
    "O": 8.0,
    "F": 9.0,
    "NA": 11.0,
    "MG": 12.0,
    "P": 15.0,
    "S": 16.0,
    "CL": 17.0,
    "K": 19.0,
    "CA": 20.0,
    "MN": 25.0,
    "FE": 26.0,
    "ZN": 30.0,
    "SE": 34.0,
}

MAX_MRC_DECOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MiB hard decompression cap
MAX_MRC_AXIS_LEN = 1024
ALLOWED_MRC_MODES = (2,)  # Strictly signed IEEE float32


@dataclass(frozen=True)
class MRCVolume:
    vol_xyz: np.ndarray        # FP64 array in canonical (X, Y, Z) axis order, shape (nx_x, ny_y, nz_z)
    origin_xyz: np.ndarray     # World Å coordinate of voxel (0, 0, 0), shape (3,)
    spacing_xyz: np.ndarray    # Voxel spacing (dx, dy, dz) in Å along (X, Y, Z), shape (3,)
    affine_idx_to_world: np.ndarray  # 4x4 affine matrix mapping [ix, iy, iz, 1]^T -> [x, y, z, 1]^T
    affine_world_to_idx: np.ndarray  # Exact 4x4 inverse mapping [x, y, z, 1]^T -> [ix, iy, iz, 1]^T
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
    raw_head = path.read_bytes()[:2] if path.stat().st_size <= max_bytes else None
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
    # Fallback strictly validated by axis permutation {1,2,3} and allowed mode
    for end in ("<", ">"):
        mode = struct.unpack_from(f"{end}i", hdr, 12)[0]
        mapc, mapr, maps = struct.unpack_from(f"{end}3i", hdr, 64)
        if mode in ALLOWED_MRC_MODES and sorted((mapc, mapr, maps)) == [1, 2, 3]:
            return end
    raise ValueError(f"ERR_MRC_UNKNOWN_ENDIAN_OR_HEADER: machst={machst.hex()}")


def parse_mrc_bytes(
    data: bytes,
    *,
    origin_policy: str = "strict_single_source",
    max_axis_len: int = MAX_MRC_AXIS_LEN,
) -> MRCVolume:
    """
    Strict MRC2014 parser obeying Codex #1 §292.4:
      * Checks endianness, mode allowlist (signed float32 only), non-negative nsymbt,
        exact payload byte length (rejects truncation), axis permutation {1,2,3},
        orthogonal angles (90 deg ± 1e-3), positive MX/MY/MZ & CELLA, finite values.
      * Transposes stored `(S, R, C)` -> canonical `(X, Y, Z)` without reflection (`det=+1`).
      * Spacing strictly `CELLA / (MX, MY, MZ)`; `start` permuted by storage axes -> Å.
      * Explicit single-source origin policy (`strict_single_source` | `origin_only` | `start_only`):
        NEVER sums `origin` + `start`, REJECTS conflicting nonzero `origin` vs `start`!
    """
    if len(data) < 1024:
        raise ValueError(f"ERR_MRC_TRUNCATED_HEADER: {len(data)} B")
    hdr = data[:1024]
    end = _detect_endianness(hdr)

    nx, ny, nz = struct.unpack_from(f"{end}3i", hdr, 0)
    mode = struct.unpack_from(f"{end}i", hdr, 12)[0]
    nxstart, nystart, nzstart = struct.unpack_from(f"{end}3i", hdr, 16)
    mx, my, mz = struct.unpack_from(f"{end}3i", hdr, 28)
    cella_x, cella_y, cella_z = struct.unpack_from(f"{end}3f", hdr, 40)
    alpha, beta, gamma = struct.unpack_from(f"{end}3f", hdr, 52)
    mapc, mapr, maps = struct.unpack_from(f"{end}3i", hdr, 64)
    nsymbt = struct.unpack_from(f"{end}i", hdr, 92)
    nsymbt = nsymbt[0]
    orig_x, orig_y, orig_z = struct.unpack_from(f"{end}3f", hdr, 196)
    map_magic = hdr[208:212]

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

    dt = np.dtype(f"{end}f4")
    vol_src = np.frombuffer(data, dtype=dt, count=n_vox, offset=payload_offset).reshape((nz, ny, nx)).astype(np.float64)
    if not np.isfinite(vol_src).all():
        raise ValueError("ERR_MRC_NONFINITE_VOXELS")

    # Map storage axes (axis0=S=maps, axis1=R=mapr, axis2=C=mapc) -> canonical (X=1, Y=2, Z=3)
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
        chosen_origin = orig_xyz_A
        origin_source = "origin_only"
    elif origin_policy == "start_only":
        chosen_origin = start_xyz_A
        origin_source = "start_only"
    elif origin_policy == "strict_single_source":
        if orig_nonzero and start_nonzero:
            if float(np.linalg.norm(orig_xyz_A - start_xyz_A)) > 1e-3:
                raise ValueError(
                    f"ERR_MRC_ORIGIN_START_CONFLICT: origin={orig_xyz_A.tolist()} vs start_A={start_xyz_A.tolist()}"
                )
            chosen_origin = orig_xyz_A
            origin_source = "origin_and_start_agreed"
        elif orig_nonzero:
            chosen_origin = orig_xyz_A
            origin_source = "origin"
        elif start_nonzero:
            chosen_origin = start_xyz_A
            origin_source = "start_fallback"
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
            "endian": end,
            "mode": mode,
            "raw_shape_crs": [nx, ny, nz],
            "xyz_shape": list(vol_xyz.shape),
            "mapcrs": [mapc, mapr, maps],
            "mx_my_mz": [mx, my, mz],
            "cella": [round(cella_x, 6), round(cella_y, 6), round(cella_z, 6)],
            "start_xyz_idx": start_xyz_idx.tolist(),
            "origin_header_A": [round(float(x), 6) for x in orig_xyz_A],
            "origin_source": origin_source,
            "nsymbt": nsymbt,
            "map_magic_ok": (map_magic == b"MAP "),
        },
    )


def load_mrc_file(path: Path, *, origin_policy: str = "strict_single_source") -> MRCVolume:
    return parse_mrc_bytes(_read_bounded_bytes(path), origin_policy=origin_policy)


def write_sanitized_minimal_mrc_gz(vol: MRCVolume, out_path: Path) -> str:
    """
    Rebuilds a strictly minimal, canonical (X,Y,Z -> mapc=1,mapr=2,maps=3), little-endian
    float32 MRC2014 header + deterministic gzip (zero filename, mtime=0, zero extended header,
    zero text labels, zero unused bytes) — Codex #1 §292.4.4 OS-isolation serializer!
    Returns SHA-256 of the written `.map.gz` file.
    """
    arr_f32 = np.ascontiguousarray(np.transpose(vol.vol_xyz, (2, 1, 0)), dtype="<f4")  # (Z, Y, X)
    nz, ny, nx = arr_f32.shape
    cella = (
        float(nx * vol.spacing_xyz[0]),
        float(ny * vol.spacing_xyz[1]),
        float(nz * vol.spacing_xyz[2]),
    )
    vmin = float(arr_f32.min())
    vmax = float(arr_f32.max())
    vmean = float(arr_f32.mean())
    vrms = float(arr_f32.std())

    hdr = bytearray(1024)
    struct.pack_into("<3i", hdr, 0, nx, ny, nz)
    struct.pack_into("<i", hdr, 12, 2)  # float32
    struct.pack_into("<3i", hdr, 16, 0, 0, 0)  # start = 0; origin carries exact world origin once
    struct.pack_into("<3i", hdr, 28, nx, ny, nz)
    struct.pack_into("<3f", hdr, 40, cella[0], cella[1], cella[2])
    struct.pack_into("<3f", hdr, 52, 90.0, 90.0, 90.0)
    struct.pack_into("<3i", hdr, 64, 1, 2, 3)  # canonical X, Y, Z
    struct.pack_into("<3f", hdr, 76, vmin, vmax, vmean)
    struct.pack_into("<i", hdr, 88, 1)  # ispg = 1 (P1)
    struct.pack_into("<i", hdr, 92, 0)  # nsymbt = 0 (zero extended header!)
    struct.pack_into("<3f", hdr, 196, float(vol.origin_xyz[0]), float(vol.origin_xyz[1]), float(vol.origin_xyz[2]))
    hdr[208:212] = b"MAP "
    hdr[212:216] = b"\x44\x44\x00\x00"  # standard little-endian IEEE
    struct.pack_into("<f", hdr, 216, vrms)
    struct.pack_into("<i", hdr, 220, 0)  # nlabl = 0 (zero text labels!)

    raw_mrc = bytes(hdr) + arr_f32.tobytes()
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        gz.write(raw_mrc)
    gz_bytes = buf.getvalue()
    out_path.write_bytes(gz_bytes)
    return hashlib.sha256(gz_bytes).hexdigest()


def autocrop_working_volume(
    vol: MRCVolume,
    *,
    z_thresh: float = 3.0,
    pad_A: float = 18.0,
    min_component_frac: float = 0.05,
    min_component_vol_A3: float = 100.0,
) -> MRCVolume:
    """
    Working-map-only positive-signal auto-crop (ZERO reference/heldout knowledge!):
      * Uses robust median/MAD background estimate from the outer border voxels of `vol`
        (handles huge empty boxes and negative solvent offsets without clipping real signal!).
      * Rejects isolated single-voxel / tiny noise islands via connected-component physical
        volume filtering (`>= min_component_vol_A3`, keeping all macromolecular components!).
      * Preserves exact world-coordinate origin & affine (`origin_new = origin_old + i0 * spacing`).
    """
    v = vol.vol_xyz
    nx, ny, nz = v.shape
    border_mask = np.zeros_like(v, dtype=bool)
    border_mask[:2, :, :] = True; border_mask[-2:, :, :] = True
    border_mask[:, :2, :] = True; border_mask[:, -2:, :] = True
    border_mask[:, :, :2] = True; border_mask[:, :, -2:] = True
    bg_vals = v[border_mask]
    bg_med = float(np.median(bg_vals))
    bg_mad = float(np.median(np.abs(bg_vals - bg_med)))
    bg_sigma = max(1.4826 * bg_mad, float(np.std(bg_vals)), 1e-12)

    v_sm = gaussian_filter(v - bg_med, sigma=1.0, mode="nearest")
    sm_std = max(float(np.std(v_sm[border_mask])), 0.25 * bg_sigma, 1e-12)
    peak = float(np.max(v_sm))
    if peak <= 0.0:
        return vol
    thr = max(z_thresh * sm_std, min_component_frac * peak)
    sig_mask = v_sm >= thr
    if not bool(sig_mask.any()):
        return vol

    # Connected-component physical-volume filter: drops isolated tiny noise spikes cleanly!
    lbl, n_comp = label(sig_mask)
    vox_vol = float(np.prod(vol.spacing_xyz))
    min_vox = max(1, int(math.ceil(min_component_vol_A3 / vox_vol)))
    if n_comp > 1:
        counts = np.bincount(lbl.ravel())
        keep_ids = [cid for cid in range(1, n_comp + 1) if counts[cid] >= min_vox]
        if keep_ids:
            sig_mask = np.isin(lbl, keep_ids)
        else:
            # Keep largest component if every component is below min_vox
            largest = int(np.argmax(counts[1:])) + 1
            sig_mask = (lbl == largest)

    xs, ys, zs = np.where(sig_mask)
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
        meta={**vol.meta, "cropped_bounds_xyz": [[x0, x1], [y0, y1], [z0, z1]], "bg_median": round(bg_med, 6)},
    )


def resample_antialiased_isotropic(
    vol: MRCVolume,
    target_voxel_A: float,
    *,
    order: int = 1,
) -> MRCVolume:
    """
    Anti-aliased resampling onto an isotropic grid with spacing `target_voxel_A` (Å),
    preserving exact world-coordinate center alignment, explicit forward/inverse affines,
    and zero-mean-error constant-field conservation!
    """
    tv = float(target_voxel_A)
    if tv <= 0.0 or not math.isfinite(tv):
        raise ValueError(f"ERR_INVALID_TARGET_VOXEL: {target_voxel_A}")

    # Anti-aliasing Gaussian prefilter along any axis being downsampled (Nyquist sigma = 0.5 * sqrt(r^2 - 1))
    ratios = tv / vol.spacing_xyz
    sigmas_vox = [
        (0.5 * math.sqrt(max(0.0, float(r) * float(r) - 1.0))) if float(r) > 1.02 else 0.0
        for r in ratios
    ]
    v_filt = gaussian_filter(vol.vol_xyz, sigma=sigmas_vox, mode="nearest") if any(s > 0 for s in sigmas_vox) else vol.vol_xyz

    # Preserve exact world bounding span `[origin, origin + (n-1)*spacing]`
    nx, ny, nz = vol.vol_xyz.shape
    span = np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64) * vol.spacing_xyz
    new_shape = tuple(max(3, int(math.floor(span[k] / tv)) + 1) for k in range(3))
    # Center-align new grid inside the original world span so half-voxel phase drift is symmetric & exact
    new_span = np.array([new_shape[k] - 1 for k in range(3)], dtype=np.float64) * tv
    new_origin = vol.origin_xyz + 0.5 * (span - new_span)
    new_spacing = np.array([tv, tv, tv], dtype=np.float64)
    A_new, A_new_inv = build_grid_affines(new_origin, new_spacing)

    # Exact coordinate mapping from new grid indices -> old grid indices via `A_old_inv @ A_new`
    M = vol.affine_world_to_idx @ A_new
    ix = np.arange(new_shape[0], dtype=np.float64)
    iy = np.arange(new_shape[1], dtype=np.float64)
    iz = np.arange(new_shape[2], dtype=np.float64)
    # Separable axis coordinates (valid since M is diagonal+translation for orthogonal grids!)
    ox = M[0, 0] * ix + M[0, 3]
    oy = M[1, 1] * iy + M[1, 3]
    oz = M[2, 2] * iz + M[2, 3]
    OX, OY, OZ = np.meshgrid(ox, oy, oz, indexing="ij")
    out_arr = map_coordinates(v_filt, [OX, OY, OZ], order=order, mode="nearest").astype(np.float64)

    return MRCVolume(
        vol_xyz=out_arr,
        origin_xyz=new_origin,
        spacing_xyz=new_spacing,
        affine_idx_to_world=A_new,
        affine_world_to_idx=A_new_inv,
        meta={
            **vol.meta,
            "resampled_voxel_A": tv,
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
    Fixed deterministic atomic-number projection scheme (C=6, N=7, O=8, P=15, S=16; explicit
    rejection of non-canonical/unknown elements, missing/non-finite coords, or invalid occupancies).
    If `group_ids` is provided (e.g. residue/nucleotide index), aggregates atoms into exact
    atomic-number-weighted centroids with total group weight (preserving total mass & COM!).
    """
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("ERR_INVALID_ATOM_COORDS")
    if len(elements) != len(pts):
        raise ValueError("ERR_ELEMENTS_LENGTH_MISMATCH")
    if not np.isfinite(pts).all():
        raise ValueError("ERR_NONFINITE_ATOM_COORDS")

    occ = np.ones(len(pts), dtype=np.float64) if occupancies is None else np.asarray(occupancies, dtype=np.float64)
    if occ.shape != (len(pts),) or not np.isfinite(occ).all() or (occ < 0.0).any() or (occ > 1.0 + 1e-6).any():
        raise ValueError("ERR_INVALID_OCCUPANCIES")

    w = np.empty(len(pts), dtype=np.float64)
    for i, el in enumerate(elements):
        key = str(el).strip().upper()
        if key not in ATOMIC_NUMBER_WEIGHTS:
            raise ValueError(f"ERR_UNSUPPORTED_ELEMENT: {el!r}")
        w[i] = ATOMIC_NUMBER_WEIGHTS[key] * float(occ[i])

    # Keep strictly positive-weight atoms (handles 0-occupancy cleanly; rejects all-zero!)
    keep = w > 0.0
    if not bool(keep.any()):
        raise ValueError("ERR_ALL_ZERO_ATOM_WEIGHTS")
    pts = pts[keep]
    w = w[keep]

    if group_ids is None:
        return pts, w

    gids = np.asarray(group_ids)[keep]
    if len(gids) != len(pts):
        raise ValueError("ERR_GROUP_IDS_LENGTH_MISMATCH")
    uniq = sorted(set(int(g) for g in gids))
    out_pts = np.empty((len(uniq), 3), dtype=np.float64)
    out_w = np.empty(len(uniq), dtype=np.float64)
    for k, gid in enumerate(uniq):
        m = (gids == gid)
        wk = w[m]
        sw = float(np.sum(wk))
        out_w[k] = sw
        out_pts[k] = np.sum(pts[m] * (wk / sw)[:, None], axis=0)
    return out_pts, out_w


def solve_real_mrc_relative_pose_working_only(
    prot_coords: np.ndarray,
    prot_elements: Sequence[str],
    prot_res_ids: Sequence[int],
    rna_coords: np.ndarray,
    rna_elements: Sequence[str],
    rna_res_ids: Sequence[int],
    work_mrc_path: Path,
    *,
    coarse_voxel_A: float = 3.0,
    origin_policy: str = "strict_single_source",
    solver_cfg: Optional[rel.SolverConfig] = None,
) -> Dict[str, Any]:
    """
    End-to-end strictly working-half-map-only real-MRC relative SE(3) solver:
      1. Loads `work_mrc_path` strictly with MRC2014 validation;
      2. Working-map-only auto-crop -> anti-aliased isotropic coarse grid (`coarse_voxel_A`);
      3. Projects protein & RNA into exact atomic-number-weighted residue/nucleotide centroids;
      4. Runs frozen `rnp_cryoem_relpose_v2` on the coarse grid; returns exact `c_P, c_R, R_rel, t_rel`
         for Codex #1 §292.5 `apply_relative_se3(x, c_P, c_R, R_rel, t_rel)`!
    """
    vol_raw = load_mrc_file(work_mrc_path, origin_policy=origin_policy)
    vol_crop = autocrop_working_volume(vol_raw)
    vol_coarse = resample_antialiased_isotropic(vol_crop, target_voxel_A=coarse_voxel_A)
    gx, gy, gz = vol_coarse.axes

    prot_beads, prot_w = project_atomic_beads(prot_coords, prot_elements, group_ids=prot_res_ids)
    rna_beads, rna_w = project_atomic_beads(rna_coords, rna_elements, group_ids=rna_res_ids)

    cfg = solver_cfg if solver_cfg is not None else rel.SolverConfig(
        sigma_solver=max(2.5, float(coarse_voxel_A)),
        sigma_bounds=(max(1.5, 0.55 * float(coarse_voxel_A)), max(6.0, 2.0 * float(coarse_voxel_A))),
        clash_dist=2.5,
        max_clash_frac=0.05,
    )
    res = rel.solve_rnp_relative_pose_working_map_only(
        prot_beads, prot_w, rna_beads, rna_w,
        vol_coarse.vol_xyz, gx, gy, gz, cfg,
    )
    res["mrc_meta"] = {
        "raw_shape_xyz": list(vol_raw.vol_xyz.shape),
        "cropped_shape_xyz": list(vol_crop.vol_xyz.shape),
        "coarse_shape_xyz": list(vol_coarse.vol_xyz.shape),
        "coarse_voxel_A": float(coarse_voxel_A),
        "origin_source": vol_raw.meta["origin_source"],
    }
    return res
