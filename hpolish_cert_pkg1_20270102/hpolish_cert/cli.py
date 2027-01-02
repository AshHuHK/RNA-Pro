"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD
CPU-only one-slot input validation, dispatch and audit receipt.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
import zipfile

import numpy as np
import scipy

TAG = "NON_PRODUCTION_RESEARCH · Stage 2 HOLD"
ARMS = {"rnp": ("A", "A42", "B", "C", "D"), "rna": ("fixed_c1", "proj", "StrongTail", "Unproj", "RAW")}
STRINGS = ("atom_name", "res_name", "element", "chain_id", "mol_type")
INTS = ("res_id", "asym_id_int", "res_index")
FLAGS = ("backbone_cb", "rna", "protein", "heavy", "legal_sidechain")
TOPO = (*STRINGS, *INTS, *FLAGS, "is_rna", "bonds")
FIELDS = ("raw", "tag", "release_date", *TOPO)
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def convert(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Fraction):
        return {"numerator": value.numerator, "denominator": value.denominator}
    raise TypeError(f"unsupported receipt field type {type(value).__name__}")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, default=convert)


def cpu_sample():
    """On Linux, stat field 39 follows the parenthesized process name."""
    try:
        cpu = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[36])
    except (OSError, ValueError, IndexError):
        cpu = None
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    return dict(actual_cpu=cpu, affinity=affinity)


def source_hashes():
    """Only loaded Python source files inside this package, no directory scan."""
    root = Path(__file__).resolve().parent
    result = {}
    for name, module in tuple(sys.modules.items()):
        if name != "__main__" and not (name == __package__ or name.startswith(__package__+".")):
            continue
        f = getattr(module, "__file__", None)
        if f and Path(f).resolve().parent == root and Path(f).suffix == ".py":
            result[Path(f).name] = sha256(Path(f).read_bytes()).hexdigest()
    return result


def coords(a, n, key):
    need(isinstance(a, np.ndarray) and a.shape == (n, 3) and a.dtype == np.float32
         and np.isfinite(a).all(), f"{key} must be finite float32 [N,3]")


def topology(t, n, mode):
    for k in (*STRINGS, *INTS, *FLAGS, "is_rna"):
        need(t[k].shape == (n,), f"bad atom axis in {k}")
    for k in STRINGS:
        need(t[k].dtype.kind == "U", f"expected Unicode {k}")
    for k in INTS:
        need(t[k].dtype.kind in "iu", f"expected integer {k}")
    for k in FLAGS:
        need(t[k].dtype == np.bool_, f"expected bool {k}")
    need(t["is_rna"].dtype.kind in "biu" and np.isin(t["is_rna"], [0, 1]).all(), "bad is_rna")
    bonds = t["bonds"]
    need(bonds.ndim == 2 and bonds.shape[1] == 2 and bonds.dtype.kind in "iu", "bad bonds")
    need((bonds >= 0).all() and (bonds < n).all() and (bonds[:, 0] != bonds[:, 1]).all(), "bad bond indices")
    need(len(np.unique(np.sort(bonds, axis=1), axis=0)) == len(bonds), "duplicate undirected bond")
    r = t["res_index"]
    need(np.array_equal(np.unique(r), np.arange(len(np.unique(r)))), "res_index is not dense from zero")
    names = t["atom_name"]
    need(len(set(zip(r.tolist(), names.tolist()))) == n, "duplicate atom in residue")
    for k in ("asym_id_int", "res_id", "res_name"):
        by_residue = {}
        for residue, value in zip(r.tolist(), t[k].tolist()):
            need(by_residue.setdefault(residue, value) == value, f"inconsistent {k} within residue")
    rn = t["mol_type"] == "rna"
    pr = t["mol_type"] == "protein"
    heavy = ~np.isin(np.char.upper(t["element"]), ("H", "D"))
    need(np.array_equal(rn, t["rna"]) and np.array_equal(pr, t["protein"])
         and np.array_equal(heavy, t["heavy"]), "inconsistent atom classes")
    need((rn & heavy).any() and bool(pr.any()) == (mode == "rnp"), "mode and atom classes disagree")
    bb = pr & np.isin(names, ("N", "CA", "C", "O", "OXT", "CB"))
    need(t["backbone_cb"][bb].all(), "missing backbone or CB freeze")
    need(not (t["legal_sidechain"] & (~pr | ~heavy | t["backbone_cb"])).any(), "invalid sidechain permission")


def read_slot(path, pin, mode):
    """Digest the same bytes that are parsed. No extraction, object arrays or extra fields."""
    need(re.fullmatch(r"[0-9a-fA-F]{64}", pin), "expected explicit SHA-256")
    need(path.suffix.lower() == ".npz" and path.is_file(), "expected an NPZ file")
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    need(digest == pin.lower(), "input SHA-256 does not match the allowlist pin")
    with zipfile.ZipFile(BytesIO(payload)) as z:
        need(sorted(z.namelist()) == sorted(k+".npy" for k in FIELDS), "missing, duplicate or extra NPZ keys")
    with np.load(BytesIO(payload), allow_pickle=False) as z:
        for k in ("tag", "release_date"):
            need(z[k].shape == () and z[k].dtype.kind == "U", f"{k} must be a scalar Unicode string")
        need(z["tag"].item() == TAG, "wrong stage tag")
        released = z["release_date"].item()
        when = date.fromisoformat(released)
        need(when.isoformat() == released and when <= date(2025, 6, 30), "release date outside allowlist")
        raw = z["raw"]
        need(raw.ndim == 2 and len(raw) > 0, "empty or malformed raw")
        coords(raw, len(raw), "raw")
        t = {k: z[k] for k in TOPO}
    topology(t, len(raw), mode)
    return t, raw, digest, released


def verify_output(t, raw, mode, arm, final, proposal, caps, info):
    n = len(raw)
    coords(final, n, "final")
    coords(proposal, n, "proposal")
    need(isinstance(caps, np.ndarray) and caps.shape == (n,) and caps.dtype == np.float64
         and np.isfinite(caps).all() and (caps >= 0).all(), "invalid caps")
    for field in (info["eligible"], info["fallback"], info["post"]["G"]):
        need(isinstance(field, (bool, np.bool_)), "expected boolean eligibility, fallback and G")
    need(info["eligible"] or info["fallback"], "an ineligible result requires fallback")
    limit = np.where(t["rna"] & t["heavy"], 1.48, 0.)
    if mode == "rnp" and arm != "A":
        limit[t["legal_sidechain"]] = .3499 if arm == "A42" else .35
    need((caps <= limit).all(), "caps exceed atom permissions")
    if info["fallback"] or arm == "RAW":
        need(final.tobytes() == raw.tobytes(), "fallback/RAW must be bitwise unchanged")
    frozen = (caps == 0.) | t["backbone_cb"]
    if arm == "fixed_c1":
        frozen |= t["rna"] & (t["atom_name"] == "C1'")
    need(final[frozen].tobytes() == raw[frozen].tobytes(), "frozen atom bytes changed")
    delta = np.linalg.norm(final.astype(np.float64)-raw.astype(np.float64), axis=1)
    need((delta <= caps).all(), "total displacement exceeds cap")
    return dict(frozen_count=int(frozen.sum()), frozen_bytes_equal=True,
                max_displacement_angstrom=float(delta.max()), byte_identical_to_raw=raw.tobytes() == final.tobytes())


def publish(folder, arrays, receipt):
    """Only claim a fresh directory. Leave a failed publication visibly incomplete."""
    folder.mkdir(mode=0o700, exist_ok=False)
    path = folder/"coords.npz"
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    data = path.read_bytes()
    with np.load(BytesIO(data), allow_pickle=False) as z:
        for k, a in arrays.items():
            saved = z[k]
            need(saved.dtype == a.dtype and saved.shape == a.shape and saved.tobytes() == a.tobytes(),
                 f"roundtrip mismatch for {k}")
    receipt["output_sha256"] = sha256(data).hexdigest()
    receipt["array_sha256"] = {k: sha256(a.tobytes()).hexdigest() for k, a in arrays.items()}
    return receipt


def run(args):
    need(not args.out.exists() and not args.out.is_symlink(), "output path already exists")
    sample = cpu_sample()
    started = datetime.now(timezone.utc).isoformat()
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    t, raw, digest, released = read_slot(args.input, args.sha256, args.mode)
    from .engine import run_slot

    final, proposal, caps, info, proof = run_slot({k:v.copy() for k,v in t.items()}, raw.copy(), args.mode, args.arm)
    checks = verify_output(t, raw, args.mode, args.arm, final, proposal, caps, info)
    report = dict(tag=TAG, status="written", mode=args.mode, arm=args.arm, n_atoms=len(raw),
                  input_sha256=digest, release_date=released, eligible=info["eligible"],
                  fallback=info["fallback"], G=info["post"]["G"], info=info, proof=proof, checks=checks,
                  source_sha256=source_hashes(), hostname=platform.node(), platform=platform.system(),
                  architecture=platform.machine(), python=sys.version, executable=sys.executable,
                  numpy=np.__version__, scipy=scipy.__version__, threads={k:os.getenv(k) for k in THREADS})
    encode(report)
    arrays = dict(raw=raw, proposal=proposal, final=final, caps=caps, tag=np.asarray(TAG), release_date=np.asarray(released))
    publish(args.out, arrays, report)
    end = cpu_sample()
    report["timing"] = dict(started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
                            wall_seconds=(time.perf_counter_ns()-wall)*1.e-9,
                            process_cpu_seconds=(time.process_time_ns()-cpu)*1.e-9,
                            start=sample, end=end, single_cpu_observed=bool(
                                sample == end and end["actual_cpu"] is not None
                                and end["affinity"] == [end["actual_cpu"]]))
    payload = (encode(report)+"\n").encode("utf-8")
    with (args.out/"receipt.json").open("xb") as f:
        f.write(payload)
    return dict(tag=TAG, status=report["status"], output=str(args.out), G=report["G"],
                eligible=report["eligible"], fallback=report["fallback"],
                output_sha256=report["output_sha256"], receipt_sha256=sha256(payload).hexdigest())


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m hpolish_cert", description=TAG, allow_abbrev=False)
    parser.add_argument("--mode", choices=(*ARMS, "selftest"), required=True)
    parser.add_argument("--arm", help="rnp: A A42 B C D | rna: fixed_c1 proj StrongTail Unproj RAW")
    parser.add_argument("--input", type=Path, help="one prediction-only NPZ slot")
    parser.add_argument("--sha256", help="preapproved SHA-256 of the input archive")
    parser.add_argument("--out", "--output", type=Path, help="new output directory")
    args = parser.parse_args(argv)
    try:
        if args.mode == "selftest":
            need(all(v is None for v in (args.arm, args.input, args.sha256, args.out)), "selftest takes no data options")
            from .cert import tests
            results = tests()
            need(int(results["n"]) > 0, "empty certificate test set")
            result = dict(tag=TAG, mode="selftest", n=int(results["n"]), tests=results)
        else:
            need(args.arm in ARMS[args.mode], "missing or incompatible arm")
            need(args.input and args.sha256 and args.out, "required --input --sha256 --out")
            result = run(args)
        print(encode(result))
        return 0
    except Exception as exc:
        print(encode(dict(tag=TAG, status="error", error=type(exc).__name__, message=str(exc))), file=sys.stderr)
        return 2
