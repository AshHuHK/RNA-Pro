"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD
Synthetic schema fixture and CLI tests. No scientific backend is loaded.
"""
from __future__ import annotations

import argparse
import contextlib
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

import numpy as np
from . import cli

TAG = cli.TAG


def fixture(mode):
    """Artificial point labels only, for exercising the file format and interface."""
    n = 5
    rna = np.array([1, 1, 0, 0, 0], bool)
    pro = np.array([0, 0, 1, 1, 0], bool) if mode == "rnp" else np.zeros(n, bool)
    bb = pro & np.array([0, 0, 1, 0, 0], bool)
    raw = np.arange(n*3, dtype=np.float32).reshape(n, 3)
    raw[-1, 0] = -0.
    return dict(tag=np.asarray(TAG), release_date=np.asarray("2025-06-30"), raw=raw,
                atom_name=np.array(["C1'", "O0", "CB", "C0", "Q"]), element=np.array(list("COCCQ")),
                res_name=np.array(["TOY", "TOY", "SYN", "SYN", "SIM"]),
                chain_id=np.array(list("AABBC")), res_index=np.array([0, 0, 1, 1, 2]),
                res_id=np.array([1, 1, 2, 2, 1]), asym_id_int=np.array([1, 1, 2, 2, 3]),
                mol_type=np.where(rna, "rna", np.where(pro, "protein", "other")),
                is_rna=rna.astype(np.int32), rna=rna, protein=pro, heavy=np.ones(n, bool),
                backbone_cb=bb, legal_sidechain=pro & ~bb, bonds=np.array([[0, 1], [2, 3]]))


def fake_engine(t, raw, mode, arm):
    caps = np.where(t["rna"], 1.48, 0.)
    if mode == "rnp" and arm != "A":
        caps[t["legal_sidechain"]] = .3499 if arm == "A42" else .35
    final = raw.copy()
    proposal = raw.copy()
    proposal[1, 2] += .25
    if arm not in ("C", "RAW"):
        final[1, 2] += .125
    info = dict(eligible=np.bool_(arm != "C"), fallback=arm == "C", post={"G": False},
                synthetic_fixture_only=True, example=np.array([1, 2]))
    return final, proposal, caps, info, [{"mock_fraction": Fraction(2, 3)}]


@contextlib.contextmanager
def mocked(engine=fake_engine):
    api, cert = ModuleType("mock_engine"), ModuleType("mock_cert")
    api.run_slot = engine
    cert.tests = lambda: {"n": np.int64(1), "fixture_only": True}
    with patch.dict(sys.modules, {__package__+".engine":api, __package__+".cert":cert}):
        yield


def call(args, success):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(args)
    cli.need(code == (0 if success else 2), f"unexpected exit {code} {err.getvalue()}")
    doc = json.loads(out.getvalue() if success else err.getvalue())
    cli.need(doc["tag"] == TAG, "missing status tag")
    return doc


def write_example(path, slot):
    with path.open("xb") as f:
        np.savez(f, **slot)
    return sha256(path.read_bytes()).hexdigest()


def execute(root):
    good = bad = 0
    with mocked():
        cli.need(call(["--mode", "selftest"], True)["n"] == 1, "selftest")
        good += 1
        for mode, arms in cli.ARMS.items():
            slot = fixture(mode)
            src = root/(mode+".npz")
            pin = write_example(src, slot)
            for arm in arms:
                dest = root/(mode+"_"+arm)
                args = ["--mode",mode,"--arm",arm,"--input",str(src),"--sha256",pin,"--out",str(dest)]
                result = call(args, True)
                p = dest/"receipt.json"
                receipt = json.loads(p.read_text(encoding="utf-8"))
                cli.need(result["receipt_sha256"] == sha256(p.read_bytes()).hexdigest(), "receipt digest")
                cli.need(receipt["input_sha256"] == pin, "input digest")
                data = (dest/"coords.npz").read_bytes()
                cli.need(receipt["output_sha256"] == sha256(data).hexdigest(), "output digest")
                cli.need(receipt["proof"][0]["mock_fraction"] == {"numerator":2, "denominator":3}, "fraction")
                cli.need(receipt["fallback"] == (arm == "C") and not receipt["G"], "status semantics")
                cli.need(receipt["info"]["synthetic_fixture_only"], "mock tag")
                with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
                    cli.need(arrays["raw"].tobytes() == slot["raw"].tobytes(), "input changed")
                    cli.need(arrays["final"].dtype == arrays["proposal"].dtype == np.float32, "coordinate dtype")
                    cli.need(arrays["final"].tobytes() != arrays["proposal"].tobytes(), "proposal retention")
                    if arm in ("C", "RAW"):
                        cli.need(arrays["final"].tobytes() == slot["raw"].tobytes(), "fallback bytes")
                good += 1
                call(args, False)
                cli.need(result["receipt_sha256"] == sha256(p.read_bytes()).hexdigest(), "overwrote receipt")
                bad += 1

        slot = fixture("rnp")
        for i, change in enumerate((
            {"raw": slot["raw"].astype(np.float64)}, {"raw": np.full((5, 3), np.nan, dtype=np.float32)},
            {"tag": np.asarray("wrong")}, {"release_date":np.asarray("2025-07-01")},
            {"extra":np.asarray(0)}, {"element":slot["element"].astype("S")},
            {"bonds":np.array([[2, 1], [1, 2]])}, {"bonds":np.array([[0, 5]])},
            {"chain_id":np.array(["badshape"])}, {"backbone_cb":np.zeros(5, bool)},
            {"is_rna":np.arange(5)}, {"atom_name":np.array(["X","X","Y","Z","A"])},
            {"legal_sidechain":np.ones(5, bool)}, {"res_index":np.arange(5)+1},
            {"protein":np.zeros(5, bool)}, {}, {"release_date":np.asarray("2025-06-30")},
        )):
            data = {**slot, **change}
            if i == 16:
                del data["asym_id_int"]
            path = root/f"invalid{i}.npz"
            pin = write_example(path, data)
            dest = root/f"rejected{i}"
            call(["--mode","rnp","--arm","A","--input",str(path),"--sha256",
                  pin if change else "0"*64,"--out",str(dest)], False)
            cli.need(not dest.exists(), "published invalid slot")
            bad += 1
        call(["--mode","rna","--arm","B"], False)
        call(["--mode","selftest","--input","unused"], False)
        bad += 2

    for i, issue in enumerate(("sign", "cap", "fallback", "ineligible", "proposal", "fixed_c1")):
        def defective(t, raw, mode, arm):
            final, proposal, caps, info, proof = fake_engine(t, raw, mode, arm)
            if issue == "sign":
                final[-1, 0] = 0.
            elif issue == "cap":
                final[1, 2] += 1.48
            elif issue == "fallback":
                info["fallback"] = True
            elif issue == "ineligible":
                info["eligible"] = False
            elif issue == "proposal":
                proposal[0, 1] = np.inf
            else:
                final[0, 0] += .1
            return final, proposal, caps, info, proof
        src = root/"rna.npz"
        dest = root/f"defective{i}"
        with mocked(defective):
            call(["--mode","rna","--arm","fixed_c1","--input",str(src),"--sha256",
                  sha256(src.read_bytes()).hexdigest(),"--out",str(dest)], False)
        cli.need(not dest.exists(), "published invalid result")
        bad += 1
    return dict(tag=TAG, mock_only=True, status="PASS", valid=good, rejected=bad)


def main():
    parser = argparse.ArgumentParser(description=TAG)
    parser.add_argument("--demo", type=Path, help="keep a synthetic NPZ and mock receipt in a new directory")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="cpu_mock_") as tmp:
        result = execute(Path(tmp))
    if args.demo:
        args.demo.mkdir(mode=0o700, exist_ok=False)
        p = args.demo/"toy_input.npz"
        pin = write_example(p, fixture("rna"))
        with mocked():
            result["mock_output"] = call(["--mode","rna","--arm","fixed_c1","--input",str(p),
                                          "--sha256",pin,"--out",str(args.demo/"mock_output")], True)
        result["synthetic_input_sha256"] = pin
    print(cli.encode(result))


if __name__ == "__main__":
    main()
