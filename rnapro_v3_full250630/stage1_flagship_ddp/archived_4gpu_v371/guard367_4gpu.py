#!/usr/bin/env python3
"""Read-only 4-GPU (B371) launch & replay verifier. Does not invoke a trainer and does not grant approval."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import textwrap
from pathlib import Path
from typing import Any, Dict, List

from b371_layout import (
    MAPPING_VERSION_B371,
    RNG_WRAPPER_VERSION_4GPU,
    WORLD_SIZE_4GPU,
    expected_exec_fields,
)

Z = Path(__file__).resolve().parent


def check(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def digest(p: Path) -> str:
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique(items: List[Any]) -> Dict[str, Any]:
    d = dict(items)
    check(len(d) == len(items), "duplicate JSON key")
    return d


def read(p: Path) -> Any:
    return json.loads(Path(p).read_bytes(), object_pairs_hook=unique, parse_constant=lambda x: check(False, "nonfinite JSON"))


def hex64(x: Any) -> None:
    check(isinstance(x, str) and re.fullmatch(r"[a-f0-9]{64}", x) is not None and len(set(x)) > 1, "independent checksum required")


def validate(got: Dict[str, Any], want: Dict[str, Any]) -> None:
    for k, x in want.items():
        check(k in got and type(got[k]) is type(x) and got[k] == x, "mismatched " + k)


def load_spec() -> Dict[str, Any]:
    specfile = Z / "spec367_4gpu.json"
    v = read(specfile)
    check(v["world_size"] == WORLD_SIZE_4GPU and v["mapping_version"] == MAPPING_VERSION_B371, "bad 4gpu spec")
    return v


def installed(v: Dict[str, Any]) -> None:
    N = Path(v["directory"])
    P = Path(v["phase0"])
    for p, h in v["code"].items():
        check(digest(Path(p)) == h, "dependency " + p)
    check(digest(N / "SHA256SUMS") == v["root"], "input inventory")
    for k, p in [
        ("tape_sha256", N / "schedule.json"),
        ("steps_sha256", N / "steps.jsonl"),
        ("folds_sha256", N / "folds.jsonl"),
        ("rna_msa_index_sha256", P / "stage0_shards/rna_msa_sequence357.json"),
        ("teachers_ledger_sha256", P / "rfm_v4_teachers_ledger.json"),
    ]:
        check(digest(p) == v["manifest"][k], k)


def parse_args(v: Dict[str, Any], a: List[str]) -> Dict[str, Any]:
    check(type(a) is list and all(type(s) is str for s in a), "array of driver arguments only")
    names = [s.split("=", 1)[0] for s in a if s.startswith("--")]
    check(len(set(names)) == len(names), "duplicate flags")
    TS = Path(v["trainer"])
    P = Path(v["phase0"])
    check(digest(TS) == v["code"][str(TS.resolve())], "trainer digest")
    lines = TS.read_text().splitlines()
    i0 = next(i for i, l in enumerate(lines) if "ap = argparse.ArgumentParser(" in l)
    i1 = next(i for i, l in enumerate(lines) if "args = ap.parse_args()" in l)
    space: Dict[str, Any] = {"argparse": argparse, "Path": Path, "HUB": P.parent, "PHASE0": P}
    exec(textwrap.dedent("\n".join(lines[i0:i1])), space)
    space["ap"].allow_abbrev = False
    return vars(space["ap"].parse_args(a))


def settings(v: Dict[str, Any], d: Dict[str, Any], end: int, arm: str) -> None:
    N = Path(v["directory"])
    validate(d, v["argv"])
    check(d["arm"] == arm and bool(arm.strip()), "arm")
    check(d["freeze_dir"].resolve() == N.resolve() and d["allow_preview"] == 0, "source")
    check(d["parity_smoke"] == (3 if end == 3 else 0), "smoke mode")
    check(d["max_steps_this_run"] in ([0, 3] if end == 3 else [end]), "explicit absolute end")
    check(d["workers"] > 0, "workers")
    if end == 3500:
        check(d["resume"] is not None and d["resume"].name == "ckpt_step_2500", "resume path")
        hex64(d["resume_expected_sums_sha"])
    else:
        check(d["resume"] is None and d["resume_expected_sums_sha"] is None, "unexpected resume")


def argv_check(v: Dict[str, Any], d: Dict[str, Any], end: int, arm: str, bind: str, external: str | None) -> None:
    settings(v, d, end, arm)
    for p, h in [
        (d["rfm_v4_bindings"], bind),
        (d["rna_msa_index_json"], v["manifest"]["rna_msa_index_sha256"]),
        (d["rnet2_old_dir"] / "rnet2_cache_manifest.json", v["manifest"]["rnet2_old_sha256"]),
        (d["rnet2_delta_dir"] / "manifest.json", v["manifest"]["rnet2_delta_sha256"]),
    ]:
        check(digest(p) == h, "file digest " + str(p))
    if end == 3500:
        hex64(external)
        check(digest(d["resume"] / "SHA256SUMS") == external == d["resume_expected_sums_sha"], "external checkpoint digest")


def metadata(v: Dict[str, Any], rec: Dict[str, Any], end: int, arm: str, bind: str, ban: str) -> None:
    hex64(bind)
    hex64(ban)
    validate(rec, dict(start_step=2500 if end == 3500 else 0, target_end_step=end, host_sha256=v["host"]))
    want_cfg = dict(
        v["contract"],
        arm=arm,
        world_size=WORLD_SIZE_4GPU,
        mapping_version=MAPPING_VERSION_B371,
        rng_wrapper_version=RNG_WRAPPER_VERSION_4GPU,
    )
    validate(rec["config_contract"], want_cfg)
    check(isinstance(rec["config_contract"].get("run_id"), str) and bool(rec["config_contract"]["run_id"].strip()), "run_id")
    validate(rec["manifest_contract"], dict(v["manifest"], rfm_v4_bindings_sha256=bind, ban_future_sha256=ban))


def replay(v: Dict[str, Any], a: Dict[str, Any], logs: List[Dict[str, Any]], run_dir: Path | None = None) -> None:
    N = Path(v["directory"])
    sched = read(N / "schedule.json")
    steps_by = {int(r["step"]): r for r in (json.loads(l) for l in (N / "steps.jsonl").read_text().splitlines() if l.strip())}
    by_step_slots: Dict[int, List[Dict[str, Any]]] = {1: [], 2: [], 3: []}
    for sl in sched["slots"] + sched["onehop_slots"]:
        if int(sl["step"]) in by_step_slots:
            by_step_slots[int(sl["step"])].append(sl)

    check([x["step"] for x in logs] == [1, 2, 3], "expected exactly three records")
    validate(
        a,
        dict(
            world_size=WORLD_SIZE_4GPU,
            mapping_version=MAPPING_VERSION_B371,
            saved_step=2,
            replay_step=3,
            replay_live_sha_exact=True,
            replay_ema_sha_exact=True,
            replay_live_sha256_exact=True,
            replay_ema_sha256_exact=True,
            status="PASS",
        ),
    )
    hex64(a["saved_ckpt_sums_sha256"])
    if run_dir is not None:
        check(
            digest(run_dir / "smoke_ckpt_step_0002/SHA256SUMS") == a["saved_ckpt_sums_sha256"],
            "smoke_ckpt_step_0002 SHA256SUMS mismatch vs parity_smoke_report.json",
        )
    check(a["replay_loss_abs_diff"] == 0 and a["original"] == logs[-1], "original log match")
    for k in [
        "step",
        "world_size",
        "mapping_version",
        "n_cycle",
        "n_slots_in_step",
        "aux_per_rank",
        "exec_n_slots_by_rank",
        "exec_aux_by_rank",
        "loss",
        "live_sha16",
        "ema_sha16",
        "live_sha256",
        "ema_sha256",
        "gstats",
        "lrs",
        "micros",
        "rfm_on_in_step",
        "tbm_on_in_step",
        "rnet2_on_in_step",
        "tpl_chains",
        "tpl_sel",
        "tpl_max_rd",
    ]:
        check(a["replay"][k] == a["original"][k], "replay differed " + k)

    check([len(x["micros"]) for x in logs] == [8, 8, 10], "slot count")
    check(logs[0]["exec_aux_by_rank"] == [0, 0, 0, 0], "step1 aux")
    check(logs[1]["exec_aux_by_rank"] == [0, 0, 0, 0], "step2 aux")
    check(logs[2]["exec_aux_by_rank"] == [0, 1, 0, 1], "step3 B371 aux")
    check(logs[2]["exec_n_slots_by_rank"] == [2, 3, 2, 3], "step3 B371 slot counts")

    for r in logs:
        st = steps_by[int(r["step"])]
        hex64(r["live_sha256"])
        hex64(r["ema_sha256"])
        check(r["live_sha16"] == r["live_sha256"][:16] and r["ema_sha16"] == r["ema_sha256"][:16], "sha16 prefix mismatch")
        check(r["world_size"] == WORLD_SIZE_4GPU and r["mapping_version"] == MAPPING_VERSION_B371, "step world/mapping")
        check(r["tbm_on_in_step"] == 0 and r["gstats"]["n_tbm_part"] == 0, "dormant bridge")
        for k in ("wait_s_by_rank", "peak_alloc_gib_by_rank", "peak_resv_gib_by_rank"):
            check(type(r[k]) is list and len(r[k]) == WORLD_SIZE_4GPU, "4gpu list " + k)
        sl_sorted = sorted(by_step_slots[int(r["step"])], key=lambda x: int(x["slot_idx"]))
        ms_sorted = sorted(r["micros"], key=lambda x: int(x["slot_idx"]))
        loss_terms = []
        for sl, m in zip(sl_sorted, ms_sorted):
            exp = expected_exec_fields(sl, st)
            for k, val in exp.items():
                if k != "step":
                    check(k in m and type(m[k]) is type(val) and m[k] == val, f"micro {k} mismatch slot {sl['slot_idx']}")
            hex64(m.get("full_input_sha256"))
            check(m["supervised_count"] > 0 and math.isfinite(m["loss"]) and not m["tbm_used"], "micro supervision")
            loss_terms.append(float(m["loss"]) * float.fromhex(exp["multiplier_hex"]))
        check(r["loss"] == round(math.fsum(loss_terms) / float(WORLD_SIZE_4GPU), 5), "step aggregate loss mismatch")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--argv-json", type=Path)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--end", type=int, required=True, choices=[3, 2500, 3500])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--binding-sha", required=True)
    ap.add_argument("--ban-sha")
    ap.add_argument("--resume-sha")
    o = ap.parse_args()
    check(bool(o.argv_json or o.run), "provide approved argument list or existing run directory")
    hex64(o.binding_sha)
    v = load_spec()
    installed(v)
    if o.argv_json:
        argv_check(v, parse_args(v, read(o.argv_json)), o.end, o.arm, o.binding_sha, o.resume_sha)
    if o.run:
        metadata(v, read(o.run / "run_config.json"), o.end, o.arm, o.binding_sha, o.ban_sha)
        if o.end == 3:
            logs = [json.loads(l, object_pairs_hook=unique) for l in (o.run / "train_log.jsonl").read_text().splitlines() if l.strip()]
            replay(v, read(o.run / "parity_smoke_report.json"), logs, run_dir=o.run)
    print("4-GPU B371 Policy comparison PASS.")
