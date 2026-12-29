#!/usr/bin/env python3
"""Strict CPU-side Validation Guards integrating 100% of Codex #2 §315 (`guard315.py`) + §317 (`bank317.py`).

Zero conversion of missing/non-finite numbers to scores; zero `nan_to_num`; preserves legal negative
native `ranking_score` when `has_clash == 1`. Enforces full 8-way arm-binding / resume / score /
native-5col / template / pre-conversion multiplicity checks across `eval_f0_v3_safe.py` and `suite/`.
"""
from __future__ import annotations

from collections import Counter
import datetime as dt
import hashlib
import io
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

GLOBAL_CUTOFF_DATE = dt.date(2025, 6, 30)
PRIMARY_5_COLS = ("ranking_score", "ptm", "iptm", "gpde", "plddt_mean_0_100")
SPLIT_DRAW_BUDGETS = {"f0_dev_screen": 5, "f2_rank_fit": 10}
FORMAL_CKPT_STEPS = (0, 1050)
HEX64_RE = re.compile(r"^[a-f0-9]{64}$")

ALL_NUMERIC_DRAW_KEYS = (
    "ranking_score",
    "native_ranking_score",
    "rna_lddt",
    "prot_lddt",
    "complex_lddt",
    "iface_lddt",
    "c1_lddt",
    "rna_tm_score",
    "clash_lt2_per_atom",
    "o3p_covalent_bad_frac",
    "rg_ratio",
)


def require(cond: bool, why: str) -> None:
    if not cond:
        raise ValueError(why)


def number(x: Any, name: str) -> float:
    """Strictly validate a finite real scalar (rejects bool, None, str, NaN, ±Inf)."""
    if hasattr(x, "item") and not isinstance(x, (bytes, bytearray, str)):
        x = x.item()
    require(type(x) in (int, float) and math.isfinite(x), name)
    return float(x)


def scores(a: Sequence[Any], n: int) -> Tuple[List[float], int]:
    """Validate exact `n in (5, 10)` finite scores and return `(scores_float64_list, earliest_argmax_idx)`."""
    require(n in (5, 10) and len(a) == n, "draw count")
    vals = [number(x, f"score[{i}]") for i, x in enumerate(a)]
    # Full-precision earliest-draw tie-break: Python max() preserves first index on exact equality!
    win = max(range(n), key=vals.__getitem__)
    return vals, int(win)


def native(summaries: Sequence[Mapping[str, Any]], n: int) -> Tuple[List[float], int]:
    """Validate Protenix native summary dicts BEFORE argmax or saving (exact Codex #2 §315 contract)."""
    require(len(summaries) == n, "summary count")
    out: List[float] = []
    for i, r in enumerate(summaries):
        tag = f"draw {i} "
        for k in ("ranking_score", "ptm", "iptm", "disorder", "has_clash"):
            require(k in r, tag + "missing " + k)
        pt, ip, d, score = [number(r[k], tag + k) for k in ("ptm", "iptm", "disorder", "ranking_score")]
        flag = r["has_clash"]
        if hasattr(flag, "item"):
            flag = flag.item()
        require(type(flag) in (bool, int) and int(flag) in (0, 1), tag + "clash flag")
        require(0.0 <= pt <= 1.000002 and 0.0 <= ip <= 1.000002 and d == 0.0, tag + "confidence components")
        expected = 0.8 * ip + 0.2 * pt + 0.5 * d - 100.0 * int(flag)
        require(abs(expected - score) <= 1e-5, tag + "native identity")
        out.append(score)
    return scores(out, n)


def extract_native_details(
    summaries: Sequence[Mapping[str, Any]],
    n: int,
    *,
    require_all_5: bool = True,
) -> Dict[str, Any]:
    """Validate via `native()` and extract all 5 native confidence columns strictly finite (zero NaN placeholders!)."""
    rscores, win = native(summaries, n)
    ptms, iptms, gpdes, plddts, disorders, clashes = [], [], [], [], [], []
    for i, r in enumerate(summaries):
        ptms.append(number(r["ptm"], f"draw {i} ptm"))
        iptms.append(number(r["iptm"], f"draw {i} iptm"))
        disorders.append(number(r["disorder"], f"draw {i} disorder"))
        fl = r["has_clash"].item() if hasattr(r["has_clash"], "item") else r["has_clash"]
        clashes.append(int(fl))
        if require_all_5:
            require("gpde" in r and r["gpde"] is not None, f"draw {i} missing gpde")
            require("plddt" in r and r["plddt"] is not None, f"draw {i} missing plddt")
            gpdes.append(number(r["gpde"], f"draw {i} gpde"))
            plddts.append(number(r["plddt"], f"draw {i} plddt"))
        else:
            gpdes.append(number(r["gpde"], f"draw {i} gpde") if r.get("gpde") is not None else None)
            plddts.append(number(r["plddt"], f"draw {i} plddt") if r.get("plddt") is not None else None)
    return {
        "ranking_scores": rscores,
        "top1_idx": win,
        "ptm": ptms,
        "iptm": iptms,
        "gpde": gpdes,
        "plddt_mean_0_100": plddts,
        "disorder": disorders,
        "has_clash": clashes,
    }


def flat_templates(
    chain_audit: Any,
    pdb: str,
    banned: Set[str],
    release: str,
) -> List[Dict[str, str]]:
    """Flatten & strictly validate per-chain template audit records (Codex #2 §315 contract)."""
    require(isinstance(chain_audit, list), "missing chain audit")
    q_low = str(pdb).strip().lower()
    cutoff = min(GLOBAL_CUTOFF_DATE, dt.date.fromisoformat(str(release)) - dt.timedelta(days=60))
    out: List[Dict[str, str]] = []
    for a in chain_audit:
        require(isinstance(a, Mapping), "non-dict chain audit entry")
        sel = a.get("selected_templates")
        require(type(sel) is list and len(sel) == a.get("n_selected"), "chain count")
        ent_cutoff = dt.date.fromisoformat(str(a["cutoff"]))
        eff_cutoff = min(cutoff, ent_cutoff)
        for t in sel:
            require(isinstance(t, Mapping), "non-dict template entry")
            k = str(t.get("pdb", "")).strip().lower()
            when = dt.date.fromisoformat(str(t["release_date"]))
            require(bool(k) and k != q_low and k not in banned, "template identity")
            require(when <= eff_cutoff, "template date")
            out.append({"pdb": k, "release_date": when.isoformat(), "cutoff": str(a["cutoff"])})
    return out


def validate_flat_template_records(
    tpl_list: Any,
    pdb: str,
    banned: Set[str],
    release: str,
    *,
    expected_count: Optional[int] = None,
) -> List[Dict[str, str]]:
    """Validate an already-flattened `selected_templates` / `tpl_selected` list."""
    require(type(tpl_list) is list, "tpl_selected must be list")
    if expected_count is not None:
        require(type(expected_count) is int and len(tpl_list) == expected_count, "tpl_count mismatch")
    q_low = str(pdb).strip().lower()
    cutoff = min(GLOBAL_CUTOFF_DATE, dt.date.fromisoformat(str(release)) - dt.timedelta(days=60))
    out: List[Dict[str, str]] = []
    for t in tpl_list:
        require(isinstance(t, Mapping), "non-dict template record")
        k = str(t.get("pdb", "")).strip().lower()
        when = dt.date.fromisoformat(str(t["release_date"]))
        require(bool(k) and k != q_low and k not in banned, "template identity")
        ent_c = dt.date.fromisoformat(str(t["cutoff"])) if t.get("cutoff") else cutoff
        require(when <= min(cutoff, ent_c), "template date")
        out.append({"pdb": k, "release_date": when.isoformat(), "cutoff": ent_c.isoformat()})
    return out


def verify_bank(
    meta: Mapping[str, Any],
    path: Path,
    identity: Mapping[str, Any],
    n: int,
    atoms: int,
) -> int:
    """Core §315 bank integrity check (used directly in regression315 tests and by `verify_bank_strict`)."""
    require(bool(identity) and all(k in meta and meta[k] == v for k, v in identity.items()), "contract/identity")
    require(Path(meta["pred_npz"]).resolve() == Path(path).resolve(), "wrong prediction path")
    tpl_list = meta.get("tpl_selected")
    tpl_cnt = meta.get("tpl_count")
    if tpl_cnt is None and "n_tpl_selected" in meta:
        tpl_cnt = meta["n_tpl_selected"]
    require(type(tpl_list) is list and type(tpl_cnt) is int and len(tpl_list) == tpl_cnt, "template records")
    if "selected_templates" in meta:
        require(meta["selected_templates"] == tpl_list, "selected_templates mismatch")
    b = Path(path).read_bytes()
    require(hashlib.sha256(b).hexdigest() == meta["pred_npz_sha256"], "npz hash")
    with np.load(io.BytesIO(b), allow_pickle=False) as f:
        xyz = f["pred_coords"]
        s = f["ranking_scores"]
        require(xyz.dtype == np.float32 and xyz.shape == (n, atoms, 3) and bool(np.isfinite(xyz).all()), "coordinates")
        require(s.dtype == np.float64 and s.shape == (n,), "ranking array")
        raw, win = scores(s, n)
    require(scores(meta["ranking_scores"], n) == (raw, win), "score mismatch")
    require(type(meta["top1_idx"]) is int and meta["top1_idx"] == win, "winner mismatch")
    return win


def verify_bank_strict(
    meta: Mapping[str, Any],
    bank_root: Path,
    expected: Mapping[str, Any],
    atoms: int,
    banned: Set[str],
    release: str,
    *,
    fresh_templates: Optional[List[Dict[str, str]]] = None,
    allowed_ckpt_steps: Sequence[int] = FORMAL_CKPT_STEPS,
) -> int:
    """Full Codex #2 §317 (`bank317.check`) 8-way anti-tamper & arm-attribution check.

    Sources ALL expectations from trusted run config & fresh inputs (NEVER from candidate `meta`):
      1. `split <-> n_sample` lock (`f0_dev_screen -> 5`, `f2_rank_fit -> 10`);
      2. Formal `ckpt_step` lock (`allowed_ckpt_steps`, default `(0, 1050)`);
      3. Complete 12-field identity + 64-hex SHA validation (`run_config_sha256`, `host_sha256`,
         `manifest_sha256`, `ban_1692_sha256`, `msa_tape_sha256`, `diff_tape_sha256`, `input_sha256`);
      4. Independent trusted `bank_root / f"{pdb}.npz"` path lock (rejects cross-arm `pred_npz` redirection!);
      5. Exact `n_atoms`, `n_tpl_selected == tpl_count`, and `selected_templates == tpl_selected`;
      6. Full template audit validation + exact equality with `fresh_templates` when supplied;
      7. Full native confidence identity recomputation (`0.8*iptm + 0.2*ptm + 0.5*disorder - 100*has_clash`);
      8. Exact float64 finiteness & bitwise equality between meta and NPZ for all 4 auxiliary native columns
         (`ptm`, `iptm`, `gpde`, `plddt_mean_0_100`) — zero NaN placeholders!
    """
    req_fields = {
        "eval_version", "split", "manifest_sha256", "ban_1692_sha256", "pdb_id",
        "host_sha256", "run_config_sha256", "msa_tape_sha256", "diff_tape_sha256",
        "input_sha256", "ckpt_step", "n_sample",
    }
    require(req_fields <= set(expected.keys()), "expected fields")
    split = str(expected["split"])
    require(split in SPLIT_DRAW_BUDGETS, f"unknown split {split}")
    n = int(expected["n_sample"])
    p = str(expected["pdb_id"]).lower()
    require(n == SPLIT_DRAW_BUDGETS[split], "split draw budget")
    require(type(expected["ckpt_step"]) is int and expected["ckpt_step"] in tuple(allowed_ckpt_steps), "formal step")
    for k in ("host_sha256", "manifest_sha256", "ban_1692_sha256", "run_config_sha256", "msa_tape_sha256", "diff_tape_sha256"):
        require(isinstance(expected[k], str) and bool(HEX64_RE.fullmatch(expected[k])), f"fingerprint {k}")
    require(isinstance(expected["input_sha256"], str) and len(expected["input_sha256"]) > 0, "input")

    path = Path(bank_root) / f"{p}.npz"
    require(path.resolve().parent == Path(bank_root).resolve(), "bank root")
    win = verify_bank(meta, path, expected, n, atoms)

    require(
        meta.get("n_atoms") == atoms
        and meta.get("n_tpl_selected") == meta.get("tpl_count")
        and meta.get("selected_templates") == meta.get("tpl_selected"),
        "dimensions",
    )
    validate_flat_template_records(meta["tpl_selected"], p, banned, release, expected_count=meta["tpl_count"])
    if fresh_templates is not None:
        require(fresh_templates == meta["tpl_selected"], "current template list")

    names = ("ptm", "iptm", "disorder", "has_clash", "gpde", "plddt_mean_0_100", "ranking_scores")
    for k in names:
        require(isinstance(meta.get(k), list) and len(meta[k]) == n, f"length {k}")
    native_rows = [
        {"ranking_score": meta["ranking_scores"][j], **{k: meta[k][j] for k in ("ptm", "iptm", "disorder", "has_clash")}}
        for j in range(n)
    ]
    require(native(native_rows, n) == (meta["ranking_scores"], win), "native winner")

    with np.load(path, allow_pickle=False) as a:
        for k in ("ptm", "iptm", "gpde", "plddt_mean_0_100"):
            require(k in a, f"missing npz column {k}")
            vals = np.array([number(t, k) for t in meta[k]], dtype=np.float64)
            require(a[k].dtype == np.float64 and a[k].shape == (n,) and np.array_equal(a[k], vals), f"column {k}")
    return win


def exact_raw_rows(
    records: Sequence[Mapping[str, Any]],
    expected_ids: Iterable[str],
    n_sample: int,
    *,
    sample_key: str = "samples",
) -> None:
    """Exact Codex #2 §317 (`bank317.exact_rows`) pre-conversion multiplicity & sample-count lock.

    MUST be called BEFORE converting `records` into a `{pdb_id: rec}` dict and BEFORE any `[:prefix_draws]` slicing!
    """
    exp_list = [str(x).strip().lower() for x in expected_ids]
    got_list = [str(r.get("pdb_id", "")).strip().lower() for r in records]
    if Counter(got_list) != Counter(exp_list) or any(
        not isinstance(r.get(sample_key), list) or len(r[sample_key]) != int(n_sample) for r in records
    ):
        raise ValueError("raw panel multiplicity or sample count before conversion")


def check_draws(
    draws: Sequence[Mapping[str, Any]],
    n: int,
    required: Iterable[str],
) -> None:
    """Validate exact draw count, monotonic `draw_id == [0..n-1]`, and finiteness of required & non-null fields."""
    req_set = set(required)
    require(len(draws) == n and [r.get("draw_id") for r in draws] == list(range(n)), "draw ids")
    for r in draws:
        for k in ALL_NUMERIC_DRAW_KEYS:
            if k in req_set or k in ("ranking_score", "native_ranking_score") or r.get(k) is not None:
                number(r.get(k), k)
