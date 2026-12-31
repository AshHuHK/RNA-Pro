"""Strict argv & run_config guard for Stage 1 Step-250 cap=0.75 migration (targets 253 and 2500 only)."""
from pathlib import Path
import argparse, hashlib, json

MIG_DIR = Path(__file__).resolve().parent
AMEND = json.loads((MIG_DIR / "amendment_r250_cap075.json").read_text(encoding="utf-8"))
ORIG_ARGV = json.loads((MIG_DIR.parent / "argv_seg1_2500.json").read_text(encoding="utf-8"))

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def parse_exact_pairs(arr):
    need(isinstance(arr, list) and len(arr) % 2 == 0, "argv must be key-value list")
    out = {}
    for i in range(0, len(arr), 2):
        k, v = arr[i], arr[i + 1]
        need(isinstance(k, str) and k.startswith("--") and isinstance(v, str), f"bad token pair at {i}: {k!r}={v!r}")
        need(k not in out, f"duplicate option {k}")
        out[k] = v
    return out

def check_argv(arr, end: int):
    need(end in (253, 2500), f"unsupported target {end}")
    base = parse_exact_pairs(ORIG_ARGV)
    cur = parse_exact_pairs(arr)
    expected_extra = {
        "--rnet2_warn_rms_ratio": "0.40",
        "--resume": AMEND["parent_ckpt_dir"],
        "--resume_expected_sums_sha": AMEND["parent_sums_sha256"],
        "--resume_migrate_rnet2_cap_from": "0.25",
        "--resume_migrate_parent_dir": AMEND["parent_ckpt_dir"],
        "--resume_migrate_parent_sums_sha": AMEND["parent_sums_sha256"],
    }
    expected_keys = set(base.keys()) | set(expected_extra.keys())
    need(set(cur.keys()) == expected_keys, f"key mismatch: extra={set(cur.keys())-expected_keys}, missing={expected_keys-set(cur.keys())}")
    for k, v in base.items():
        if k == "--out_dir":
            need(Path(cur[k]).resolve() != Path(AMEND["original_run_dir"]).resolve(), "must not write to original run dir")
        elif k == "--max_steps_this_run":
            need(int(cur[k]) == end, f"max_steps_this_run {cur[k]} != {end}")
        elif k == "--rnet2_max_rms_ratio":
            need(float(cur[k]) == 0.75, f"rnet2_max_rms_ratio {cur[k]} != 0.75")
        else:
            need(cur[k] == v, f"unapproved drift on {k}: {cur[k]!r} != {v!r}")
    for k, v in expected_extra.items():
        need(cur[k] == v, f"migration arg mismatch on {k}: {cur[k]!r} != {v!r}")
    p0 = MIG_DIR.parent.parent
    for fname, exp_sha in AMEND["pinned_sources_sha256"].items():
        if fname.endswith(".json"):
            p = MIG_DIR / fname
        elif fname == "rnet2_s_only_branch.py":
            p = p0.parent / "nodeC_stage0/rnet2_s_only_unit_check/rnet2_s_only_branch.py"
        elif fname == "ddp_resume_state.py":
            p = p0.parent / "shared_code/ddp_resume_state.py"
        else:
            p = p0 / fname
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        need(got == exp_sha, f"pinned source sha mismatch for {fname}: {got} != {exp_sha}")
    sr = Path(cur["--out_dir"]) / "slot_receipts.jsonl"
    need(sr.is_file(), f"missing pre-seeded slot_receipts.jsonl at {sr}")
    raw = sr.read_bytes()
    need(len(raw) >= AMEND["slot_receipts_prefix_bytes"], "slot_receipts shorter than 250-step prefix")
    need(hashlib.sha256(raw[:AMEND["slot_receipts_prefix_bytes"]]).hexdigest() == AMEND["slot_receipts_prefix_sha256"], "slot_receipts prefix sha mismatch")
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--argv-json", type=Path, required=True)
    ap.add_argument("--end", type=int, required=True, choices=[253, 2500])
    a = ap.parse_args()
    check_argv(json.loads(a.argv_json.read_text(encoding="utf-8")), a.end)
    print(f"guard385_cap075 PASS (end={a.end}, argv={a.argv_json.name})")

if __name__ == "__main__":
    main()
