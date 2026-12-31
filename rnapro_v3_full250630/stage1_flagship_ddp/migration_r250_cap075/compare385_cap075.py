"""CPU-only evidence comparator for user-approved cap=0.75 migration (250 -> 253 or 2500).
Exact mirror of Codex #2 phase0_384/compare385.py with rnet2_max_rms_ratio=0.75 (user approved 2026-12-31T00:46:57Z).
No training, no writes, no authorization."""
from pathlib import Path
import json, hashlib, argparse

Z = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261218/work_codex2/phase0_384")
OLD = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229/phase0_full250630/stage1_2gpu_official_20261230/train_stage1_3500")
NEW_CAP = 0.75

def ck(x): return hashlib.sha256(x).hexdigest()
def need(ok, msg):
    if not ok:
        raise ValueError(msg)
def pairs(p):
    d = dict(p)
    need(len(d) == len(p), "duplicate key")
    return d
def unpack(b): return json.loads(b, object_pairs_hook=pairs, parse_constant=lambda x: need(False, x))
def canonical(x): return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))
def same(a, b, k): need(canonical(a) == canonical(b), k)
def read(p): return unpack(p.read_bytes())
def lines(p):
    b = p.read_bytes()
    need(b.endswith(b"\n"), "truncated " + str(p))
    return [unpack(s) for s in b.splitlines()]

REF = read(Z / "audit385.json")
LF = "train_log.jsonl"
RF = "slot_receipts.jsonl"
for _p in [OLD / t for t in [LF, RF, "run_config.json"]] + [OLD / "ckpt_step_0250/SHA256SUMS"]:
    need(ck(_p.read_bytes()) == REF["inputs"][str(_p)], "prior evidence " + _p.name)
BASE = read(OLD / "run_config.json")
PRIOR = lines(OLD / LF)
SR = lines(OLD / RF)

def compare(cfg, logs, receipts, end):
    need(end in (253, 2500), "segment target")
    expected_cfg = {
        "start_step": 250,
        "target_end_step": end,
        "host_sha256": BASE["host_sha256"],
        "manifest_contract": BASE["manifest_contract"],
        "diagnostics": BASE["diagnostics"],
        "config_contract": dict(BASE["config_contract"], rnet2_max_rms_ratio=NEW_CAP),
        "receipt_preflight": dict(action="checked", retained=2186),
    }
    for k, v in expected_cfg.items():
        same(cfg[k], v, k)
    need(len(logs) > 0, "no log")
    first = logs[0]["step"]
    last = logs[-1]["step"]
    need(first in (1, 251) and min(end, 253) <= last <= end, "bounds")
    same([r["step"] for r in logs], list(range(first, last + 1)), "step order")
    if first == 1:
        same(logs[:250], PRIOR[:250], "pre-250 log")
    last_overlap = min(400, last)
    # tpl_max_rd is a per-process running-max telemetry counter (initialized "" at process start, never enters model/grads/loss)
    exclude = {"utc", "sec", "wait_s_by_rank", "peak_alloc_gib_by_rank", "peak_resv_gib_by_rank", "tpl_max_rd"}
    def select(x): return {k: v for k, v in x.items() if k not in exclude}
    for j in range(251, last_overlap + 1):
        same(select(PRIOR[j - 1]), select(logs[j - first]), "step " + str(j))
        need(logs[j - first].get("tpl_max_rd", "") <= "2025-06-30", "tpl_max_rd cutoff at step " + str(j))
        need(logs[j - first].get("tpl_max_rd", "") <= PRIOR[j - 1].get("tpl_max_rd", ""), "tpl_max_rd > prior at step " + str(j))
    same([r for r in receipts if r["step"] <= last_overlap], [r for r in SR if r["step"] <= last_overlap], "executed slot receipts")
    return dict(
        replay_start=251,
        replay_end=last_overlap,
        latest_step=last,
        matched=last_overlap - 250,
        approved_cap=NEW_CAP,
        exclusions=sorted(exclude),
        authority=False,
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--target", type=int, choices=[253, 2500])
    a = ap.parse_args()
    if a.run is not None:
        need(a.run.resolve() != OLD and a.target, "separate folder and target")
        raw = (a.run / RF).read_bytes()
        s = REF["prefix"][RF]
        need(ck(raw[:s["bytes"]]) == s["sha256"], "prefix digest")
        print(json.dumps(compare(read(a.run / "run_config.json"), lines(a.run / LF), lines(a.run / RF), a.target), sort_keys=True))
        return
    import copy
    f = dict(BASE, start_step=250, receipt_preflight=dict(action="checked", retained=2186),
             config_contract=dict(BASE["config_contract"], rnet2_max_rms_ratio=NEW_CAP))
    compare(f, PRIOR[250:], SR, 2500)
    compare(f, PRIOR, SR, 2500)
    compare(dict(f, target_end_step=253), PRIOR[250:253], [t for t in SR if t["step"] <= 253], 253)
    cases = [
        ("cap_old", lambda c, l, r: c["config_contract"].update(rnet2_max_rms_ratio=0.25)),
        ("cap_wrong", lambda c, l, r: c["config_contract"].update(rnet2_max_rms_ratio=0.50)),
        ("start", lambda c, l, r: c.update(start_step=0)),
        ("drop", lambda c, l, r: c["config_contract"].update(rnet2_drop_prob=0.5)),
        ("tape", lambda c, l, r: c["manifest_contract"].update(tape_sha256="0" * 64)),
        ("live", lambda c, l, r: l[0].update(live_sha16="wrong")),
        ("ema", lambda c, l, r: l[0].update(ema_sha16="wrong")),
        ("input", lambda c, l, r: l[0]["micros"][0].update(input_sha256="wrong")),
        ("loss", lambda c, l, r: l[0].update(loss=-1)),
        ("receipt", lambda c, l, r: r.pop()),
        ("step", lambda c, l, r: l.pop(2)),
    ]
    for name, mut in cases:
        args = copy.deepcopy((f, PRIOR[250:], SR))
        mut(*args)
        try:
            compare(*args, 2500)
        except ValueError:
            continue
        raise ValueError("negative failed to reject: " + name)
    print(f"SELF-TEST PASS: 3 controls and {len(cases)} negative controls passed (cap={NEW_CAP}).")

if __name__ == "__main__":
    main()
