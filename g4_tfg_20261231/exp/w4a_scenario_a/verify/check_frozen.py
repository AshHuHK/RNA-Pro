"""CPU-only verification of Wave 1B K2 controls at the first seed.

Regenerates frozen.json when absent. Existing locks are checked without rewriting.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[2]
BASE = TEAM / "exp/w1b_g4_v2"
ROSTER = TEAM / "audits/b03_panel_audit/runlist_Post21.tsv"
SEED = 20261231
ROSTER_SHA = "36400c0fcac6474b47fd504bd98ff90ac20c9b9b3b8fb8e57b89470960aa1343"
ROOT_SHA = "ab4378854555bb3b8983422c5f9b3d7e4ff76764492723de8c7e3a1af42dcbf7"
FILES = {"meta.json","step_stats.json","tail.json","raw.npz","raw_ions.npz",
         "raw_conf.json","polished.npz","polished_ions.npz","polished_conf.json"}


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(data):
    rows = [line.split("  ", 1) for line in data.decode().splitlines()]
    hashes = {name:sha for sha,name in rows}
    check(len(rows)==len(hashes), "duplicate manifest entry")
    return hashes


def main():
    panel = ROSTER.read_bytes()
    check(digest(panel)==ROSTER_SHA, ROSTER)
    rows = list(csv.DictReader(panel.decode().splitlines(), delimiter="\t"))
    check(len(rows)==len({row["id"] for row in rows})==12, "roster coverage")
    root = (BASE/"SHA256SUMS").read_bytes()
    check(digest(root)==ROOT_SHA, "Wave 1B master manifest")
    index = manifest(root)
    result = {}
    checked = 0
    for row in rows:
        name = row["id"]
        check(digest(row["sequence"].encode())==row["sha256"],name)
        group = BASE/"results"/name/str(SEED)
        ctrl = group/"K2_NoForceV2_a00"
        tape = group/"K2_tape.npz"
        local = ctrl/"SHA256SUMS"
        check(not group.is_symlink() and not ctrl.is_symlink(),group)
        check({p.name for p in ctrl.iterdir()} == FILES | {"SHA256SUMS"},ctrl)
        payloads = {}
        for p in (tape,local):
            check(not p.is_symlink(),p)
            data = p.read_bytes()
            sha = digest(data)
            check(sha==index[str(p.relative_to(BASE))],p)
            payloads[p.name]=sha
            checked += 1
        sub = manifest(data)
        check(set(sub)==FILES,local)
        for filename in sorted(FILES):
            p = ctrl/filename
            check(not p.is_symlink(),p)
            data = p.read_bytes()
            check(digest(data)==sub[filename]==index[str(p.relative_to(BASE))],p)
            checked += 1
            if filename=="meta.json":
                m = json.loads(data)
                expected = dict(name=name,seed=SEED,entity="K2",arm="NoForceV2",
                                eff_amp=0.,budget=0.,vjps=0,tail_slots=40,
                                oracle=False,tape_sha=payloads[tape.name])
                check(all(m[k]==v for k,v in expected.items()),p)
            elif filename=="step_stats.json":
                check(json.loads(data)==[],p)
            elif filename=="tail.json":
                check([r["i"] for r in json.loads(data)]==list(range(160,200)),p)
        result[name]=dict(tape_sha=payloads[tape.name],f_manifest_sha=payloads[local.name])
    raw=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    out=HERE/"frozen.json"
    if out.exists():
        check(out.read_bytes()==raw, "existing lock differs")
    else:
        with out.open("xb") as handle:
            handle.write(raw)
    print(f"PASS seed={SEED} K2_controls={len(result)} manifest_entries={checked} "
          f"frozen_sha256={digest(raw)}")


if __name__=="__main__":
    main()
