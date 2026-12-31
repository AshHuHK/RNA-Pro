"""Read Wave 4A archives, recompute descriptive counts and write TSV on stdout."""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

assert __debug__
here = Path(__file__).resolve().parent
a = here.parents[1] / "exp/w4a_scenario_a"
b = here.parent / "b25_w4a_audit"
sha = lambda raw: hashlib.sha256(raw).hexdigest()
manifests = {}
for root, pin in [
    (a, "5bbbf52d318ebf794394764adaeeb313d9c6b569ef5a9627f57fa69c85a50fa9"),
    (b, "672059a8f884a713bfa0bdb8cafa8535d7808446c894ea68f42885a5ad439b49"),
]:
    manifest = (root / "SHA256SUMS").read_bytes()
    assert sha(manifest) == pin
    manifests[root] = {p: h for h, p in (line.split("  ",1) for line in manifest.decode().splitlines())}

def checked(root, name):
    raw = (root / name).read_bytes()
    assert sha(raw) == manifests[root][name]
    return raw.decode()

def rows(name):
    return csv.DictReader(checked(b, name + ".tsv").splitlines(), delimiter="\t")

end = {}
for row in rows("by_target"):
    if row["stage"] == "polished" and row["variant"] in ("C", "T") and row["applied"] == "True":
        k = row["trajectory"]
        result = tuple(row[x] for x in ("safe7_full", "hits", "safe_valid_full", "safe_path_full"))
        assert end.setdefault(k, result) == result
history = defaultdict(list)
for row in rows("step_checks"):
    if (row["run"], row["entity"], row["size"]) == ("S", "K2", "12"):
        history[row["trajectory"]].append(row)
assert len(history) == 26
proc = {}
def partition(groups):
    assert sorted(x for g in groups for x in g) == list(range(12))
    return frozenset(frozenset(g) for g in groups)
for key, frame_rows in sorted(history.items()):
    _, target, uid, entity, arm = key.split("/")
    logs = json.loads(checked(a, f"results/{target}/20261231/{uid}/{arm}/forces.json"))
    assert len(logs) == len(frame_rows) == 66
    track = []
    prev = None
    for i, (r, log) in enumerate(zip(sorted(frame_rows, key=lambda z: int(z["i"])), logs), 94):
        assert int(r["i"]) == i
        assert (arm == "T" and i >= 125) == log["hog_active"] == ("set_hog" in log["terms"])
        c = log["coord"]
        ordered = tuple(frozenset(g) for g in c["groups"])
        groups = partition(ordered)
        ring_groups = partition(log["hog"]["rings"])
        match = int(groups == ring_groups)
        assert match == int(r["groups_full"])
        change = None if prev is None else int(prev != ordered)
        if prev is not None:
            assert bool(change) == c["changed"] == (r["coord_switch"] == "True")
        regroup = None if prev is None else int(partition(prev) != groups)
        track.append((ordered, ring_groups, match, change, regroup))
        prev = ordered
    proc[target, uid, arm] = track
keys = sorted({(t, u) for t,u,_ in proc})
assert len(keys) == 13
for t,u in keys:
    assert proc[t,u,"C"][:31] == proc[t,u,"T"][:31]

out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
out.writerow("id uid arm phase steps agree transitions ordered_change unordered_change safe true_edges safe_rings safe_path".split())
for arm in ("C", "T"):
    for key in [None] + keys:
        tracks = [proc[t,u,arm] for t,u in (keys if key is None else [key])]
        target,uid = key or ("ALL","-")
        for phase,lo,hi in (("all",0,66),("early",0,31),("late",31,66)):
            obs = [p for track in tracks for p in track[lo:hi]]
            within = [p for track in tracks for p in track[lo+1:hi]]
            res = end[f"S/{target}/{uid}/K2/{arm}"] if key and phase == "all" else ("",)*4
            out.writerow([target, uid, arm, phase, len(obs), sum(p[2] for p in obs),
                          len(within), sum(p[3] for p in within), sum(p[4] for p in within), *res])
