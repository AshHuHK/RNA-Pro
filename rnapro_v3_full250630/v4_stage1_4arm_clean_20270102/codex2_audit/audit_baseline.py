"""Content pins from §357, verified before any binding to candidate code."""
from pathlib import Path
from audit_common import HERE, ROOT, need, checked, sha, key, read

BUNDLE="22cd8290c9b350cfdb1509eeec7829daa0c9eb15ef888e4b0dfbdf9be75e1d47"
FOUR=("NATIVE","BALANCED","FRONTIER_TOPO","SIGMA_MULTISCALE")

def entries():
    p=checked(HERE/"BUNDLE357.sha256",BUNDLE)
    v={name:h for h,name in (line.split(maxsplit=1) for line in p.read_text().splitlines())}
    need(len(v)==33,"wrong §357 inventory")
    return v

def verify():
    v=entries()
    data={k:h for k,h in v.items() if k.startswith("data_v4_2500/")}
    root=ROOT/"data_v4_2500"
    need(not root.is_symlink() and not any(p.is_symlink() for p in root.rglob("*")),"data link")
    actual={p.relative_to(ROOT).as_posix():sha(p) for p in root.rglob("*") if p.is_file()}
    need(len(data)==5 and data==actual,"changed tape, crop or extra data")
    checked(HERE/"ref357.py",v["loss_stream.py"])
    checked(HERE/"PREFETCH357.json",v["reports/prefetch_0.json"])
    checked(HERE/"REAL357.json",v["reports/real_0.json"])
    return dict(data=data,source=BUNDLE,identity=key(data))


def reports():
    pins=entries()
    checked(ROOT/"reports/original_357.sha256",BUNDLE)
    stable={k:h for k,h in pins.items() if k in ("build_schedule.py","crop_safe.py","host.py","environment.json",
            "replay_crops.py") or k.startswith(("reports/crops_","reports/gloo_","reports/real_","reports/prefetch_"))}
    need(len(stable)==13 and all(sha(ROOT/k)==h for k,h in stable.items()),"base implementation or evidence drift")
    queue=read(HERE/"PREFETCH357.json")
    origin=read(HERE/"REAL357.json")
    for t in (0,1):
        folder=ROOT/"reports"
        now=read(folder/f"prefetch_{t}.json")
        items={s["slot_idx"]:s for s in now}
        need(len(items)==len(now)==len(queue)==27,"prefetch count")
        for row in queue:
            need(all(items[row["slot_idx"]][k]==v for k,v in row.items()),"changed prefetch or order")
        host=read(folder/f"four_real_{t}.json")
        need(set(host["micro"])==set(FOUR) and len({x["common_sha256"] for x in host["micro"].values()})==1,
             "real CPU four-arm initial forward")
        need(all(origin[k]==host[k] for k in ("initial","frozen","groups")),"RAW groups")
        for arm in FOUR[:2]:
            current=host["micro"][arm]
            need(all(current[k]==v for k,v in origin["micro"][arm].items()),"§357 real micro drift "+arm)
    return dict(prefetch=len(queue),old=2,same=True)

