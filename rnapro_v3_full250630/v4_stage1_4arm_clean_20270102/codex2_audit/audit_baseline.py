"""Content pins from §357, verified before any binding to candidate code."""
import ast
from hashlib import sha256
from audit_common import HERE, ROOT, need, checked, sha, key, read

BUNDLE="22cd8290c9b350cfdb1509eeec7829daa0c9eb15ef888e4b0dfbdf9be75e1d47"
FOUR=("NATIVE","BALANCED","FRONTIER_TOPO","SIGMA_MULTISCALE")

def entries():
    p=checked(HERE/"BUNDLE357.sha256",BUNDLE)
    v={name:h for h,name in (line.split(maxsplit=1) for line in p.read_text().splitlines())}
    need(len(v)==33,"wrong §357 inventory")
    return v

def host_delta(raw, original):
    change=b",cache_enabled=False"
    target=b'enabled=ifd["ref_pos"].is_cuda'+change+b"):"
    need(raw.count(target)==1 and raw.count(change)==1,"missing exact cache fix")
    offset=raw.index(target)+target.index(change)
    old=raw[:offset]+raw[offset+len(change):]
    need(len(change)==20 and sha256(old).hexdigest()==original,"additional host changes")
    nodes=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=="trunk"]
    need(len(nodes)==1,"unique trunk")
    contexts=[n for n in ast.walk(nodes[0]) if isinstance(n,ast.With) and
              any(isinstance(it.context_expr,ast.Call) and ast.unparse(it.context_expr.func)=="torch.autocast"
                  and any(k.arg=="cache_enabled" and isinstance(k.value,ast.Constant) and k.value.value is False
                          for k in it.context_expr.keywords) for it in n.items)]
    need(len(contexts)==1 and any(isinstance(q,ast.Call) and ast.unparse(q.func)=="host.get_pairformer_output"
                                 for q in ast.walk(contexts[0])),"unprotected recycle")
    return dict(old=original,now=sha256(raw).hexdigest(),added=len(change),line=contexts[0].lineno)


def fixed(pins):
    stable={k:h for k,h in pins.items() if k in ("build_schedule.py","crop_safe.py","environment.json",
            "replay_crops.py") or k.startswith(("reports/crops_","reports/gloo_","reports/real_","reports/prefetch_"))}
    need(len(stable)==12 and all(sha(ROOT/k)==h for k,h in stable.items()),"§357 fixed evidence drift")
    old=read(checked(HERE/"CPU361.json","2ca137fdc6c65229345250aac3058ef677a625acd889710e8d6345e2fde3eed3"))
    files=old["result"]["snapshot"]["files"]
    same={k:files[k] for k in ("loss_stream.py","state.py")}
    for name,digest in same.items():
        checked(ROOT/name,digest)
    return dict(fixed357=len(stable),fixed361=same,host=host_delta((ROOT/"host.py").read_bytes(),pins["host.py"]))


def verify(legacy=False):
    v=entries()
    data={k:h for k,h in v.items() if k.startswith("data_v4_2500/")}
    root=ROOT/"data_v4_2500"
    need(not root.is_symlink() and not any(p.is_symlink() for p in root.rglob("*")),"data link")
    actual={p.relative_to(ROOT).as_posix():sha(p) for p in root.rglob("*") if p.is_file()}
    need(len(data)==5 and data==actual,"changed tape, crop or extra data")
    checked(HERE/"ref357.py",v["loss_stream.py"])
    checked(HERE/"PREFETCH357.json",v["reports/prefetch_0.json"])
    checked(HERE/"REAL357.json",v["reports/real_0.json"])
    out=dict(data=data,source=BUNDLE,identity=key(data))
    if not legacy:
        out["fixed"]=fixed(v)
    return out


def reports():
    pins=entries()
    checked(ROOT/"reports/original_357.sha256",BUNDLE)
    fixed(pins)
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

