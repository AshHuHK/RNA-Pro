"""NON_PRODUCTION_RESEARCH · Stage 2 HOLD. CPU prediction-only postprocessing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import stat
import sys
import time
import types
import zipfile

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np

TAG="NON_PRODUCTION_RESEARCH · Stage 2 HOLD"
PK=Path(__file__).resolve().parents[1]
E=PK/"codex_E1"
ZIP="5783f14a60328241171c56aa5b52af0a4313a46a65c398539d60b7c7b8b6c959"
IO="72bf90e8faca5a45a1eaffaaae1a200b0101dff9fc6b563feddedd79c220cf34"
ARMS={"rna":{"Bypass":"RAW","StrongTail":"StrongTail","B":"proj","Unproj":"Unproj","Fixed_C1":"fixed_c1"},
      "rnp":{a:a for a in ("A","A42","B","C","D")}}

def need(ok,why):
    if not ok: raise RuntimeError(f"{TAG} | {why}")

def h(b):
    return sha256(b).hexdigest()

def read(path,pin):
    need(path.is_absolute() and path.resolve()==path and not path.is_symlink(),"path")
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as stream:
        need(stat.S_ISREG(os.fstat(stream.fileno()).st_mode),"regular file")
        data=stream.read()
    need(h(data)==pin,"digest "+path.name)
    return data

def dump(v):
    def conv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    return (json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False,default=conv)+"\n").encode()

def put(p,b):
    with p.open("xb") as f:f.write(b)
    need(h(p.read_bytes())==h(b),"output bytes")
    return h(b)

def load_reader():
    path=E/"stage3b_inputs/stage3b_io_mixed_v1.py"
    mod=types.ModuleType("s3b_reader")
    mod.__file__=str(path)
    exec(compile(read(path,IO),str(path),"exec"),mod.__dict__)
    return mod

def install(dest):
    data=read(E/"hpolish_cert.zip",ZIP)
    dest.mkdir(mode=0o700)
    sub=dest/"hpolish_cert"
    sub.mkdir()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for member in z.infolist():
            p=Path(member.filename)
            need(p.parent==Path("hpolish_cert") and p.suffix in (".py",".txt",".md")
                 and stat.S_ISREG(member.external_attr>>16),"package member")
            put(dest/p,z.read(member))
    need("hpolish_cert" not in sys.modules,"preloaded package")
    sys.path.insert(0,str(dest))
    from hpolish_cert import engine
    need(Path(engine.__file__).resolve()==sub/"engine.py","package origin")
    return engine.run_slot

def identity(stem,mode,s,arm):
    ordinal=int(stem) if stem.isdigit() else 0
    return dict(stem=stem,mode=mode,ordinal=ordinal,package_slot=ordinal+1 if stem.isdigit() else 0,
                parent=s,slot=s,arm=arm)

def metrics(mode,t,raw,final,info):
    delta=np.linalg.norm(final.astype(float)-raw.astype(float),axis=1)
    result=dict(max_disp=float(delta.max(initial=0)),lr_rms=None,lr_max=None)
    if mode=="rna":
        if info is not None:
            result.update(lr_rms=info["post"]["long_rms"],lr_max=info["post"]["long_max"])
    else:
        ctrl=info["control"] if info is not None else {}
        complete=bool(info and info["match_complete"])
        balanced=complete and ctrl["B_atoms"]==ctrl["C_atoms"] and ctrl["requested"]==ctrl["matched"]
        need(not complete or balanced,"match counts")
        result.update(match_complete=complete,balanced=balanced,
                      active_balanced=balanced and ctrl["requested"]>0,
                      **{k:ctrl.get(k) for k in ("B_atoms","C_atoms","requested","matched")})
        bb=t["backbone_cb"]
        cb=bb & (t["atom_name"]=="CB")
        for label,mask in (("backbone_cb",bb),("backbone",bb&~cb),("cb",cb)):
            same=raw[mask].tobytes()==final[mask].tobytes()
            need(same,"frozen "+label)
            result[label+"_bytes_equal"]=same
            result[label+"_max_disp"]=float(delta[mask].max(initial=0))
    return result

def execute(task):
    stem,mode,s,arm=task
    x,t,top=INPUTS[stem]
    raw=x[s]
    start=time.perf_counter()
    error=None
    try:
        final,proposal,caps,info,proof=ENGINE(t,raw.copy(),mode,ARMS[mode][arm])
        for a in (proposal,final):
            need(a.shape==raw.shape and a.dtype==np.float32 and np.isfinite(a).all(),"output FP32")
        need(caps.shape==(len(raw),) and caps.dtype==np.float64 and np.isfinite(caps).all() and (caps>=0).all(),"caps")
        need((raw[caps==0].tobytes()==final[caps==0].tobytes()) and
             (np.linalg.norm(final.astype(float)-raw.astype(float),axis=1)<=caps).all(),"frozen or cap")
        stats=info["solver" if mode=="rna" else "info"]
        nfe=int(stats["nfe"])
        need(0<=nfe<=120,"evaluation budget")
        if info.get("exception") or stats.get("status")=="engineering_failure":
            error="engineering_failure"
        G=bool(info["post"]["G"])
        eligible=bool(info["eligible"]) and not error
        fallback=bool(info["fallback"]) or bool(error)
        need((eligible and not fallback) or final.tobytes()==raw.tobytes(),"fallback")
        extra=metrics(mode,t,raw,final,info)
        dump([info,proof,extra])
    except Exception as e:
        error=type(e).__name__+": "+str(e)[:240]
        final=proposal=raw
        caps=np.zeros(len(raw),dtype=np.float64)
        info=proof=None
        nfe=G=None
        eligible,fallback=False,True
        extra=metrics(mode,t,raw,final,None)
    path=OUT/f"{stem}_{s:02d}_{arm}"
    buf=io.BytesIO()
    np.savez(buf,tag=TAG,raw=raw,proposal=proposal,final=final,caps=caps)
    npz=path.with_suffix(".npz")
    detail=path.with_suffix(".json")
    row=dict(**identity(stem,mode,s,arm),selected=s==top,**extra,
             eligible=eligible,fallback=fallback,error=error,G=G,nfe=nfe,NFE=nfe,
             path=str(npz.relative_to(PK)),sha256=put(npz,buf.getvalue()))
    row.update(details_path=str(detail.relative_to(PK)),details_sha256=put(detail,dump(dict(
        tag=TAG,**row,info=info,proof=proof,certificates=proof,pid=os.getpid(),seconds=time.perf_counter()-start))))
    return row

def parallel(out,inputs,engine,workers):
    global OUT,INPUTS,ENGINE
    OUT,INPUTS,ENGINE=out,inputs,engine
    tasks=[]
    for stem,(x,t,top) in inputs.items():
        mode="rnp" if t["protein"].any() else "rna"
        tasks.extend((stem,mode,s,arm) for s in range(10) for arm in ARMS[mode])
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("fork")) as pool:
        return list(pool.map(execute,tasks,chunksize=1))

def load_one(reader,pred,stem,ordinal,smoke,root,pin):
    m=reader.parse(read(pred/(stem+".meta.json"),pin))
    need(m["tag"]==TAG and m["ordinal"]==ordinal and type(m["ordinal"]) is int,"prediction identity")
    reader.check_slot("smoke" if smoke else "formal",ordinal,m["slot"])
    if smoke:
        need(m["inputs"]==reader.TRIO and m["axis_sha256"]==reader.AXIS and m["input_dir"]=="","smoke pins")
        directory=root
    else:
        import re
        need(re.fullmatch("[0-9_]+",m["input_dir"]) and root is not None,"input subdirectory")
        directory=root/m["input_dir"]
    _,g,meta=reader.read_bundle(directory,m["inputs"])
    need(all(m[k]==meta[k] for k in ("mode","slot","n_atoms","n_tokens","axis_sha256"))
         and m["calls"]["template"]==0,"metadata mismatch")
    data=read(pred/(stem+".npz"),m["data_sha256"])
    keys="pred_coords ranking_scores ptm iptm gpde plddt_mean_0_100 top1_idx".split()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(sorted(z.namelist())==sorted(k+".npy" for k in keys),"prediction keys")
    need(set(keys)==set(m["array_sha256"]),"array signatures")
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        a={k:z[k] for k in keys}
    for k,v in a.items():
        dtype,shape={"pred_coords":("<f4",(10,meta["n_atoms"],3)),"top1_idx":("<i8",())}.get(k,("<f8",(10,)))
        need(v.dtype.str==dtype and v.shape==shape and v.flags.c_contiguous and np.isfinite(v).all()
             and h(v.tobytes())==m["array_sha256"][k],"prediction "+k)
    top=int(a["ranking_scores"].argmax())
    need(type(m["top1_idx"]) is int and m["top1_idx"]==top==a["top1_idx"].item(),"ranking")
    return a["pred_coords"],g,top

def metadata(reader,pred,smoke):
    pins,records,failed={},{},{}
    for i in range(1 if smoke else 119):
        stem="smoke_0" if smoke else f"{i:03d}"
        p=pred/(stem+".meta.json")
        if not smoke:
            alt=pred/(stem+".failed.json")
            need(os.path.lexists(p)!=os.path.lexists(alt),"exactly one metadata file "+stem)
            if os.path.lexists(alt):p=alt
        need(p.resolve()==p and p.is_file(),"metadata path")
        blob=p.read_bytes()
        pins[stem]=h(blob)
        m=reader.parse(blob)
        need(m["mode"] in ARMS and type(m["ordinal"]) is int and m["ordinal"]==i,"metadata identity")
        reader.check_slot("smoke" if smoke else "formal",i,m["slot"])
        if p.name.endswith(".failed.json"):
            need(m.get("tag",TAG)==TAG and m.get("error"),"failure metadata")
            failed[stem]=m["error"]
        else:
            need(m["tag"]==TAG,"tag")
        records[stem]=m["mode"]
    if not smoke:
        need(list(records.values()).count("rna")==98 and list(records.values()).count("rnp")==21,"mode counts")
    return pins,records,failed,h("".join(pins.values()).encode("ascii"))

def placeholders(stem,mode,error):
    extra={} if mode=="rna" else dict(match_complete=False,balanced=False,active_balanced=False,
        B_atoms=None,C_atoms=None,requested=None,matched=None,backbone_cb_bytes_equal=None,
        backbone_cb_max_disp=None,backbone_bytes_equal=None,backbone_max_disp=None,
        cb_bytes_equal=None,cb_max_disp=None)
    return [dict(**identity(stem,mode,s,arm),**extra,selected=False,eligible=False,fallback=True,
                 G=False,nfe=0,NFE=0,max_disp=None,lr_rms=None,lr_max=None,
                 path=None,details_path=None,sha256=None,details_sha256=None,error=error,
                 prediction_failed=True) for s in range(10) for arm in ARMS[mode]]

def main():
    import tempfile
    ap=argparse.ArgumentParser(description=TAG,allow_abbrev=False)
    ap.add_argument("--mode",choices=["smoke","formal"],required=True)
    ap.add_argument("--subset",choices=["rna","rnp"])
    for k in ("pred_dir","out_dir","inputs_dir"):
        ap.add_argument("--"+k,type=Path,required=k!="inputs_dir")
    ap.add_argument("--meta_sha256")
    ap.add_argument("--meta_index_sha256")
    ap.add_argument("--workers",type=int,default=10)
    a=ap.parse_args()
    start=time.perf_counter()
    need(sys.dont_write_bytecode and sys.flags.optimize and os.environ.get("CUDA_VISIBLE_DEVICES")==""
         and os.environ.get("PYTHONHASHSEED")=="0" and a.workers>=1,"CPU settings")
    smoke=a.mode=="smoke"
    import re
    pred,out=a.pred_dir.absolute(),a.out_dir.absolute()
    def allowed(path,parent):
        need(parent in path.parents and '..' not in path.parts and all(
            n not in ('codex_E2','confirmation.jsonl','bioassembly_pkl') and
            not re.search(r'(?<![0-9])432[0-9]{4}(?![0-9])',n) for n in path.parts),'path scope')
    allowed(pred,PK/'runs')
    allowed(out,PK/'runs')
    if a.inputs_dir is not None:allowed(a.inputs_dir.absolute(),E)
    need(pred.resolve()==pred and out.resolve()==out and out.parent==PK/"runs"
         and pred.parent==out.parent and pred!=out and not out.exists(),"new output directory")
    need(smoke==(a.inputs_dir is None) and (smoke or not a.meta_sha256),"mode inputs")
    need(smoke==(a.subset is None) and (smoke or a.meta_index_sha256),"subset and formal index")
    reader=load_reader()
    pins,records,failed,index=metadata(reader,pred,smoke)
    names=[stem for stem,mode in records.items() if smoke or mode==a.subset]
    if a.meta_sha256:need(pins["smoke_0"]==a.meta_sha256,"meta pin")
    if a.meta_index_sha256:need(a.meta_index_sha256==index,"index pin")
    reader.reserve(out)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        if smoke:
            root=Path(tmp)
            for k,pin in reader.TRIO.items():
                put(root/k,read(E/"stage3b_smoke_v1"/k,pin))
        else:
            root=a.inputs_dir.absolute()
            need(root.resolve()==root,"formal inputs path")
        inputs={stem:load_one(reader,pred,stem,0 if smoke else int(stem),smoke,root,pins[stem])
                for stem in names if stem not in failed}
        need(all(bool(t["protein"].any())==(records[stem]=="rnp") for stem,(_,t,_) in inputs.items()),"mode")
    engine=install(out/"sealed")
    rows=parallel(out,inputs,engine,a.workers)
    for stem in names:
        if stem in failed:
            rows.extend(placeholders(stem,records[stem],failed[stem]))
    rows.sort(key=lambda r:(r["ordinal"],r["slot"],list(ARMS[r["mode"]]).index(r["arm"])))
    need(len(rows)==len(names)*50,"denominator")
    errors=sum(r["error"] is not None for r in rows)
    result=dict(tag=TAG,status="FAIL" if errors else "COMPLETE",mode=a.mode,workers=a.workers,errors=errors,
                n=len(rows),subset=a.subset,failed_ordinals=[int(s) for s in names if s in failed],
                meta_sha256=pins,meta_index_sha256=index,external_pin_checked=bool(a.meta_sha256 or a.meta_index_sha256),
                zip_sha256=ZIP,io_sha256=IO,script_sha256=h(Path(__file__).read_bytes()),
                seconds=time.perf_counter()-start,rows=rows)
    pin=put(out/"manifest.json",dump(result))
    print(TAG,result["status"],len(rows),errors,pin,flush=True)
    if errors:raise SystemExit(2)

if __name__=="__main__":
    main()
