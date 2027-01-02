"""Exercise the actual spawn, MSA, template and serialization path for the GPU smoke tape on CPU."""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from contracts import DATA, ROOT, require, save
from prefetch_v4 import samples
from train_ddp import sequence


def run():
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    tape=json.loads((DATA/"schedule.json").read_bytes())
    views=[json.loads(line) for line in (DATA/"crop_replay.jsonl").read_bytes().splitlines()]
    seq=[s for rank in (0,1) for group in sequence(tape,rank)[1:4] for s in group]
    seq.append(tape["slots"][max(views[:20000],key=lambda v:v["n_atoms"])["slot_idx"]])
    out=[]
    sites=[]
    for slot,x in samples(seq,views,ROOT/"runtime"/f"queue{sys.flags.optimize}",workers=3):
        m=x["meta"]
        print(m["slot_idx"],m["query_from"],m["msa_rows"],m["templates"],flush=True)
        require(m["selection_sha256"]==views[slot["slot_idx"]]["selection_sha256"],"queue selection")
        out.append(m)
        sites.append(dict(slot_idx=m["slot_idx"],**x["site_audit"]))
    require(len(out)==27 and out[-1]["n_tokens"]==640 and
            [m["slot_idx"] for m in out]==[s["slot_idx"] for s in seq],"order")
    save(ROOT/"reports"/f"prefetch_{sys.flags.optimize}.json",out)
    save(ROOT/"reports"/f"sites_{sys.flags.optimize}.json",sites)
    print("PASS prefetch")


if __name__=="__main__":
    run()
