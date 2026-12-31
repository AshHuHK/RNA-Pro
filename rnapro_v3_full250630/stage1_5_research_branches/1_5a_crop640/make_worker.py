"""Derive the main/aux paired worker from the signed isolated prefetcher."""
from plan import *
L=H/'nodeC_stage0/qa_stage1_stress363'
def original(name,digest):
    b=(L/name).read_bytes();check(sha(b)==digest,name);return b.decode()
a=original('metrics357.py','3524b6e63a0870215251e0ab862270cfbcbee6412f6dc0f3cc6803f46ed0bf48')
(A/'metrics357.py').write_text(a)
s=original('stress_worker.py','d0f85e07adc900dff960d631ba21c361f69ab7126a8b3d86b1863fc8a82e9552')
def change(old,new):
    global s
    check(s.count(old)==1,old);s=s.replace(old,new)
change(s.splitlines()[0],'"""Isolated paired worker. Official 6107 OOF, fixed 512 auxiliary window, positive date checks."""')
change('from provider.stress_provider import StressProvider as RFMv4PriorProvider','from rfm_v4_provider import RFMv4PriorProvider')
change('    _STATE.clear()', '''    if len(rfm_provider.bindings)!=6107 or cfg["enable_tbm"]:raise RuntimeError("paired conditions")
    import t001_dataset
    original_crop=t001_dataset.crop_bioassembly_v2
    def tracked(*args,**kwargs):
        o=original_crop(*args,**kwargs)
        _STATE["last_ix"]=digest_ix(o)
        return o
    t001_dataset.crop_bioassembly_v2=tracked
    _STATE.clear()''')
change('    ta = crop_res["token_array"]','    _STATE["last_ix"]=digest_ix(crop_res)\n    ta = crop_res["token_array"]')
change('def _get_bio(pkl_path: str)', '''def digest_ix(o):
    ix=np.asarray(o['selected_token_indices'] if o['is_cropped'] else np.arange(len(o['token_array'])),dtype='<i4')
    return hashlib.sha256(ix.tobytes()).hexdigest()

def _get_bio(pkl_path: str, slot)''')
change('    bio = _STATE["feat"].load_bioassembly(Path(pkl_path))','''    import gzip,pickle,datetime
    if not (datetime.date.fromisoformat(slot["release_date"])<=datetime.date(2025,6,30) and Path(pkl_path).name==slot["pdb_id"]+".pkl.gz"):
        raise ValueError("slot date/ID")
    raw=Path(pkl_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=slot["pkl_sha256"]:raise ValueError("PKL identity")
    bio=pickle.loads(gzip.decompress(raw))
    if bio["pdb_id"].lower()!=slot["pdb_id"]:raise ValueError("PKL pdb_id")''')
change('    bio = _get_bio(str(slot["bioassembly_pkl"]))','''    bio = _get_bio(str(slot["bioassembly_pkl"]),slot)
    _STATE["last_ix"]=None
    if slot["domain"]=="ONEHOP_RBP":cfg=dict(cfg,crop_size=512,full_max_tokens=512)''')
change('    buf = io.BytesIO()', '''    sample["paired_ix"]=_STATE["last_ix"]
    if not sample["paired_ix"]:raise ValueError("missing selected indices")
    if "crop512" in slot:
        expected=slot["crop"+str(cfg["crop_size"])]
        observed=(sample["paired_ix"],int(sample["cropped_n_tokens"]),len(sample["gt_atom_mask"]),sample["crop_method"])
        if observed!=tuple(expected[k] for k in ("ix","n","atoms","method")):
            raise ValueError(("crop mismatch",slot["slot_idx"],observed,expected))
    buf = io.BytesIO()''')
compile(s,'paired_worker.py','exec')
(A/'paired_worker.py').write_text(s)
