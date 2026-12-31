"""W17b CPU fail-closed direct eval API tests. 0 sample or checkpoint reads, no CUDA.
Retains all 13 C-W1-6 cases + adds Fix 4 rnet2_max_rms_ratio mismatch checks (15 cases total).
Zero AST assert statements.
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import boundary as b

target = Path(sys.argv[1]).resolve()
b.allowed_writes = (target, *b.allowed_writes)
target.mkdir(parents=True, exist_ok=False)
os.chdir(target)
import stage2_bioassembly_io_v3
import w14c_authority as w
import eval_flagship_v3_j2_v1_4 as ev

auth = w.step2()
ratio = w.require_rnet2_max_rms_ratio(auth)
panel = [b.strict(b.checked(w.PANEL, auth["eval"]["panel_sha256"]))]
valid_meta = {
    "production_authorized": False,
    "ckpt_path": str(w.PAR / "ema_eval.pt"),
    "parent_sums_sha256": w.SUM,
    "parent_ema_sha256": w.EMA,
    "parent_contract": b.read(w.PAR / "metadata.json")["contract"],
    "step": 2,
    "host_sha256": w.HOST,
    "frozen_sha256": w.FROZEN,
    "confidence_head_sha256": w.HEAD,
    "rnet2_max_rms_ratio": ratio,
    "rnet2_max_rms_ratio_hex": ratio.hex(),
}
cfg = dict(
    panel=panel,
    model=SimpleNamespace(use_rfm_branch=True, use_rnet2_s_only=True, prebuild_tbm_bridge=True, rnet2_max_rms_ratio=ratio),
    cfg=None,
    model_meta={**valid_meta, "parent_sums_sha256": "0" * 64},
    out_dir=target,
    tag=b.PRE + "w14c_6u79",
    seed_prefix="W14C_381_EVAL",
    device=None,
    non_prod_debug=True,
    rfm_provider=object(),
    rnet2_provider=object(),
)
cases = []
opened = []


def record(event, args):
    if event == "open" and isinstance(args[0], str) and args[0].endswith((".pkl.gz", ".pt", ".npz")):
        opened.append(args[0])
        raise RuntimeError("unapproved probe read")


sys.addaudithook(record)


def reject(case, reason, fn, data):
    before = set(target.rglob("*"))
    try:
        fn(**data)
    except ValueError as exc:
        after = set(target.rglob("*"))
        b.need(reason in str(exc) and before == after and not opened, case + " unexpected exception or side effect: " + str(exc))
        cases.append(dict(name=case, observed=str(exc), prod_file_emitted=bool(after - before)))
    else:
        raise RuntimeError("not rejected: " + case)


for key, val, msg in [
    ("out_dir", w.J, "isolated debug destination"),
    ("panel", [{**panel[0], "pkl_sha256": "0" * 64}], "signed evaluation panel"),
    ("seed_prefix", "other", "scope/tag/seed"),
    ("n_cycle", 4, "procedure"),
    ("n_sample", 3, "procedure"),
    ("n_step", 20, "procedure"),
    ("enable_rna_msa", False, "evaluation MSA"),
    ("allow_custom_rna_msa_index", True, "evaluation MSA"),
    ("tbm_attach", object(), "branches"),
    ("model_meta", cfg["model_meta"], "evaluation parent"),
    ("model_meta", {**valid_meta, "rnet2_max_rms_ratio": 0.75, "rnet2_max_rms_ratio_hex": (0.75).hex()}, "rnet2_max_rms_ratio"),
    ("model", SimpleNamespace(use_rfm_branch=True, use_rnet2_s_only=True, prebuild_tbm_bridge=True, rnet2_max_rms_ratio=0.75), "rnet2_max_rms_ratio"),
]:
    use_base = {**cfg, "model_meta": valid_meta} if key in ("model", "model_meta") and val is not cfg["model_meta"] else cfg
    reject(key + ("_ratio_meta" if key == "model_meta" and msg == "rnet2_max_rms_ratio" else ""), msg, ev.infer_and_score_v1_2, {**use_base, key: val})

for key, val, reason in [
    ("req_rna_msa", False, "not requested"),
    ("req_rna_msa", 1, "not requested"),
    ("rna_nonq_depth", 0, "no nonquery"),
]:
    reject(key + "=" + str(val), reason, ev.require_observed_msa, dict(samp={"req_rna_msa": True, "rna_nonq_depth": 1, key: val}))

b.write(
    target / (b.PRE + "direct.json"),
    dict(
        optimized=sys.flags.optimize,
        authority=auth["authority_sha256"],
        code=b.digest(Path(ev.__file__)),
        cases=cases,
        n_cases=len(cases),
        opened=opened,
    ),
)
print("PASS", len(cases))
