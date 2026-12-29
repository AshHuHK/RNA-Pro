#!/usr/bin/env python3
"""Physically Zero-MSA Joint Multi-Chain RFMcoFold-v3 Assembly Exporter (schedule_1050x8_v3 + f0/f1/f2).

Three clean stages:
  --stage extract (protenix env, CPU): extracts exact bijective per-asym RNA chains from bioassembly_pkl
      for all multi-chain assemblies with layout_len = sum_nt + 8*(n_chains-1) <= 512 in schedule_1050x8_v3
      (strictly excluding routes.tsv OFF PDBs!) plus f0 / f1 / f2 (all routed to v3_train_full).
  --stage dimers  (vienna env, CPU): builds clean zero-MSA ViennaRNA 2.7.2 dimer cache (reusing verified
      nomsa_dimer_cache files first and computing any missing sequence-only dimers cleanly).
  --stage export  (protenix env, GPU): runs FP32 TF32=False joint multi-chain inference with 4090's
      v3_fold0 / v3_fold1 / v3_train_full checkpoints under strict zero-MSA read guards, disk-verifies
      every symmetry & SHA invariant, and writes verified_asm_v3_nomsa.json + SHA256SUMS.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

HUB = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
OUT_DIR = HUB / "shared_code/rfm_v3_mc_nomsa"
SCHED_JSON = HUB / "shared_code/schedule_1050x8_v3.json"
ROOT = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
RFM = ROOT / "work_rfmcofold_250630_20261225"
V4_SRC = ROOT / "RFMcoFold_K4_thermo_fdrop_20261208/src"
IV3 = ROOT / "work_node4090_rnapro_v2/inner_val_v3"
VAULT = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa"
RUN_ROOT = ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_train_run"

EXPECTED_VAULT_SHA = "70d762e8aa5f07c9b4ebc7509a29a9a9687d1cc9c43f674be54578558a2bcdba"
EXPECTED_MSA_POLICY = "PHYSICALLY_DISABLED_ZERO_MSA_CACHE"
DIMER_VERSION = "RFMcoFold-dimer-2.7.2-v1"

ORIENTED_18_LW = [
    "cWW", "tWW",
    "cWH", "cHW", "tWH", "tHW",
    "cWS", "cSW", "tWS", "tSW",
    "cHH", "tHH",
    "cHS", "cSH", "tHS", "tSH",
    "cSS", "tSS",
]
_LW_IDX = {k: i for i, k in enumerate(ORIENTED_18_LW)}
_TRANSPOSE_NAMES = {
    "cWW": "cWW", "tWW": "tWW",
    "cWH": "cHW", "cHW": "cWH", "tWH": "tHW", "tHW": "tWH",
    "cWS": "cSW", "cSW": "cWS", "tWS": "tSW", "tSW": "tWS",
    "cHH": "cHH", "tHH": "tHH",
    "cHS": "cSH", "cSH": "cHS", "tHS": "tSH", "tSH": "tHS",
    "cSS": "cSS", "tSS": "tSS",
}
TRANSPOSE_18_IDX = np.asarray([_LW_IDX[_TRANSPOSE_NAMES[k]] for k in ORIENTED_18_LW], dtype=np.int64)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def norm_rna(s: str) -> str:
    return re.sub(r"[^ACGU]", "N", "".join(s.upper().split()).replace("T", "U"))


def seq_sha(s: str) -> str:
    return hashlib.sha256(norm_rna(s).encode("ascii")).hexdigest()


def dimer_key(a: str, b: str) -> str:
    x, y = sorted((a, b))
    return hashlib.sha256((DIMER_VERSION + "\0" + x + "\0" + y).encode("ascii")).hexdigest()


def atomic_savez(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(fh, **data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _extract_one(task: Tuple[Dict[str, Any], str, str]) -> Optional[Dict[str, Any]]:
    row, split_name, teacher = task
    P3 = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")
    if P3 not in sys.path:
        sys.path.insert(0, P3)
    for _p in (str(V2 / "core"), str(ROOT / "work_phase2_20261225/p2_data")):
        if _p not in sys.path:
            sys.path.append(_p)
    from v2_dataset import V2BioassemblyFeaturizer, extract_gap_free_o3p_and_rna_geom, normalize_rna_seq, rna_seq_sha256

    pdb = row["pdb_id"].lower()
    pkl = Path(row["bioassembly_pkl"])
    bio = V2BioassemblyFeaturizer.load_bioassembly(pkl)
    ta, aa = bio["token_array"], bio["atom_array"]
    gi = extract_gap_free_o3p_and_rna_geom(ta, aa)
    tok_shas = V2BioassemblyFeaturizer._entity_rna_seq_shas(bio, ta, aa)
    cent_idx = ta.get_annotation("centre_atom_index")
    ca = aa[cent_idx]
    seqs = bio.get("sequences", {})

    by_aid: Dict[int, List[int]] = defaultdict(list)
    aid_order: List[int] = []
    for t in range(len(ta)):
        if not gi["token_is_rna"][t]:
            continue
        aid = int(gi["token_asym_id"][t])
        if aid not in by_aid:
            aid_order.append(aid)
        by_aid[aid].append(t)

    if len(aid_order) < 2:
        return None
    chains: List[Dict[str, Any]] = []
    for aid in aid_order:
        toks = by_aid[aid]
        eids = sorted({str(ca.label_entity_id[t]) for t in toks})
        if len(eids) != 1:
            return None
        raw_seq = seqs.get(eids[0], "")
        if not raw_seq:
            return None
        ns = normalize_rna_seq(raw_seq)
        ssha = rna_seq_sha256(raw_seq)
        for t in toks:
            if tok_shas[t] != ssha:
                return None
            p0 = int(gi["token_orig_res_pos"][t])
            if not (0 <= p0 < len(ns)):
                return None
        chains.append({
            "id": f"A{aid}",
            "asym_id_int": aid,
            "entity_id": eids[0],
            "sequence": ns,
            "seq_sha256": ssha,
            "length": len(ns),
            "orig_positions": list(range(1, len(ns) + 1)),
        })

    sum_nt = sum(c["length"] for c in chains)
    layout_len = sum_nt + 8 * (len(chains) - 1)
    if layout_len > 512:
        return None
    return {
        "pdb_id": pdb,
        "split": split_name,
        "domain": row["domain"],
        "teacher": teacher,
        "n_rna_chains": len(chains),
        "sum_nt": sum_nt,
        "layout_len": layout_len,
        "bioassembly_pkl": str(pkl),
        "chains": chains,
    }


def stage_extract(workers: int) -> None:
    t0 = time.perf_counter()
    assert sha_file(VAULT / "SHA256SUMS") == EXPECTED_VAULT_SHA
    routes = {r["pdb_id"].lower(): r["teacher"] for r in csv.DictReader((VAULT / "routes.tsv").open(), delimiter="\t")}
    sched = json.loads(SCHED_JSON.read_text())
    sched_pdbs = {s["pdb_id"].lower() for s in sched["slots"]}

    tasks: List[Tuple[Dict[str, Any], str, str]] = []
    seen_pdbs = set()
    allowed_splits = {
        "inner_train_sched": ("inner_train.jsonl", True),
        "f0_dev_screen": ("f0_dev_screen.jsonl", False),
        "f2_rank_fit": ("f2_rank_fit.jsonl", False),
    }
    requested = [s.strip() for s in os.environ.get("RNAPRO_EXPORT_SPLITS", "inner_train_sched,f0_dev_screen,f2_rank_fit").split(",") if s.strip()]
    for sp_name in requested:
        if sp_name not in allowed_splits:
            raise ValueError(f"HARD BLOCK: Split `{sp_name}` is forbidden or unsupported! Allowed={sorted(allowed_splits)}")
        fn, only_sched = allowed_splits[sp_name]
        for ln in (IV3 / fn).open():
            if not ln.strip():
                continue
            r = json.loads(ln)
            p = r["pdb_id"].lower()
            if only_sched and p not in sched_pdbs:
                continue
            if p in seen_pdbs:
                continue
            teacher = routes[p] if only_sched else "v3_train_full"
            if teacher == "OFF":
                continue
            chs = r.get("rna_chains", [])
            if len(chs) >= 2 and sum(len(c["sequence"]) for c in chs) <= 512:
                seen_pdbs.add(p)
                tasks.append((r, sp_name, teacher))

    items: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_extract_one, tasks, chunksize=8):
            if res is not None:
                items.append(res)
    items.sort(key=lambda x: x["pdb_id"])

    dimer_pairs = sorted({tuple(sorted((a["sequence"], b["sequence"]))) for it in items for a, b in itertools.combinations(it["chains"], 2)})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wo = {
        "vault_sha256sums": EXPECTED_VAULT_SHA,
        "routes_tsv_sha256": sha_file(VAULT / "routes.tsv"),
        "schedule_sha256": sha_file(SCHED_JSON),
        "n_assemblies": len(items),
        "by_split": dict(Counter(x["split"] for x in items)),
        "by_teacher": dict(Counter(x["teacher"] for x in items)),
        "n_unique_dimer_pairs": len(dimer_pairs),
        "dimer_pairs": [{"a": a, "b": b, "key": dimer_key(a, b)} for a, b in dimer_pairs],
        "items": items,
    }
    wo_p = OUT_DIR / "workorder_v3_mc.json"
    wo_p.write_text(json.dumps(wo, indent=2) + "\n", encoding="utf-8")
    print(f"[EXTRACT] {len(items)} multi-chain assemblies ({wo['by_split']}), {len(dimer_pairs)} unique dimers in {time.perf_counter()-t0:.1f}s -> {wo_p}", flush=True)


def _compute_one_dimer(task: Tuple[str, str, str]) -> Tuple[str, str]:
    a, b, cache_dir = task
    sys.path.insert(0, str(V4_SRC))
    from rfmcofold import thermo_cache

    key = thermo_cache.key_for(a, b)
    dst = Path(cache_dir) / key[:2] / f"{key}.npz"
    if dst.is_file():
        return key, "exists"
    src_nomsa = VAULT / "nomsa_dimer_cache" / key[:2] / f"{key}.npz"
    if src_nomsa.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_nomsa, dst)
        return key, "copied_nomsa"
    thermo_cache.ensure(cache_dir, a, b)
    with np.load(dst, allow_pickle=False) as d:
        assert d["version"].item() == DIMER_VERSION
        assert d["raw"].shape == (8,) and np.isfinite(d["raw"]).all()
        assert not any("msa" in k.lower() for k in d.files)
    return key, "computed_vienna272"


def stage_dimers(workers: int) -> None:
    t0 = time.perf_counter()
    wo = json.loads((OUT_DIR / "workorder_v3_mc.json").read_text())
    dcache = OUT_DIR / "dimer_cache_v3_nomsa"
    dcache.mkdir(parents=True, exist_ok=True)
    tasks = [(d["a"], d["b"], str(dcache)) for d in wo["dimer_pairs"]]
    counts = Counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for _, status in ex.map(_compute_one_dimer, tasks, chunksize=4):
            counts[status] += 1
    print(f"[DIMERS] {len(tasks)} dimers ready in {time.perf_counter()-t0:.1f}s: {dict(counts)} -> {dcache}", flush=True)


def verify_npz(path: Path, clens: List[int], expected_teacher: str, expected_model_sha: str) -> str:
    fsha = sha_file(path)
    n = sum(clens)
    cids = np.repeat(np.arange(len(clens)), clens)
    exp_inter = (cids[:, None] != cids[None, :]).astype(np.float32)
    with np.load(path, allow_pickle=False) as z:
        assert str(z["msa_policy"].item()) == EXPECTED_MSA_POLICY
        assert str(z["teacher"].item()) == expected_teacher
        assert str(z["model_sha256"].item()) == expected_model_sha
        rp = z["rfm_pair"].astype(np.float32)
        rv = z["rfm_valid"]
        assert rp.shape == (n, n, 24) and rv.shape == (n, n) and rv.dtype == np.bool_
        assert np.isfinite(rp).all() and np.array_equal(rv, rv.T) and (not rv.diagonal().any())
        p = rp[:, :, 0]
        lw = rp[:, :, 1:19]
        assert np.all((p >= 0.0) & (p <= 1.0)) and np.all((lw >= 0.0) & (lw <= 1.0))
        assert np.allclose(p, p.T, atol=2e-3)
        assert np.allclose(rp[:, :, 20], exp_inter, atol=1e-5)
        lw_t = np.transpose(lw, (1, 0, 2))[:, :, TRANSPOSE_18_IDX]
        assert np.allclose(lw, lw_t, atol=2e-3)
    return fsha


def stage_export(device_str: str) -> None:
    import torch
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    sys.path.insert(0, str(RFM / "src"))
    import rf250630.features as rf_feat
    from data_and_sampler_250630 import assemble, slot
    from export_3d_oof_250630 import tensors
    from model_250630 import RFMcoFold

    t0 = time.perf_counter()
    assert sha_file(VAULT / "SHA256SUMS") == EXPECTED_VAULT_SHA
    wo = json.loads((OUT_DIR / "workorder_v3_mc.json").read_text())
    fidx_p = VAULT / "feature_index_nomsa.json"
    fidx_map = json.loads(fidx_p.read_text())
    # Explicitly bind any short (<4nt) missing chain to [] in local copy (zero edits to VAULT!)
    for it in wo["items"]:
        for c in it["chains"]:
            if c["seq_sha256"] not in fidx_map:
                fidx_map[c["seq_sha256"]] = []
    local_fidx = OUT_DIR / "feature_index_nomsa_local.json"
    local_fidx.write_text(json.dumps(fidx_map) + "\n", encoding="utf-8")
    dcache = OUT_DIR / "dimer_cache_v3_nomsa"
    feat_prefix = str((VAULT / "nomsa_feature_cache").resolve()) + os.sep

    msa_files_opened = 0
    msa_arrays_loaded = 0
    msa_nonzero_masks = 0
    orig_rc = rf_feat.read_chain

    def guarded_rc(path: Path) -> Dict[str, np.ndarray]:
        nonlocal msa_files_opened, msa_arrays_loaded
        rp = str(Path(path).resolve())
        if "/msa/" in rp or not rp.startswith(feat_prefix):
            msa_files_opened += 1
            raise RuntimeError(f"Blocked non-vault/MSA path: {rp}")
        with np.load(rp, allow_pickle=False) as z:
            out = {}
            for k in z.files:
                if "msa" in k.lower():
                    msa_arrays_loaded += 1
                    raise RuntimeError(f"Blocked MSA key {k} in {rp}")
                if k.removesuffix("_mask") in (rf_feat.RESIDUE.keys() | rf_feat.PAIR.keys()):
                    out[k] = z[k]
        return out

    rf_feat.read_chain = guarded_rc  # type: ignore[assignment]
    try:
        by_t: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for it in wo["items"]:
            by_t[it["teacher"]].append(it)

        bindings: Dict[str, Dict[str, Any]] = {}
        for teacher in ("v3_train_full", "v3_fold0", "v3_fold1"):
            t_items = by_t.get(teacher, [])
            if not t_items:
                continue
            tm = json.loads((RUN_ROOT / "eval" / f"teacher_meta_{teacher}.json").read_text())
            ckpt_p = Path(tm["checkpoint"])
            assert sha_file(ckpt_p) == tm["model_sha256"]
            fit = json.loads(Path(tm["thermo_fit_path"]).read_text())
            temp_T = float(tm["temp_T"])
            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            model = RFMcoFold(thermo_mode="T3")
            model.load_state_dict(ck["ema"], strict=True)
            model.to(device_str).eval()
            del ck

            out_tdir = OUT_DIR / "assemblies" / teacher
            out_tdir.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                for it in t_items:
                    pdb = it["pdb_id"]
                    chains = it["chains"]
                    clens = [c["length"] for c in chains]
                    row_in = {"chains": [{"id": c["id"], "sequence": c["sequence"]} for c in chains]}
                    layout, v, m = assemble(row_in, local_fidx, dcache, fit, slot(0, 0, 0, True), device_str, False)
                    if bool(m["msa_res"].any().item()) or bool(m["msa_pair"].any().item()):
                        msa_nonzero_masks += 1
                        raise RuntimeError("Non-zero MSA mask during multi-chain export!")
                    pred = model(layout, v, m, depth=4)
                    data = tensors(layout, pred, temp_T)
                    mapping = [(c["id"], pos1) for c in chains for pos1 in c["orig_positions"]]
                    out_p = out_tdir / f"{pdb}.npz"
                    atomic_savez(
                        out_p,
                        {
                            "rfm_pair": data["rfm_pair"].astype(np.float16),
                            "rfm_seq": data["rfm_seq"].astype(np.float16),
                            "rfm_valid": data["rfm_valid"].astype(bool),
                            "seq_valid": data["seq_valid"].astype(bool),
                            "entropy": data["entropy"].astype(np.float32),
                            "residue_map": np.asarray(json.dumps(mapping)),
                            "chain_order": np.asarray(json.dumps([c["id"] for c in chains])),
                            "chain_shas": np.asarray(json.dumps([c["seq_sha256"] for c in chains])),
                            "teacher": np.asarray(teacher),
                            "model_sha256": np.asarray(tm["model_sha256"]),
                            "temp_T": np.asarray(temp_T, dtype=np.float32),
                            "temp_sha256": np.asarray(tm["temp_sha256"]),
                            "pdb_id": np.asarray(pdb),
                            "version": np.asarray("250630.v3_nomsa_mc"),
                            "msa_policy": np.asarray(EXPECTED_MSA_POLICY),
                        },
                    )
                    fsha = verify_npz(out_p, clens, teacher, tm["model_sha256"])
                    bindings[pdb] = {
                        "pdb_id": pdb,
                        "split": it["split"],
                        "teacher": teacher,
                        "model_sha256": tm["model_sha256"],
                        "temp_T": temp_T,
                        "temp_sha256": tm["temp_sha256"],
                        "npz_path": str(out_p.resolve()),
                        "file_sha256": fsha,
                        "src_indices_in_target_order": list(range(len(chains))),
                        "target_asym_id_ints": [c["asym_id_int"] for c in chains],
                        "target_chain_lengths": clens,
                        "target_chain_order": [c["id"] for c in chains],
                        "target_chain_shas": [c["seq_sha256"] for c in chains],
                    }
            del model
            if device_str.startswith("cuda"):
                torch.cuda.empty_cache()

        assert msa_files_opened == 0 and msa_arrays_loaded == 0 and msa_nonzero_masks == 0
        bind_p = OUT_DIR / "verified_asm_v3_nomsa.json"
        bind_p.write_text(json.dumps(bindings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        sha_lines = [f"{v['file_sha256']}  {Path(v['npz_path']).relative_to(OUT_DIR)}" for _, v in sorted(bindings.items())]
        sha_lines.append(f"{sha_file(bind_p)}  {bind_p.name}")
        (OUT_DIR / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
        print(
            f"[EXPORT COMPLETE] {len(bindings)} joint multi-chain RFM-v3 assemblies in {time.perf_counter()-t0:.1f}s "
            f"(zero_msa=0/0/0) -> {bind_p} (sha={sha_file(bind_p)[:16]})",
            flush=True,
        )
    finally:
        rf_feat.read_chain = orig_rc  # type: ignore[assignment]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["extract", "dimers", "export"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    if args.stage == "extract":
        os.environ["RNAPRO_EXPORT_SPLITS"] = args.splits
        stage_extract(args.workers)
    elif args.stage == "dimers":
        stage_dimers(args.workers)
    elif args.stage == "export":
        stage_export(args.device)


if __name__ == "__main__":
    main()
