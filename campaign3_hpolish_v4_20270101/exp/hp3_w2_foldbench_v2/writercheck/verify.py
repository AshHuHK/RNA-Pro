"""Independent CPU checks of official FoldBench prediction CIFs against writer inputs."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import string
import sys
import tempfile

import gemmi
import numpy as np

assert __debug__ and sys.dont_write_bytecode and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert Path(tempfile.gettempdir()).samefile("runtime")
D = Path("..")
MONOMERS = {"rnaSequence": "polyribonucleotide", "proteinChain": "polypeptide(L)"}
AA = dict(zip("ARNDCQEGHILKMFPSTWYV", "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(), strict=True))
JOBS = ["sentinel_fb01/v2", "sentinel_fb01/v1def"] + [
    f"results/fb{i:02d}/{seed}" for i in range(1, 10) for seed in range(20270201, 20270204)
]
NAMES = ("input.json", "raw.npz", "raw_conf.json", "raw.cif")
F = np.float32


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_status():
    if any((Path("../../..")/f).exists() for f in ("STOP", "PAUSE")):
        raise SystemExit(3)


def compare(label, got, expected):
    a, b = np.asarray(got), np.asarray(expected)
    assert a.shape == b.shape, (label, a.shape, b.shape)
    if a.dtype == b.dtype == F:
        mismatch = a.view(np.uint32) != b.view(np.uint32)
    else:
        mismatch = a != b
    if np.any(mismatch):
        p = tuple(np.argwhere(mismatch)[0])
        raise AssertionError((label, "mismatches", int(mismatch.sum()), "first", p, a[p], b[p]))


def columns(block, category):
    table = block.find_mmcif_category("_" + category + ".")
    assert len(table), category
    return {
        tag.split(".", 1)[1]: [gemmi.cif.as_string(v) for v in table.column(i)]
        for i, tag in enumerate(table.tags)
    }


def expected_layout(item):
    """Map sequence components to author and label chain IDs before looking at CIF metadata."""
    entities = []
    reserved = set()
    for index, sequence in enumerate(item["sequences"], 1):
        (kind, obj), = sequence.items()
        assert kind in MONOMERS
        count = int(obj["count"])
        supplied = obj.get("id", [])
        assert not supplied or len(supplied) == count
        for chain in supplied:
            assert isinstance(chain, str) and chain and chain not in reserved
            reserved.add(chain)
        names = [AA[c] if kind == "proteinChain" else c for c in obj["sequence"]]
        assert names and count > 0
        if kind == "rnaSequence":
            assert set(names) <= set("ACGU")
        entities.append((str(index), kind, count, supplied, names))
    available = iter(i for i in string.ascii_uppercase if i not in reserved)
    chains, header, seq = {}, [], []
    for eid, kind, count, supplied, names in entities:
        ids = supplied or [next(available) for _ in range(count)]
        header.append((eid, MONOMERS[kind], ",".join(sorted(ids))))
        for i, name in enumerate(names, 1):
            seq.append((eid, str(i), name))
        for chain in ids:
            chains[chain] = (eid, kind, names)
    return chains, header, seq


def validate_layout(block, item, z, n):
    chains, header, seq = expected_layout(item)
    at = columns(block, "atom_site")
    assert len(at["id"]) == n and len(set(at["id"])) == n
    assert set(at["group_PDB"]) == {"ATOM"} and set(at["pdbx_PDB_model_num"]) == {"1"}
    assert not any(at["label_alt_id"]) and not any(at["pdbx_PDB_ins_code"])
    compare("occupancy", np.asarray(at["occupancy"], dtype=F), np.ones(n, dtype=F))
    compare("element", at["type_symbol"], z["element"])
    for name, field in [("asym_id", "chain_id"), ("atom_id", "atom_name"), ("comp_id", "res_name"), ("seq_id", "res_id")]:
        for tag in ("auth_", "label_"):
            compare(tag + name, at[tag + name], z[field].astype(str))
    atom_keys = list(zip(at["label_asym_id"], at["label_seq_id"], at["label_atom_id"], strict=True))
    assert len(set(atom_keys)) == n
    compare("chain order", list(dict.fromkeys(at["label_asym_id"])), list(chains))
    entities = columns(block, "entity")
    compare("entity", sorted(zip(entities["id"], entities["type"])), sorted((eid, "polymer") for eid, _, _ in header))
    ep, eps = columns(block, "entity_poly"), columns(block, "entity_poly_seq")
    compare("entity_poly", list(zip(ep["entity_id"], ep["type"], ep["pdbx_strand_id"])), header)
    compare("entity_poly_seq", list(zip(eps["entity_id"], eps["num"], eps["mon_id"])), seq)
    compare("chem_comp", sorted(columns(block, "chem_comp")["id"]), sorted(set(at["label_comp_id"])))
    expected = [(c, str(i), a, eid) for c, (eid, kind, names) in chains.items() for i, a in enumerate(names, 1)]
    layout = list(zip(at["label_asym_id"], at["label_seq_id"], at["label_comp_id"], at["label_entity_id"], strict=True))
    residues, tokens = [], []
    for row in layout:
        if not residues or row != residues[-1]:
            residues.append(row)
        tokens.append(len(residues) - 1)
    compare("residue layout and entity IDs", residues, expected)
    compare("atom-to-token map", tokens, z["token"])
    return at, chains, len(residues)


def confidence(info, summary, full, at, chains, z):
    """Reproduce official writer arithmetic and check independently reduced summaries."""
    assert summary == info["summary_confidence"], "summary_confidence divergence"
    p = np.asarray(info["per_atom_plddt"], dtype=F)
    n = len(at["id"])
    assert p.shape == (n,) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    b = np.asarray(at["B_iso_or_equiv"], dtype=F)
    wanted = np.round(p * F(100), 2)
    compare("B_iso_or_equiv", b, wanted)
    compare("official full_data.atom_plddt", np.asarray(full["atom_plddt"], dtype=F), np.round(p, 2))
    assert np.max(b) > 0
    rank = float(summary["ranking_score"])
    assert rank == info["ranking_score"] and np.isfinite(rank)
    rank_again = F(.8)*F(summary["iptm"])+F(.2)*F(summary["ptm"])+F(.5)*F(summary["disorder"])-F(100)*F(summary["has_clash"])
    assert abs(rank - float(rank_again)) <= 1.e-5
    mean_err = abs(float(p.mean(dtype=F)*F(100)) - summary["plddt"])
    assert mean_err <= 5.e-5, ("mean pLDDT", mean_err)
    masks = [z["chain_id"] == c for c in chains]
    single = np.array([p[m].mean(dtype=F) for m in masks], dtype=F)
    pair = np.array([[p[a|b].mean(dtype=F) if i != j else F(0) for j, b in enumerate(masks)]
                     for i, a in enumerate(masks)], dtype=F)
    max_err = 0.
    for label, calculated in (("chain_plddt", single), ("chain_pair_plddt", pair)):
        got = np.array(summary[label], dtype=F)
        assert got.shape == calculated.shape and np.isfinite(got).all(), label
        max_err = max(max_err, float(np.max(np.abs(got - calculated))))
    assert max_err <= 5.e-7, ("chain pLDDT", max_err)
    return dict(plddt=summary["plddt"], ranking_score=rank,
                conf_b_exact=True, conf_full_exact=True, conf_summary_exact=True,
                cif_b_mean=float(b.mean(dtype=F)), mean_plddt_abs=mean_err, max_chain_plddt_abs=max_err)


def terminal(pre, post, z, chains, meta):
    """The official export may move terminal O and OXT after confidence estimation."""
    assert pre.dtype == F and pre.shape == post.shape and np.isfinite(pre).all()
    expected = pre.copy()
    fixed = set()
    for c, (eid, kind, names) in chains.items():
        if kind != "proteinChain":
            continue
        idx = np.flatnonzero((z["chain_id"] == c) & (z["res_id"] == len(names)))
        pos = {z["atom_name"][i]: i for i in idx}
        if not {"C", "CA", "O", "OXT"} <= pos.keys():
            continue
        a, ca, o, end = (pre[0, pos[k]] for k in ("C", "CA", "O", "OXT"))
        b = o if np.linalg.norm(o-a) <= np.linalg.norm(end-a) else end
        axis = ca-a
        axis = axis / max(np.linalg.norm(axis), F(1.e-8))
        d = a + F(2) * np.sum((b-a)*axis, dtype=F)*axis - (b-a)
        expected[0, pos["O"]] = b
        expected[0, pos["OXT"]] = d
        fixed.add(pos["OXT"])
    free = [j for j in range(pre.shape[1]) if j not in fixed]
    compare("non-reflected positions", post[0, free], expected[0, free])
    err = float(np.abs(expected - post).max())
    assert err <= 2.e-5, ("terminal reflection", err)
    diff = np.abs(post - pre)
    moved = np.flatnonzero(diff.max(axis=-1)[0] > 0).tolist()
    assert moved == meta["cterm_atom_indices"] and float(diff.max()) == meta["cterm_max_abs"]
    return dict(cterm_atoms=len(moved), cterm_max_abs=float(diff.max()), reflection_max_abs=err)


def verify(job, samples, inventory):
    check_status()
    source = D / job
    sentinel = job.startswith("sentinel_")
    target = "fb01" if sentinel else source.parent.name
    seed = 20270201 if sentinel else int(source.name)
    def get(name):
        path = source / name
        assert not path.is_symlink() and not any(p.is_symlink() for p in path.parents)
        buf = path.read_bytes()
        inventory[str(path)] = sha(buf)
        return buf
    item, = json.loads(get("input.json"))
    assert item == samples[target]
    meta = json.loads(get("meta.json"))
    assert (meta["name"], meta["seed"], meta["sentinel"]) == (target, seed, sentinel)
    prefix = f"predictions/{target}"
    buf = get("raw.cif")
    assert buf == get(f"{prefix}_sample_0.cif"), "raw.cif differs from predictions export"
    summary = json.loads(get(f"{prefix}_summary_confidence_sample_0.json"))
    full = json.loads(get(f"{prefix}_full_data_sample_0.json"))
    raw_conf = json.loads(get("raw_conf.json"))
    pre = np.load(io.BytesIO(get("pre_cterm.npy")), allow_pickle=False)
    with np.load(io.BytesIO(get("raw.npz")), allow_pickle=False) as archive:
        z = {k: archive[k] for k in ("atom_name", "res_name", "res_id", "chain_id", "token", "xyz", "element")}
    for label, name in zip(("input_sha", "raw_sha", "conf_sha", "cif_sha"), NAMES, strict=True):
        assert meta[label] == inventory[str(source / name)], label
    post = z["xyz"]
    n = len(z["atom_name"])
    assert post.dtype == F and post.shape == (1, n, 3) and np.isfinite(post).all()
    assert not np.isin(z["element"], ["H", "D", "T"]).any()
    block = gemmi.cif.read_string(buf).sole_block()
    assert block.name == f"{target}_sample_0_predicted_by_protenix"
    assert gemmi.cif.as_string(block.find_value("_entry.id")) == target
    at, chains, residue_count = validate_layout(block, item, z, n)
    assert meta["n_tokens"] == residue_count and meta["atoms"] == n
    n_rna = int(np.isin(z["res_name"], list("ACGU")).sum())
    assert n_rna == meta["n_rna"] and n - n_rna == meta["n_protein"]
    cif_xyz = np.array([at["Cartn_"+k] for k in "xyz"], dtype=F).T
    compare("raw.cif coordinates", cif_xyz, post[0])
    conf = confidence(raw_conf, summary, full, at, chains, z)
    end = terminal(pre, post, z, chains, meta)
    layout = ",".join(f"{c}/{kind}/{len(names)}" for c, (eid, kind, names) in chains.items())
    return dict(job=job, model=meta["model"], target=target, seed=seed, sentinel=sentinel,
                atoms=n, rna_atoms=n_rna, protein_atoms=n-n_rna, chains=layout, residues=residue_count,
                cif_original=True, xyz_bits_exact=True, xyz_max_abs=float(np.abs(cif_xyz-post[0]).max()),
                **conf, **end, cif_sha=sha(buf), raw_sha=meta["raw_sha"], conf_sha=meta["conf_sha"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", choices=JOBS, help="Check one completed job without writing the batch report")
    options = parser.parse_args()
    source = D / "foldbench_inputs.json"
    digest = sha(source.read_bytes())
    assert digest == "5fe2525059e93836b010f9f6f0099ecc6df68c97ff3252740002ec19d4fe0102"
    samples = {x["name"]: x for x in json.loads(source.read_bytes())}
    assert list(samples) == [f"fb{i:02d}" for i in range(1, 10)]
    inventory = {str(source): digest}
    rows = []
    for job in ([options.one] if options.one else JOBS):
        try:
            r = verify(job, samples, inventory)
        except Exception as e:
            raise RuntimeError("writer verification failed for " + job) from e
        print(json.dumps(r, allow_nan=False, sort_keys=True))
        rows.append(r)
    if options.one:
        return
    check_status()
    for k in ("raw_sha", "conf_sha", "cif_sha"):
        assert rows[0][k] == rows[2][k], k
    assert rows[0]["model"] != rows[1]["model"] and all(r["model"] == rows[0]["model"] for r in rows[2:])
    assert len(rows) == 29
    for p, h in inventory.items():
        assert sha(Path(p).read_bytes()) == h, p
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    stats = dict(cases=len(rows), sentinels=2, main_exports=27,
                 atoms_main=sum(r["atoms"] for r in rows[2:]), atoms_sentinels=sum(r["atoms"] for r in rows[:2]),
                 max_xyz_abs=max(r["xyz_max_abs"] for r in rows), max_mean_plddt_abs=max(r["mean_plddt_abs"] for r in rows),
                 max_chain_plddt_abs=max(r["max_chain_plddt_abs"] for r in rows),
                 max_reflection_abs=max(r["reflection_max_abs"] for r in rows),
                 gemmi=gemmi.__version__, numpy=np.__version__)
    outputs = {
        "checked.tsv":out.getvalue(),
        "summary.json":json.dumps(stats, allow_nan=False, sort_keys=True, indent=2)+"\n",
        "inputs.sha256":"".join(f"{h}  {path}\n" for path, h in sorted(inventory.items())),
    }
    for name, data in outputs.items():
        Path(name).write_text(data)
    names = ("run.sh", "verify.py", *outputs)
    Path("outputs.sha256").write_text("".join(f"{sha(Path(n).read_bytes())}  {n}\n" for n in names))
    print(json.dumps(stats, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
