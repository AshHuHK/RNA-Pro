"""Named heavy-atom chemistry and optional, strict PoseBusters dock checks.

No coordinates from a CCD graph are used as a pose. The built-in set is small.
Pass a trusted, standard components.cif[.gz] or named RDKit graphs.json for
other components. An explicit library replaces the bundled set.
"""
from __future__ import annotations

import gzip
import json
import math
from importlib import resources
from pathlib import Path

import numpy as np
from rdkit import Chem


class ChemistryError(ValueError):
    """A recoverable chemistry failure. Callers can return the original input."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def _require(ok, code, message):
    if not ok:
        raise ChemistryError(code, message)


def _validate_graph(key, mol, names):
    _require(mol is not None, "CCD_INVALID", f"{key} graph could not be read")
    mol.RemoveAllConformers()
    Chem.SanitizeMol(mol)
    _require(
        len(names) == len(set(names)) == mol.GetNumAtoms() == mol.GetNumHeavyAtoms()
        and all(isinstance(n, str) and n for n in names)
        and len(Chem.GetMolFrags(mol)) == 1,
        "CCD_INVALID", f"{key} needs a connected, uniquely named heavy-atom graph",
    )
    for a, name in zip(mol.GetAtoms(), names):
        a.SetProp("atom_name", name)
    return mol, list(names)


def _json_graph(key, spec):
    mol, names = _validate_graph(key, Chem.Mol(bytes.fromhex(spec["graph"])), spec["names"])
    elements = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    _require(elements == [s.upper() for s in spec["elements"]], "CCD_INVALID",
             f"{key} element table disagrees with its RDKit graph")
    if "smiles" in spec:
        expected = Chem.MolFromSmiles(spec["smiles"])
        _require(expected is not None and Chem.MolToSmiles(mol, True) == Chem.MolToSmiles(expected, True),
                 "CCD_INVALID", f"{key} graph disagrees with its isomeric SMILES")
    return mol, names


def _components(path, wanted):
    """Stream dictionary blocks, including semicolon-delimited text fields."""
    import gemmi

    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rb") as stream:
        collecting = None
        in_text = False
        for line in stream:
            if line.startswith(b";"):
                in_text = not in_text
            if not in_text and line[:5].lower() == b"data_":
                if collecting is not None:
                    yield key, gemmi.cif.read_string(b"".join(collecting)).sole_block()
                key = line[5:].split()[0].decode("ascii").upper()
                collecting = [] if key in wanted else None
            if collecting is not None:
                collecting.append(line)
        if collecting is not None:
            yield key, gemmi.cif.read_string(b"".join(collecting)).sole_block()


def _cif_graph(key, block):
    import gemmi

    def column(category, field, default=None):
        vals = block.find_values(category + "." + field)
        return [gemmi.cif.as_string(x) for x in vals] if vals else default

    atom, bond = "_chem_comp_atom", "_chem_comp_bond"
    names = column(atom, "atom_id", [])
    elems = column(atom, "type_symbol", [])
    charges = column(atom, "charge", ["0"] * len(names))
    tags = column(atom, "pdbx_stereo_config", [""] * len(names))
    _require(len(set(names)) == len(names) > 0, "CCD_INVALID", f"Invalid {key} atom table")
    index = {name: i for i, name in enumerate(names)}
    rw = Chem.RWMol()
    for name, elem, charge in zip(names, elems, charges, strict=True):
        a = Chem.Atom("H" if elem.upper() in ("D", "T") else elem.capitalize())
        a.SetProp("atom_name", name)
        a.SetFormalCharge(int(charge or 0))
        rw.AddAtom(a)
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE,
             "TRIP": Chem.BondType.TRIPLE, "AROM": Chem.BondType.AROMATIC}
    starts = column(bond, "atom_id_1", [])
    ends = column(bond, "atom_id_2", [])
    types = column(bond, "value_order", [])
    ez = column(bond, "pdbx_stereo_config", [""] * len(starts))
    for left, right, kind in zip(starts, ends, types, strict=True):
        rw.AddBond(index[left], index[right], order[kind.upper()])
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    # The ideal dictionary geometry can establish stereo only. Never consume
    # deposited model coordinates, never use an ideal pose for a prediction.
    cols = [column(atom, "pdbx_model_Cartn_" + axis + "_ideal") for axis in "xyz"]
    if all(col and all(col) for col in cols):
        coords = np.asarray(cols, dtype=float).T
        _require(np.isfinite(coords).all(), "CCD_INVALID", f"{key} ideal geometry is not finite")
        _set_positions(m, coords)
        Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    m = Chem.RemoveHs(m)
    m.RemoveAllConformers()
    heavy = [a.GetProp("atom_name") for a in m.GetAtoms()]
    indices = {name: i for i, name in enumerate(heavy)}
    _set_declared_stereo(m, key, indices, dict(zip(names, tags, strict=True)),
                         list(zip(starts, ends, ez, strict=True)))
    return _validate_graph(key, m, heavy)


def _set_declared_stereo(mol, key, indices, tags, bonds):
    """Honor CCD R/S and E/Z annotations even in a dictionary without ideal xyz."""
    from rdkit.Chem import rdCIPLabeler

    expected = []
    for name, tag in tags.items():
        if tag.upper() in ("R", "S"):
            atom = mol.GetAtomWithIdx(indices[name])
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
            expected.append((atom, tag.upper()))
    for left, right, tag in bonds:
        if tag.upper() in ("E", "Z"):
            a, b = indices[left], indices[right]
            bond = mol.GetBondBetweenAtoms(a, b)
            _require(bond.GetBondType() == Chem.BondType.DOUBLE, "CCD_STEREO_INVALID",
                     f"{key} has an E/Z label on a non-double bond")
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            def neighbor(i, j):
                return next(n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() != j)
            bond.SetStereoAtoms(neighbor(a, b), neighbor(b, a))
            bond.SetStereo(Chem.BondStereo.STEREOCIS)
            expected.append((bond, tag.upper()))
    for _ in range(4):
        for obj, _tag in expected:
            obj.ClearProp("_CIPCode")
        rdCIPLabeler.AssignCIPLabels(mol)
        mismatch = [(obj, tag) for obj, tag in expected
                    if not obj.HasProp("_CIPCode") or obj.GetProp("_CIPCode") != tag]
        if not mismatch:
            break
        for obj, tag in mismatch:
            if tag in ("R", "S"):
                obj.InvertChirality()
            else:
                trans = Chem.BondStereo.STEREOTRANS
                cis = Chem.BondStereo.STEREOCIS
                obj.SetStereo(cis if obj.GetStereo() == trans else trans)
    else:
        raise ChemistryError("CCD_STEREO_INVALID", f"{key} has unresolved stereochemistry")
    Chem.SetDoubleBondNeighborDirections(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)


def _library(keys, path):
    try:
        if path is None:
            data = resources.files(__package__).joinpath("data", "ligands.json")
            source = json.loads(data.read_bytes())
        elif Path(path).suffix.lower() == ".json":
            source = json.loads(Path(path).read_bytes())
        else:
            graphs = {}
            for key, block in _components(Path(path), keys):
                _require(key not in graphs, "CCD_INVALID", f"Duplicate CCD block {key}")
                graphs[key] = _cif_graph(key, block)
                if graphs.keys() == keys:
                    break
            return graphs
        return {k: _json_graph(k, source[k]) for k in keys if k in source}
    except ChemistryError:
        raise
    except OSError as exc:
        raise ChemistryError("CCD_UNREADABLE", f"Cannot read CCD library: {exc}") from exc
    except Exception as exc:
        raise ChemistryError("CCD_INVALID", f"Cannot parse a CCD entry: {exc}") from exc


def _set_positions(mol, xyz):
    conf = Chem.Conformer(len(xyz))
    conf.Set3D(True)
    for j, point in enumerate(xyz):
        conf.SetAtomPosition(j, point.astype(float))
    mol.AddConformer(conf, assignId=True)


def _stereo(base, names, xyz):
    m = Chem.Mol(base)
    Chem.RemoveStereochemistry(m)
    _set_positions(m, xyz)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    chirality = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    failed = [names[a.GetIdx()] for a in base.GetAtoms() if a.GetChiralTag() in chirality
              and a.GetChiralTag() != m.GetAtomWithIdx(a.GetIdx()).GetChiralTag()]
    dbl = []
    for b in base.GetBonds():
        if b.GetStereo() in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY):
            continue
        obs = m.GetBondWithIdx(b.GetIdx())
        if obs.GetStereo() != b.GetStereo():
            dbl.append([b.GetIdx(), str(b.GetStereo()), str(obs.GetStereo())])
    return m, dict(stereo_ok=not (failed or dbl), lig_stereo=failed, lig_ez=dbl,
                   lig_chiral_fail=len(failed), lig_ez_fail=len(dbl))


def _pb_engine(policy):
    if policy == "off":
        return None, "disabled"
    try:
        import posebusters
        if getattr(posebusters, "__version__", None) != "0.7.1":
            raise ImportError("PoseBusters 0.7.1 is required")
    except ImportError as exc:
        if policy == "auto":
            return None, "unavailable"
        raise ChemistryError("PB_UNAVAILABLE", f"Install PoseBusters 0.7.1: {exc}") from exc
    try:
        return posebusters.PoseBusters(config="dock", max_workers=0), "checked"
    except Exception as exc:
        raise ChemistryError("PB_INIT_FAILED", f"Unable to initialize PoseBusters: {exc}") from exc


def _receptor(structure, xyz):
    from posebusters.tools.protein import get_atom_type_mask

    end = len(xyz) - structure.n_ions
    poly = list(range(structure.n_rna)) + list(range(end - structure.n_protein, end))
    poly.sort(key=lambda i: (structure.chain_id[i], structure.res_id[i], structure.atom_name[i]))
    ion = list(range(end, len(xyz)))
    rw = Chem.RWMol()
    for i in poly + ion:
        a = Chem.Atom(str(structure.element[i]).capitalize())
        a.SetNoImplicit(True)
        info = Chem.AtomPDBResidueInfo()
        info.SetName(str(structure.atom_name[i]).ljust(4))
        info.SetIsHeteroAtom(i >= end)
        info.SetResidueName(str(structure.res_name[i]))
        info.SetResidueNumber(int(structure.res_id[i]))
        info.SetChainId(str(structure.chain_id[i]))
        a.SetMonomerInfo(info)
        rw.AddAtom(a)
    receptor = rw.GetMol()
    receptor.UpdatePropertyCache(strict=False)
    _set_positions(receptor, xyz[poly + ion])
    for group, expect in [("inorganic_cofactors", [True]*len(poly) + [False]*len(ion)),
                          ("protein", [False]*len(poly) + [True]*len(ion))]:
        mask = get_atom_type_mask(receptor, ["hydrogens", group, "organic_cofactors", "waters"])
        _require(mask == expect, "PB_MASK_INVALID", "PB cannot separate polymer and ion atom masks")
    return receptor, (xyz[poly], xyz[ion])


def _pb_result(engine, ligand, rec, groups):
    result = engine.bust(mol_pred=ligand, mol_cond=rec, full_report=True)
    count = sum(len(m.get("chosen_binary_test_output", [])) for m in engine.config["modules"])
    _require(len(result) == 1 and count == 22, "PB_SCHEMA", "Expected one pose and 22 PB dock tests")
    row = result.iloc[0]
    tests = row.iloc[:count].to_dict()
    _require(len(tests) == 22, "PB_SCHEMA", "Missing or duplicate PB test columns")
    missing = [k for k, v in tests.items() if not isinstance(v, (bool, np.bool_))]
    failed = [k for k, v in tests.items() if isinstance(v, (bool, np.bool_)) and not v]
    required = ["energy_ratio", "mol_pred_energy", "ensemble_avg_energy", "number_bonds", "number_angles",
                "number_noncov_pairs", "shortest_bond_relative_length", "longest_bond_relative_length",
                "most_extreme_relative_angle", "shortest_noncovalent_relative_distance", "number_clashes"]
    for group in ("aromatic_ring", "non-aromatic_ring", "double_bond"):
        field = "number_" + group + "s_checked"
        required += [field, "number_" + group + "s_pass"]
        if field in row and row[field] > 0:
            required.append(group + "_maximum_distance_from_plane")
    coords = ligand.GetConformer().GetPositions()
    for label, atoms, scale in zip(("protein", "inorganic_cofactors"), groups, (0.8, 0.5)):
        if len(atoms):
            d = np.linalg.norm(atoms[:, None] - coords, axis=-1).min()
            required.append("num_pairwise_clashes_" + label)
            if d <= 6:
                required.append("smallest_distance_" + label)
            if d <= 6 * scale:
                required.append("volume_overlap_" + label)
    for col in required:
        try:
            finite = math.isfinite(float(row[col]))
        except (KeyError, ValueError, TypeError):
            finite = False
        if not finite:
            missing.append(col)
    return dict(pb_n=count, pb_complete=not missing, pb_pass=not missing and not failed,
                pb_missing=missing, pb_failed=failed,
                energy_ratio=None if "energy_ratio" in missing else float(row["energy_ratio"]))


def prepare_chemistry(structure, *, ccd_path=None, pb="auto"):
    """Return heavy RDKit graphs in input order and a pose-test callback.

    For ligand-free structures return ([], None). Each ligand is tested
    against all RNA, protein and ion atoms. Inter-ligand collisions are
    assessed by the geometry kernel. Without PB, pb_pass is always None.
    """
    _require(pb in ("auto", "on", "off"), "PB_POLICY", "pb must be auto, on or off")
    if not structure.ligands:
        return [], None
    keys = {k for k, _, _ in structure.ligands}
    graphs = _library(keys, ccd_path)
    mols, jobs = [], []
    start = structure.n_rna
    for key, i, j in structure.ligands:
        _require(i == start and j > i, "CCD_LAYOUT", f"Invalid atom range for {key}")
        start = j
        _require(key in graphs, "CCD_MISSING", f"No graph for {key}. Supply components.cif or graphs.json")
        base, names = graphs[key]
        original = list(map(str, structure.atom_name[i:j]))
        _require(len(original) == len(names) and set(original) == set(names), "CCD_ATOM_MISMATCH",
                 f"{key} heavy atom names or count differ from the CCD")
        index = {n: p for p, n in enumerate(names)}
        mol = Chem.RenumberAtoms(base, [index[a] for a in original])
        _require([a.GetSymbol().upper() for a in mol.GetAtoms()] ==
                 [str(e).upper() for e in structure.element[i:j]], "CCD_ELEMENT_MISMATCH",
                 f"{key} elements disagree with the named CCD atoms")
        mols.append(mol)
        source = {a: n for n, a in enumerate(original, i)}
        jobs.append((key, base, names, [source[a] for a in names]))
    count = len(structure.xyz)
    _require(start + structure.n_protein + structure.n_ions == count, "CCD_LAYOUT",
             "Ligand ranges must cover the atoms between RNA and protein/ions")
    engine, status = _pb_engine(pb)

    def chemical(xyz):
        _require(xyz.shape == (count, 3) and xyz.dtype == np.float32 and np.isfinite(xyz).all(),
                 "CHEM_COORDS", "Expected finite FP32 heavy-atom positions")
        results = []
        try:
            if engine is not None:
                rec, groups = _receptor(structure, xyz)
            for key, base, names, indices in jobs:
                ligand, out = _stereo(base, names, xyz[indices])
                out.update(ccd=key, pb_status=status)
                if engine is not None:
                    out.update(_pb_result(engine, ligand, rec, groups))
                else:
                    out.update(pb_n=0, pb_pass=None, pb_complete=False, pb_missing=[],
                               pb_failed=[], energy_ratio=None)
                results.append(out)
        except ChemistryError:
            raise
        except Exception as exc:
            raise ChemistryError("CHEM_CHECK_FAILED", f"Pose check failed: {exc}") from exc
        return dict(copies=results, stereo_ok=all(r["stereo_ok"] for r in results),
                    pb_status=status, pb_complete=all(r["pb_complete"] for r in results),
                    pb_pass=None if engine is None else all(r["pb_pass"] for r in results))

    return mols, chemical
