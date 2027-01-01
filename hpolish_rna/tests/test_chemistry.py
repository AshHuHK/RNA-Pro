"""Chemistry coverage using synthetic structures and bundled coordinate-free graphs."""
import gzip
import json
import sys
from importlib import resources
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from hpolish_rna import chemistry as ch


CCD = """data_dummy
_chem_comp.name
;this text contains a CIF block marker
data_SYN
;
data_SYN
_chem_comp.id SYN
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
C1 C 0 R
F1 F 0 N
BR1 BR 0 N
CL1 CL 0 N
C2 C 0 N
C3 C 0 N
C4 C 0 N
H1 H 0 N
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_stereo_config
C1 F1 SING N
C1 BR1 SING N
C1 CL1 SING N
C1 C2 SING N
C2 C3 DOUB E
C3 C4 SING N
C2 H1 SING N
"""


def _embedded(mol):
    m = Chem.AddHs(Chem.Mol(mol))
    assert AllChem.EmbedMolecule(m, randomSeed=13) == 0
    return Chem.RemoveHs(m).GetConformer().GetPositions().astype(np.float32)


def _structure(key, mol, names, count=1, ions=True):
    x = _embedded(mol)
    atoms = [("A", "A", "C1'", "C"), ("B", "U", "P", "P")]
    positions = [np.array([-30, 0, 0]), np.array([0, -30, 0])]
    copies = []
    for j in range(count):
        start = len(atoms)
        for i in np.roll(np.arange(len(x))[::-1], j):
            atoms.append((str(j), key, names[i], mol.GetAtomWithIdx(int(i)).GetSymbol().upper()))
            positions.append(x[i] + [0, 0, 24*j])
        copies.append((key, start, len(atoms)))
    atoms.append(("P", "ALA", "CA", "C"))
    positions.append(np.array([30, 0, 0]))
    if ions:
        atoms.append(("M", "MG", "MG", "MG"))
        positions.append(np.array([0, 30, 0]))
    chain, res, labels, element = np.asarray(atoms).T.copy()
    return SimpleNamespace(
        xyz=np.array(positions, dtype=np.float32), chain_id=chain, res_name=res,
        atom_name=labels, element=element, res_id=np.ones(len(atoms), dtype=int),
        n_rna=2, n_protein=1, n_ions=int(ions), ligands=copies,
    )


def _ligand(key="TEP", count=1, ions=True):
    m, names = ch._library({key}, None)[key]
    return _structure(key, m, names, count, ions)


def test_embedded_data():
    data = json.loads(resources.files("hpolish_rna").joinpath("data", "ligands.json").read_bytes())
    assert len(data) == 8
    for key, (m, names) in ch._library(set(data), None).items():
        assert m.GetNumAtoms() == m.GetNumHeavyAtoms() == len(names)
        assert m.GetNumConformers() == 0
        assert [a.GetProp("atom_name") for a in m.GetAtoms()] == data[key]["names"]


def test_ligand_free():
    assert ch.prepare_chemistry(SimpleNamespace(ligands=[]), pb="on") == ([], None)


@pytest.mark.parametrize("extension", [".cif", ".cif.gz"])
def test_external_ccd_stereo(tmp_path, extension):
    path = tmp_path / ("components" + extension)
    path.write_bytes(gzip.compress(CCD.encode()) if extension.endswith(".gz") else CCD.encode())
    m, names = ch._library({"SYN"}, path)["SYN"]
    assert len(names) == 7 and "H1" not in names
    assert m.GetAtomWithIdx(0).GetProp("_CIPCode") == "R"
    assert m.GetBondBetweenAtoms(4, 5).GetStereo() == Chem.BondStereo.STEREOE
    s = _structure("SYN", m, names, count=2)
    mols, check = ch.prepare_chemistry(s, ccd_path=path, pb="off")
    for mol, (_, i, j) in zip(mols, s.ligands):
        assert [a.GetProp("atom_name") for a in mol.GetAtoms()] == list(s.atom_name[i:j])
        assert Chem.MolToSmiles(mol, True) == Chem.MolToSmiles(m, True)
    raw = s.xyz.copy()
    report = check(raw)
    assert report["stereo_ok"] and report["pb_pass"] is None and report["pb_status"] == "disabled"
    assert not report["pb_complete"]
    assert np.array_equal(s.xyz, raw)
    # Reflect only copy two. E/Z should be preserved, R/S should invert.
    _, i, j = s.ligands[1]
    raw[i:j, 0] *= -1
    report = check(raw)
    assert not report["stereo_ok"] and report["copies"][0]["stereo_ok"]
    assert report["copies"][1]["lig_stereo"] == ["C1"]
    assert not report["copies"][1]["lig_ez"]
    # Reflect the terminal substituent across the C=C axis to invert E/Z.
    raw = s.xyz.copy()
    a, b, c = [raw[i + list(s.atom_name[i:j]).index(n)] for n in ("C2", "C3", "C4")]
    axis = (b-a) / np.linalg.norm(b-a)
    c[:] = b + 2*np.dot(c-b, axis)*axis - (c-b)
    assert check(raw)["copies"][1]["lig_ez_fail"] == 1


def test_external_graph_and_invalid_key(tmp_path):
    data = json.loads(resources.files("hpolish_rna").joinpath("data", "ligands.json").read_bytes())
    path = tmp_path / "graphs.json"
    path.write_text(json.dumps({"TEP": data["TEP"]}))
    s = _ligand()
    mols, check = ch.prepare_chemistry(s, ccd_path=path, pb="off")
    assert len(mols) == 1 and check(s.xyz)["stereo_ok"]
    with pytest.raises(ch.ChemistryError) as exc:
        ch.prepare_chemistry(_ligand("GMP"), ccd_path=path)
    assert exc.value.code == "CCD_MISSING"
    path.write_text('{"TEP":{"graph":"invalid"}}')
    with pytest.raises(ch.ChemistryError) as exc:
        ch.prepare_chemistry(s, ccd_path=path)
    assert exc.value.code == "CCD_INVALID"
    with pytest.raises(ch.ChemistryError) as exc:
        ch.prepare_chemistry(s, ccd_path=tmp_path / "absent.cif")
    assert exc.value.code == "CCD_UNREADABLE"


@pytest.mark.parametrize("field,value,code", [
    ("atom_name", "ZZ", "CCD_ATOM_MISMATCH"), ("element", "B", "CCD_ELEMENT_MISMATCH"),
])
def test_named_atom_errors(field, value, code):
    s = _ligand()
    getattr(s, field)[2] = value
    with pytest.raises(ch.ChemistryError) as exc:
        ch.prepare_chemistry(s, pb="off")
    assert exc.value.code == code


def test_pb_missing(monkeypatch):
    s = _ligand()
    monkeypatch.setitem(sys.modules, "posebusters", None)
    _, check = ch.prepare_chemistry(s, pb="auto")
    out = check(s.xyz)
    assert out["pb_pass"] is None and not out["pb_complete"]
    assert out["pb_status"] == "unavailable" and out["copies"][0]["pb_n"] == 0
    with pytest.raises(ch.ChemistryError) as exc:
        ch.prepare_chemistry(s, pb="on")
    assert exc.value.code == "PB_UNAVAILABLE"
    with pytest.raises(ch.ChemistryError) as exc:
        ch.prepare_chemistry(s, pb="maybe")
    assert exc.value.code == "PB_POLICY"
    with pytest.raises(ch.ChemistryError) as exc:
        check(np.full_like(s.xyz, np.nan))
    assert exc.value.code == "CHEM_COORDS"


def test_real_pb_per_copy():
    pb = pytest.importorskip("posebusters")
    if pb.__version__ != "0.7.1":
        pytest.skip("requires PoseBusters 0.7.1")
    s = _ligand(count=2)
    # One RNA contact per copy, plus a protein clash on copy two only.
    for k, (_, i, j) in enumerate(s.ligands):
        x = s.xyz[i:j]
        s.xyz[k] = x[x[:, 0].argmax()] + [3.7, 0, 0]
    s.xyz[-2] = s.xyz[s.ligands[1][1]] + [0.02, 0, 0]
    _, check = ch.prepare_chemistry(s, pb="on")
    result = check(s.xyz)
    assert result["pb_status"] == "checked" and result["pb_complete"]
    first, second = result["copies"]
    assert first["pb_n"] == second["pb_n"] == 22
    assert "minimum_distance_to_protein" not in first["pb_failed"]
    assert "minimum_distance_to_protein" in second["pb_failed"]
    assert not result["pb_pass"]
    json.dumps(result, allow_nan=False)


def test_mixed_components_independent_chemistry():
    s = _ligand("TEP", ions=False)
    extra = _ligand("GMP", ions=False)
    _, i, j = extra.ligands[0]
    join = s.ligands[-1][2]
    for key in ("xyz", "chain_id", "res_name", "atom_name", "element", "res_id"):
        main = getattr(s, key)
        mid = getattr(extra, key)[i:j].copy()
        if key == "xyz":
            mid[:, 2] += 20
        if key == "chain_id":
            mid[:] = "R"
        setattr(s, key, np.concatenate((main[:join], mid, main[join:])))
    s.ligands.append(("GMP", join, join+j-i))
    mols, check = ch.prepare_chemistry(s, pb="off")
    assert [m.GetNumAtoms() for m in mols] == [13, 20]
    assert check(s.xyz)["stereo_ok"]
    s.xyz[join:join+j-i, 1] *= -1
    result = check(s.xyz)
    assert not result["stereo_ok"]
    assert result["copies"][0]["stereo_ok"] and not result["copies"][1]["stereo_ok"]


def test_dictionary_ideal_geometry_is_not_a_pose(tmp_path):
    path = tmp_path / "components.cif"
    path.write_text("""data_XTR
_chem_comp.id XTR
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0 0 0 0
F1 F 0 1 1 1
I1 I 0 -1 -1 1
BR BR 0 -1 1 -1
CL CL 0 1 -1 -1
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 F1 SING
C1 I1 SING
C1 BR SING
C1 CL SING
""")
    m, names = ch._library({"XTR"}, path)["XTR"]
    assert m.GetNumConformers() == 0
    assert m.GetAtomWithIdx(0).GetChiralTag() in (
        Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    s = _structure("XTR", m, names, ions=False)
    _, check = ch.prepare_chemistry(s, ccd_path=path, pb="off")
    assert check(s.xyz)["stereo_ok"]
    assert not check(-s.xyz)["stereo_ok"]


def test_wrong_pb_release(monkeypatch):
    monkeypatch.setitem(sys.modules, "posebusters", SimpleNamespace(__version__="0.0.0"))
    with pytest.raises(ch.ChemistryError) as exc:
        ch.prepare_chemistry(_ligand(), pb="on")
    assert exc.value.code == "PB_UNAVAILABLE"
    assert ch._pb_engine("auto") == (None, "unavailable")
