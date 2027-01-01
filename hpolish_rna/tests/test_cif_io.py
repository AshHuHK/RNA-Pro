"""Synthetic mmCIF fixtures only. No model, structure download, or reference files."""
from pathlib import Path
import tempfile
import unittest

import gemmi
import numpy as np

from hpolish_rna.cif_io import CifError, parse_cif, read_cif


HEADER = """data_prediction
_entry.id 'demo'
_struct.title
;Multiline text with a decoy loop
loop_
_atom_site.group_PDB
_atom_site.Cartn_y
not coordinates
;
# pLDDT and arbitrary vendor annotations are not to be reformatted.
loop_
_chem_comp.id
_chem_comp.type
G  'RNA linking'
LIG 'non-polymer'
#
"""
FIELDS = """group_PDB id label_asym_id label_seq_id label_comp_id label_atom_id type_symbol
Cartn_y Cartn_z Cartn_x B_iso_or_equiv occupancy label_alt_id pdbx_PDB_model_num"""
RNA = 'ATOM 1 AA 9 G "C1\'" C +1.200E+0 -2.00 3.000000 87.410000 1 . 1'
TAIL = """#
loop_
_demo.row
_demo.value
1 '_atom_site.Cartn_y'
2 '3.000000'
# Standalone words in comments: ATOM 1 LIG
"""


def form(*lines, fields=FIELDS, metadata="", suffix=TAIL):
    tags = "".join(f"_atom_site.{k}\n" for k in fields.split())
    return (HEADER + metadata + "loop_\n" + tags + "\n".join(lines) + "\n" + suffix).encode()


def atom(serial, chain, rid, ccd, name, element, group="HETATM"):
    return f'{group} {serial} {chain} {rid} {ccd} "{name}" {element} {serial}.1 2 3 86.10 1.00 ? 1'


class CifIOTests(unittest.TestCase):
    def expect_code(self, code, fun, *args):
        with self.assertRaises(CifError) as out:
            fun(*args)
        self.assertEqual(out.exception.code, code)

    def test_identity_and_exact_byte_patch(self):
        raw = form(RNA, atom(2, "AA", 9, "G", "P", "P", "ATOM")).replace(b"\n", b"\r\n")
        raw = raw.replace(b"3.000000 87.", b"'3.000000'\t87.")
        raw = raw.replace(b"87.410000 ", b"87.410000 # inline\r\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "some prediction.cif")
            path.write_bytes(raw)
            s = read_cif(path)
            self.assertEqual(path.read_bytes(), raw)
        self.assertEqual(s.raw, raw)
        self.assertEqual(s.render(s.xyz), raw)
        self.assertEqual(s.xyz.dtype, np.float32)
        self.assertEqual(s.xyz.shape, (2, 3))
        self.assertEqual(s.atom_name.tolist(), ["C1'", "P"])
        self.assertEqual(s.chain_id.tolist(), ["AA", "AA"])
        self.assertEqual(s.res_id.tolist(), [9, 9])
        self.assertEqual((s.seq, s.chain_lengths, s.n_rna, s.n_ions, s.n_protein), ("G", (1,), 2, 0, 0))
        self.assertEqual(s.ligands, [])
        before = s.xyz.copy()
        s.xyz[0, 0] = np.float32(-1.25)
        changed = s.render(s.xyz)
        self.assertEqual(changed, raw.replace(b"'3.000000'\t", b"'-1.25'\t"))
        self.assertEqual(s.render(before), raw)
        self.assertEqual(parse_cif(changed).xyz.tobytes(), s.xyz.tobytes())

    def test_reordered_mixed_interleaved_and_duplicate_copies(self):
        raw = form(
            atom(1, "P", 7, "ALA", "CA", "C", "ATOM"),
            atom(2, "B", ".", "LIG", "C2", "C"),
            atom(3, "R", 2, "C", "P", "P", "ATOM"),
            atom(4, "K", 1, "K", "K", "K"),
            atom(5, "D", 4, "LIG", "O1", "O"),
            atom(6, "B", ".", "LIG", "O1", "O"),
            atom(7, "D", 4, "LIG", "C2", "C"),
            atom(8, "Q", 2, "G", "N9", "N", "ATOM"),
            atom(9, "R", 1, "A", "N9", "N", "ATOM"),
            atom(10, "P", 7, "ALA", "CB", "C", "ATOM"),
            atom(11, "I", 1, "MG", "MG", "Mg"),
        )
        s = parse_cif(raw)
        self.assertEqual(s.render(s.xyz), raw)
        self.assertEqual((s.seq, s.chain_lengths), ("ACG", (2, 1)))
        self.assertEqual((s.n_rna, s.n_protein, s.n_ions), (3, 2, 2))
        self.assertEqual(s.ligands, [("LIG", 3, 5), ("LIG", 5, 7)])
        self.assertEqual(s.token.tolist(), [0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9])
        self.assertEqual(s.chain_id.tolist(), list("RRQBBDDPPKI"))
        self.assertEqual(s.atom_name[3:7].tolist(), ["C2", "O1", "O1", "C2"])
        self.assertEqual(s.element[-2:].tolist(), ["K", "MG"])
        moved = s.xyz.copy()
        moved[5, 1] = np.float32(39.25)
        moved[1, 2] = np.float32(5.5)
        out = s.render(moved)
        self.assertEqual(out, raw.replace(b"5.1 2 3", b"39.25 2 3").replace(b"3.1 2 3", b"3.1 5.5 3"))
        self.assertEqual(parse_cif(out).xyz.tobytes(), moved.tobytes())
        for j in (-1, -3):
            x = s.xyz.copy()
            x[j] += np.float32(.1)
            self.expect_code("FROZEN_COORDINATES", s.render, x)

    def test_salt_residue_numbers_auth_fallback_and_extra_categories(self):
        fields = FIELDS + " auth_seq_id auth_asym_id auth_comp_id auth_atom_id"
        raw = form(
            RNA + " 123 author G C1",
            atom(2, "I", ".", "NA", "NA", "Na") + " 44 salt NA Na",
            atom(3, "I", ".", "MN", "MN", "Mn") + " 45 salt MN Mn",
            fields=fields,
        )
        obj = parse_cif(raw)
        self.assertEqual(obj.seq, "G")
        self.assertEqual(obj.n_ions, 2)
        self.assertEqual(obj.res_id.tolist(), [9, 44, 45])
        self.assertEqual(obj.render(obj.xyz), raw)
        only_auth = form(RNA, fields=FIELDS.replace("label_", "auth_"))
        self.assertEqual(parse_cif(only_auth).seq, "G")

    def test_float32_round_trip_and_rejections(self):
        obj = parse_cif(form(RNA))
        x = np.array([[np.nextafter(np.float32(1), np.float32(2)),
                       np.float32(-127.575757), np.float32(1.119e-7)]], np.float32)
        new = obj.render(x)
        self.assertEqual(parse_cif(new).xyz.tobytes(), x.tobytes())
        self.assertEqual(gemmi.cif.read_string(new).sole_block().name, "prediction")
        neg = np.zeros((1, 3), np.float32)
        neg[0, 1] = np.float32(-0.)
        y = parse_cif(obj.render(neg))
        neg[0, 1] = np.float32(0.)
        self.assertEqual(parse_cif(y.render(neg)).xyz.tobytes(), neg.tobytes())
        self.expect_code("OUTPUT_SHAPE", obj.render, x.astype(np.float64))
        self.expect_code("OUTPUT_SHAPE", obj.render, x.reshape(-1))
        x[0, 0] = np.nan
        self.expect_code("NONFINITE_OUTPUT", obj.render, x)

    def test_bad_inputs_fail_closed(self):
        cases = [
            ("CIF_SYNTAX", b""),
            ("ATOM_SITE", b"data_x\n_entry.id demo\n"),
            ("CIF_BLOCKS", form(RNA) + b"data_other\n_entry.id y\n"),
            ("DUPLICATE_ID", form(RNA, RNA)),
            ("DUPLICATE_ATOM", form(RNA, RNA.replace("ATOM 1", "ATOM 2"))),
            ("ALTLOC", form(RNA[:-3] + "A 1")),
            ("INVALID_NUMBER", form(RNA.replace("-2.00", "NaN"))),
            ("NONFINITE_INPUT", form(RNA.replace("-2.00", "1e999"))),
            ("OCCUPANCY", form(RNA.replace(" 1 . 1", " .30 . 1"))),
            ("MULTIPLE_MODELS", form(RNA, RNA[:-1] + "2")),
            ("NO_RNA", form(atom(1, "X", 1, "GLY", "CA", "C", "ATOM"))),
            ("RESIDUE_GAP", form(RNA, atom(2, "AA", 11, "G", "P", "P", "ATOM"))),
            ("RESIDUE_CONFLICT", form(RNA, atom(2, "AA", 9, "A", "P", "P", "ATOM"))),
            ("POLYMER", form(RNA, atom(2, "BB", 9, "DT", "P", "P", "ATOM"))),
            ("WATER", form(RNA, atom(2, "W", ".", "HOH", "O", "O"))),
            ("HYDROGEN", form(RNA, atom(2, "AA", 9, "G", "H2", "H", "ATOM"))),
            ("UNKNOWN_ION", form(RNA, atom(2, "I", 1, "LIG", "N1", "N"))),
        ]
        for code, raw in cases:
            with self.subTest(code=code):
                self.expect_code(code, parse_cif, raw)

    def test_declared_polymer_sequence(self):
        declared = """loop_
_entity_poly_seq.entity_id
_entity_poly_seq.num
_entity_poly_seq.mon_id
1 1 G
1 2 A
"""
        residue = RNA + " 1"
        fields = FIELDS + " label_entity_id"
        self.expect_code("SEQUENCE_MISMATCH", parse_cif, form(residue, fields=fields, metadata=declared))
        s = form(residue, atom(2, "AA", 10, "A", "C1'", "C", "ATOM") + " 1",
                 fields=fields, metadata=declared)
        self.assertEqual(parse_cif(s).seq, "GA")
        self.expect_code("SEQUENCE_MISMATCH", parse_cif, s.replace(b"1 2 A", b"1 2 U"))

    def test_declared_polymer_and_covalent_links(self):
        metadata = "_entity_poly.entity_id 1\n_entity_poly.type polyribonucleotide\n"
        raw = form(RNA + " 1", fields=FIELDS + " label_entity_id", metadata=metadata)
        self.assertEqual(parse_cif(raw).seq, "G")
        self.expect_code("POLYMER", parse_cif, raw.replace(b"polyribonucleotide", b"polydeoxyribonucleotide"))
        conn = """loop_
_struct_conn.conn_type_id
_struct_conn.ptnr1_label_asym_id
_struct_conn.ptnr1_label_seq_id
_struct_conn.ptnr1_label_comp_id
_struct_conn.ptnr1_label_atom_id
_struct_conn.ptnr2_label_asym_id
_struct_conn.ptnr2_label_seq_id
_struct_conn.ptnr2_label_comp_id
_struct_conn.ptnr2_label_atom_id
covale AA 10 C P AA 9 G "O3'"
"""
        linked = form(RNA, atom(2, "AA", 9, "G", "O3'", "O", "ATOM"),
                      atom(3, "AA", 10, "C", "P", "P", "ATOM"), suffix=conn)
        self.assertEqual(parse_cif(linked).seq, "GC")
        self.expect_code("COVALENT_LINK", parse_cif, linked.replace(b"10 C P", b"10 C N1"))
        self.expect_code("COVALENT_LINK", parse_cif, linked.replace(b"AA 10 C P", b"B 1 LIG O1"))


if __name__ == "__main__":
    unittest.main()
