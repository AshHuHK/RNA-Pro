"""Lossless coordinate edits for single-model, heavy-atom Protenix mmCIF.

Gemmi is the syntax and value parser. A second, byte-oriented pass records the
exact spans of its atom-loop numbers. Nothing else is ever serialized again.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import gemmi
import numpy as np

_RNA = frozenset("ACGU")
_AA = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
_ION = frozenset(("LI NA K RB CS MG CA SR BA MN CO NI CU ZN FE CD HG AG AU AL CR "
                  "BE V TI ZR MO RU RH PD PT IR YB Y LA CE PB TL GD SM EU F CL BR I").split())
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")
_SPACE = b" \t\r\n"
_SKIP = re.compile(rb"[ \t\r\n]+|#[^\r\n]*")
_WORD = re.compile(rb"[^ \t\r\n]+")
_TEXT_END = re.compile(rb"(?m)^;(?=[ \t\r\n]|\Z)")


class CifError(ValueError):
    """Input or output could not safely be interpreted. 'code' is stable."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


def _check(ok, code, detail):
    if not ok:
        raise CifError(code, detail)


@dataclass
class CifStructure:
    """Canonical heavy atom blocks: RNA, ligand copies, protein, ions.

    RNA tokens index the concatenated sequence. Each ligand atom has its own
    token. Chain lengths count RNA residues. All block sizes count atoms.
    Ligand ranges are zero-based and half-open. The source bytes and an
    independent baseline survive in-place edits to the public coordinate array.
    """

    xyz: np.ndarray
    atom_name: np.ndarray
    element: np.ndarray
    res_name: np.ndarray
    chain_id: np.ndarray
    res_id: np.ndarray
    token: np.ndarray
    seq: str
    chain_lengths: tuple[int, ...]
    n_rna: int
    n_protein: int
    n_ions: int
    ligands: list[tuple[str, int, int]]
    raw: bytes = field(repr=False)
    _baseline: np.ndarray = field(repr=False)
    _ranges: np.ndarray = field(repr=False)

    def render(self, xyz: np.ndarray, *, sidechain=None) -> bytes:
        """Patch only changed scalar coordinates, preserving untouched bytes."""
        _check(isinstance(xyz, np.ndarray) and xyz.dtype == np.float32
               and xyz.shape == self._baseline.shape, "OUTPUT_SHAPE",
               "expected an FP32 array matching the input [N,3]")
        _check(np.isfinite(xyz).all(), "NONFINITE_OUTPUT", "invalid updated coordinate")
        # Distinguish signed zero so that the caller's byte-for-byte FP32
        # validation also holds when a moved coordinate rounds to zero.
        changed = xyz.view(np.uint32) != self._baseline.view(np.uint32)
        if not changed.any():
            return self.raw
        stop = len(xyz) - self.n_protein - self.n_ions
        frozen = changed.copy()
        if sidechain is not None:
            allowed = np.asarray(sidechain, dtype=np.int64)
            _check(bool(((allowed >= stop) & (allowed < stop+self.n_protein)).all()) and
                   not np.isin(self.atom_name[allowed], ["N","CA","C","O","OXT","CB"]).any(),
                   "FROZEN_COORDINATES", "invalid movable side chain selection")
            frozen[allowed] = False
        _check(not frozen[stop:].any(), "FROZEN_COORDINATES", "frozen protein and ions must stay fixed")
        # Nine significant digits round-trip every finite IEEE binary32 value.
        patches = sorted((int(start), int(end), format(v, ".9g").encode("ascii"))
                         for (start, end), v in zip(self._ranges[changed], xyz[changed]))
        data = bytearray()
        offset = 0
        for start, end, value in patches:
            data.extend(self.raw[offset:start])
            data.extend(value)
            offset = end
        data.extend(self.raw[offset:])
        return bytes(data)


def _tokens(raw):
    """Yield byte boundaries outside whitespace and comments (CIF 1.1)."""
    p = 0
    while p < len(raw):
        skip = _SKIP.match(raw, p)
        if skip:
            p = skip.end()
            continue
        start = p
        quote = raw[p:p+1]
        if quote == b";" and (p == 0 or raw[p-1] == 10):
            end = _TEXT_END.search(raw, p + 1)
            _check(end is not None, "CIF_SYNTAX", "unterminated text field")
            p = end.end()
        elif quote in (b"'", b'"'):
            while True:
                p = raw.find(quote, p + 1)
                _check(p >= 0, "CIF_SYNTAX", "unterminated quoted field")
                if p + 1 == len(raw) or raw[p+1] in _SPACE:
                    p += 1
                    break
        else:
            p = _WORD.match(raw, p).end()
        yield start, p


def _coordinate_ranges(raw, loop, values, axes):
    # A header or a comment can contain apparent atom-site fields. Match the
    # complete loop declaration and every lexical value to Gemmi before editing.
    tokens = iter(_tokens(raw))
    previous_loop = False
    tags = [t.lower().encode() for t in loop.tags]
    for a, b in tokens:
        current = raw[a:b].lower()
        if previous_loop and current == tags[0]:
            break
        previous_loop = current == b"loop_"
    else:
        raise CifError("CIF_MAPPING", "atom loop not found in original bytes")
    try:
        for tag in tags[1:]:
            a, b = next(tokens)
            _check(raw[a:b].lower() == tag, "CIF_MAPPING", "atom loop tag mismatch")
        result = np.empty((loop.length(), 3, 2), dtype=np.int64)
        columns = {col: j for j, col in enumerate(axes)}
        for i, text in enumerate(values):
            a, b = next(tokens)
            _check(raw[a:b] == text.encode(), "CIF_MAPPING", "atom loop token mismatch")
            row, col = divmod(i, len(tags))
            if col in columns:
                shift = int(raw[a] in (34, 39))
                result[row, columns[col]] = a + shift, b - shift
        return result
    except StopIteration as exc:
        raise CifError("CIF_MAPPING", "incomplete atom loop") from exc


def _integer(value):
    _check(re.fullmatch(r"[+-]?[0-9]+", value), "RESIDUE_ID", "invalid residue number")
    n = int(value)
    _check(-(1 << 63) <= n < (1 << 63), "RESIDUE_ID", "residue number out of range")
    return n


def _number(text):
    _check(_NUMBER.fullmatch(text), "INVALID_NUMBER", "invalid coordinate or occupancy")
    with np.errstate(over="ignore", invalid="ignore"):
        v = np.float32(text)
    _check(np.isfinite(v), "NONFINITE_INPUT", "nonfinite coordinate or occupancy")
    return v


def _field_map(block, category, key, name):
    return {gemmi.cif.as_string(k): gemmi.cif.as_string(v).lower()
            for k, v in block.find(category, [key, name])}


def _check_connections(block):
    table = block.find_mmcif_category("_struct_conn.")
    if not table:
        return
    keys = [t.split(".", 1)[1].lower() for t in table.tags]
    for row in table:
        rec = {tag: gemmi.cif.as_string(x) for tag, x in zip(keys, row)}
        typ = rec.get("conn_type_id", "").lower()
        if not (typ.startswith("covale") or typ in {"modres", "disulf"}):
            continue
        def partner(n):
            def col(label):
                return rec.get(f"ptnr{n}_label_{label}") or rec.get(f"ptnr{n}_auth_{label}", "")
            return col("asym_id"), col("seq_id"), col("atom_id"), col("comp_id")
        a, i, x, c = partner(1)
        b, j, y, d = partner(2)
        if c == d == "CYS" and x == y == "SG":
            # Both endpoints belong to the frozen protein block.
            continue
        _check(a and a == b and i and j, "COVALENT_LINK", "unsupported inter-entity link")
        delta = _integer(j) - _integer(i)
        if delta == -1:
            delta, x, y, c, d = 1, y, x, d, c
        backbone = ((x, y) == ("O3'", "P") and c in _RNA and d in _RNA or
                    (x, y) == ("C", "N") and c in _AA and d in _AA)
        _check(delta == 1 and backbone,
               "COVALENT_LINK", "unsupported covalent modification or crosslink")


def _parse(raw):
    doc = gemmi.cif.read_string(raw)
    _check(len(doc) == 1, "CIF_BLOCKS", "exactly one data block required")
    block = doc.sole_block()
    loop = block.find_loop("_atom_site.Cartn_x").get_loop()
    _check(loop is not None and loop.length(), "ATOM_SITE", "missing atom_site loop")
    columns = {t.split(".", 1)[-1].lower(): i for i, t in enumerate(loop.tags)}
    _check(len(columns) == len(loop.tags)
           and all(t.lower().startswith("_atom_site.") for t in loop.tags),
           "ATOM_SITE", "invalid atom_site columns")
    axis_names = ("cartn_x", "cartn_y", "cartn_z")
    _check(all(k in columns for k in (*axis_names, "type_symbol")),
           "ATOM_SITE", "missing Cartesian coordinates or element")
    axes = [columns[q] for q in axis_names]
    values = loop.values
    spans = _coordinate_ranges(raw, loop, values, axes)
    _check_connections(block)
    declared = _field_map(block, "_entity_poly.", "entity_id", "type")
    entities = _field_map(block, "_entity.", "id", "type")
    expected = defaultdict(dict)
    for eid, position, component in block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"]):
        eid = gemmi.cif.as_string(eid)
        number = _integer(gemmi.cif.as_string(position))
        _check(number not in expected[eid], "SEQUENCE_MISMATCH", "ambiguous declared residue")
        expected[eid][number] = gemmi.cif.as_string(component).upper()
    width = len(columns)
    coords = np.empty((loop.length(), 3), dtype=np.float32)
    models, ids = set(), set()
    residues = {}
    chain_classes = {}
    chains = defaultdict(list)
    metadata = []
    for ri in range(loop.length()):
        row = values[ri*width:(ri+1)*width]

        def get(*names):
            for name in names:
                if name in columns:
                    value = gemmi.cif.as_string(row[columns[name]])
                    if value:
                        return value
            return ""

        models.add(get("pdbx_pdb_model_num") or "1")
        _check(len(models) == 1, "MULTIPLE_MODELS", "only one prediction model is supported")
        atom_id = get("id")
        if atom_id:
            _check(atom_id not in ids, "DUPLICATE_ID", "duplicate atom_site.id")
            ids.add(atom_id)
        _check(not get("label_alt_id", "auth_alt_id"), "ALTLOC", "alternate positions are ambiguous")
        _check(not get("pdbx_pdb_ins_code"), "INSERTION_CODE", "unsupported insertion code")
        if "occupancy" in columns:
            _check(_number(get("occupancy")) == 1, "OCCUPANCY", "non-unit occupancy")
        for axis, ci in enumerate(axes):
            coords[ri, axis] = _number(gemmi.cif.as_string(row[ci]))
        name = get("label_atom_id", "auth_atom_id")
        res = get("label_comp_id", "auth_comp_id").upper()
        chain = get("label_asym_id", "auth_asym_id")
        elem = get("type_symbol").upper()
        entity = get("label_entity_id")
        group = get("group_pdb").upper()
        _check(name and res and chain and elem, "ATOM_IDENTITY", "missing atom metadata")
        _check(elem not in {"H", "D", "T"}, "HYDROGEN", "only heavy atom predictions are supported")
        _check(gemmi.Element(elem).name.upper() == elem and elem != "X",
               "ELEMENT", "unknown element symbol")
        _check(group in {"", "ATOM", "HETATM"}, "ATOM_SITE", "unexpected group_PDB")
        _check(res not in {"DOD", "HOH", "WAT"}, "WATER", "solvent is unsupported")
        kind = "rna" if res in _RNA else "protein" if res in _AA else "other"
        polymer = declared.get(entity, "")
        entity_kind = entities.get(entity, "")
        if polymer:
            allowed = {"rna": {"polyribonucleotide", "rna"}, "protein": {"polypeptide(l)", "protein"}}
            _check(polymer in allowed.get(kind, set()), "POLYMER", "unsupported or modified polymer residue")
        if kind == "other":
            _check(group != "ATOM" and entity_kind != "polymer"
                   and res not in {"DA", "DC", "DG", "DT", "DI", "UNK", "N"},
                   "POLYMER", "unknown polymer or residue")
        else:
            _check(entity_kind in ("", "polymer"), "POLYMER", "ambiguous polymer identity")
        number = get("label_seq_id", "auth_seq_id")
        _check(number or kind == "other", "RESIDUE_ID", "missing polymer residue number")
        rid = _integer(number or "1")
        _check(chain_classes.setdefault(chain, kind) == kind, "MIXED_CHAIN", "mixed polymer chain")
        key = (chain, rid)
        if key not in residues:
            chains[chain].append(rid)
            residues[key] = (res, entity, {})
        comp, eid, atoms = residues[key]
        _check((comp, eid) == (res, entity), "RESIDUE_CONFLICT", "conflicting residue identities")
        _check(name not in atoms, "DUPLICATE_ATOM", "duplicate atom name in residue")
        atoms[name] = ri
        metadata.append((name, elem, res, chain, rid))

    order, tokens, sequence, chain_lengths, ligands = [], [], [], [], []
    token = 0
    for chain, numbers in chains.items():
        if chain_classes[chain] == "other":
            continue
        numbers.sort()
        _check(numbers[-1] - numbers[0] + 1 == len(numbers),
               "RESIDUE_GAP", "nonconsecutive polymer residue numbering")
        entity_ids = {residues[chain, pos][1] for pos in numbers}
        _check(len(entity_ids) == 1, "MIXED_CHAIN", "multiple entities in one polymer chain")
        declared_seq = expected.get(next(iter(entity_ids)))
        if declared_seq:
            observed = [residues[chain, pos][0] for pos in numbers]
            _check(observed == [declared_seq[j] for j in sorted(declared_seq)],
                   "SEQUENCE_MISMATCH", "atom records disagree with entity_poly_seq")
        if chain_classes[chain] == "rna":
            chain_lengths.append(len(numbers))
            for rid in numbers:
                res, _, atoms = residues[chain, rid]
                order.extend(atoms.values())
                tokens.extend([token] * len(atoms))
                token += 1
                sequence.append(res)
    n_rna = len(order)
    _check(n_rna > 0, "NO_RNA", "no standard RNA chain found")
    ions = []
    for (chain, _), (res, _, atoms) in residues.items():
        if chain_classes[chain] != "other":
            continue
        if len(atoms) == 1:
            idx = next(iter(atoms.values()))
            element = metadata[idx][1]
            _check(element in _ION and re.fullmatch(element + r"[0-9]?", res),
                   "UNKNOWN_ION", "unrecognized monatomic component")
            ions.append(idx)
        else:
            _check(res not in _ION, "ION_IDENTITY", "expected a monatomic ion")
            start = len(order)
            order.extend(atoms.values())
            tokens.extend(range(token, token + len(atoms)))
            token += len(atoms)
            ligands.append((res, start, len(order)))
    n_before = len(order)
    for chain, numbers in chains.items():
        if chain_classes[chain] == "protein":
            for rid in numbers:
                atoms = residues[chain, rid][2]
                order.extend(atoms.values())
                tokens.extend([token] * len(atoms))
                token += 1
    n_protein = len(order) - n_before
    order.extend(ions)
    tokens.extend(range(token, token + len(ions)))
    _check(len(order) == len(tokens) == loop.length(), "CIF_MAPPING", "inconsistent atom count")
    names, elements, components, asym, numbers = zip(*(metadata[j] for j in order))
    xyz = coords[order]
    return CifStructure(
        xyz, np.asarray(names), np.asarray(elements), np.asarray(components), np.asarray(asym),
        np.asarray(numbers, dtype=np.int64), np.asarray(tokens, dtype=np.int64),
        "".join(sequence), tuple(chain_lengths), n_rna, n_protein, len(ions), ligands,
        raw, xyz.copy(), spans[order],
    )


def parse_cif(raw: bytes) -> CifStructure:
    """Parse a prediction, or raise CifError without emitting a partial structure."""
    _check(isinstance(raw, bytes) and raw and b"\x00" not in raw,
           "CIF_SYNTAX", "expected nonempty mmCIF bytes")
    try:
        return _parse(raw)
    except CifError:
        raise
    except (RuntimeError, ValueError, OverflowError, IndexError, TypeError) as exc:
        raise CifError("CIF_SYNTAX", str(exc)) from exc


def read_cif(path: str | Path) -> CifStructure:
    """Read a single, uncompressed mmCIF prediction using its original bytes."""
    return parse_cif(Path(path).read_bytes())
