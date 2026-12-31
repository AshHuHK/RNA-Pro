"""Opt-in, in-memory CPU replay acceleration for the locked Protenix_v3 revision.

Call install() once per process. Use 'with paired():' only around two consecutive
ON/OFF featurizations of one immutable assembly. No results persist across pairs.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import inspect
import os
from pathlib import Path
import textwrap

import numpy as np

_pair = ContextVar("msa_target", default=None)
_installed = False


@contextmanager
def paired():
    cache = {}
    token = _pair.set(cache)
    try:
        yield
    finally:
        _pair.reset(token)
        cache.clear()


def _protein_key(feat, bio, seq):
    # Require the same physical mapping(s) and lookup recipe in both branches.
    mgr = feat.prot_mgr
    return ("a3m", id(bio), bio["pdb_id"], seq, mgr.enabled, tuple(mgr.raw_paths),
            tuple(mgr.methods), tuple((k, id(m)) for k, m in mgr.mappings.items()),
            tuple(feat.prot_p_dbs), tuple(feat.prot_np_dbs))


def _profile(msa, width):
    # Same int64 counts and float64 division as the original, bounded scratch.
    rows, cols = msa.shape
    if msa.size and (msa.min() < 0 or msa.max() >= width):
        return (msa[..., None] == np.arange(width)).sum(axis=0) / rows
    counts = np.zeros((cols, width), dtype=np.int64)
    shift = np.arange(cols, dtype=np.int64) * width
    step = max(1, 524288 // max(1, cols))
    for i in range(0, rows, step):
        codes = msa[i:i+step] + shift
        counts += np.bincount(codes.ravel(), minlength=cols*width).reshape(cols, width)
    return counts / rows


def _align_species(all_species, chain_species_map, species_min_hits):
    # Upstream mappings are slices of np.arange(), with missing cells padded
    # with int32 -1. All ranked species occur in >=2 chains. Keep every column.
    lengths = [species_min_hits[s] for s in all_species]
    rows = np.full((sum(lengths), len(chain_species_map)), -1, dtype=np.intp)
    for col, mapping in enumerate(chain_species_map):
        if not mapping:
            continue
        pos = 0
        for species, size in zip(all_species, lengths):
            ids = mapping.get(species)
            if ids is not None:
                rows[pos:pos+size, col] = ids[:size]
            pos += size
    return rows


def _encoder(orig, u):
    maps = {u.PROTEIN_CHAIN: u.MSA_PROTEIN_SEQ_TO_ID,
            u.RNA_CHAIN: u.MSA_RNA_SEQ_TO_ID, u.DNA_CHAIN: u.MSA_DNA_SEQ_TO_ID}
    tables = {}
    for k, mapping in maps.items():
        table = np.full(128, -1, dtype=np.int32)
        for c, val in mapping.items():
            table[ord(c)] = val
        tables[k] = table

    def encode(sequences, chain_type):
        if len(sequences) < 16 or chain_type not in maps:
            return orig(sequences, chain_type)
        width = sum(c in maps[chain_type] for c in sequences[0])
        if not width:
            return orig(sequences, chain_type)
        msa = np.empty((len(sequences), width), np.int32)
        deletion = np.empty_like(msa)
        block = max(1, 262144 // width)
        for i in range(0, len(sequences), block):
            seq = sequences[i:i+block]
            offsets = np.cumsum([0] + [len(s) for s in seq])
            vals = tables[chain_type][np.frombuffer("".join(seq).encode("ascii"), np.uint8)]
            valid = np.flatnonzero(vals >= 0)
            if valid.size != len(seq) * width:
                return orig(sequences, chain_type)
            pos = valid.reshape(len(seq), width)
            if np.any(pos[:, 0] < offsets[:-1]) or np.any(pos[:, -1] >= offsets[1:]):
                return orig(sequences, chain_type)
            msa[i:i+len(seq)] = vals[pos]
            deletion[i:i+len(seq), 0] = pos[:, 0] - offsets[:-1]
            deletion[i:i+len(seq), 1:] = np.diff(pos, axis=1) - 1
        return msa, deletion
    return encode


def _method(function, edits):
    # Only transform pinned functions in memory. Leave assembly order, all
    # sorting, deletion handling, padding, cropping, and final projection intact.
    src = textwrap.dedent(inspect.getsource(function))
    for before, after in edits:
        if src.count(before) != 1:
            raise RuntimeError("Unexpected Protenix source: " + before)
        src = src.replace(before, after)
    scope = dict(function.__globals__, _pair=_pair, _profile=_profile,
                 _protein_key=_protein_key)
    exec(compile(src, "<nodeD.fast_msa." + function.__name__ + ">", "exec"), scope)
    return scope[function.__name__]


def install():
    global _installed
    if _installed:
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("CPU audit only: hide CUDA devices before install()")
    from protenix.data.msa import msa_featurizer as f, msa_utils as u
    for m, expected in (
        (f, "cac245cd3165fc3ca2318ffa8dba0b77ac961024f09e6b3dec48d768001e8fd6"),
        (u, "fbacbbdfa5afd0e17cacb9dba33f8e9e094531640ff665a285f507ecd4395918"),
    ):
        if sha256(Path(m.__file__).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Protenix source lock failed: " + m.__file__)

    assemble = _method(f.FeatureAssemblyLine.assemble, [
        ("""prof = (msa[..., None] == np.arange(len(STD_RESIDUES_WITH_GAP))).sum(
            axis=0
        ) / msa.shape[0]""", "prof = _profile(msa, len(STD_RESIDUES_WITH_GAP))"),
        ("        if ctype in STANDARD_POLYMER_CHAIN_TYPES:", """        cache = _pair.get() if ctype == PROTEIN_CHAIN else None
        if cache is not None:
            key = ('chain', seq, need_pairing, info['paired_msa'], info['unpaired_msa'])
            if key in cache:
                cf = dict(cache[key])
                cf.update(asym_id=np.full(len(seq), aid), chain_id=info['chain_id'], entity_id=info['entity_id'])
                raw_chains.append(cf)
                continue
        if ctype in STANDARD_POLYMER_CHAIN_TYPES:"""),
        ("        raw_chains.append(chain_feat)", """        if cache is not None:
            # Later cleanup rebinds dictionary entries rather than mutating arrays.
            cache[key] = dict(chain_feat)
        raw_chains.append(chain_feat)"""),
    ])
    make = _method(f.MSAFeaturizer.make_msa_features, [
        ("            up_msas, p_msas = [], []", """            cache = _pair.get() if ctype == PROTEIN_CHAIN else None
            if cache is not None:
                key = _protein_key(self, bioassembly_dict, seq)
                if key in cache:
                    paired_str, unpaired_str = cache[key]
                    meta[aid] = dict(entity_id=eid,
                        chain_id=atom_array.chain_id[atom_array.asym_id_int == aid][0],
                        sequence=seq, chain_entity_type=ctype,
                        paired_msa=paired_str, unpaired_msa=unpaired_str)
                    continue
            up_msas, p_msas = [], []"""),
        ("    # 2. Map coordinates and assemble features", """            if cache is not None:
                cache[key] = meta[aid]['paired_msa'], meta[aid]['unpaired_msa']

    # 2. Map coordinates and assemble features"""),
    ])
    u.MSACore.sequences_to_array = staticmethod(_encoder(u.MSACore.sequences_to_array, u))
    u.MSAPairingEngine._align_species = staticmethod(_align_species)
    f.FeatureAssemblyLine.assemble = assemble
    f.MSAFeaturizer.make_msa_features = make
    _installed = True
