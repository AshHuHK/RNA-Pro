#!/usr/bin/env python3
"""
Phase 6 Card #7B (Frozen Pre-Lock v2.0 `fda23a4f...`) — Stage III Gate 1 Metadata-Only Screening Engine (`v7`).

Surgical delta over `v6` (`8d59d885...`, closing 100% of Codex #1 §353.3 while preserving all 193 core AST items
identical to frozen `v5` `976dcebe...`):
  - ZERO change to Pre-Lock v2.0 rules, RCSB/EMDB fetching, Clash transport whitelist, MMseqs2, S/P graph,
    R1..R4, conflict clustering, representative ordering, 3-map EMDB QC, source provenance, or derangement!
  - Hardens `parse_cmscan_rfam_strict` & `annotate_separate_rna_homology` ONLY:
      1. Records EVERY actual `cmscan` invocation in `cmscan_invocations_audit` and computes canonical adopted
         `query_fa_sha256` & `tblout_data_rows_sha256` across ALL adopted queries & adopted result rows
         (covering BOTH batch and per-sequence isolated recovery — full recovery matches batch digests;
         partial recovery covers all adopted queries/rows and lists failed queries separately without double-counting);
      2. Explicitly logs historical-80 RNAs shorter than 10 nt (`RFAM_UNSCREENED_TOO_SHORT_LT_10NT`), propagates
         their PDB IDs into `rfam_unscreened_hist80_pdbs` (audit & per-target), and prevents claiming `COMPLETED`
         when any historical-80 RNA was short-skipped, unsearchable, or failed;
      3. Preserves COMPLETE per-position sanitization `replacements` (zero 20-item truncation + `replacements_sha256`)
         and COMPLETE `stderr` + `stderr_sha256` (zero 400-char truncation), explicitly distinguishing
         `SUBPROCESS_NONZERO_RC` from `OUTPUT_PARSE_OR_VALIDATION_ERROR` (`rc == 0` parse failures).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_nobody")
os.environ.setdefault(
    "PROTENIX_ROOT_DIR",
    "/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase3_rnp_wetlab/protenix_ccd_root",
)

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
EXEC_ROOT = ROOT / "RFM_rnp_exec"
CARD5_DIR = EXEC_ROOT / "phase5_card5_rna_msa_2d_directx0"
CARD6_DIR = EXEC_ROOT / "phase5_card6_multifam_rnamsa_localrel"
CARD7_DIR = EXEC_ROOT / "phase6_card7_rnp_cryoem_relpose"

PINNED_PRELOCK_V2_0_MD = CARD7_DIR / "PHASE6_CARD7B_PRELOCK_V2_0.md"
PINNED_PRELOCK_V2_0_SHA256 = "fda23a4fc5bdc6590de2818615ec0f24115dddbf5fbc167dd8f6029ef578df0d"

PINNED_NODES_DMP = CARD5_DIR / "gate1_ncbi_taxonomy_ref" / "nodes.dmp"
PINNED_NODES_DMP_SHA256 = "8730c6884e1264b128b9b6c273a0529e0dea4483a150a105d5c662497988ea96"

PINNED_MMSEQS_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "openfold3" / "bin" / "mmseqs"
PINNED_MMSEQS_SHA256 = "d6d1bf1b50c095eb0cb66f685a7fb1d9b8b69497e1e88416fd48f28e313cc773"

PINNED_CMSCAN_BIN = ROOT / "rmsa" / "builds" / "infernal-1.1.3-native" / "bin" / "cmscan"
PINNED_CMSCAN_SHA256 = "e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23"

PINNED_RFAM_LEDGER = CARD5_DIR / "gate2_rfam14_9_provenance_ledger.json"
PINNED_RFAM_LEDGER_SHA256 = "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92"
REQUIRED_RFAM_CM_FILES: Tuple[str, ...] = ("Rfam.cm", "Rfam.cm.i1f", "Rfam.cm.i1i", "Rfam.cm.i1m", "Rfam.cm.i1p")

PINNED_LOCALREL_V3_PY = CARD6_DIR / "localrel_v3_card6_v3.py"
PINNED_LOCALREL_V3_SHA256 = "26fdef6bec7e67c91976630842c5c94f925d1c46b9f4fb61054baf1a812908ce"

PINNED_EXP56_JSON = CARD5_DIR / "live_enrich56_v4_out" / "exposed56_enrichment_live_v4_nobody.json"
PINNED_EXP56_SHA256 = "79dc8e77f5dc099333446890264a827c60b137dcbc451222ff58031362cf499f"

PINNED_CARD5_G1_JSON = CARD5_DIR / "live_gate1_v6_out" / "gate1_full_window_live_v6_nobody.json"
PINNED_CARD5_G1_SHA256 = "b6ff10614c8324234cab3f1bda1e1668bbf7bde043f90509ba45451d454c6cff"

PINNED_CARD6_2A_JSON = CARD6_DIR / "live_gate2_step2a_v5_out" / "card6_gate2_reconciliation_and_cluster_graph_v2_nobody.json"
PINNED_CARD6_2A_SHA256 = "4f95ad9773e9a798b75387704fb4b36cf5a00c9c36e94a12489723c8ef17bbff"

CARD7B_WINDOW_START_DATE = date(2021, 10, 1)
CARD7B_TRACK1_MIN_DATE = "2025-07-01"
CARD7B_MAX_TOTAL_TOKENS = 1024
CARD7B_MIN_RNA_LEN = 15
CARD7B_MAX_FSC0143_RES_A = Fraction(9, 2)            # exact 4.5 Å
CARD7B_MAX_EVAL_VOXEL_A = Fraction(3, 1)             # exact 3.0 Å
CARD7B_MW_RATIO_MIN = Fraction(1, 2)                 # exact 0.50
CARD7B_MW_RATIO_MAX = Fraction(2, 1)                 # exact 2.00
CARD7B_MIN_BOX_EDGE_A = Fraction(25, 1)              # exact 25.0 Å
CARD7B_PIXEL_CROSSMAP_MAX_REL = Fraction(1, 10000)   # exact 1e-4
CARD7B_CELL_VS_MPIXEL_MAX_REL = Fraction(1, 100)     # exact 1e-2
CARD7B_CELL_ANGLE_TOL_DEG = Fraction(1, 1000)        # exact 1e-3 deg
CARD7B_MIN_CONFIRMATORY_G = 6
CARD7B_PROT_MIN_FIDENT = 0.30
CARD7B_PROT_MIN_COV_NUM = 1
CARD7B_PROT_MIN_COV_DEN = 2
CARD7B_RNA_MIN_IDENT_NUM = 7
CARD7B_RNA_MIN_IDENT_DEN = 10
CARD7B_RNA_MIN_LEN_RATIO_NUM = 7
CARD7B_RNA_MIN_LEN_RATIO_DEN = 10
CARD7B_RFAM_MAX_EVALUE = 1e-5
MAX_HTTP_RESPONSE_BYTES = 64 * 1024 * 1024

EXPECTED_HTTP_PROXY = "http://127.0.0.1:7890"
EXPECTED_SOCKS_PROXY = "socks5h://127.0.0.1:7891"
ALLOWED_NO_PROXY_TOKENS = frozenset({"localhost", "127.0.0.1", "::1"})

CANONICAL_AA_20 = set("ACDEFGHIKLMNPQRSTVWY")
CANONICAL_RNA_4 = set("ACGU")
CMSCAN_ACCEPTED_IUPAC_RNA = frozenset("ABCDGHIKMNRSTUVWXY")
_LEGAL_PROT_AA: Set[str] = CANONICAL_AA_20 | {"B", "Z", "J", "U", "O", "X"}
_BLOSUM_POS_AA: Set[str] = CANONICAL_AA_20 | {"B", "Z"}
_NON20_NEG_OR_AMB_AA: Set[str] = {"X", "U", "O", "J"}
_PURE_XUO_AA: Set[str] = {"X", "U", "O"}

_AA1_TO_AA3: Dict[str, str] = {
    "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
    "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
    "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
}
_PROT_RES_MASS_DA = {
    "A": "71.078", "R": "156.187", "N": "114.103", "D": "115.088", "C": "103.144",
    "E": "129.115", "Q": "128.130", "G": "57.051", "H": "137.141", "I": "113.159",
    "L": "113.159", "K": "128.174", "M": "131.198", "F": "147.176", "P": "97.116",
    "S": "87.078", "T": "101.105", "W": "186.213", "Y": "163.176", "V": "99.132",
}
_RNA_RES_MASS_DA = {"A": "329.21", "C": "305.18", "G": "345.21", "U": "306.17"}

_ALLOWED_METADATA_URL_RE = re.compile(
    r"^(https://search\.rcsb\.org/rcsbsearch/v2/query"
    r"|https://data\.rcsb\.org/graphql"
    r"|https://www\.ebi\.ac\.uk/emdb/api/entry/EMD-[0-9]+)$"
)
_ALLOWED_OBS_SPR_TYPES = frozenset({"OBSLTE", "SPRSDE"})
# Strict RC3 §3.2 L161 enumeration (NO bare "a"!)
_ALLOWED_ANGSTROM_UNITS = frozenset({"å", "\u00e5", "\u212b", "angstrom", "angstroms"})
_ALLOWED_NM_UNITS = frozenset({"nm", "nanometer", "nanometers", "nanometre", "nanometres"})
_ALLOWED_DEG_UNITS = frozenset({"deg", "degree", "degrees", "°"})
_RE_STRICT_FSC0143_METHOD = re.compile(r"^FSC\s*0\.143(\s+CUT-?OFF)?$", re.IGNORECASE)
_RE_RAW_POLY_TOKEN = re.compile(r"\(([A-Z0-9]{1,5})\)|([A-Z])")
_RE_POS_INT_ASCII = re.compile(r"[1-9][0-9]*", re.ASCII)
_RE_UNIPROT_ASCII = re.compile(
    r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})",
    re.ASCII,
)
_RE_PFAM_ASCII = re.compile(r"PF[0-9]{5}", re.ASCII)
_RE_RFAM_ACC = re.compile(r"^RF[0-9]{5}$", re.ASCII)
_RE_CMSCAN_QUERY = re.compile(r"^Query:\s+(\S+)\s+\[L=(\d+)\]\s*$")
_PLACEHOLDER_EXT_IDS = frozenset({
    "UNKNOWN", "UNIPROT", "NONE", "NULL", "NA", "N/A", "UNDEFINED", "UNASSIGNED",
    "000000", "PF00000", "0", "-", "?", "TBD", "PENDING",
})

VIRAL_RE = re.compile(
    r"\b(virus|viral|phage|bacteriophage|coronavirus|sars-?cov|influenza|hiv-?1|hiv-?2|"
    r"hepatitis|flavivirus|ebola|marburg|rabies|measles|mumps|rhabdovirus|paramyxovirus|"
    r"picornavirus|poliovirus|rhinovirus|dengue|zika|west nile|chikungunya|retrovirus|"
    r"lentivirus|reovirus|rotavirus|bunyavirus|hantavirus|arenavirus|lassa|filovirus|"
    r"orthomyxovirus|alphavirus|togavirus|norovirus|calicivirus|astrovirus|hepacivirus|"
    r"pegivirus|pestivirus|arterivirus|nidovirus|torovirus|mononegavirales|bornavirus|"
    r"pneumovirus|syncytial|metapneumovirus|nipah|hendra|parainfluenza|sendai|vesicular stomatitis|"
    r"capsid|nucleocapsid|replicase|viroid|tobacco mosaic|brome mosaic|tombusvirus|potyvirus)\b",
    re.IGNORECASE,
)
ANTIBODY_FAB_RE = re.compile(
    r"\b(antibody|nanobody|fab|scfv|vhh|megabody|legobody|immunoglobulin|igg|monobody|"
    r"f\s*\(\s*ab\s*\)\s*2?|antigen[- ]binding|heavy chain|light chain|camelid)\b",
    re.IGNORECASE,
)
FOCUSED_MAP_RE = re.compile(
    r"\b(focused|local(?:ly)?\s+refin(?:ed|ement)|signal[- ]subtract(?:ed|ion)|subtracted|"
    r"composite|combined\s+map|consensus\s+composite|multi[- ]?body|multibody|"
    r"masked\s+refinement|focused\s+classification|focused\s+refinement|partial\s+map)\b",
    re.IGNORECASE,
)

# Clause-aware negation-safe processing & lineage patterns (§343.4 #4, §345.2 #1 & #4)
_RE_CLAUSE_SPLIT = re.compile(r"[.;,\n]+|\b(?:but|however|whereas|while)\b", re.IGNORECASE)
_RE_NEGATED_RAW = re.compile(
    r"\b(?:not|never|no\s+longer)\s+(?:a\s+|an\s+|the\s+)?"
    r"(?:raw|un[- ]?sharpened|un[- ]?filtered|un[- ]?masked|un[- ]?processed)\b",
    re.IGNORECASE,
)
_RE_NEGATED_PROC = re.compile(
    r"(?:\b(?:no|not|without|never|non[- ]?|un[- ]?)\s*"
    r"(?:post[- ]?process(?:ed|ing)?|sharpen(?:ed|ing)?|"
    r"(?:(?:low|high|band)[- ]?pass\s+|gaussian\s+|wiener\s+|local(?:ly)?\s+)?filter(?:ed|ing)?|"
    r"enhanc(?:ed|ement|ing)|(?:soft[- ]?)?mask(?:ed|ing)?|denois(?:ed|ing)?|"
    r"b[- ]?factor\s+(?:sharpen(?:ed|ing)?|applied|corrected|correction)|density\s+modif(?:ied|ication))\b"
    r"|\b(?:post[- ]?process(?:ed|ing)?|sharpen(?:ed|ing)?|filter(?:ed|ing)?|(?:soft[- ]?)?mask(?:ed|ing)?|"
    r"enhanc(?:ed|ement|ing)|denois(?:ed|ing)?)\s+(?:was|were|is|are)\s+(?:not|never)\s+(?:applied|performed|used|done)\b)",
    re.IGNORECASE,
)
_RE_PROHIBITED_PROC = re.compile(
    r"\b(?:deepemhancer|emready|locscale|locspiral|lasagne|phenix\.auto_sharpen|auto[- ]?sharpen(?:ed|ing)?|"
    r"sharpen(?:ed|ing)?|post[- ]?process(?:ed|ing)?|b[- ]?factor\s+(?:sharpen(?:ed|ing)?|applied|corrected|correction)|"
    r"denois(?:ed|ing)?|enhanc(?:ed|ement|ing)|density\s+modif(?:ied|ication)|"
    r"(?:low[- ]?pass|high[- ]?pass|band[- ]?pass|gaussian|wiener|local(?:ly)?)\s*[- ]?filter(?:ed|ing)?|"
    r"filter(?:ed|ing)|(?<!un)(?:soft[- ]?)?mask(?:ed|ing))\b",
    re.IGNORECASE,
)
# Note (§345.2 #4): standalone "unmasked" / "without masking" / "not masked" does NOT establish raw/unsharpened!
_RE_POSITIVE_RAW_CLAIM = re.compile(
    r"\b(?:un[- ]?sharpened|un[- ]?filtered|un[- ]?processed|"
    r"raw\s+(?:half[- ]?maps?|un[- ]?filtered|un[- ]?sharpened|density|volume|map)|"
    r"no\s+post[- ]?processing|without\s+(?:post[- ]?processing|sharpening|filtering|enhancement)|"
    r"not\s+(?:sharpened|post[- ]?processed|filtered|enhanced)|"
    r"(?:post[- ]?processing|sharpening|filtering)\s+(?:was|were|is|are)\s+(?:not|never)\s+(?:applied|performed|used|done))\b",
    re.IGNORECASE,
)
_RE_BOTH_HALFMAPS_TARGET = re.compile(
    r"\b(?:both\s+half[- ]?maps?|half[- ]?maps?\s+1\s*(?:and|&)\s*2|half[- ]?maps\s+(?:are|were))\b",
    re.IGNORECASE,
)
_RE_PRIMARY_MAP_SUBJECT = re.compile(
    r"\b(?:primary|consensus|full|final|deposited\s+full)\s+map\b",
    re.IGNORECASE,
)
_RE_HALF_MAP_SUBJECT = re.compile(r"\bhalf[- ]?maps?\b", re.IGNORECASE)
# Phrase-scoped negation & independence patterns (§349.3):
# Strictly scope negation/independence to DATA-SOURCE nouns (NOT output contrast like "Different map/reconstruction")!
_RE_DIRECT_NEGATED_SHARED = re.compile(
    r"(?:\b(?:not|never|no|without|neither|nor)\s+(?:from\s+)?(?:the\s+)?"
    r"(?:same|shared|common|identical)\s+(?:cryo[- ]?em\s+)?"
    r"(?:particles?|particle\s+(?:stack|set|data|dataset|subset)|dataset|data\s*set|micrographs|movies|half[- ]?maps?)\b"
    r"|\b(?:particles?|particle\s+(?:stack|set|data|dataset)|dataset|data\s*set|micrographs|movies)\s+"
    r"(?:(?:are|were|is|was)\s+)?(?:not|never)\s+(?:shared|in\s+common)\b"
    r"|\b(?:not|never|no|without)\s+(?:a\s+|the\s+)?subset\s+of\s+particles\b)",
    re.IGNORECASE,
)
_RE_DIRECT_NEGATED_DERIVED = re.compile(
    r"(?:\b(?:not|never|neither|nor)\s+(?:derived|reconstructed|re[- ]?refined)\s+(?:from|of)"
    r"(?:\s+(?:the\s+)?(?:same|shared|common|identical)\s+(?:cryo[- ]?em\s+)?"
    r"(?:particles?|particle\s+(?:stack|set|data|dataset|subset)|dataset|data\s*set|micrographs|movies|half[- ]?maps?|map|reconstruction))?\b"
    r"|\b(?:independent\s+of|unrelated\s+to|separate\s+from|different\s+from)\s+(?:the\s+)?"
    r"(?:emd[- ]?\d+|(?:same|shared|linked|parent|this|that)\s+(?:cryo[- ]?em\s+)?"
    r"(?:particles?|particle\s+(?:stack|set|data|dataset)|dataset|data\s*set|micrographs|movies|map|reconstruction))\b)",
    re.IGNORECASE,
)
_RE_INDEPENDENT_SOURCE_PHRASE = re.compile(
    r"(?:\b(?:unrelated|independent|different|distinct|separate)\s+(?:cryo[- ]?em\s+)?"
    r"(?:dataset|data\s*set|particles?|particle\s+(?:stack|set|data|dataset)|micrographs|movies|sample|experiment)\b"
    r"|\bunrelated\s+(?:map|reconstruction|volume|emdb)\b)",
    re.IGNORECASE,
)
_RE_SHARED_DIRECT_OBJECT = re.compile(
    r"(?:\b(?:same|shared|common|identical)\s+(?:cryo[- ]?em\s+)?(?:particles?|particle\s+(?:stack|set|data|dataset|subset)|"
    r"dataset|data\s*set|micrographs|movies|half[- ]?maps?)\b"
    r"|\b(?:particles?|particle\s+(?:stack|set|data|dataset)|dataset|data\s*set|micrographs|movies)\s+"
    r"(?:(?:are|were|is|was)\s+)?(?:shared|in\s+common)\s+with\b"
    r"|\b(?:parent\s+(?:map|reconstruction|volume|emdb)|subset\s+of\s+particles|half[- ]?map\s+source)\b)",
    re.IGNORECASE,
)
_RE_DERIVED_OR_REREFINED_VERB = re.compile(
    r"\b(?:derived\s+from|reconstruct(?:ed|ion)\s+from|re[- ]?refin(?:ed|ement)\s+(?:of|from))\b",
    re.IGNORECASE,
)
_RE_POSITIVE_LINKED_TARGET_REF = re.compile(
    r"\b(?:(?:the\s+)?(?:same|shared|linked|parent|this|that)\s+(?:cryo[- ]?em\s+)?"
    r"(?:particles?|particle\s+(?:stack|set|data|dataset)|dataset|data\s*set|map|reconstruction|volume|emdb|micrographs|movies)|"
    r"(?:derived|reconstructed|re[- ]?refined)\s+from\s+(?:it|this|that)\b)",
    re.IGNORECASE,
)
_RE_AMBIGUOUS_LINEAGE_CUE = re.compile(
    r"\b(?:particles?|particle\s+(?:stack|set|data|dataset)|re[- ]?refin(?:ed|ement)|"
    r"reconstruct(?:ed|ion)\s+from|derived\s+from|parent\s+(?:map|reconstruction|volume)|"
    r"half[- ]?maps?|micrographs|movies|dataset|data\s*set)\b",
    re.IGNORECASE,
)
_RE_EMDB_MENTION = re.compile(r"\bEMD[- ]?([0-9]+)\b", re.IGNORECASE | re.ASCII)
_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})

POLYPEPTIDE_D_GRAPH_ROLE_DISCLOSURE = (
    "Only polypeptide(L) sequences enter MMseqs2 sequence-alignment homology edges, identical-sequence S edges, "
    "and verified obs_spr entity-replacement edges. Verified background polypeptide(D) entities are accounted in "
    "rcsb_entry_info.polymer_entity_count_protein (declared == n_L + n_D), undergo full string/length/token/nonstd "
    "integrity validation, retain canonical SHA-256 digests, are strictly excluded from Track-1 and historical-80/aliases, "
    "and contribute ONLY verified non-empty external RCSB cluster30/UniProt/Pfam links."
)

GRAPHQL_ENTRY_QUERY = """
query ($ids: [String!]!) {
  entries(entry_ids: $ids) {
    rcsb_id
    rcsb_accession_info {
      initial_release_date
    }
    rcsb_entry_container_identifiers {
      emdb_ids
    }
    pdbx_database_PDB_obs_spr {
      id
      pdb_id
      replace_pdb_id
    }
    rcsb_primary_citation {
      pdbx_database_id_PubMed
      pdbx_database_id_DOI
      title
    }
    struct {
      title
    }
    struct_keywords {
      pdbx_keywords
      text
    }
    rcsb_entry_info {
      polymer_entity_count
      polymer_entity_count_protein
      polymer_entity_count_RNA
      polymer_entity_count_DNA
      resolution_combined
    }
    polymer_entities {
      rcsb_polymer_entity_container_identifiers {
        entity_id
        asym_ids
        uniprot_ids
      }
      rcsb_polymer_entity {
        pdbx_description
      }
      entity_poly {
        type
        pdbx_seq_one_letter_code_can
        pdbx_seq_one_letter_code
        rcsb_sample_sequence_length
        rcsb_non_std_monomer_count
      }
      rcsb_entity_source_organism {
        ncbi_taxonomy_id
        scientific_name
      }
      rcsb_cluster_membership {
        cluster_id
        identity
      }
      rcsb_polymer_entity_annotation {
        type
        annotation_id
      }
    }
    assemblies {
      rcsb_assembly_container_identifiers {
        assembly_id
      }
      rcsb_assembly_info {
        polymer_entity_count
        polymer_entity_count_protein
        polymer_entity_count_RNA
        polymer_entity_count_DNA
        polymer_entity_instance_count
        polymer_entity_instance_count_protein
        polymer_entity_instance_count_RNA
        polymer_entity_instance_count_DNA
        nonpolymer_entity_instance_count
        polymer_monomer_count
      }
      polymer_entity_instances {
        rcsb_polymer_entity_instance_container_identifiers {
          entity_id
          asym_id
        }
      }
      nonpolymer_entity_instances {
        rcsb_nonpolymer_entity_instance_container_identifiers {
          entity_id
          asym_id
          comp_id
        }
      }
    }
  }
}
"""


class Gate1Card7BError(RuntimeError):
    pass


class ClashProxyError(Gate1Card7BError):
    """Fatal Clash/proxy error — NEVER swallowed even on comparator branches!"""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_verify_readback(path: Path, payload: bytes, mode: int = 0o444) -> str:
    """Exclusive O_CREAT|O_EXCL full-loop write + fsync + full readback SHA-256 verification."""
    if path.exists():
        raise Gate1Card7BError(f"ERR_REFUSING_OVERWRITE:{path}")
    want_sha = sha256_bytes(payload)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        mv = memoryview(payload)
        written = 0
        while written < len(payload):
            n = os.write(fd, mv[written:])
            if n <= 0:
                raise Gate1Card7BError(f"ERR_SHORT_WRITE:{path}")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    readback = path.read_bytes()
    got_sha = sha256_bytes(readback)
    if readback != payload or got_sha != want_sha:
        raise Gate1Card7BError(f"ERR_READBACK_SHA_MISMATCH:{got_sha}!={want_sha}")
    return got_sha


def is_clean_nonws_id(val: Any) -> bool:
    return isinstance(val, str) and bool(val) and (val == val.strip()) and (not any(ch.isspace() for ch in val))


def strict_nonneg_int(val: Any, label: str) -> int:
    if type(val) is not int or val < 0:
        raise Gate1Card7BError(f"ERR_INVALID_NONNEG_INT:{label}={val!r}")
    return int(val)


def strict_pos_int(val: Any, label: str) -> int:
    if type(val) is not int or val <= 0:
        raise Gate1Card7BError(f"ERR_INVALID_POS_INT:{label}={val!r}")
    return int(val)


def strict_any_int(val: Any, label: str) -> int:
    if type(val) is not int:
        raise Gate1Card7BError(f"ERR_INVALID_INT:{label}={val!r}")
    return int(val)


def parse_strict_iso_day(val: Any) -> Optional[date]:
    if type(val) is not str:
        return None
    s = val.strip()
    if len(s) < 10 or not re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}($|T)", s):
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def parse_exact_positive_fraction(val: Any) -> Optional[Fraction]:
    """Exact Decimal/int -> Fraction parser with ZERO float64 rounding loss!"""
    if isinstance(val, dict):
        val = val.get("valueOf_")
    if val is None or isinstance(val, bool):
        return None
    try:
        if type(val) is int:
            fr = Fraction(val, 1)
        elif isinstance(val, Decimal):
            if not val.is_finite() or (val != 0 and abs(val.adjusted()) > 300):
                return None
            fr = Fraction(val)
        elif type(val) is float:
            if not math.isfinite(val):
                return None
            fr = Fraction(Decimal(str(val)))
        elif type(val) is str:
            s = val.strip()
            if not s or s != val or not s.isascii():
                return None
            d = Decimal(s)
            if not d.is_finite() or (d != 0 and abs(d.adjusted()) > 300):
                return None
            fr = Fraction(d)
        else:
            return None
    except (InvalidOperation, ValueError, ZeroDivisionError, OverflowError):
        return None
    return fr if fr > 0 else None


def parse_emdb_numeric_id(emdb_id: str) -> Optional[int]:
    if type(emdb_id) is not str or not emdb_id.isascii():
        return None
    m = re.fullmatch(r"EMD-([0-9]+)", emdb_id.strip(), re.IGNORECASE | re.ASCII)
    return int(m.group(1)) if m else None


def _reject_dup_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise Gate1Card7BError(f"ERR_JSON_DUPLICATE_KEY:{k!r}")
        out[k] = v
    return out


def _reject_nonfinite_json(tok: str) -> Any:
    raise Gate1Card7BError(f"ERR_JSON_NONFINITE_CONSTANT:{tok!r}")


def _assert_all_numbers_finite_recursive(obj: Any, depth: int = 0) -> None:
    if depth > 256:
        raise Gate1Card7BError("ERR_JSON_MAX_DEPTH_EXCEEDED")
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise Gate1Card7BError(f"ERR_JSON_NONFINITE_DECIMAL:{obj!r}")
        if obj != 0 and abs(obj.adjusted()) > 300:
            raise Gate1Card7BError(f"ERR_JSON_DECIMAL_EXPONENT_OUT_OF_RANGE:{obj!r}")
        try:
            fval = float(obj)
        except OverflowError as exc:
            raise Gate1Card7BError(f"ERR_JSON_FLOAT_OVERFLOW:{obj!r}") from exc
        if not math.isfinite(fval):
            raise Gate1Card7BError(f"ERR_JSON_FLOAT_OVERFLOW:{obj!r}")
    elif type(obj) is float:
        if not math.isfinite(obj):
            raise Gate1Card7BError(f"ERR_JSON_NONFINITE_FLOAT:{obj!r}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_all_numbers_finite_recursive(v, depth + 1)
    elif isinstance(obj, list):
        for x in obj:
            _assert_all_numbers_finite_recursive(x, depth + 1)


def parse_strict_json_bytes(raw: bytes, label: str = "json") -> Any:
    """Strict UTF-8, duplicate-key rejection, exact Decimal float parsing, recursive finite check (catches 1e999!)."""
    try:
        txt = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise Gate1Card7BError(f"ERR_INVALID_UTF8:{label}:{exc}") from exc
    try:
        parsed = json.loads(
            txt,
            object_pairs_hook=_reject_dup_json_keys,
            parse_constant=_reject_nonfinite_json,
            parse_float=Decimal,
        )
    except Gate1Card7BError:
        raise
    except Exception as exc:
        raise Gate1Card7BError(f"ERR_INVALID_JSON:{label}:{exc}") from exc
    _assert_all_numbers_finite_recursive(parsed)
    return parsed


def verify_unprivileged_worker_env(*, require_nobody: bool = True) -> Dict[str, Any]:
    uid, gid = os.getuid(), os.getgid()
    euid, egid = os.geteuid(), os.getegid()
    groups = sorted(os.getgroups())
    if require_nobody:
        if (uid, gid, euid, egid) != (65534, 65534, 65534, 65534):
            raise Gate1Card7BError(f"ERR_MUST_RUN_AS_NOBODY_65534: uid={uid} gid={gid} euid={euid} egid={egid}")
        if groups != []:
            raise Gate1Card7BError(f"ERR_SUPPLEMENTARY_GROUPS_MUST_BE_EMPTY: groups={groups}")
        if not sys.flags.isolated:
            raise Gate1Card7BError("ERR_PYTHON_ISOLATED_FLAG_I_REQUIRED")
        if not sys.flags.dont_write_bytecode:
            raise Gate1Card7BError("ERR_PYTHON_DONT_WRITE_BYTECODE_FLAG_B_REQUIRED")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise Gate1Card7BError(f"ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY: got={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    thread_env = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    }
    if require_nobody and any(v != "1" for v in thread_env.values()):
        raise Gate1Card7BError(f"ERR_SINGLE_THREAD_ENV_REQUIRED: {thread_env}")
    return {
        "uid": uid,
        "gid": gid,
        "euid": euid,
        "egid": egid,
        "groups": groups,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sys_flags_isolated": bool(sys.flags.isolated),
        "sys_flags_dont_write_bytecode": bool(sys.flags.dont_write_bytecode),
        "thread_env": thread_env,
        "python_executable": sys.executable,
    }


def install_offline_network_block() -> None:
    def _blocked(*args: Any, **kwargs: Any) -> Any:
        raise Gate1Card7BError("OFFLINE_NETWORK_BLOCKED: outbound network call forbidden in offline unit test")

    socket.create_connection = _blocked  # type: ignore[assignment]
    urllib.request.urlopen = _blocked  # type: ignore[assignment]
    urllib.request.OpenerDirector.open = _blocked  # type: ignore[method-assign]


def assert_metadata_only_url(url: str) -> None:
    if type(url) is not str or not _ALLOWED_METADATA_URL_RE.fullmatch(url):
        raise Gate1Card7BError(f"ERR_FORBIDDEN_URL_NOT_METADATA_ALLOWLIST: {url!r}")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise Gate1Card7BError(f"ERR_HTTP_REDIRECT_FORBIDDEN: code={code} newurl={newurl!r}")


def verify_clash_proxy_env_strict(env: Optional[Dict[str, str]] = None, *, probe_tcp: bool = True) -> Dict[str, str]:
    e = dict(os.environ if env is None else env)
    by_lower: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for k, v in e.items():
        kl = k.lower()
        if kl in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
            by_lower[kl].append((k, v))

    snap: Dict[str, str] = {}
    for req_l in ("http_proxy", "https_proxy"):
        items = by_lower.get(req_l, [])
        if not items:
            raise ClashProxyError(f"ERR_PROXY_MISSING: {req_l} must be {EXPECTED_HTTP_PROXY}")
        for k, v in items:
            if v.strip() != EXPECTED_HTTP_PROXY:
                raise ClashProxyError(f"ERR_PROXY_MISMATCH: {k}={v!r} expected {EXPECTED_HTTP_PROXY!r}")
            snap[k] = v

    for k, v in by_lower.get("all_proxy", []):
        if v.strip() != EXPECTED_SOCKS_PROXY:
            raise ClashProxyError(f"ERR_SOCKS_PROXY_MISMATCH: {k}={v!r} expected {EXPECTED_SOCKS_PROXY!r}")
        snap[k] = v

    no_items = by_lower.get("no_proxy", [])
    if not no_items:
        raise ClashProxyError("ERR_NO_PROXY_MISSING: must be localhost,127.0.0.1,::1")
    for k, v in no_items:
        toks = [t.strip() for t in v.split(",") if t.strip()]
        if not toks or not set(toks).issubset(ALLOWED_NO_PROXY_TOKENS):
            raise ClashProxyError(f"ERR_NO_PROXY_EXPANDED: {k}={v!r} allowed={sorted(ALLOWED_NO_PROXY_TOKENS)}")
        snap[k] = v

    for req_exact in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "no_proxy", "NO_PROXY"):
        if req_exact not in e:
            raise ClashProxyError(f"ERR_PROXY_CASE_VARIANT_MISSING: {req_exact}")

    if probe_tcp:
        try:
            with socket.create_connection(("127.0.0.1", 7890), timeout=3.0):
                pass
        except OSError as exc:
            raise ClashProxyError(f"ERR_CLASH_PROXY_UNREACHABLE_127_0_0_1_7890: {exc}") from exc
    return snap


def read_bounded_json_response(resp: Any, *, max_bytes: int = MAX_HTTP_RESPONSE_BYTES) -> Any:
    """§347.3 B: Requires HTTP 200 AND explicit `Content-Type: application/json` (parameters allowed; missing rejected!)."""
    status = getattr(resp, "status", 200)
    if status != 200:
        raise Gate1Card7BError(f"ERR_HTTP_STATUS_NOT_200:{status}")
    hdrs = getattr(resp, "headers", None)
    raw_ct = hdrs.get("Content-Type") if hdrs is not None else None
    if type(raw_ct) is not str or not raw_ct.strip():
        raise Gate1Card7BError(f"ERR_MISSING_CONTENT_TYPE:{raw_ct!r}")
    ctype = raw_ct.split(";", 1)[0].strip().lower()
    if ctype != "application/json":
        raise Gate1Card7BError(f"ERR_UNEXPECTED_CONTENT_TYPE:{ctype!r}")
    chunks: List[bytes] = []
    total = 0
    while True:
        buf = resp.read(65536)
        if not buf:
            break
        total += len(buf)
        if total > max_bytes:
            raise Gate1Card7BError(f"ERR_HTTP_RESPONSE_TOO_LARGE: >{max_bytes} bytes")
        chunks.append(buf)
    raw = b"".join(chunks)
    if not raw:
        raise Gate1Card7BError("ERR_HTTP_EMPTY_BODY")
    return parse_strict_json_bytes(raw, label="http_response")


def _is_retryable_timeout_exception(exc: BaseException) -> bool:
    """
    §347.3 B: Strict whitelist for direct/wrapped timeouts ONLY!
    Explicitly returns False for SSL/TLS errors (direct or wrapped in URLError),
    connection refused, DNS errors, and all other non-timeout OSError/URLError exceptions.
    """
    seen: Set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError):
            return False
        if isinstance(cur, (TimeoutError, socket.timeout)):
            return True
        if isinstance(cur, urllib.error.URLError):
            reason = getattr(cur, "reason", None)
            if isinstance(reason, BaseException):
                cur = reason
                continue
            if isinstance(reason, str) and "timed out" in reason.lower():
                return True
            return False
        cur = cur.__cause__ or cur.__context__
    return False


def build_clash_http_transport(
    *,
    opener: Any = None,
    proxy_check_fn: Optional[Callable[..., Dict[str, str]]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> Callable[[str, Optional[Dict[str, Any]]], Any]:
    """
    HTTP/HTTPS metadata-only transport strictly pinned to Clash `http://127.0.0.1:7890` + TLS + no-redirect.
    Strict §347.3 B single-whitelist retry policy:
      - Whole-run policy: strictly ONE live Gate 1 invocation (O_CREAT|O_EXCL output; ZERO automatic whole-run rerun).
      - Per-request transient HTTP retry whitelist: ONLY HTTP {429, 500, 502, 503, 504} AND direct/wrapped timeouts,
        max 3 attempts (1 initial + up to 2 retries).
      - Mandatory Clash proxy check (`proxy_check(probe_tcp=True)`) at init AND immediately BEFORE EVERY actual retry
        (for BOTH 429/5xx AND timeouts!). If Clash is down, immediately raises ClashProxyError (never swallowed!).
      - ZERO retries on SSL/TLS errors, non-timeout URLError/OSError, 4xx (except 429), ClashProxyError, redirects,
        missing/wrong Content-Type, or bad JSON. All retries logged in `_transport.audit` AND emitted on failure!
    """
    proxy_check = verify_clash_proxy_env_strict if proxy_check_fn is None else proxy_check_fn
    do_sleep = time.sleep if sleep_fn is None else sleep_fn

    proxy_check(probe_tcp=True)
    if opener is None:
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = True
        ssl_ctx.verify_mode = ssl.CERT_REQUIRED
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": EXPECTED_HTTP_PROXY, "https": EXPECTED_HTTP_PROXY}),
            urllib.request.HTTPSHandler(context=ssl_ctx),
            _NoRedirectHandler(),
        )
    audit: Dict[str, Any] = {
        "whole_run_rerun_policy": "SINGLE_RUN_ZERO_AUTO_RERUN",
        "per_request_transient_retry_policy": "WHITELIST_ONLY_HTTP_429_500_502_503_504_AND_DIRECT_OR_WRAPPED_TIMEOUT_MAX_3_ATTEMPTS_WITH_CLASH_RECHECK_BEFORE_EVERY_RETRY",
        "n_requests": 0,
        "n_attempts_total": 0,
        "n_transient_retries": 0,
        "n_proxy_checks_before_retry": 0,
        "retried_events": [],
    }

    def _transport(url: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        assert_metadata_only_url(url)
        audit["n_requests"] += 1
        data = None
        headers = {"Accept": "application/json", "User-Agent": "RFMcoFold-Card7B-Gate1/7.0"}
        method = "GET"
        if payload is not None:
            data = json.dumps(payload, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
            method = "POST"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        last_err: Optional[Exception] = None
        for attempt in range(3):
            audit["n_attempts_total"] += 1
            try:
                with opener.open(req, timeout=60) as resp:
                    final_url = str(resp.geturl())
                    if final_url != url:
                        raise Gate1Card7BError(f"ERR_FINAL_URL_MISMATCH:{final_url!r}!={url!r}")
                    return read_bounded_json_response(resp)
            except (ClashProxyError, Gate1Card7BError):
                raise
            except urllib.error.HTTPError as exc:
                last_err = exc
                if attempt < 2 and exc.code in _RETRYABLE_HTTP_CODES:
                    audit["n_proxy_checks_before_retry"] += 1
                    proxy_check(probe_tcp=True)
                    audit["n_transient_retries"] += 1
                    audit["retried_events"].append({"url": url, "attempt": attempt + 1, "kind": "http_status", "code": exc.code})
                    do_sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as exc:
                last_err = exc
                if attempt < 2 and _is_retryable_timeout_exception(exc):
                    audit["n_proxy_checks_before_retry"] += 1
                    proxy_check(probe_tcp=True)
                    audit["n_transient_retries"] += 1
                    audit["retried_events"].append({"url": url, "attempt": attempt + 1, "kind": "timeout", "err": type(exc).__name__})
                    do_sleep(1.5 * (attempt + 1))
                    continue
                # Non-retryable error (SSL/TLS, non-timeout URLError/OSError) or final timeout:
                # Re-verify Clash so a dead proxy NEVER masquerades as a generic error!
                proxy_check(probe_tcp=True)
                break
        raise Gate1Card7BError(
            f"ERR_CLASH_HTTP_FAILED:{url}:{type(last_err).__name__}:{last_err}|"
            f"transport_audit={json.dumps(audit, sort_keys=True)}"
        )

    _transport.audit = audit  # type: ignore[attr-defined]
    return _transport


# ---------------------------------------------------------------------------
# Taxonomy & Exact v7 Historical-80 Ledger (§343.3 #2)
# ---------------------------------------------------------------------------

def load_ncbi_nodes_dmp(
    nodes_path: Path = PINNED_NODES_DMP,
    expected_sha: Optional[str] = PINNED_NODES_DMP_SHA256,
) -> Dict[int, int]:
    if not nodes_path.is_file():
        raise Gate1Card7BError(f"ERR_MISSING_NODES_DMP: {nodes_path}")
    if expected_sha is not None and sha256_file(nodes_path) != expected_sha.lower():
        raise Gate1Card7BError("ERR_NODES_DMP_SHA256_MISMATCH")
    parents: Dict[int, int] = {}
    with nodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split("\t|\t")
            if len(parts) >= 2:
                parents[int(parts[0].strip())] = int(parts[1].strip())
    return parents


def is_viral_taxid(tid: int, parents: Dict[int, int]) -> bool:
    cur = tid
    seen: Set[int] = set()
    while cur not in seen:
        if cur == 10239:
            return True
        seen.add(cur)
        nxt = parents.get(cur)
        if nxt is None or nxt == cur:
            break
        cur = nxt
    return False


def load_pinned_historical_80_ledger(
    exp56_path: Path = PINNED_EXP56_JSON,
    card5_path: Path = PINNED_CARD5_G1_JSON,
    card6_path: Path = PINNED_CARD6_2A_JSON,
    *,
    verify_pinned_sha: bool = True,
) -> Dict[str, Any]:
    """Restored verbatim from v7 L443–495 (reads real enriched_entries / enrolled_ids)."""
    if verify_pinned_sha:
        for p, sha in [
            (exp56_path, PINNED_EXP56_SHA256),
            (card5_path, PINNED_CARD5_G1_SHA256),
            (card6_path, PINNED_CARD6_2A_SHA256),
        ]:
            if not p.is_file() or sha256_file(p) != sha.lower():
                raise Gate1Card7BError(f"ERR_HISTORICAL_LEDGER_SHA_MISMATCH: {p}")

    e56_d = json.loads(exp56_path.read_text(encoding="utf-8"))
    c5_d = json.loads(card5_path.read_text(encoding="utf-8"))
    c6_d = json.loads(card6_path.read_text(encoding="utf-8"))

    s56: Set[str] = set()
    aliases_by_canon: Dict[str, Set[str]] = defaultdict(set)
    for r in e56_d["enriched_entries"]:
        cid = str(r["canonical_pdb_id"]).upper()
        s56.add(cid)
        for edge in (r.get("obs_spr_alias_edges") or []):
            if isinstance(edge, (list, tuple)):
                for x in edge:
                    if is_clean_nonws_id(x) and x.upper() != cid:
                        aliases_by_canon[cid].add(x.upper())
            elif isinstance(edge, dict):
                for k in ("obsolete_id", "superseding_id", "from_id", "to_id", "pdb_id", "replace_pdb_id"):
                    v = edge.get(k)
                    if is_clean_nonws_id(v) and str(v).upper() != cid:
                        aliases_by_canon[cid].add(str(v).upper())
            elif is_clean_nonws_id(edge) and str(edge).upper() != cid:
                aliases_by_canon[cid].add(str(edge).upper())

    s5 = {str(x).upper() for x in c5_d["track2_ledger56_desc"]["enrolled_ids"]}
    s6 = {str(x).upper() for x in c6_d["full_frame_cluster_and_quota"]["enrolled_ids"]}
    if len(s56) != 56 or len(s5) != 12 or len(s6) != 12:
        raise Gate1Card7BError(f"ERR_HISTORICAL_LEDGER_COUNTS_INVALID: {len(s56)}/{len(s5)}/{len(s6)}")
    canonical_80 = s56 | s5 | s6
    if len(canonical_80) != 80:
        raise Gate1Card7BError(f"ERR_HISTORICAL_LEDGER_UNION_NOT_80: {len(canonical_80)}")

    return {
        "exposed56": sorted(s56),
        "card5_12": sorted(s5),
        "card6_12": sorted(s6),
        "historical_80_canonical": sorted(canonical_80),
        "frozen_aliases_by_canonical": {k: sorted(v - {k}) for k, v in sorted(aliases_by_canon.items()) if v - {k}},
    }


# ---------------------------------------------------------------------------
# RCSB Search & Reconciled GraphQL Retrieval
# ---------------------------------------------------------------------------

def fetch_exhaustive_rcsb_rnp_ids(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    *,
    snapshot_date: date,
    rows_per_page: int = 500,
) -> Tuple[List[str], Dict[str, Any]]:
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    if rows_per_page <= 0:
        raise Gate1Card7BError("ERR_INVALID_ROWS_PER_PAGE")
    start_iso = f"{CARD7B_WINDOW_START_DATE.isoformat()}T00:00:00Z"
    end_iso = f"{snapshot_date.isoformat()}T23:59:59Z"

    all_ids: List[str] = []
    seen_ids: Set[str] = set()
    start = 0
    total_count: Optional[int] = None
    pages = 0
    page_lengths: List[int] = []

    while True:
        payload = {
            "query": {
                "type": "group",
                "logical_operator": "and",
                "nodes": [
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "ELECTRON MICROSCOPY"}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater", "value": 0}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_RNA", "operator": "greater", "value": 0}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": start_iso}},
                    {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less_or_equal", "value": end_iso}},
                ],
            },
            "request_options": {
                "paginate": {"start": start, "rows": rows_per_page},
                "sort": [{"sort_by": "rcsb_id", "direction": "asc"}],
            },
            "return_type": "entry",
        }
        resp = transport(url, payload)
        if not isinstance(resp, dict):
            raise Gate1Card7BError(f"ERR_RCSB_SEARCH_NON_DICT: {type(resp).__name__}")
        tc = resp.get("total_count")
        if type(tc) is not int or tc < 0:
            raise Gate1Card7BError(f"ERR_RCSB_SEARCH_BAD_TOTAL_COUNT: {tc!r}")
        if total_count is None:
            total_count = tc
        elif tc != total_count:
            raise Gate1Card7BError(f"ERR_RCSB_SEARCH_TOTAL_COUNT_DRIFT: {total_count} -> {tc}")

        rset = resp.get("result_set")
        if rset is None:
            rset = []
        if not isinstance(rset, list):
            raise Gate1Card7BError("ERR_RCSB_SEARCH_BAD_RESULT_SET")
        pages += 1
        page_lengths.append(len(rset))
        if len(rset) == 0:
            if len(all_ids) < total_count:
                raise Gate1Card7BError(f"ERR_RCSB_SEARCH_TRUNCATED: got {len(all_ids)} < total_count={total_count}")
            break
        for row in rset:
            if not isinstance(row, dict) or not is_clean_nonws_id(row.get("identifier")):
                raise Gate1Card7BError(f"ERR_RCSB_SEARCH_BAD_ROW: {row!r}")
            pid = str(row["identifier"]).upper()
            if pid in seen_ids:
                raise Gate1Card7BError(f"ERR_RCSB_SEARCH_DUPLICATE_ID: {pid}")
            seen_ids.add(pid)
            all_ids.append(pid)
        start += len(rset)
        if len(all_ids) >= total_count:
            break

    if total_count is None or len(all_ids) != total_count:
        raise Gate1Card7BError(f"ERR_RCSB_SEARCH_COUNT_MISMATCH: got {len(all_ids)} vs declared {total_count}")
    return sorted(all_ids), {
        "total_count": total_count,
        "pages_fetched": pages,
        "rows_per_page": rows_per_page,
        "page_lengths": page_lengths,
        "window_start": start_iso,
        "window_end": end_iso,
    }


def fetch_reconciled_graphql_entries(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    pdb_ids: Sequence[str],
    *,
    batch_size: int = 80,
) -> Dict[str, Dict[str, Any]]:
    url = "https://data.rcsb.org/graphql"
    want = sorted({str(x).upper() for x in pdb_ids})
    out: Dict[str, Dict[str, Any]] = {}
    for i in range(0, len(want), batch_size):
        chunk = want[i : i + batch_size]
        resp = transport(url, {"query": GRAPHQL_ENTRY_QUERY, "variables": {"ids": chunk}})
        if not isinstance(resp, dict):
            raise Gate1Card7BError("ERR_GRAPHQL_NON_DICT")
        if resp.get("errors"):
            raise Gate1Card7BError(f"ERR_GRAPHQL_ERRORS: {resp['errors']!r}")
        entries = (resp.get("data") or {}).get("entries")
        if not isinstance(entries, list):
            raise Gate1Card7BError("ERR_GRAPHQL_MISSING_ENTRIES")
        for ent in entries:
            if not isinstance(ent, dict) or not is_clean_nonws_id(ent.get("rcsb_id")):
                raise Gate1Card7BError(f"ERR_GRAPHQL_NULL_OR_MALFORMED_ENTRY: {ent!r}")
            pid = str(ent["rcsb_id"]).upper()
            if pid in out:
                raise Gate1Card7BError(f"ERR_GRAPHQL_DUPLICATE_ENTRY: {pid}")
            out[pid] = ent

    missing = sorted(set(want) - set(out.keys()))
    extra = sorted(set(out.keys()) - set(want))
    if missing or extra:
        raise Gate1Card7BError(f"ERR_GRAPHQL_RECONCILE_MISMATCH: missing={missing[:10]} extra={extra[:10]}")
    return out


# ---------------------------------------------------------------------------
# Strict Typed Normalization, Polypeptide Integrity (exact v7 L710), & Entry Parsing
# ---------------------------------------------------------------------------

def compute_exact_ba1_mw_kda_fraction(prot_seq: str, rna_seq: str) -> Fraction:
    mw_prot_da = sum(Fraction(_PROT_RES_MASS_DA[c]) for c in prot_seq) + Fraction("18.015")
    mw_rna_da = sum(Fraction(_RNA_RES_MASS_DA[c]) for c in rna_seq) + Fraction("18.015")
    return (mw_prot_da + mw_rna_da) / Fraction(1000, 1)


def _tokenize_raw_poly_strict(clean_raw: str) -> Optional[List[str]]:
    if not clean_raw:
        return None
    toks: List[str] = []
    pos = 0
    n = len(clean_raw)
    while pos < n:
        m = _RE_RAW_POLY_TOKEN.match(clean_raw, pos)
        if m is None:
            return None
        if m.group(2) is not None:
            ch = m.group(2)
            if ch not in _LEGAL_PROT_AA:
                return None
            toks.append(ch)
        else:
            toks.append(m.group(0))
        pos = m.end()
    return toks


def _validate_polypeptide_entity_strict(
    *,
    eid: str,
    prefix: str,
    seq_can: Any,
    seq_raw: Any,
    seq_len_field: Any,
    nonstd_cnt: Any,
) -> Tuple[Optional[str], Optional[str], int, List[str]]:
    """Aligned 100% verbatim with v7 L660–718 (including non-20 single-char nonstd rule at L710!)."""
    issues: List[str] = []
    if type(seq_can) is not str or type(seq_raw) is not str:
        issues.append(f"{prefix}_{eid}_SEQ_NOT_STR")
        return None, None, -1, issues
    if not seq_can.isascii() or not seq_raw.isascii():
        issues.append(f"{prefix}_{eid}_SEQ_NON_ASCII")
        return None, None, -1, issues
    clean_can = re.sub(r"\s+", "", seq_can).upper()
    clean_raw = re.sub(r"\s+", "", seq_raw).upper()
    if not clean_can or not clean_raw or type(seq_len_field) is not int or seq_len_field <= 0:
        issues.append(f"{prefix}_{eid}_MISSING_SEQ_OR_LEN")
        return None, None, -1, issues
    if len(clean_can) != int(seq_len_field):
        issues.append(f"{prefix}_{eid}_LEN_CONTRADICTION:{len(clean_can)}!={seq_len_field}")
        return None, None, -1, issues
    bad_can = sorted({ch for ch in clean_can if ch not in _LEGAL_PROT_AA})
    if bad_can:
        issues.append(f"{prefix}_{eid}_ILLEGAL_CAN_AA:{bad_can}")
        return None, None, -1, issues
    if type(nonstd_cnt) is not int or nonstd_cnt < 0 or nonstd_cnt > len(clean_can):
        issues.append(f"{prefix}_{eid}_INVALID_NONSTD_COUNT:{nonstd_cnt!r}_LEN_{len(clean_can)}")
        return None, None, -1, issues
    nonstd_int = int(nonstd_cnt)
    raw_toks = _tokenize_raw_poly_strict(clean_raw)
    if raw_toks is None:
        issues.append(f"{prefix}_{eid}_MALFORMED_RAW_TOKENS")
        return None, None, nonstd_int, issues
    if len(raw_toks) != len(clean_can):
        issues.append(f"{prefix}_{eid}_RAW_TOKEN_LEN_MISMATCH:{len(raw_toks)}!={len(clean_can)}")
        return None, None, nonstd_int, issues
    if nonstd_int == 0:
        if clean_raw != clean_can:
            issues.append(f"{prefix}_{eid}_UNMODIFIED_RAW_VS_CAN_MISMATCH")
            return None, None, nonstd_int, issues
    else:
        # Exact v7 L710 rule: parenthesized CCD token OR single non-20 letter (e.g. X/U/O/B/Z/J)!
        n_nonstd_toks = sum(1 for tk in raw_toks if len(tk) > 1 or tk not in CANONICAL_AA_20)
        if n_nonstd_toks == 0:
            issues.append(f"{prefix}_{eid}_MODIFIED_NO_NONSTD_TOKENS")
            return None, None, nonstd_int, issues
        for tk, c_ch in zip(raw_toks, clean_can):
            if len(tk) == 1 and tk in CANONICAL_AA_20 and tk != c_ch:
                issues.append(f"{prefix}_{eid}_MODIFIED_RAW_STD_POS_MISMATCH")
                return None, None, nonstd_int, issues
    return clean_can, clean_raw, nonstd_int, issues


def normalize_typed_cluster30(raw_list: Any, eid: str) -> Tuple[List[int], List[Any], List[str]]:
    """Strict typed check: rejects non-int identity (e.g. string '30') and non-positive/bool cluster_id!"""
    issues: List[str] = []
    raw_seen: List[Any] = []
    if raw_list is None:
        return [], [], issues
    if not isinstance(raw_list, list):
        return [], [], [f"ENTITY_{eid}_MALFORMED_CLUSTER_LIST"]
    out: Set[int] = set()
    for cm in raw_list:
        if not isinstance(cm, dict):
            issues.append(f"ENTITY_{eid}_MALFORMED_CLUSTER_ITEM")
            continue
        ident = cm.get("identity")
        if type(ident) is not int or ident <= 0 or ident > 100:
            issues.append(f"ENTITY_{eid}_INVALID_CLUSTER_IDENTITY_TYPE:{ident!r}")
            continue
        if ident == 30:
            cid = cm.get("cluster_id")
            raw_seen.append(cid)
            if type(cid) is not int or cid <= 0:
                issues.append(f"ENTITY_{eid}_INVALID_CLUSTER30_ID:{cid!r}")
            else:
                out.add(int(cid))
    return sorted(out), raw_seen, issues


def normalize_typed_uniprots(raw_list: Any, eid: str) -> Tuple[List[str], List[str], List[str]]:
    """Checks ASCII BEFORE .upper() (catching P12ſ45!), preserves original raw strings, rejects placeholders!"""
    issues: List[str] = []
    if raw_list is None:
        return [], [], issues
    if not isinstance(raw_list, list):
        return [], [], [f"ENTITY_{eid}_MALFORMED_UNIPROT_LIST"]
    norm_set: Set[str] = set()
    raw_list_out: List[str] = []
    for item in raw_list:
        if type(item) is not str:
            issues.append(f"ENTITY_{eid}_NONSTR_UNIPROT:{item!r}")
            continue
        raw_list_out.append(item)
        if not item.isascii():
            issues.append(f"ENTITY_{eid}_NON_ASCII_UNIPROT:{item!r}")
            continue
        s = item.strip().upper()
        if not s or s != item.upper() or any(ch.isspace() for ch in s):
            issues.append(f"ENTITY_{eid}_WS_OR_EMPTY_UNIPROT:{item!r}")
            continue
        base = re.sub(r"-[0-9]+$", "", s)
        if base in _PLACEHOLDER_EXT_IDS or (base.isdigit() and set(base) == {"0"}):
            issues.append(f"ENTITY_{eid}_PLACEHOLDER_UNIPROT:{item!r}")
            continue
        if not _RE_UNIPROT_ASCII.fullmatch(base):
            issues.append(f"ENTITY_{eid}_INVALID_UNIPROT_FORMAT:{item!r}")
            continue
        norm_set.add(base)
    return sorted(norm_set), sorted(set(raw_list_out)), issues


def normalize_typed_pfams(raw_list: Any, eid: str) -> Tuple[List[str], List[str], List[str]]:
    """Checks ASCII BEFORE .upper(), preserves original raw strings, strict ASCII ^PF[0-9]{5}$!"""
    issues: List[str] = []
    if raw_list is None:
        return [], [], issues
    if not isinstance(raw_list, list):
        return [], [], [f"ENTITY_{eid}_MALFORMED_PFAM_LIST"]
    norm_set: Set[str] = set()
    raw_list_out: List[str] = []
    for ann in raw_list:
        if not isinstance(ann, dict):
            issues.append(f"ENTITY_{eid}_MALFORMED_ANN_ITEM")
            continue
        atype_raw = ann.get("type")
        if type(atype_raw) is not str or not atype_raw.isascii():
            continue
        if atype_raw.strip().upper() != "PFAM":
            continue
        aid = ann.get("annotation_id")
        if type(aid) is not str:
            issues.append(f"ENTITY_{eid}_NONSTR_PFAM:{aid!r}")
            continue
        raw_list_out.append(aid)
        if not aid.isascii():
            issues.append(f"ENTITY_{eid}_NON_ASCII_PFAM:{aid!r}")
            continue
        s = aid.strip().upper()
        if not s or s != aid.upper() or any(ch.isspace() for ch in s):
            issues.append(f"ENTITY_{eid}_WS_OR_EMPTY_PFAM:{aid!r}")
            continue
        base = re.sub(r"\.[0-9]+$", "", s)
        if base in _PLACEHOLDER_EXT_IDS or not _RE_PFAM_ASCII.fullmatch(base):
            issues.append(f"ENTITY_{eid}_INVALID_PFAM_FORMAT:{aid!r}")
            continue
        norm_set.add(base)
    return sorted(norm_set), sorted(set(raw_list_out)), issues


def normalize_doi(raw: Any) -> Optional[str]:
    if type(raw) is not str or not raw.isascii():
        return None
    s = raw.strip()
    if not s:
        return None
    s_lo = s.lower()
    for pref in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:"):
        if s_lo.startswith(pref):
            s_lo = s_lo[len(pref):].strip()
    if not s_lo or any(ch.isspace() for ch in s_lo) or not s_lo.startswith("10.") or "/" not in s_lo:
        return None
    return s_lo


def normalize_pmid(raw: Any) -> Optional[str]:
    if type(raw) is int:
        return str(raw) if raw > 0 else None
    if type(raw) is str and raw.isascii():
        s = raw.strip()
        if _RE_POS_INT_ASCII.fullmatch(s):
            return s
    return None


def parse_and_screen_entry_metadata_7b(
    ent: Dict[str, Any],
    ncbi_parents: Dict[int, int],
    *,
    snapshot_date: date,
) -> Dict[str, Any]:
    pid = str(ent["rcsb_id"]).upper()
    acc = ent.get("rcsb_accession_info") or {}
    rel_d = parse_strict_iso_day(acc.get("initial_release_date"))
    rel_day = rel_d.isoformat() if rel_d is not None else ""
    rel_date_future = bool(rel_d is not None and rel_d > snapshot_date)
    rel_day_valid = bool(rel_d is not None and not rel_date_future and rel_d >= date(1970, 1, 1))

    obs_spr_edges: List[Dict[str, str]] = []
    raw_obs = ent.get("pdbx_database_PDB_obs_spr")
    if raw_obs is not None:
        if not isinstance(raw_obs, list):
            raise Gate1Card7BError(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}")
        for obs in raw_obs:
            if not isinstance(obs, dict):
                raise Gate1Card7BError(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}")
            otype = str(obs.get("id") or "").strip().upper()
            p_a = obs.get("pdb_id")
            p_b = obs.get("replace_pdb_id")
            if otype not in _ALLOWED_OBS_SPR_TYPES or not is_clean_nonws_id(p_a) or not is_clean_nonws_id(p_b):
                raise Gate1Card7BError(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}:{obs!r}")
            pa_u, pb_u = str(p_a).upper(), str(p_b).upper()
            if pid not in (pa_u, pb_u) or pa_u == pb_u:
                raise Gate1Card7BError(f"ERR_OBS_SPR_ENDPOINT_MISMATCH_OR_SELF:{pid}:{obs!r}")
            obs_spr_edges.append({"type": otype, "pdb_id": pa_u, "replace_pdb_id": pb_u, "source_entry": pid})

    rcsb_cit_blk = ent.get("rcsb_primary_citation") or {}
    rcsb_pmid = normalize_pmid(rcsb_cit_blk.get("pdbx_database_id_PubMed")) if isinstance(rcsb_cit_blk, dict) else None
    rcsb_doi = normalize_doi(rcsb_cit_blk.get("pdbx_database_id_DOI")) if isinstance(rcsb_cit_blk, dict) else None

    cid_blk = ent.get("rcsb_entry_container_identifiers") or {}
    raw_emdbs = cid_blk.get("emdb_ids")
    malformed_emdb_ids: List[Any] = []
    emdb_ids: List[str] = []
    if raw_emdbs is not None:
        if not isinstance(raw_emdbs, list):
            malformed_emdb_ids.append(raw_emdbs)
        else:
            for x in raw_emdbs:
                if not is_clean_nonws_id(x) or parse_emdb_numeric_id(x) is None:
                    malformed_emdb_ids.append(x)
                else:
                    emdb_ids.append(x.upper())
    emdb_ids = sorted(set(emdb_ids), key=lambda s: parse_emdb_numeric_id(s) or 0)

    title = str((ent.get("struct") or {}).get("title") or "")
    kw_blk = ent.get("struct_keywords") or {}
    kw_txt = str(kw_blk.get("pdbx_keywords") or "") + " " + str(kw_blk.get("text") or "")

    einfo = ent.get("rcsb_entry_info") or {}
    ei_p_raw = einfo.get("polymer_entity_count_protein")
    ei_p_valid = (type(ei_p_raw) is int and ei_p_raw >= 0)

    poly_ents = ent.get("polymer_entities")
    if not isinstance(poly_ents, list) or len(poly_ents) == 0:
        return {
            "pdb_id": pid, "release_date": rel_day, "release_date_obj": rel_d,
            "post_2025_07_01": False, "emdb_ids": emdb_ids, "raw_emdb_ids": raw_emdbs,
            "malformed_emdb_ids": malformed_emdb_ids, "obs_spr_edges": obs_spr_edges,
            "rcsb_citation": {"pmid": rcsb_pmid, "doi": rcsb_doi},
            "pre_vcand_status": "ELIGIBILITY_UNKNOWN_MISSING_POLYMER_ENTITIES",
            "terminal_rcsb_status": "NOT_REACHED",
            "graph_prot_complete": False, "graph_prot_issues": ["MISSING_POLYMER_ENTITIES"],
            "n_ent_prot_l": 0, "n_ent_prot_d": 0, "declared_ei_p": None,
            "prot_entities_by_eid": {}, "prot_d_entities_by_eid": {},
            "prot_seqs_by_eid": {}, "entity_to_prot_seq_sha256": {}, "rna_seqs_by_eid": {},
        }

    prot_entities_by_eid: Dict[str, Dict[str, Any]] = {}
    prot_d_entities_by_eid: Dict[str, Dict[str, Any]] = {}
    prot_seqs_by_eid: Dict[str, str] = {}
    entity_to_prot_seq_sha256: Dict[str, str] = {}
    rna_seqs_by_eid: Dict[str, str] = {}
    prot_raw_seqs_by_eid: Dict[str, str] = {}
    rna_raw_seqs_by_eid: Dict[str, str] = {}
    prot_nonstd_by_eid: Dict[str, int] = {}
    rna_nonstd_by_eid: Dict[str, int] = {}
    asym_owner_by_asym: Dict[str, str] = {}
    entity_asyms_by_eid: Dict[str, Set[str]] = {}

    n_ent_prot = 0
    n_ent_prot_d = 0
    n_ent_rna = 0
    n_ent_dna = 0
    has_forbidden_poly_type = False
    is_viral = bool(VIRAL_RE.search(title) or VIRAL_RE.search(kw_txt))
    is_antibody_fab = bool(ANTIBODY_FAB_RE.search(title) or ANTIBODY_FAB_RE.search(kw_txt))
    unknown_taxonomy = False
    seq_len_contradiction = False
    missing_seq_or_len = False
    bad_entity_asym = False
    graph_prot_issues: List[str] = []
    seen_eids: Set[str] = set()

    for pe in poly_ents:
        if not isinstance(pe, dict):
            missing_seq_or_len = True
            graph_prot_issues.append("MALFORMED_POLYMER_ENTITY_OBJ")
            continue
        pcid = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        eid = pcid.get("entity_id")
        if not is_clean_nonws_id(eid) or eid in seen_eids:
            return {
                "pdb_id": pid, "release_date": rel_day, "release_date_obj": rel_d,
                "post_2025_07_01": False, "emdb_ids": emdb_ids, "raw_emdb_ids": raw_emdbs,
                "malformed_emdb_ids": malformed_emdb_ids, "obs_spr_edges": obs_spr_edges,
                "rcsb_citation": {"pmid": rcsb_pmid, "doi": rcsb_doi},
                "pre_vcand_status": "ELIGIBILITY_UNKNOWN_INVALID_OR_DUP_ENTITY_ID",
                "terminal_rcsb_status": "NOT_REACHED",
                "graph_prot_complete": False, "graph_prot_issues": ["INVALID_OR_DUP_ENTITY_ID"],
                "n_ent_prot_l": 0, "n_ent_prot_d": 0, "declared_ei_p": None,
                "prot_entities_by_eid": {}, "prot_d_entities_by_eid": {},
                "prot_seqs_by_eid": {}, "entity_to_prot_seq_sha256": {}, "rna_seqs_by_eid": {},
            }
        seen_eids.add(eid)

        e_asyms = pcid.get("asym_ids")
        if not isinstance(e_asyms, list) or len(e_asyms) == 0:
            bad_entity_asym = True
            entity_asyms_by_eid[eid] = set()
        else:
            aset: Set[str] = set()
            for a_id in e_asyms:
                if not is_clean_nonws_id(a_id) or a_id in aset or a_id in asym_owner_by_asym:
                    bad_entity_asym = True
                else:
                    aset.add(a_id)
                    asym_owner_by_asym[a_id] = eid
            entity_asyms_by_eid[eid] = aset

        ep = pe.get("entity_poly") or {}
        ptype = str(ep.get("type") or "")
        desc = str((pe.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "")
        if VIRAL_RE.search(desc):
            is_viral = True
        if ANTIBODY_FAB_RE.search(desc):
            is_antibody_fab = True

        orgs = pe.get("rcsb_entity_source_organism")
        if not isinstance(orgs, list) or len(orgs) == 0:
            unknown_taxonomy = True
        else:
            for org in orgs:
                if not isinstance(org, dict):
                    unknown_taxonomy = True
                    continue
                sname = str(org.get("scientific_name") or "")
                if VIRAL_RE.search(sname):
                    is_viral = True
                tid = org.get("ncbi_taxonomy_id")
                if type(tid) is not int or tid <= 0 or (tid not in ncbi_parents):
                    unknown_taxonomy = True
                elif is_viral_taxid(tid, ncbi_parents):
                    is_viral = True

        seq_can = ep.get("pdbx_seq_one_letter_code_can")
        seq_raw = ep.get("pdbx_seq_one_letter_code")
        seq_len_field = ep.get("rcsb_sample_sequence_length")
        nonstd_cnt = ep.get("rcsb_non_std_monomer_count")

        seq_can_str_ok = (type(seq_can) is str)
        seq_raw_str_ok = (type(seq_raw) is str)
        clean_can = re.sub(r"\s+", "", seq_can).upper() if seq_can_str_ok else ""
        clean_raw = re.sub(r"\s+", "", seq_raw).upper() if seq_raw_str_ok else ""
        ent_missing_seq = ((not seq_can_str_ok) or (not clean_can) or type(seq_len_field) is not int or seq_len_field <= 0)
        ent_len_bad = (not ent_missing_seq) and (len(clean_can) != int(seq_len_field))
        if ent_missing_seq:
            missing_seq_or_len = True
        if ent_len_bad:
            seq_len_contradiction = True
        nonstd_int = int(nonstd_cnt) if (type(nonstd_cnt) is int and nonstd_cnt >= 0) else -1

        if ptype == "polypeptide(L)":
            n_ent_prot += 1
            v_can, v_raw, v_nonstd, v_issues = _validate_polypeptide_entity_strict(
                eid=eid, prefix="PROT_ENTITY",
                seq_can=seq_can, seq_raw=seq_raw, seq_len_field=seq_len_field, nonstd_cnt=nonstd_cnt,
            )
            c30_list, c30_raw, c30_iss = normalize_typed_cluster30(pe.get("rcsb_cluster_membership"), eid)
            up_list, up_raw, up_iss = normalize_typed_uniprots(pcid.get("uniprot_ids"), eid)
            pf_list, pf_raw, pf_iss = normalize_typed_pfams(pe.get("rcsb_polymer_entity_annotation"), eid)
            all_iss = v_issues + c30_iss + up_iss + pf_iss
            if all_iss:
                graph_prot_issues.extend(all_iss)
            else:
                assert v_can is not None and v_raw is not None
                seq_sha = sha256_bytes(v_can.encode("utf-8"))
                prot_seqs_by_eid[eid] = v_can
                entity_to_prot_seq_sha256[eid] = seq_sha
                prot_raw_seqs_by_eid[eid] = v_raw
                prot_nonstd_by_eid[eid] = v_nonstd
                ev_status = "FETCH_OK_ANNOTATED" if (c30_list or up_list or pf_list) else "FETCH_OK_EMPTY"
                has_blosum_pos = any(ch in _BLOSUM_POS_AA for ch in v_can)
                if has_blosum_pos:
                    seq_ch_status = "ALIGNABLE_L"
                else:
                    if set(v_can).issubset(_PURE_XUO_AA):
                        seq_ch_status = "UNALIGNABLE_ALL_XUO_L"
                    else:
                        graph_prot_issues.append(f"PROT_ENTITY_{eid}_ZERO_POS_AA_WITH_J")
                        continue
                prot_entities_by_eid[eid] = {
                    "entity_key": f"{pid}|{eid}",
                    "pdb_id": pid,
                    "entity_id": eid,
                    "polymer_type": ptype,
                    "seq_len": len(v_can),
                    "nonstd_count": v_nonstd,
                    "seq_sha256": seq_sha,
                    "cluster30": c30_list,
                    "cluster30_raw": c30_raw,
                    "uniprot": up_list,
                    "uniprot_raw": up_raw,
                    "pfam": pf_list,
                    "pfam_raw": pf_raw,
                    "evidence_status": ev_status,
                    "seq_chirality_status": seq_ch_status,
                }
        elif ptype == "polyribonucleotide":
            n_ent_rna += 1
            if seq_can_str_ok and clean_can:
                rna_seqs_by_eid[eid] = clean_can
            rna_raw_seqs_by_eid[eid] = clean_raw
            rna_nonstd_by_eid[eid] = nonstd_int
        elif ptype == "polypeptide(D)":
            has_forbidden_poly_type = True
            n_ent_prot_d += 1
            v_can, v_raw, v_nonstd, v_issues = _validate_polypeptide_entity_strict(
                eid=eid, prefix="PROT_D_ENTITY",
                seq_can=seq_can, seq_raw=seq_raw, seq_len_field=seq_len_field, nonstd_cnt=nonstd_cnt,
            )
            c30_list, c30_raw, c30_iss = normalize_typed_cluster30(pe.get("rcsb_cluster_membership"), eid)
            up_list, up_raw, up_iss = normalize_typed_uniprots(pcid.get("uniprot_ids"), eid)
            pf_list, pf_raw, pf_iss = normalize_typed_pfams(pe.get("rcsb_polymer_entity_annotation"), eid)
            all_iss = v_issues + c30_iss + up_iss + pf_iss
            if all_iss:
                graph_prot_issues.extend(all_iss)
            else:
                assert v_can is not None and v_raw is not None
                seq_sha = sha256_bytes(v_can.encode("utf-8"))
                ev_status = "FETCH_OK_ANNOTATED" if (c30_list or up_list or pf_list) else "FETCH_OK_EMPTY"
                d_rec = {
                    "entity_key": f"{pid}|{eid}",
                    "pdb_id": pid,
                    "entity_id": eid,
                    "polymer_type": ptype,
                    "seq_len": len(v_can),
                    "nonstd_count": v_nonstd,
                    "seq_sha256": seq_sha,
                    "cluster30": c30_list,
                    "cluster30_raw": c30_raw,
                    "uniprot": up_list,
                    "uniprot_raw": up_raw,
                    "pfam": pf_list,
                    "pfam_raw": pf_raw,
                    "evidence_status": ev_status,
                    "seq_chirality_status": "POLYPEPTIDE_D",
                    "mmseqs2_aligned": False,
                }
                prot_d_entities_by_eid[eid] = d_rec
                prot_entities_by_eid[eid] = d_rec
        elif ptype == "polydeoxyribonucleotide":
            n_ent_dna += 1
            has_forbidden_poly_type = True
        else:
            has_forbidden_poly_type = True
            if "polypeptide" in ptype.lower():
                graph_prot_issues.append(f"NON_L_POLYPEPTIDE_ENTITY_{eid}:{ptype}")

    if not ei_p_valid:
        graph_prot_issues.append("ENTRY_INFO_PROT_COUNT_MISSING_OR_INVALID")
    elif int(ei_p_raw) != (n_ent_prot + n_ent_prot_d):
        graph_prot_issues.append(f"ENTRY_INFO_PROT_COUNT_MISMATCH:declared={ei_p_raw},obs_l={n_ent_prot},obs_d={n_ent_prot_d}")
    if (n_ent_prot + n_ent_prot_d) == 0 or len(prot_seqs_by_eid) != n_ent_prot or len(prot_d_entities_by_eid) != n_ent_prot_d:
        graph_prot_issues.append(f"INCOMPLETE_PROT_SEQ_COVERAGE:l={len(prot_seqs_by_eid)}/{n_ent_prot},d={len(prot_d_entities_by_eid)}/{n_ent_prot_d}")

    graph_prot_complete = (len(graph_prot_issues) == 0)

    base_rec: Dict[str, Any] = {
        "pdb_id": pid,
        "release_date": rel_day,
        "release_date_obj": rel_d,
        "post_2025_07_01": (rel_day_valid and rel_day >= CARD7B_TRACK1_MIN_DATE),
        "emdb_ids": emdb_ids,
        "raw_emdb_ids": raw_emdbs,
        "malformed_emdb_ids": malformed_emdb_ids,
        "obs_spr_edges": obs_spr_edges,
        "rcsb_citation": {"pmid": rcsb_pmid, "doi": rcsb_doi},
        "title": title[:200],
        "graph_prot_complete": graph_prot_complete,
        "graph_prot_issues": graph_prot_issues,
        "n_ent_prot_l": n_ent_prot,
        "n_ent_prot_d": n_ent_prot_d,
        "declared_ei_p": int(ei_p_raw) if ei_p_valid else None,
        "prot_entities_by_eid": prot_entities_by_eid,
        "prot_d_entities_by_eid": prot_d_entities_by_eid,
        "prot_seqs_by_eid": prot_seqs_by_eid,
        "entity_to_prot_seq_sha256": entity_to_prot_seq_sha256,
        "rna_seqs_by_eid": rna_seqs_by_eid,
        "is_viral": is_viral,
        "is_antibody_fab": is_antibody_fab,
        "unknown_taxonomy": unknown_taxonomy,
        "pre_vcand_status": "PENDING",
        "terminal_rcsb_status": "NOT_REACHED",
    }

    if rel_d is None:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_INVALID_RELEASE_DATE"
        return base_rec
    if rel_date_future or not rel_day_valid:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_FUTURE_OR_OOB_RELEASE_DATE"
        return base_rec
    if is_viral:
        base_rec["pre_vcand_status"] = "EXCLUDED_VIRAL"
        return base_rec
    if unknown_taxonomy:
        base_rec["pre_vcand_status"] = "QUARANTINED_UNKNOWN_TAXONOMY"
        return base_rec
    if is_antibody_fab:
        base_rec["pre_vcand_status"] = "EXCLUDED_ANTIBODY_FAB_BINDER"
        return base_rec

    try:
        ei_p = strict_nonneg_int(einfo.get("polymer_entity_count_protein"), "ei_prot")
        ei_r = strict_nonneg_int(einfo.get("polymer_entity_count_RNA"), "ei_rna")
        ei_d = strict_nonneg_int(einfo.get("polymer_entity_count_DNA"), "ei_dna")
    except Gate1Card7BError:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BAD_ENTRY_POLY_COUNTS"
        return base_rec
    if ei_d > 0 or has_forbidden_poly_type:
        base_rec["pre_vcand_status"] = "EXCLUDED_DNA_OR_FORBIDDEN_POLYMER"
        return base_rec
    if ei_p != n_ent_prot or ei_r != n_ent_rna or ei_d != n_ent_dna:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_ENTRY_VS_ENTITY_COUNT_CONTRADICTION"
        return base_rec
    if missing_seq_or_len:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_MISSING_SEQ_OR_LEN"
        return base_rec
    if seq_len_contradiction:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_DECLARED_SEQ_LEN_CONTRADICTION"
        return base_rec
    if bad_entity_asym:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BAD_OR_COLLIDING_ENTITY_ASYM_IDS"
        return base_rec

    ba1_matches = [
        a for a in (ent.get("assemblies") or [])
        if isinstance(a, dict) and str((a.get("rcsb_assembly_container_identifiers") or {}).get("assembly_id")) == "1"
    ]
    if len(ba1_matches) == 0:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_NO_BA1"
        return base_rec
    if len(ba1_matches) > 1:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_DUPLICATE_BA1"
        return base_rec
    ba1_obj = ba1_matches[0]

    ainfo = ba1_obj.get("rcsb_assembly_info") or {}
    try:
        a_ent_tot = strict_nonneg_int(ainfo.get("polymer_entity_count"), "ba1_ent_tot")
        a_ent_p = strict_nonneg_int(ainfo.get("polymer_entity_count_protein"), "ba1_ent_p")
        a_ent_r = strict_nonneg_int(ainfo.get("polymer_entity_count_RNA"), "ba1_ent_r")
        a_ent_d = strict_nonneg_int(ainfo.get("polymer_entity_count_DNA"), "ba1_ent_d")
        n_p_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_protein"), "ba1_prot_inst")
        n_r_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_RNA"), "ba1_rna_inst")
        n_d_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count_DNA"), "ba1_dna_inst")
        n_tot_inst = strict_nonneg_int(ainfo.get("polymer_entity_instance_count"), "ba1_tot_inst")
        n_nonpoly_inst = strict_nonneg_int(ainfo.get("nonpolymer_entity_instance_count"), "ba1_nonpoly_inst")
        ba1_mono_cnt = strict_nonneg_int(ainfo.get("polymer_monomer_count"), "ba1_mono_cnt")
    except Gate1Card7BError:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BAD_BA1_COUNTS"
        return base_rec

    if a_ent_d > 0 or n_d_inst > 0:
        base_rec["pre_vcand_status"] = "EXCLUDED_BA1_CONTAINS_DNA"
        return base_rec
    if a_ent_tot != (a_ent_p + a_ent_r) or n_tot_inst != (n_p_inst + n_r_inst):
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BA1_POLYMER_COUNT_CONTRADICTION"
        return base_rec

    p_insts = ba1_obj.get("polymer_entity_instances")
    if not isinstance(p_insts, list) or len(p_insts) != n_tot_inst:
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BA1_INSTANCE_MISMATCH"
        return base_rec

    ba1_prot_eids: List[str] = []
    ba1_rna_eids: List[str] = []
    seen_asyms: Set[str] = set()
    computed_mono_sum = 0
    for inst in p_insts:
        ic = (inst or {}).get("rcsb_polymer_entity_instance_container_identifiers") or {}
        ieid = ic.get("entity_id")
        iasym = ic.get("asym_id")
        if not is_clean_nonws_id(ieid) or not is_clean_nonws_id(iasym) or iasym in seen_asyms:
            base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BA1_BAD_INSTANCE_ID"
            return base_rec
        if ieid not in entity_asyms_by_eid or iasym not in entity_asyms_by_eid[ieid]:
            base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BA1_ASYM_NOT_IN_ENTITY"
            return base_rec
        seen_asyms.add(iasym)
        if ieid in prot_seqs_by_eid:
            ba1_prot_eids.append(ieid)
            computed_mono_sum += len(prot_seqs_by_eid[ieid])
        elif ieid in rna_seqs_by_eid:
            ba1_rna_eids.append(ieid)
            computed_mono_sum += len(rna_seqs_by_eid[ieid])
        else:
            base_rec["pre_vcand_status"] = "EXCLUDED_BA1_UNKNOWN_OR_FORBIDDEN_ENTITY"
            return base_rec

    if (
        len(ba1_prot_eids) != n_p_inst
        or len(ba1_rna_eids) != n_r_inst
        or len(set(ba1_prot_eids)) != a_ent_p
        or len(set(ba1_rna_eids)) != a_ent_r
        or computed_mono_sum != ba1_mono_cnt
    ):
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BA1_STOICH_OR_MONOMER_CONTRADICTION"
        return base_rec

    np_insts = ba1_obj.get("nonpolymer_entity_instances")
    if np_insts is None:
        if n_nonpoly_inst > 0:
            base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BA1_NONPOLY_LIST_MISSING"
            return base_rec
        np_insts_clean: List[Any] = []
    elif not isinstance(np_insts, list):
        base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BA1_NONPOLY_LIST_MALFORMED"
        return base_rec
    else:
        np_insts_clean = np_insts
        if len(np_insts_clean) != n_nonpoly_inst:
            base_rec["pre_vcand_status"] = "ELIGIBILITY_UNKNOWN_BA1_NONPOLY_COUNT_CONTRADICTION"
            return base_rec

    base_rec["ba1_prot_chains"] = n_p_inst
    base_rec["ba1_rna_chains"] = n_r_inst
    base_rec["ba1_nonpoly_instance_count"] = n_nonpoly_inst
    if n_nonpoly_inst > 0:
        base_rec["ba1_nonpoly_ccd_ids"] = sorted(
            str(((npi or {}).get("rcsb_nonpolymer_entity_instance_container_identifiers") or {}).get("comp_id") or "")
            for npi in np_insts_clean
        )

    if not (n_p_inst == 1 and n_r_inst == 1):
        base_rec["pre_vcand_status"] = f"EXCLUDED_NON_1P1R_STOICH_{n_p_inst}P_{n_r_inst}R"
        return base_rec

    base_rec["pre_vcand_status"] = "PASS_PRE_VCAND_1P1R"

    p_eid = ba1_prot_eids[0]
    r_eid = ba1_rna_eids[0]
    p_seq = prot_seqs_by_eid[p_eid]
    r_seq = rna_seqs_by_eid[r_eid]
    p_raw = prot_raw_seqs_by_eid[p_eid]
    r_raw = rna_raw_seqs_by_eid[r_eid]
    base_rec["ba1_prot_eid"] = p_eid
    base_rec["ba1_rna_eid"] = r_eid
    base_rec["ba1_prot_seq"] = p_seq
    base_rec["ba1_rna_seq"] = r_seq
    base_rec["ba1_prot_len"] = len(p_seq)
    base_rec["ba1_rna_len"] = len(r_seq)

    if malformed_emdb_ids:
        base_rec["terminal_rcsb_status"] = "ELIGIBILITY_UNKNOWN_MALFORMED_EMDB_ID"
        return base_rec
    if not emdb_ids:
        base_rec["terminal_rcsb_status"] = "EXCLUDED_NO_EMDB_ID"
        return base_rec
    if len(r_seq) < CARD7B_MIN_RNA_LEN:
        base_rec["terminal_rcsb_status"] = "EXCLUDED_RNA_LT_15_NT"
        return base_rec
    if (
        prot_nonstd_by_eid.get(p_eid, -1) != 0
        or rna_nonstd_by_eid.get(r_eid, -1) != 0
        or p_raw != p_seq
        or r_raw != r_seq
        or any(ch not in CANONICAL_AA_20 for ch in p_seq)
        or any(ch not in CANONICAL_RNA_4 for ch in r_seq)
    ):
        base_rec["terminal_rcsb_status"] = "EXCLUDED_MODIFIED_OR_NONCANONICAL_RESIDUE"
        return base_rec
    if n_nonpoly_inst > 0:
        base_rec["terminal_rcsb_status"] = "EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3"
        return base_rec
    if (len(p_seq) + len(r_seq)) > CARD7B_MAX_TOTAL_TOKENS:
        base_rec["terminal_rcsb_status"] = "EXCLUDED_EXACT_TOKENS_GT_1024"
        return base_rec

    mw_frac = compute_exact_ba1_mw_kda_fraction(p_seq, r_seq)
    base_rec["ba1_mw_kda_exact"] = str(mw_frac)
    base_rec["ba1_mw_kda"] = round(float(mw_frac), 6)
    base_rec["terminal_rcsb_status"] = "PASS_TERMINAL_RCSB_PRE_TOKENIZATION"
    return base_rec


# ---------------------------------------------------------------------------
# Exact v7 Real Protenix Tokenization + LocalRel v3 Verification (§343.3 #1)
# ---------------------------------------------------------------------------

def verify_protenix_tokenization_and_localrel_v3(
    prot_seq: str,
    rna_seq: str,
    *,
    localrel_mod: Any,
    sample_dict_to_features_cls: Any,
) -> Dict[str, Any]:
    """Restored verbatim from v7 L1195–1244 with Card #7B strict token check."""
    if any(c not in CANONICAL_AA_20 for c in prot_seq) or any(c not in CANONICAL_RNA_4 for c in rna_seq):
        return {"ok": False, "reason": "EXCLUDED_NONCANONICAL_SEQUENCE", "n_tokens": 0, "n_atoms": 0}
    sample = {
        "name": "card7b_gate1_tokcheck",
        "sequences": [
            {"proteinChain": {"sequence": prot_seq, "count": 1}},
            {"rnaSequence": {"sequence": rna_seq, "count": 1}},
        ],
    }
    s2f = sample_dict_to_features_cls(sample)
    feat, atom_arr, tok_arr = s2f.get_feature_dict()
    n_tokens = int(len(tok_arr))
    n_atoms = int(len(atom_arr))
    if n_tokens != (len(prot_seq) + len(rna_seq)):
        return {
            "ok": False,
            "reason": f"EXCLUDED_PROTENIX_TOKEN_SPLIT_MISMATCH:{n_tokens}!={len(prot_seq)+len(rna_seq)}",
            "n_tokens": n_tokens,
            "n_atoms": n_atoms,
        }
    if n_tokens > CARD7B_MAX_TOTAL_TOKENS:
        return {"ok": False, "reason": "EXCLUDED_EXACT_TOKENS_GT_1024", "n_tokens": n_tokens, "n_atoms": n_atoms}

    chain_ids = [str(c).strip() for c in atom_arr.chain_id]
    uniq_cids: List[str] = []
    for c in chain_ids:
        if c not in uniq_cids:
            uniq_cids.append(c)
    if len(uniq_cids) != 2:
        return {"ok": False, "reason": "ERR_PROTENIX_CHAIN_COUNT_NE_2", "n_tokens": n_tokens, "n_atoms": n_atoms}
    c_p, c_r = uniq_cids[0], uniq_cids[1]
    exp_specs = {c_p: ("PROT", len(prot_seq)), c_r: ("RNA", len(rna_seq))}
    exp_seqs = {c_p: ("PROT", [_AA1_TO_AA3[ch] for ch in prot_seq]), c_r: ("RNA", list(rna_seq))}

    try:
        topo = localrel_mod.build_canonical_topology_v3(
            chain_ids=chain_ids,
            res_ids=[int(r) for r in atom_arr.res_id],
            res_names=[str(r).strip().upper() for r in atom_arr.res_name],
            atom_names=[str(a).strip() for a in atom_arr.atom_name],
            is_prot_atom=[bool(x) for x in feat["is_protein"].cpu().numpy().tolist()],
            is_rna_atom=[bool(x) for x in feat["is_rna"].cpu().numpy().tolist()],
            ccd_bonds_array=atom_arr.bonds.as_array().tolist(),
            require_terminal_caps=True,
            expected_chain_specs=exp_specs,
            expected_chain_sequences=exp_seqs,
        )
    except Exception as exc:
        return {"ok": False, "reason": f"EXCLUDED_LOCALREL_V3_TOPO_FAIL:{exc}", "n_tokens": n_tokens, "n_atoms": n_atoms}

    return {
        "ok": True,
        "reason": "OK",
        "exact_protenix_tokens": n_tokens,
        "n_tokens": n_tokens,
        "n_atoms": n_atoms,
        "topology_sha256": str(topo["topology_sha256"]),
    }


# ---------------------------------------------------------------------------
# Exact v7-Identical CPU MMseqs2 Engine
# ---------------------------------------------------------------------------

def run_mmseqs2_prot_edges(
    prot_seqs_by_ek: Dict[str, str],
    *,
    strict_full_self_hit_pdbs: Set[str],
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    expected_sha: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    if not prot_seqs_by_ek:
        return {
            "n_unique_prots": 0, "n_raw_tsv_rows": 0, "max_hits_per_query": 0, "max_seqs_cap": 10000,
            "query_fa_sha256": sha256_bytes(b""), "tsv_sha256": sha256_bytes(b""),
            "n_unalignable_all_xuo_entities": 0, "unalignable_all_xuo_entities": [],
            "n_partial_non20_local_self_hit_uids": 0, "partial_non20_local_self_hit_audit": [],
            "partial_local_self_hit_eks": [], "edges_ek": [],
        }
    if not mmseqs_bin.is_file() or sha256_file(mmseqs_bin) != expected_sha.lower():
        raise Gate1Card7BError(f"ERR_MMSEQS_BIN_INVALID: {mmseqs_bin}")

    strict_pdbs_upper = {p.upper() for p in strict_full_self_hit_pdbs}
    ek_by_uid: Dict[str, List[str]] = defaultdict(list)
    unique_seq_by_uid: Dict[str, str] = {}
    uid_has_strict_owner: Dict[str, bool] = defaultdict(bool)
    unalignable_all_xuo: List[Dict[str, Any]] = []

    for ek, seq in sorted(prot_seqs_by_ek.items()):
        s = re.sub(r"\s+", "", str(seq)).upper()
        if not s:
            raise Gate1Card7BError(f"ERR_EMPTY_PROT_SEQ:{ek}")
        owner_pdb = ek.split("|", 1)[0].upper()
        is_strict = owner_pdb in strict_pdbs_upper
        bad_chars = sorted({ch for ch in s if ch not in _LEGAL_PROT_AA})
        if bad_chars:
            raise Gate1Card7BError(f"ERR_MMSEQS_ILLEGAL_AA:{ek}:{bad_chars}")
        if not any(ch in _BLOSUM_POS_AA for ch in s):
            if is_strict:
                raise Gate1Card7BError(f"ERR_STRICT_OWNER_UNALIGNABLE_ALL_XUO:{ek}")
            if not set(s).issubset(_PURE_XUO_AA):
                raise Gate1Card7BError(f"ERR_MMSEQS_ZERO_POS_AA_WITH_J:{ek}")
            unalignable_all_xuo.append({
                "entity_key": ek, "seq_len": len(s), "unique_chars": sorted(set(s)),
                "seq_sha256": sha256_bytes(s.encode("utf-8")),
            })
            continue
        uid = "PSEQ_" + sha256_bytes(s.encode("utf-8"))[:16]
        if uid in unique_seq_by_uid and unique_seq_by_uid[uid] != s:
            raise Gate1Card7BError(f"ERR_MMSEQS_UID_HASH_COLLISION:{uid}")
        unique_seq_by_uid[uid] = s
        ek_by_uid[uid].append(ek)
        if is_strict:
            uid_has_strict_owner[uid] = True

    if not unique_seq_by_uid:
        return {
            "n_unique_prots": 0, "n_raw_tsv_rows": 0, "max_hits_per_query": 0, "max_seqs_cap": 10000,
            "query_fa_sha256": sha256_bytes(b""), "tsv_sha256": sha256_bytes(b""),
            "n_unalignable_all_xuo_entities": len(unalignable_all_xuo),
            "unalignable_all_xuo_entities": unalignable_all_xuo,
            "n_partial_non20_local_self_hit_uids": 0, "partial_non20_local_self_hit_audit": [],
            "partial_local_self_hit_eks": [], "edges_ek": [],
        }

    fa_txt = "".join(f">{uid}\n{unique_seq_by_uid[uid]}\n" for uid in sorted(unique_seq_by_uid.keys()))
    max_seqs_cap = max(10000, len(unique_seq_by_uid) + 100)

    with tempfile.TemporaryDirectory(prefix="c7b_g1v2_mmseqs_") as td_s:
        td = Path(td_s)
        fa = td / "unique_prots.fa"
        fa.write_text(fa_txt, encoding="utf-8")
        out_tsv = td / "res.tsv"
        tmp_sub = td / "tmp"
        tmp_sub.mkdir()
        cmd = [
            str(mmseqs_bin), "easy-search", str(fa), str(fa), str(out_tsv), str(tmp_sub),
            "--threads", "1", "--prefilter-mode", "1", "--min-ungapped-score", "1",
            "-e", "1e9", "--max-seqs", str(max_seqs_cap), "--mask", "0", "--comp-bias-corr", "0",
            "--format-output", "query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not out_tsv.is_file():
            raise Gate1Card7BError(f"ERR_MMSEQS_EXEC_FAILED: rc={p.returncode} {p.stderr[:200]}")
        tsv_txt = out_tsv.read_text(encoding="utf-8")

    full_self_ok: Set[str] = set()
    best_local_self: Dict[str, Dict[str, Any]] = {}
    hits_per_q: Dict[str, int] = defaultdict(int)
    qualifying_uid_pairs: Set[Tuple[str, str]] = set()
    n_rows = 0

    for line in tsv_txt.splitlines():
        if not line.strip():
            continue
        n_rows += 1
        parts = line.split("\t")
        if len(parts) != 12:
            raise Gate1Card7BError(f"ERR_MMSEQS_BAD_COLS: {len(parts)}")
        q, t = parts[0], parts[1]
        if q not in unique_seq_by_uid or t not in unique_seq_by_uid:
            raise Gate1Card7BError(f"ERR_MMSEQS_UNKNOWN_ID: {q}/{t}")
        hits_per_q[q] += 1
        fident = float(parts[2])
        qstart, qend, qlen = int(parts[4]), int(parts[5]), int(parts[6])
        tstart, tend, tlen = int(parts[7]), int(parts[8]), int(parts[9])
        ev = float(parts[10])
        if not (math.isfinite(fident) and math.isfinite(ev) and ev >= 0.0):
            raise Gate1Card7BError("ERR_MMSEQS_NONFINITE_ROW")
        if qlen != len(unique_seq_by_uid[q]) or tlen != len(unique_seq_by_uid[t]):
            raise Gate1Card7BError("ERR_MMSEQS_LEN_MISMATCH")
        if qstart < 1 or qend > qlen or qend < qstart or tstart < 1 or tend > tlen or tend < tstart:
            raise Gate1Card7BError("ERR_MMSEQS_COORD_OOB")
        if q == t and fident == 1.0 and qstart == tstart and qend == tend:
            if qstart == 1 and qend == qlen:
                full_self_ok.add(q)
            else:
                qseq_str = unique_seq_by_uid[q]
                non20_present = sorted({ch for ch in qseq_str if ch in _NON20_NEG_OR_AMB_AA})
                if (not uid_has_strict_owner[q]) and non20_present and (qend - qstart + 1) >= 1:
                    span = qend - qstart + 1
                    prev = best_local_self.get(q)
                    cand_rec = {
                        "uid": q, "entity_keys": sorted(ek_by_uid[q]), "qlen": qlen,
                        "qstart": qstart, "qend": qend, "tstart": tstart, "tend": tend,
                        "span": span, "fident": fident, "non20_chars": non20_present,
                    }
                    if prev is None or (span, -qstart) > (prev["span"], -prev["qstart"]):
                        best_local_self[q] = cand_rec
        q_span = qend - qstart + 1
        t_span = tend - tstart + 1
        if (
            fident >= CARD7B_PROT_MIN_FIDENT
            and (q_span * CARD7B_PROT_MIN_COV_DEN >= qlen * CARD7B_PROT_MIN_COV_NUM)
            and (t_span * CARD7B_PROT_MIN_COV_DEN >= tlen * CARD7B_PROT_MIN_COV_NUM)
        ):
            a, b = (q, t) if q <= t else (t, q)
            qualifying_uid_pairs.add((a, b))

    self_ok = full_self_ok | set(best_local_self.keys())
    missing_self = sorted(set(unique_seq_by_uid.keys()) - self_ok)
    if missing_self:
        missing_detail = [f"{u}({','.join(sorted(ek_by_uid[u])[:3])})" for u in missing_self]
        raise Gate1Card7BError(f"ERR_MMSEQS_MISSING_SELF_HIT (n={len(missing_self)}): {missing_detail}")
    partial_audit = [best_local_self[u] for u in sorted(best_local_self.keys()) if u not in full_self_ok]
    partial_eks = sorted(ek for rec in partial_audit for ek in rec["entity_keys"])

    max_hits = max(hits_per_q.values()) if hits_per_q else 0
    if max_hits >= max_seqs_cap:
        raise Gate1Card7BError(f"ERR_MMSEQS_MAX_SEQS_TRUNCATION:{max_hits}>={max_seqs_cap}")

    edges_ek: List[Tuple[str, str]] = []
    for u, v in sorted(qualifying_uid_pairs):
        if u == v:
            eks = ek_by_uid[u]
            for i in range(len(eks)):
                for j in range(i + 1, len(eks)):
                    edges_ek.append((eks[i], eks[j]))
        else:
            for e1 in ek_by_uid[u]:
                for e2 in ek_by_uid[v]:
                    edges_ek.append((e1, e2) if e1 <= e2 else (e2, e1))

    return {
        "n_unique_prots": len(unique_seq_by_uid),
        "n_raw_tsv_rows": n_rows,
        "max_hits_per_query": max_hits,
        "max_seqs_cap": max_seqs_cap,
        "query_fa_sha256": sha256_bytes(fa_txt.encode("utf-8")),
        "tsv_sha256": sha256_bytes(tsv_txt.encode("utf-8")),
        "n_unalignable_all_xuo_entities": len(unalignable_all_xuo),
        "unalignable_all_xuo_entities": unalignable_all_xuo,
        "n_partial_non20_local_self_hit_uids": len(partial_audit),
        "partial_non20_local_self_hit_audit": partial_audit,
        "partial_local_self_hit_eks": partial_eks,
        "qualifying_uid_pairs_count": len(qualifying_uid_pairs),
        "qualifying_uid_pairs_sorted": [[u, v] for u, v in sorted(qualifying_uid_pairs) if u != v],
        "uid_to_entity_keys": {u: sorted(eks) for u, eks in sorted(ek_by_uid.items())},
        "edges_ek": sorted(set(edges_ek)),
    }


# ---------------------------------------------------------------------------
# Entity-Level Homology Graph (`S`, `P`), `R1..R4`, Contracted BFS Distance
# ---------------------------------------------------------------------------

def build_entity_level_protein_graph_7b(
    entries_by_pdb: Dict[str, Dict[str, Any]],
    exposed_canonical_ids: Set[str],
    frozen_aliases_by_canonical: Dict[str, List[str]],
    *,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    mmseqs_sha: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    all_pids = sorted(entries_by_pdb.keys())
    incomplete_pdbs = [p for p in all_pids if not entries_by_pdb[p].get("graph_prot_complete")]
    if incomplete_pdbs:
        detail = {p: entries_by_pdb[p].get("graph_prot_issues") for p in incomplete_pdbs[:10]}
        raise Gate1Card7BError(f"ERR_INCOMPLETE_BRIDGE_OR_HIST_PROTEIN_GRAPH (n={len(incomplete_pdbs)}): {detail}")

    alias_nodes: Set[str] = set(all_pids) | set(exposed_canonical_ids)
    alias_edges_prov: List[Dict[str, str]] = []
    obs_spr_pairs_in_graph: Set[Tuple[str, str]] = set()
    for cid, alist in sorted(frozen_aliases_by_canonical.items()):
        alias_nodes.add(cid)
        for al in alist:
            alias_nodes.add(al)
            alias_edges_prov.append({"u": cid, "v": al, "source": "frozen_historical_ledger"})
            a, b = (cid, al) if cid <= al else (al, cid)
            if a in entries_by_pdb and b in entries_by_pdb and a != b:
                obs_spr_pairs_in_graph.add((a, b))
    directed_sprsde: Set[Tuple[str, str]] = set()
    for pid in all_pids:
        for edge in entries_by_pdb[pid].get("obs_spr_edges") or []:
            u, v = edge["pdb_id"], edge["replace_pdb_id"]
            if edge["type"] == "SPRSDE":
                directed_sprsde.add((u, v))
            alias_nodes.add(u); alias_nodes.add(v)
            alias_edges_prov.append({"u": u, "v": v, "source": f"live_obs_spr:{edge['type']}:{edge['source_entry']}"})
            a, b = (u, v) if u <= v else (v, u)
            if a in entries_by_pdb and b in entries_by_pdb and a != b:
                obs_spr_pairs_in_graph.add((a, b))
    for u, v in sorted(directed_sprsde):
        if (v, u) in directed_sprsde:
            raise Gate1Card7BError(f"ERR_OBS_SPR_CONTRADICTORY_RECIPROCAL_SPRSDE:{u}<->{v}")

    a_par = {x: x for x in alias_nodes}

    def a_find(x: str) -> str:
        while a_par[x] != x:
            a_par[x] = a_par[a_par[x]]
            x = a_par[x]
        return x

    def a_union(x: str, y: str) -> None:
        rx, ry = a_find(x), a_find(y)
        if rx != ry:
            if rx < ry:
                a_par[ry] = rx
            else:
                a_par[rx] = ry

    for ae in alias_edges_prov:
        a_union(ae["u"], ae["v"])

    exposed_alias_roots = {a_find(x) for x in exposed_canonical_ids}
    exposed_transitive_ids = {x for x in alias_nodes if a_find(x) in exposed_alias_roots}

    # Verify every in-graph historical/alias PDB has zero polypeptide(D)!
    for pid in sorted(p for p in all_pids if p in exposed_transitive_ids):
        if entries_by_pdb[pid]["n_ent_prot_d"] > 0:
            raise Gate1Card7BError(f"ERR_STRICT_HIST_OR_ALIAS_CONTAINS_POLYPEPTIDE_D:{pid}")

    prot_seqs_by_ek: Dict[str, str] = {}
    for pid in all_pids:
        for eid, seq in entries_by_pdb[pid]["prot_seqs_by_eid"].items():
            prot_seqs_by_ek[f"{pid}|{eid}"] = seq

    mm_res = run_mmseqs2_prot_edges(
        prot_seqs_by_ek,
        strict_full_self_hit_pdbs=(set(exposed_canonical_ids) | set(exposed_transitive_ids)),
        mmseqs_bin=mmseqs_bin,
        expected_sha=mmseqs_sha,
    )
    partial_ek_set = set(mm_res["partial_local_self_hit_eks"])
    mm_edge_set = set(mm_res["edges_ek"])

    entity_nodes: Dict[str, Dict[str, Any]] = {}
    eks_by_pdb: Dict[str, List[str]] = defaultdict(list)
    for pid in all_pids:
        for eid, erec in sorted(entries_by_pdb[pid]["prot_entities_by_eid"].items()):
            ek = erec["entity_key"]
            rec_copy = dict(erec)
            if ek in partial_ek_set and rec_copy["seq_chirality_status"] == "ALIGNABLE_L":
                rec_copy["seq_chirality_status"] = "PARTIAL_NON20_L_LOCAL_SELF_OK"
            entity_nodes[ek] = rec_copy
            eks_by_pdb[pid].append(ek)
    all_eks = sorted(entity_nodes.keys())

    # Strictly unique 1-to-1 evidence-backed obs_spr polypeptide(L) entity-replacement edges ONLY (§343.4 #1, §345.3 #1)
    obs_spr_entity_edges: List[Dict[str, Any]] = []
    obs_spr_ambiguous_pairs: List[Dict[str, Any]] = []
    for pa, pb in sorted(obs_spr_pairs_in_graph):
        la = [ek for ek in eks_by_pdb[pa] if entity_nodes[ek]["polymer_type"] == "polypeptide(L)"]
        lb = [ek for ek in eks_by_pdb[pb] if entity_nodes[ek]["polymer_type"] == "polypeptide(L)"]
        cand_pairs: List[Tuple[str, str, List[str]]] = []
        deg_a: Dict[str, int] = defaultdict(int)
        deg_b: Dict[str, int] = defaultdict(int)
        for ea in la:
            ra = entity_nodes[ea]
            if ra["seq_chirality_status"] == "UNALIGNABLE_ALL_XUO_L":
                continue
            for eb in lb:
                rb = entity_nodes[eb]
                if rb["seq_chirality_status"] == "UNALIGNABLE_ALL_XUO_L":
                    continue
                ev_reasons: List[str] = []
                if ra["seq_sha256"] == rb["seq_sha256"]:
                    ev_reasons.append("exact_alignable_L_seq_sha256")
                if set(ra["uniprot"]) & set(rb["uniprot"]):
                    ev_reasons.append("shared_uniprot")
                if set(ra["cluster30"]) & set(rb["cluster30"]):
                    ev_reasons.append("shared_cluster30")
                pair_k = (ea, eb) if ea <= eb else (eb, ea)
                if pair_k in mm_edge_set:
                    ev_reasons.append("mmseqs2_30_bilat_cov50")
                if ev_reasons:
                    cand_pairs.append((ea, eb, ev_reasons))
                    deg_a[ea] += 1
                    deg_b[eb] += 1
        uniq_matched_a: Set[str] = set()
        uniq_matched_b: Set[str] = set()
        non_unique_cands: List[Dict[str, Any]] = []
        for ea, eb, ev_reasons in cand_pairs:
            pair_k = (ea, eb) if ea <= eb else (eb, ea)
            if deg_a[ea] == 1 and deg_b[eb] == 1:
                obs_spr_entity_edges.append({
                    "entity_a": pair_k[0], "entity_b": pair_k[1],
                    "pdb_pair": [pa, pb], "evidence": ev_reasons,
                })
                uniq_matched_a.add(ea); uniq_matched_b.add(eb)
            else:
                non_unique_cands.append({
                    "entity_a": pair_k[0], "entity_b": pair_k[1],
                    "deg_a": deg_a[ea], "deg_b": deg_b[eb], "evidence": ev_reasons,
                })
        unm_a = [ek for ek in la if ek not in uniq_matched_a]
        unm_b = [ek for ek in lb if ek not in uniq_matched_b]
        if unm_a or unm_b or non_unique_cands:
            obs_spr_ambiguous_pairs.append({
                "pdb_a": pa, "pdb_b": pb,
                "involves_exposed_hist": (pa in exposed_transitive_ids or pb in exposed_transitive_ids),
                "unmatched_or_nonunique_a": unm_a,
                "unmatched_or_nonunique_b": unm_b,
                "non_unique_candidate_pairs": non_unique_cands,
            })

    # Build Entity-Level Sequence/Identity Equivalence S (DSU over entity_keys)
    s_par = {ek: ek for ek in all_eks}

    def s_find(x: str) -> str:
        while s_par[x] != x:
            s_par[x] = s_par[s_par[x]]
            x = s_par[x]
        return x

    s_edge_counts: Dict[str, int] = defaultdict(int)

    def s_union(a: str, b: str, reason: str) -> None:
        if a == b:
            return
        s_edge_counts[reason] += 1
        ra, rb = s_find(a), s_find(b)
        if ra != rb:
            if ra < rb:
                s_par[rb] = ra
            else:
                s_par[ra] = rb

    c30_buckets: Dict[int, List[str]] = defaultdict(list)
    up_buckets: Dict[str, List[str]] = defaultdict(list)
    seq_buckets: Dict[str, List[str]] = defaultdict(list)
    pf_buckets: Dict[str, List[str]] = defaultdict(list)

    for ek in all_eks:
        erec = entity_nodes[ek]
        for c30 in erec["cluster30"]:
            c30_buckets[c30].append(ek)
        for up in erec["uniprot"]:
            up_buckets[up].append(ek)
        for pf in erec["pfam"]:
            pf_buckets[pf].append(ek)
        if erec["polymer_type"] == "polypeptide(L)" and erec["seq_chirality_status"] != "UNALIGNABLE_ALL_XUO_L":
            seq_buckets[erec["seq_sha256"]].append(ek)

    for eks in c30_buckets.values():
        if len(eks) >= 2:
            for ex in eks[1:]:
                s_union(eks[0], ex, "entity_rcsb_cluster30")
    for eks in up_buckets.values():
        if len(eks) >= 2:
            for ex in eks[1:]:
                s_union(eks[0], ex, "entity_uniprot")
    for eks in seq_buckets.values():
        if len(eks) >= 2:
            for ex in eks[1:]:
                s_union(eks[0], ex, "entity_identical_alignable_L_seq")
    for e1, e2 in mm_res["edges_ek"]:
        s_union(e1, e2, "entity_mmseqs2_30_bilat_cov50")
    for rec_oe in obs_spr_entity_edges:
        s_union(rec_oe["entity_a"], rec_oe["entity_b"], "obs_spr_verified_entity_replacement_L")

    s_comps_raw: Dict[str, List[str]] = defaultdict(list)
    for ek in all_eks:
        s_comps_raw[s_find(ek)].append(ek)
    s_comp_list = sorted((sorted(m) for m in s_comps_raw.values()), key=lambda m: (-len(m), m[0]))
    ek_to_s_comp: Dict[str, str] = {}
    for idx, members in enumerate(s_comp_list, 1):
        scid = f"SCOMP_{idx:05d}"
        for ek in members:
            ek_to_s_comp[ek] = scid

    H_eks: Set[str] = {ek for pid in all_pids if pid in exposed_transitive_ids for ek in eks_by_pdb[pid]}
    s_comps_H: Set[str] = {ek_to_s_comp[ek] for ek in H_eks}
    S_H_eks: Set[str] = {ek for ek in all_eks if ek_to_s_comp[ek] in s_comps_H}

    pfams_of_H: Set[str] = {pf for ek in H_eks for pf in entity_nodes[ek]["pfam"]}
    pfams_of_SH: Set[str] = {pf for ek in S_H_eks for pf in entity_nodes[ek]["pfam"]}

    P_H_eks: Set[str] = {ek for pf in pfams_of_H for ek in pf_buckets.get(pf, ())}
    P_SH_eks: Set[str] = {ek for pf in pfams_of_SH for ek in pf_buckets.get(pf, ())}
    s_comps_PSH: Set[str] = {ek_to_s_comp[ek] for ek in P_SH_eks}
    S_P_SH_eks: Set[str] = {ek for ek in all_eks if ek_to_s_comp[ek] in s_comps_PSH}

    exposed_eks_R1: Set[str] = S_H_eks | P_H_eks
    exposed_eks_R2: Set[str] = S_H_eks | S_P_SH_eks

    # R3: Full entity S U P transitive closure
    r3_par = {ek: s_find(ek) for ek in all_eks}

    def r3_find(x: str) -> str:
        while r3_par[x] != x:
            r3_par[x] = r3_par[r3_par[x]]
            x = r3_par[x]
        return x

    for eks in pf_buckets.values():
        if len(eks) >= 2:
            r0 = r3_find(eks[0])
            for ex in eks[1:]:
                rx = r3_find(ex)
                if r0 != rx:
                    if r0 < rx:
                        r3_par[rx] = r0
                    else:
                        r3_par[r0] = rx
                        r0 = rx

    r3_comps_raw: Dict[str, List[str]] = defaultdict(list)
    for ek in all_eks:
        r3_comps_raw[r3_find(ek)].append(ek)
    r3_largest_entity_comp = max((len(v) for v in r3_comps_raw.values()), default=0)
    r3_hist_roots = {r3_find(ek) for ek in H_eks}
    exposed_eks_R3: Set[str] = {ek for ek in all_eks if r3_find(ek) in r3_hist_roots}

    # R4: Same-snapshot whole-PDB projection on identical unified edge set (S U P U alias)
    r4_par = {pid: pid for pid in all_pids}

    def r4_find(x: str) -> str:
        while r4_par[x] != x:
            r4_par[x] = r4_par[r4_par[x]]
            x = r4_par[x]
        return x

    def r4_union(p1: str, p2: str) -> None:
        if p1 == p2:
            return
        a, b = r4_find(p1), r4_find(p2)
        if a != b:
            if a < b:
                r4_par[b] = a
            else:
                r4_par[a] = b

    for members in r3_comps_raw.values():
        if len(members) >= 2:
            p0 = members[0].split("|", 1)[0]
            for ex in members[1:]:
                r4_union(p0, ex.split("|", 1)[0])
    by_alias_r: Dict[str, List[str]] = defaultdict(list)
    for pid in all_pids:
        by_alias_r[a_find(pid)].append(pid)
    for grp in by_alias_r.values():
        if len(grp) >= 2:
            for px in grp[1:]:
                r4_union(grp[0], px)

    r4_comps_raw: Dict[str, List[str]] = defaultdict(list)
    for pid in all_pids:
        r4_comps_raw[r4_find(pid)].append(pid)
    r4_largest_pdb_comp = max((len(v) for v in r4_comps_raw.values()), default=0)
    r4_hist_roots = {r4_find(pid) for pid in all_pids if pid in exposed_transitive_ids}
    exposed_pdbs_R4: Set[str] = {pid for pid in all_pids if r4_find(pid) in r4_hist_roots}

    # Contracted S-Component Shortest Pfam-Hop Distance BFS
    pfam_to_s_comps: Dict[str, List[str]] = defaultdict(list)
    s_comp_to_pfams: Dict[str, Set[str]] = defaultdict(set)
    for pf, eks in pf_buckets.items():
        scs = sorted({ek_to_s_comp[ek] for ek in eks})
        pfam_to_s_comps[pf] = scs
        for sc in scs:
            s_comp_to_pfams[sc].add(pf)

    s_comp_dist: Dict[str, int] = {}
    s_comp_parent_witness: Dict[str, Optional[Tuple[str, str]]] = {}
    q_bfs: deque[str] = deque()
    for sc in sorted(s_comps_H):
        s_comp_dist[sc] = 0
        s_comp_parent_witness[sc] = None
        q_bfs.append(sc)
    visited_pfams: Set[str] = set()
    while q_bfs:
        cur = q_bfs.popleft()
        cur_d = s_comp_dist[cur]
        for pf in sorted(s_comp_to_pfams.get(cur, ())):
            if pf in visited_pfams:
                continue
            visited_pfams.add(pf)
            for nxt in pfam_to_s_comps[pf]:
                if nxt not in s_comp_dist:
                    s_comp_dist[nxt] = cur_d + 1
                    s_comp_parent_witness[nxt] = (cur, pf)
                    q_bfs.append(nxt)

    def shortest_pfam_path_witness(sc: str) -> Optional[List[Dict[str, str]]]:
        if sc not in s_comp_dist:
            return None
        path: List[Dict[str, str]] = []
        cur = sc
        while s_comp_parent_witness.get(cur) is not None:
            prev_sc, via_pf = s_comp_parent_witness[cur]  # type: ignore[misc]
            path.append({"from_s_comp": prev_sc, "via_pfam": via_pf, "to_s_comp": cur})
            cur = prev_sc
        path.reverse()
        return path

    def entity_contracted_pfam_distance(ek: str) -> Union[int, str]:
        sc = ek_to_s_comp[ek]
        d = s_comp_dist.get(sc)
        if d in (0, 1):
            return int(d)
        erec = entity_nodes[ek]
        if erec["evidence_status"] == "FETCH_OK_EMPTY" or erec["seq_chirality_status"] == "UNALIGNABLE_ALL_XUO_L":
            return "EVIDENCE_UNKNOWN"
        if d is None:
            return "UNREACHABLE"
        return int(d)

    exposed_pdbs_by_rule: Dict[str, Set[str]] = {
        "R1_S_H_union_P_H": {pid for pid in all_pids if pid in exposed_transitive_ids or any(ek in exposed_eks_R1 for ek in eks_by_pdb[pid])},
        "R2_S_H_union_S_P_S_H_PRIMARY": {pid for pid in all_pids if pid in exposed_transitive_ids or any(ek in exposed_eks_R2 for ek in eks_by_pdb[pid])},
        "R3_FULL_ENTITY_S_U_P_CLOSURE": {pid for pid in all_pids if pid in exposed_transitive_ids or any(ek in exposed_eks_R3 for ek in eks_by_pdb[pid])},
        "R4_SAME_SNAPSHOT_WHOLE_PDB_PROJECTION": exposed_pdbs_R4,
    }

    quarantined_pdbs: Set[str] = set()
    quarantined_reasons_by_pdb: Dict[str, List[str]] = {}
    for pid in all_pids:
        q_rsns: List[str] = []
        for ek in eks_by_pdb[pid]:
            erec = entity_nodes[ek]
            if erec["evidence_status"] == "FETCH_OK_EMPTY":
                q_rsns.append(f"{ek}:FETCH_OK_EMPTY")
            if erec["seq_chirality_status"] == "UNALIGNABLE_ALL_XUO_L":
                q_rsns.append(f"{ek}:UNALIGNABLE_ALL_XUO_L")
        if q_rsns:
            quarantined_pdbs.add(pid)
            quarantined_reasons_by_pdb[pid] = q_rsns

    return {
        "n_graph_pdbs": len(all_pids),
        "n_graph_entities": len(all_eks),
        "n_s_components": len(s_comp_list),
        "s_layer_largest_component_entities": len(s_comp_list[0]) if s_comp_list else 0,
        "full_entity_closure_largest_component_entities": r3_largest_entity_comp,
        "whole_pdb_r4_largest_component_pdbs": r4_largest_pdb_comp,
        "n_exposed_s_components_S_H": len(s_comps_H),
        "n_exposed_entities_S_H": len(S_H_eks),
        "n_exposed_entities_R1": len(exposed_eks_R1),
        "n_exposed_entities_R2": len(exposed_eks_R2),
        "n_exposed_entities_R3": len(exposed_eks_R3),
        "s_edge_counts_by_reason": dict(sorted(s_edge_counts.items())),
        "polypeptide_d_graph_role_disclosure": POLYPEPTIDE_D_GRAPH_ROLE_DISCLOSURE,
        "mmseqs2_audit": {k: v for k, v in mm_res.items() if k not in ("edges_ek", "partial_local_self_hit_eks")},
        "alias_closure_provenance": alias_edges_prov,
        "obs_spr_entity_replacement_edges": obs_spr_entity_edges,
        "obs_spr_ambiguous_pairs": obs_spr_ambiguous_pairs,
        "exposed_transitive_ids_in_graph": sorted(p for p in all_pids if p in exposed_transitive_ids),
        "entity_nodes": entity_nodes,
        "eks_by_pdb": dict(eks_by_pdb),
        "ek_to_s_comp": ek_to_s_comp,
        "s_comp_dist": s_comp_dist,
        "shortest_pfam_path_witness_fn": shortest_pfam_path_witness,
        "entity_contracted_pfam_distance_fn": entity_contracted_pfam_distance,
        "P_H_eks": P_H_eks,
        "exposed_pdbs_by_rule": exposed_pdbs_by_rule,
        "quarantined_pdbs": quarantined_pdbs,
        "quarantined_reasons_by_pdb": quarantined_reasons_by_pdb,
    }


# ---------------------------------------------------------------------------
# Clause-Aware Processing Classifier & Live-Informed 3-Map EMDB QC (§343.4 #2–#6)
# ---------------------------------------------------------------------------

def _classify_processing_clauses(text: str, *, field_scope: str = "half_map") -> Dict[str, Any]:
    """
    Negation-safe, object-scoped, clause-aware processing classifier (§343.4 #4, §345.2 #4):
      - `field_scope` ∈ {"half_map", "shared", "primary"}
      - Detects negated rawness ("Not a raw half map") as `contradicts_raw=True` (prohibited/ambiguous!)
      - Detects negated processing ("no post-processing", "not sharpened", "filtering was not applied")
        before prohibited matching; standalone "unmasked" is stripped as non-prohibited WITHOUT conferring positive_raw!
      - Detects prohibited processing including gerunds ("Filtering was applied", "Masking was applied",
        "Low-pass filtered", "enhanced", "Masked half map", "DeepEMhancer", "sharpened", etc.).
      - In `shared` fields, `positive_raw_both_halfmaps` requires BOTH a positive rawness claim AND an explicit
        both-half-maps subject inside the SAME clause, WITHOUT primary/consensus/full-map subject!
      - In `half_map` fields, ignores positive rawness claims whose clause explicitly targets primary/consensus/full map
        without naming half-map.
    """
    prohibited_hits: List[str] = []
    positive_hits: List[str] = []
    positive_shared_both_hits: List[str] = []
    contradicts_raw_hits: List[str] = []
    if not text or not text.strip():
        return {
            "prohibited": False, "positive_raw": False,
            "positive_raw_both_halfmaps": False, "contradicts_raw": False, "hits": {},
        }

    for clause in _RE_CLAUSE_SPLIT.split(text):
        c = clause.strip()
        if not c:
            continue
        m_nraw = _RE_NEGATED_RAW.search(c)
        if m_nraw:
            contradicts_raw_hits.append(m_nraw.group(0))
            continue
        c_wo_neg = _RE_NEGATED_PROC.sub(" ", c)
        m_proh = _RE_PROHIBITED_PROC.search(c_wo_neg)
        if m_proh:
            prohibited_hits.append(m_proh.group(0))
            continue
        m_pos = _RE_POSITIVE_RAW_CLAIM.search(c)
        if m_pos:
            has_prim_subj = bool(_RE_PRIMARY_MAP_SUBJECT.search(c))
            has_hm_subj = bool(_RE_HALF_MAP_SUBJECT.search(c))
            if field_scope == "shared":
                if _RE_BOTH_HALFMAPS_TARGET.search(c) and not has_prim_subj:
                    positive_hits.append(m_pos.group(0))
                    positive_shared_both_hits.append(c)
            elif field_scope == "half_map":
                if not (has_prim_subj and not has_hm_subj):
                    positive_hits.append(m_pos.group(0))
            else:
                positive_hits.append(m_pos.group(0))

    has_proh = bool(prohibited_hits or contradicts_raw_hits)
    return {
        "prohibited": has_proh,
        "positive_raw": bool(positive_hits) and not has_proh,
        "positive_raw_both_halfmaps": bool(positive_shared_both_hits) and not has_proh,
        "contradicts_raw": bool(contradicts_raw_hits),
        "hits": {
            "prohibited": prohibited_hits,
            "positive_raw": positive_hits,
            "positive_shared_both": positive_shared_both_hits,
            "contradicts_raw": contradicts_raw_hits,
        },
    }


def _classify_pdb_reference_in_frame(pref: Dict[str, Any]) -> Tuple[bool, str]:
    """
    §345.2 #3: Shared strict FULLOVERLAP predicate for BOTH provenance extraction AND EMDB QC!
    ONLY explicit `relationship: {"in_frame": "FULLOVERLAP"}` passes. Missing relationship,
    non-dict relationship (e.g. string "PARTIALOVERLAP"), missing/null/empty `in_frame`, or
    any value != "FULLOVERLAP" fails!
    """
    rel = pref.get("relationship")
    if not isinstance(rel, dict):
        return False, f"MISSING_OR_NON_DICT_RELATIONSHIP:{type(rel).__name__}"
    raw_if = rel.get("in_frame")
    if type(raw_if) is not str:
        return False, f"MISSING_OR_NON_STR_IN_FRAME:{raw_if!r}"
    norm_if = raw_if.strip().upper()
    if norm_if != "FULLOVERLAP":
        return False, f"NOT_FULLOVERLAP:{norm_if or 'EMPTY'}"
    return True, "FULLOVERLAP"


def _classify_emdb_other_db_lineage(
    details: str,
    ref_accession_id: str,
    self_emdb_id: str,
) -> Dict[str, Any]:
    """
    §345.2 #1, §347.3 A & §349.3: Phrase-scoped 4-state classifier for `other_db_list.db_reference.details`:
      - Strictly scopes negation/independence to DATA-SOURCE nouns (particles, dataset, micrographs, sample),
        NEVER negating output contrasts like "Different map / Different reconstruction from the same particles"!
      - Neither whole-clause negate-wins nor whole-clause positive-wins: masks directly negated/independent
        data-source phrases first, then checks residual clause for positive sharing or lineage cues.
      - If BOTH data-source negation/independence AND positive data-source sharing occur on the same clause
        (or conflict on the same target EMDB across clauses), classifies as `AMBIGUOUS_CONFLICTING_LINEAGE_SCOPE`
        (preserves text & target -> pairwise `SOURCE_UNKNOWN` + primary R2 fail-closed HALT per L98).
    """
    confirmed_shared: Set[str] = set()
    negated_targets: Set[str] = set()
    ambiguous_records: List[Dict[str, Any]] = []
    clause_audit: List[Dict[str, Any]] = []

    if not details or not details.strip():
        return {"confirmed_shared_emdbs": confirmed_shared, "ambiguous_records": ambiguous_records, "clause_audit": clause_audit}

    def _mask_span(txt: str, pat: re.Pattern[str]) -> Tuple[str, List[str]]:
        hits: List[str] = []
        def _repl(m: re.Match[str]) -> str:
            hits.append(m.group(0))
            return " ; "
        return pat.sub(_repl, txt), hits

    for clause in _RE_CLAUSE_SPLIT.split(details):
        c = clause.strip()
        if not c:
            continue

        all_mentions = sorted({f"EMD-{int(m.group(1))}" for m in _RE_EMDB_MENTION.finditer(c) if f"EMD-{int(m.group(1))}" != self_emdb_id})
        default_targets = all_mentions if all_mentions else ([ref_accession_id] if ref_accession_id != self_emdb_id else [])

        # Mask phrase-scoped data-source negation/independence WITHOUT discarding non-negated sharing in the same clause!
        c_res, h1 = _mask_span(c, _RE_DIRECT_NEGATED_DERIVED)
        c_res, h2 = _mask_span(c_res, _RE_DIRECT_NEGATED_SHARED)
        c_res, h3 = _mask_span(c_res, _RE_INDEPENDENT_SOURCE_PHRASE)
        neg_hits = h1 + h2 + h3

        res_mentions = sorted({f"EMD-{int(m.group(1))}" for m in _RE_EMDB_MENTION.finditer(c_res) if f"EMD-{int(m.group(1))}" != self_emdb_id})
        pos_targets = res_mentions if res_mentions else ([ref_accession_id] if ref_accession_id != self_emdb_id else [])

        has_pos_direct = bool(_RE_SHARED_DIRECT_OBJECT.search(c_res))
        has_pos_derived = bool(_RE_DERIVED_OR_REREFINED_VERB.search(c_res))
        has_pos_shared = False
        has_ambig_cue = False

        if has_pos_direct:
            has_pos_shared = True
        elif has_pos_derived:
            if res_mentions or _RE_POSITIVE_LINKED_TARGET_REF.search(c_res):
                has_pos_shared = True
            elif not neg_hits:
                # Derived verb with neither an explicit EMDB/linked-source target nor an unrelated/independent explanation
                has_ambig_cue = True
        elif _RE_AMBIGUOUS_LINEAGE_CUE.search(c_res):
            has_ambig_cue = True

        # Symmetric conflict resolution (neither whole-clause negate-wins nor whole-clause positive-wins!)
        if neg_hits and (has_pos_shared or has_ambig_cue):
            rec_c = {
                "ref_emdb_id": ref_accession_id, "targets": default_targets,
                "status": "AMBIGUOUS_CONFLICTING_LINEAGE_SCOPE",
                "neg_hits": neg_hits, "clause": c, "full_details": details,
            }
            ambiguous_records.append(rec_c)
            clause_audit.append({"ref_emdb_id": ref_accession_id, "status": "AMBIGUOUS_CONFLICTING_LINEAGE_SCOPE", "targets": default_targets, "clause": c})
            continue

        if neg_hits:
            negated_targets.update(default_targets)
            clause_audit.append({"ref_emdb_id": ref_accession_id, "status": "EXPLICITLY_NEGATED_OR_INDEPENDENT", "targets": default_targets, "neg_hits": neg_hits, "clause": c})
            continue

        if has_pos_shared:
            confirmed_shared.update(pos_targets)
            clause_audit.append({"ref_emdb_id": ref_accession_id, "status": "CONFIRMED_SHARED", "targets": pos_targets, "clause": c})
            continue

        if has_ambig_cue:
            rec_a = {
                "ref_emdb_id": ref_accession_id, "targets": default_targets,
                "status": "AMBIGUOUS_LINEAGE_CUE", "clause": c, "full_details": details,
            }
            ambiguous_records.append(rec_a)
            clause_audit.append({"ref_emdb_id": ref_accession_id, "status": "AMBIGUOUS_LINEAGE_CUE", "targets": default_targets, "clause": c})
            continue

        clause_audit.append({"ref_emdb_id": ref_accession_id, "status": "UNRELATED_OR_CITATION_NOTE", "clause": c})

    # Cross-clause target conflict check: if the SAME target EMDB is both confirmed AND explicitly negated -> ambiguous!
    conflicting_targets = sorted(confirmed_shared & negated_targets)
    if conflicting_targets:
        for ct in conflicting_targets:
            confirmed_shared.discard(ct)
        ambiguous_records.append({
            "ref_emdb_id": ref_accession_id, "targets": conflicting_targets,
            "status": "AMBIGUOUS_CONFLICTING_LINEAGE_SCOPE",
            "clause": details, "full_details": details,
        })

    return {
        "confirmed_shared_emdbs": confirmed_shared,
        "ambiguous_records": ambiguous_records,
        "clause_audit": clause_audit,
    }


def _parse_unit_length_angstrom_strict(obj: Any) -> Tuple[Optional[Fraction], Optional[str]]:
    if not isinstance(obj, dict):
        return None, "MISSING_UNIT_OBJ"
    val = parse_exact_positive_fraction(obj.get("valueOf_"))
    if val is None:
        return None, "BAD_VALUE"
    unit_raw = obj.get("units")
    if type(unit_raw) is not str:
        return None, "MISSING_UNIT"
    u = unit_raw.strip().lower()
    if u in _ALLOWED_ANGSTROM_UNITS:
        return val, None
    if u in _ALLOWED_NM_UNITS:
        return val * Fraction(10, 1), None
    return None, f"BAD_UNIT:{unit_raw!r}"


def _parse_unit_angle_deg_strict(obj: Any) -> Tuple[Optional[Fraction], Optional[str]]:
    if not isinstance(obj, dict):
        return None, "MISSING_UNIT_OBJ"
    val = parse_exact_positive_fraction(obj.get("valueOf_"))
    if val is None:
        return None, "BAD_VALUE"
    unit_raw = obj.get("units")
    if type(unit_raw) is not str:
        return None, "MISSING_UNIT"
    if unit_raw.strip().lower() not in _ALLOWED_DEG_UNITS:
        return None, f"BAD_ANGLE_UNIT:{unit_raw!r}"
    return val, None


def _parse_mw_kda_exact(obj: Any) -> Tuple[Optional[Fraction], Optional[str]]:
    if not isinstance(obj, dict):
        return None, "MISSING_UNIT_OBJ"
    val = parse_exact_positive_fraction(obj.get("valueOf_"))
    if val is None:
        return None, "BAD_VALUE"
    unit_raw = obj.get("units")
    if type(unit_raw) is not str or not unit_raw.isascii():
        return None, "MISSING_OR_NONASCII_UNIT"
    u = unit_raw.strip().lower()
    if u == "mda":
        return val * Fraction(1000, 1), "MDa"
    if u == "kda":
        return val, "kDa"
    if u == "da":
        return val / Fraction(1000, 1), "Da"
    return None, f"UNKNOWN_MW_UNIT:{unit_raw!r}"


def _extract_positive_copy_strict_7b(val: Any) -> Optional[int]:
    if isinstance(val, dict):
        val = val.get("valueOf_")
    if type(val) is int:
        return val if val >= 1 else None
    if type(val) is str:
        if val.isascii() and _RE_POS_INT_ASCII.fullmatch(val):
            return int(val)
        return None
    return None


def _sym_rel_err(a: Fraction, b: Fraction) -> Fraction:
    hi = a if a >= b else b
    return abs(a - b) / hi


def _validate_single_map_grid_block(
    blk: Any,
    *,
    label: str,
    expected_ba1_mw_kda: Fraction,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(blk, dict):
        return None, f"EMDB_QC_{label}_NOT_DICT"

    dims_raw = blk.get("dimensions")
    if not isinstance(dims_raw, dict):
        return None, f"EMDB_QC_{label}_MISSING_DIMENSIONS"
    try:
        dim_crs = {ax: strict_pos_int(dims_raw.get(ax), f"{label}_dim_{ax}") for ax in ("col", "row", "sec")}
    except Gate1Card7BError:
        return None, f"EMDB_QC_{label}_BAD_DIMENSIONS"
    if any(v < 16 for v in dim_crs.values()):
        return None, f"EMDB_QC_{label}_DIM_LT_16"

    ao_raw = blk.get("axis_order")
    if not isinstance(ao_raw, dict):
        return None, f"EMDB_QC_{label}_MISSING_AXIS_ORDER"
    ao = {}
    for k in ("fast", "medium", "slow"):
        v = ao_raw.get(k)
        if type(v) is not str or not v.isascii() or v.strip().upper() not in ("X", "Y", "Z"):
            return None, f"EMDB_QC_{label}_BAD_AXIS_ORDER:{k}={v!r}"
        ao[k] = v.strip().upper()
    if set(ao.values()) != {"X", "Y", "Z"}:
        return None, f"EMDB_QC_{label}_AXIS_ORDER_NOT_PERMUTATION:{ao}"

    dim_xyz: Dict[str, int] = {
        ao["fast"]: dim_crs["col"],
        ao["medium"]: dim_crs["row"],
        ao["slow"]: dim_crs["sec"],
    }

    ps_raw = blk.get("pixel_spacing")
    if not isinstance(ps_raw, dict):
        return None, f"EMDB_QC_{label}_MISSING_PIXEL_SPACING"
    px_xyz: Dict[str, Fraction] = {}
    for ax_lo, ax_up in (("x", "X"), ("y", "Y"), ("z", "Z")):
        f_ax, err_ax = _parse_unit_length_angstrom_strict(ps_raw.get(ax_lo))
        if err_ax is not None or f_ax is None:
            return None, f"EMDB_QC_{label}_PIXEL_SPACING_{ax_up}_{err_ax}"
        if f_ax > CARD7B_MAX_EVAL_VOXEL_A:
            return None, f"EMDB_QC_{label}_PIXEL_SPACING_GT_3A:{ax_up}={float(f_ax):.4f}"
        px_xyz[ax_up] = f_ax

    edges_xyz = {ax: Fraction(dim_xyz[ax], 1) * px_xyz[ax] for ax in ("X", "Y", "Z")}
    min_edge = min(edges_xyz.values())
    box_vol = edges_xyz["X"] * edges_xyz["Y"] * edges_xyz["Z"]
    min_vol = Fraction(4 * 1210, 1) * expected_ba1_mw_kda
    if min_edge < CARD7B_MIN_BOX_EDGE_A or box_vol < min_vol:
        return None, f"EMDB_QC_{label}_BOX_EDGE_OR_VOLUME_TOO_SMALL:min_edge={float(min_edge):.2f}A"

    orig_raw = blk.get("origin")
    if not isinstance(orig_raw, dict):
        return None, f"EMDB_QC_{label}_MISSING_ORIGIN"
    try:
        orig_crs = {ax: strict_any_int(orig_raw.get(ax), f"{label}_orig_{ax}") for ax in ("col", "row", "sec")}
    except Gate1Card7BError:
        return None, f"EMDB_QC_{label}_BAD_ORIGIN"

    sp_raw = blk.get("spacing")
    if not isinstance(sp_raw, dict):
        return None, f"EMDB_QC_{label}_MISSING_GRID_SAMPLING_SPACING"
    sp_xyz: Dict[str, int] = {}
    for ax_lo, ax_up in (("x", "X"), ("y", "Y"), ("z", "Z")):
        try:
            sp_xyz[ax_up] = strict_pos_int(sp_raw.get(ax_lo), f"{label}_spacing_{ax_lo}")
        except Gate1Card7BError:
            return None, f"EMDB_QC_{label}_BAD_GRID_SAMPLING_SPACING_{ax_up}"
        if sp_xyz[ax_up] != dim_xyz[ax_up]:
            return None, f"EMDB_QC_{label}_SAMPLING_NE_DIM_{ax_up}:{sp_xyz[ax_up]}!={dim_xyz[ax_up]}"

    cell_raw = blk.get("cell")
    if not isinstance(cell_raw, dict):
        return None, f"EMDB_QC_{label}_MISSING_CELL"
    cell_abc: Dict[str, Fraction] = {}
    for c_k, ax_up in (("a", "X"), ("b", "Y"), ("c", "Z")):
        fc, errc = _parse_unit_length_angstrom_strict(cell_raw.get(c_k))
        if errc is not None or fc is None:
            return None, f"EMDB_QC_{label}_CELL_{c_k.upper()}_{errc}"
        m_times_px = Fraction(sp_xyz[ax_up], 1) * px_xyz[ax_up]
        if _sym_rel_err(fc, m_times_px) > CARD7B_CELL_VS_MPIXEL_MAX_REL:
            return None, f"EMDB_QC_{label}_CELL_VS_MPIXEL_CONFLICT_{ax_up}:{float(fc):.3f}_vs_{float(m_times_px):.3f}"
        eff_vox = fc / Fraction(sp_xyz[ax_up], 1)
        if eff_vox > CARD7B_MAX_EVAL_VOXEL_A:
            return None, f"EMDB_QC_{label}_CELL_OVER_M_GT_3A:{ax_up}={float(eff_vox):.5f}"
        cell_abc[ax_up] = fc
    for ang_k in ("alpha", "beta", "gamma"):
        fa, erra = _parse_unit_angle_deg_strict(cell_raw.get(ang_k))
        if erra is not None or fa is None:
            return None, f"EMDB_QC_{label}_CELL_{ang_k.upper()}_{erra}"
        if abs(fa - Fraction(90, 1)) > CARD7B_CELL_ANGLE_TOL_DEG:
            return None, f"EMDB_QC_{label}_NON_ORTHOGONAL_CELL_{ang_k.upper()}:{float(fa):.4f}"

    return {
        "dim_crs": dim_crs, "dim_xyz": dim_xyz, "axis_order": ao,
        "pixel_spacing_xyz": px_xyz, "edges_xyz": edges_xyz,
        "origin_crs": orig_crs, "spacing_xyz": sp_xyz, "cell_xyz": cell_abc,
    }, None


_EMDB_PROT_VOCAB = frozenset({
    "protein", "proteins", "peptide", "peptides", "protein_or_peptide",
    "polypeptide", "polypeptide(l)", "polypeptide_l", "l_polypeptide",
})
_EMDB_RNA_VOCAB = frozenset({"rna", "polyribonucleotide", "ribonucleic_acid", "rna_molecule"})
_EMDB_DNA_VOCAB = frozenset({"dna", "polydeoxyribonucleotide", "deoxyribonucleic_acid", "dna_rna_hybrid", "rna_dna_hybrid", "hybrid"})
_EMDB_OTHER_VOCAB = frozenset({
    "ligand", "ligands", "small_molecule", "carbohydrate", "oligosaccharide", "polysaccharide",
    "lipid", "other", "other_polymer", "polypeptide(d)", "polypeptide_d", "d_polypeptide", "pna",
})


def _extract_structured_type_token(val: Any) -> Optional[str]:
    if isinstance(val, dict):
        if "valueOf_" in val:
            val = val["valueOf_"]
        else:
            return None
    if type(val) is not str:
        return None
    s = re.sub(r"[\s\-/]+", "_", val.strip().lower()).strip("_")
    return s if s else None


def _classify_emdb_macromol_kind(item: Dict[str, Any], container_key: str) -> Tuple[Optional[str], List[str]]:
    candidates: List[str] = []
    ck = re.sub(r"[\s\-/]+", "_", container_key.strip().lower()).strip("_")
    if ck not in ("macromolecule", "macromolecules", "items"):
        candidates.append(ck)
    for field in ("instance_type", "macromolecule_type", "molecule_type", "entity_type", "type", "sequence_type"):
        if field in item:
            tok = _extract_structured_type_token(item[field])
            if tok is None:
                return None, []
            candidates.append(tok)
    if "sequence" in item and item["sequence"] is not None:
        seq_blk = item["sequence"]
        if not isinstance(seq_blk, dict):
            return None, []
        for sf in ("type", "polymer_type", "molecule_type"):
            if sf in seq_blk:
                tok = _extract_structured_type_token(seq_blk[sf])
                if tok is None:
                    return None, []
                candidates.append(tok)
    if not candidates:
        return None, []
    kinds: Set[str] = set()
    for norm in candidates:
        if norm in _EMDB_PROT_VOCAB:
            kinds.add("PROT")
        elif norm in _EMDB_RNA_VOCAB:
            kinds.add("RNA")
        elif norm in _EMDB_DNA_VOCAB:
            kinds.add("DNA")
        elif norm in _EMDB_OTHER_VOCAB:
            kinds.add("OTHER")
        else:
            return None, sorted(set(candidates))
    if len(kinds) != 1:
        return None, sorted(set(candidates))
    return next(iter(kinds)), sorted(set(candidates))


def verify_emdb_sample_1p1r_and_mw_7b(
    sample: Any,
    *,
    expected_ba1_mw_kda: Fraction,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Strict RC3 §3.3 + §343.4 #5 verification (explicit null enantiomer, full supra coverage & ref copies)."""
    if not isinstance(sample, dict):
        return False, "EMDB_QC_MISSING_SAMPLE", {}

    ml = sample.get("macromolecule_list")
    if not isinstance(ml, dict) or len(ml) == 0:
        return False, "EMDB_QC_UNCERTAIN_MISSING_MACROMOLECULE_LIST", {}

    prot_copies = 0
    rna_copies = 0
    other_copies = 0
    n_items = 0
    macromol_by_id: Dict[int, Dict[str, Any]] = {}
    macromol_copies_by_id: Dict[int, int] = {}
    macromols_all: List[Tuple[Dict[str, Any], int, str]] = []
    type_audit: List[Dict[str, Any]] = []

    for key, val in sorted(ml.items()):
        if not isinstance(val, list):
            return False, f"EMDB_QC_MALFORMED_MACROMOL_KEY:{key}", {}
        for item in val:
            if not isinstance(item, dict):
                return False, f"EMDB_QC_MALFORMED_MACROMOL_ITEM:{key}", {}
            n_items += 1
            nc = _extract_positive_copy_strict_7b(item.get("number_of_copies"))
            if nc is None:
                return False, f"EMDB_QC_UNCERTAIN_MACROMOL_COPY:{item.get('number_of_copies')!r}", {}
            kind, obs_toks = _classify_emdb_macromol_kind(item, key)
            if kind is None:
                return False, f"EMDB_QC_UNCERTAIN_MACROMOL_TYPE:{key}", {"type_audit": type_audit}
            if kind == "PROT":
                # §343.4 #5: if 'enantiomer' key is present (even if explicit null!), value MUST be canonical 'LEVO'!
                if "enantiomer" in item:
                    en = item["enantiomer"]
                    if type(en) is not str or not en.isascii() or en.strip().upper() != "LEVO":
                        return False, f"EMDB_QC_PROTEIN_CHIRALITY_NOT_LEVO:{en!r}", {}
                prot_copies += nc
            elif kind == "RNA":
                rna_copies += nc
            else:
                other_copies += nc
            mid_raw = item.get("macromolecule_id")
            if mid_raw is not None:
                try:
                    mid = strict_pos_int(mid_raw, "macromolecule_id")
                except Gate1Card7BError:
                    return False, f"EMDB_QC_BAD_MACROMOL_ID:{mid_raw!r}", {}
                if mid in macromol_by_id:
                    return False, f"EMDB_QC_DUPLICATE_MACROMOL_ID:{mid}", {}
                macromol_by_id[mid] = item
                macromol_copies_by_id[mid] = nc
            macromols_all.append((item, nc, kind))
            type_audit.append({
                "container_key": key, "macromolecule_id": mid_raw,
                "number_of_copies": nc, "resolved_kind": kind, "observed_type_tokens": obs_toks,
            })

    if n_items == 0:
        return False, "EMDB_QC_UNCERTAIN_EMPTY_MACROMOLECULE_LIST", {}
    if other_copies > 0 or prot_copies != 1 or rna_copies != 1:
        return False, f"EMDB_QC_SAMPLE_STOICH_NOT_1P1R:{prot_copies}P_{rna_copies}R_{other_copies}OTHER", {"type_audit": type_audit}

    # §343.4 #5: if supramolecule_list is present, enforce complete IDs, unique root, full ref coverage, and ref copy agreement!
    root_supra: Optional[Dict[str, Any]] = None
    if "supramolecule_list" in sample and sample["supramolecule_list"] is not None:
        sl_blk = sample["supramolecule_list"]
        if not isinstance(sl_blk, dict):
            return False, "EMDB_QC_MALFORMED_SUPRAMOLECULE_LIST_OBJ", {}
        supras = sl_blk.get("supramolecule")
        if not isinstance(supras, list) or len(supras) == 0:
            return False, "EMDB_QC_MALFORMED_OR_EMPTY_SUPRAMOLECULE_LIST", {}
        supra_by_id: Dict[int, Dict[str, Any]] = {}
        parent_of: Dict[int, int] = {}
        roots: List[int] = []
        referenced_mids: List[int] = []
        for sup in supras:
            if not isinstance(sup, dict) or len(sup) == 0:
                return False, "EMDB_QC_MALFORMED_OR_EMPTY_SUPRAMOLECULE_ITEM", {}
            if "number_of_copies" in sup:
                nc_s = _extract_positive_copy_strict_7b(sup["number_of_copies"])
                if nc_s != 1:
                    return False, f"EMDB_QC_SAMPLE_SUPRAMOL_COPY_CONFLICT:{sup['number_of_copies']!r}", {}
            try:
                sid = strict_pos_int(sup.get("supramolecule_id"), "supramolecule_id")
                par = strict_nonneg_int(sup.get("parent"), "supra_parent")
            except Gate1Card7BError:
                return False, "EMDB_QC_MISSING_OR_BAD_SUPRAMOL_ID_OR_PARENT", {}
            if sid in supra_by_id:
                return False, f"EMDB_QC_DUPLICATE_SUPRAMOL_ID:{sid}", {}
            supra_by_id[sid] = sup
            parent_of[sid] = par
            if par == 0:
                roots.append(sid)
            s_ml = sup.get("macromolecule_list")
            if s_ml is not None:
                if not isinstance(s_ml, dict):
                    return False, "EMDB_QC_MALFORMED_SUPRA_MACROMOL_LIST", {}
                s_mms = s_ml.get("macromolecule")
                if not isinstance(s_mms, list):
                    return False, "EMDB_QC_MALFORMED_SUPRA_MACROMOL_ITEMS", {}
                for sm in s_mms:
                    if not isinstance(sm, dict):
                        return False, "EMDB_QC_MALFORMED_SUPRA_MACROMOL_REF", {}
                    try:
                        rmid = strict_pos_int(sm.get("macromolecule_id"), "ref_mid")
                    except Gate1Card7BError:
                        return False, f"EMDB_QC_BAD_SUPRA_MACROMOL_REF_ID:{sm.get('macromolecule_id')!r}", {}
                    if "number_of_copies" in sm:
                        ref_cp = _extract_positive_copy_strict_7b(sm["number_of_copies"])
                        if ref_cp is None or (rmid in macromol_copies_by_id and ref_cp != macromol_copies_by_id[rmid]):
                            return False, f"EMDB_QC_SUPRA_REF_COPY_CONFLICT:mid={rmid},ref={sm['number_of_copies']!r}", {}
                    referenced_mids.append(rmid)
        if len(roots) != 1:
            return False, f"EMDB_QC_SUPRAMOL_ROOT_COUNT_NE_1:{len(roots)}", {}
        root_supra = supra_by_id[roots[0]]
        for sid in supra_by_id:
            seen_s: Set[int] = set()
            cur = sid
            while cur != 0:
                if cur in seen_s:
                    return False, f"EMDB_QC_SUPRAMOL_CYCLE:{sid}", {}
                seen_s.add(cur)
                par = parent_of.get(cur)
                if par is None or (par != 0 and par not in supra_by_id):
                    return False, f"EMDB_QC_SUPRAMOL_ORPHAN_PARENT:{cur}->{par}", {}
                cur = par
        if not referenced_mids:
            return False, "EMDB_QC_SUPRAMOL_MISSING_ALL_MACROMOL_REFS", {}
        if len(set(referenced_mids)) != len(referenced_mids):
            return False, "EMDB_QC_SUPRAMOL_DUPLICATE_MACROMOL_REF", {}
        if len(macromol_by_id) != n_items or set(referenced_mids) != set(macromol_by_id.keys()):
            return False, f"EMDB_QC_SUPRAMOL_MACROMOL_REF_MISMATCH:{sorted(referenced_mids)}!={sorted(macromol_by_id.keys())}", {}

    # Unambiguous 3-container exact-Fraction MW verification
    mw_sources: Dict[str, Fraction] = {}
    mw_absent: List[str] = []

    def _parse_mw_container(blk_val: Any, prefix: str) -> Optional[str]:
        if blk_val is None:
            mw_absent.extend([f"{prefix}.theoretical", f"{prefix}.experimental"])
            return None
        if not isinstance(blk_val, dict):
            return f"EMDB_QC_MALFORMED_MW_CONTAINER:{prefix}"
        for kind_k in ("theoretical", "experimental"):
            if kind_k not in blk_val or blk_val[kind_k] is None:
                mw_absent.append(f"{prefix}.{kind_k}")
                continue
            val_f, unit_or_err = _parse_mw_kda_exact(blk_val[kind_k])
            if val_f is None:
                return f"EMDB_QC_INVALID_MW:{prefix}.{kind_k}:{unit_or_err}"
            mw_sources[f"{prefix}.{kind_k}"] = val_f
        return None

    err_c1 = _parse_mw_container(sample.get("molecular_weight"), "sample")
    if err_c1:
        return False, err_c1, {}
    err_c2 = _parse_mw_container(root_supra.get("molecular_weight") if root_supra is not None else None, "root_supramolecule")
    if err_c2:
        return False, err_c2, {}

    for kind_k in ("theoretical", "experimental"):
        n_present = 0
        total_kda = Fraction(0, 1)
        for item, nc, _ in macromols_all:
            mmw = item.get("molecular_weight")
            if mmw is None:
                continue
            if not isinstance(mmw, dict):
                return False, "EMDB_QC_MALFORMED_MACROMOL_MW_CONTAINER", {}
            if kind_k not in mmw or mmw[kind_k] is None:
                continue
            val_f, unit_or_err = _parse_mw_kda_exact(mmw[kind_k])
            if val_f is None:
                return False, f"EMDB_QC_INVALID_MACROMOL_MW:{kind_k}:{unit_or_err}", {}
            n_present += 1
            total_kda += Fraction(nc, 1) * val_f
        if n_present == 0:
            mw_absent.append(f"macromolecule_sum.{kind_k}")
        elif n_present == len(macromols_all):
            mw_sources[f"macromolecule_sum.{kind_k}"] = total_kda
        else:
            return False, f"EMDB_QC_PARTIAL_MACROMOL_MW_SUM:{kind_k}:{n_present}/{len(macromols_all)}", {}

    if not mw_sources:
        return False, "EMDB_QC_UNCERTAIN_NO_COMPLETE_MW_SOURCE", {"mw_absent": mw_absent}

    src_keys = sorted(mw_sources.keys())
    for i in range(len(src_keys)):
        k1, v1 = src_keys[i], mw_sources[src_keys[i]]
        r_ba1 = v1 / expected_ba1_mw_kda
        if r_ba1 < CARD7B_MW_RATIO_MIN or r_ba1 > CARD7B_MW_RATIO_MAX:
            return False, f"EMDB_QC_MW_VS_BA1_INCONSISTENT:{k1}:ratio={float(r_ba1):.4f}", {}
        for j in range(i + 1, len(src_keys)):
            k2, v2 = src_keys[j], mw_sources[src_keys[j]]
            r_pair = v1 / v2
            if r_pair < CARD7B_MW_RATIO_MIN or r_pair > CARD7B_MW_RATIO_MAX:
                return False, f"EMDB_QC_MW_CROSS_SOURCE_CONFLICT:{k1}_vs_{k2}:ratio={float(r_pair):.4f}", {}

    pref_order = (
        "sample.theoretical", "root_supramolecule.theoretical", "macromolecule_sum.theoretical",
        "sample.experimental", "root_supramolecule.experimental", "macromolecule_sum.experimental",
    )
    primary_key = next(k for k in pref_order if k in mw_sources)
    primary_mw = mw_sources[primary_key]
    return True, "OK_1P1R_AND_MW", {
        "type_audit": type_audit,
        "mw_primary_source": primary_key,
        "mw_primary_kda_exact": str(primary_mw),
        "mw_primary_kda": round(float(primary_mw), 6),
        "mw_ratio_over_ba1": round(float(primary_mw / expected_ba1_mw_kda), 6),
        "mw_all_sources_kda_exact": {k: str(v) for k, v in sorted(mw_sources.items())},
        "mw_absent_sources": sorted(mw_absent),
    }


def validate_and_extract_emdb_provenance(emdb_id: str, ed: Any) -> Dict[str, Any]:
    """
    §343.4 #2, §345.2 #1–#3: Strictly validates EMDB response identity, required top-level structure,
    AND container types BEFORE conflict graph clustering! Malformed dicts-as-lists (e.g., other_db_list.db_reference),
    empty dicts, or wrong emdb_id -> `parsed_ok = False` -> fail-closed HALT on primary R2!
    Also computes per-link `provenance_metadata_complete` (site, ISO date, authors, microscopes, number_images_used).
    """
    want_id = emdb_id.upper()
    if not isinstance(ed, dict) or not ed:
        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_EMPTY_OR_NOT_DICT"}
    got_id = str(ed.get("emdb_id") or "").strip().upper()
    if got_id != want_id:
        return {"emdb_id": want_id, "parsed_ok": False, "error": f"EMDB_PROV_RESPONSE_ID_MISMATCH:{got_id}!={want_id}"}
    admin = ed.get("admin")
    xref = ed.get("crossreferences")
    sdet_wrap = ed.get("structure_determination_list")
    if not isinstance(admin, dict) or not isinstance(xref, dict) or not isinstance(sdet_wrap, dict):
        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MISSING_REQUIRED_TOP_SECTIONS"}

    # Strict citation container validation
    cit_list_obj = xref.get("citation_list")
    if cit_list_obj is not None and not isinstance(cit_list_obj, dict):
        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_CITATION_LIST"}
    pc_wrap = cit_list_obj.get("primary_citation") if isinstance(cit_list_obj, dict) else None
    if pc_wrap is not None and not isinstance(pc_wrap, dict):
        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_PRIMARY_CITATION"}
    ct = pc_wrap.get("citation_type") if isinstance(pc_wrap, dict) else None
    if ct is not None and not isinstance(ct, dict):
        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_CITATION_TYPE"}
    pmids: Set[str] = set()
    dois: Set[str] = set()
    if isinstance(ct, dict):
        ext_refs = ct.get("external_references")
        if ext_refs is not None:
            if not isinstance(ext_refs, list):
                return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_EXT_REFS"}
            for er in ext_refs:
                if not isinstance(er, dict):
                    return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_EXT_REF_ITEM"}
                t = str(er.get("type_") or "").strip().upper()
                v = er.get("valueOf_")
                if t == "PUBMED":
                    pm = normalize_pmid(v)
                    if pm:
                        pmids.add(pm)
                elif t == "DOI":
                    di = normalize_doi(v)
                    if di:
                        dois.add(di)
    if len(pmids) > 1 or len(dois) > 1:
        cit_status = "CONFLICT"
    elif pmids or dois:
        cit_status = "OK"
    elif isinstance(ct, dict) and ct.get("published") is False:
        cit_status = "NO_CITATION"
    else:
        cit_status = "UNKNOWN"

    # §345.2 #1 & §347.3 A: Strict other_db_list container check + unified 4-state lineage classifier!
    shared_lineage_emdbs: Set[str] = set()
    ambiguous_lineage_refs: List[Dict[str, Any]] = []
    lineage_clause_audit: List[Dict[str, Any]] = []
    odb_wrap = xref.get("other_db_list")
    if odb_wrap is not None:
        if not isinstance(odb_wrap, dict):
            return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_OTHER_DB_LIST"}
        odb = odb_wrap.get("db_reference")
        if odb is not None:
            if not isinstance(odb, list):
                return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_OTHER_DB_REFERENCE_NOT_LIST"}
            for ref in odb:
                if not isinstance(ref, dict):
                    return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_OTHER_DB_REFERENCE_ITEM"}
                dbn = str(ref.get("db_name") or "").strip().upper()
                det = str(ref.get("details") or "").strip()
                aid = str(ref.get("accession_id") or "").strip().upper()
                if dbn == "EMDB":
                    if parse_emdb_numeric_id(aid) is None:
                        return {"emdb_id": want_id, "parsed_ok": False, "error": f"EMDB_PROV_BAD_OTHER_DB_EMDB_ID:{aid!r}"}
                    if aid == want_id:
                        continue
                    lc = _classify_emdb_other_db_lineage(det, aid, want_id)
                    shared_lineage_emdbs.update(lc["confirmed_shared_emdbs"])
                    ambiguous_lineage_refs.extend(lc["ambiguous_records"])
                    lineage_clause_audit.extend(lc["clause_audit"])

    # §345.2 #3: Strict pdb_list container check + shared explicit FULLOVERLAP check (conflict-aware!)
    pdb_fulloverlap: Set[str] = set()
    pdb_partial_or_other: Dict[str, List[str]] = defaultdict(list)
    pl_wrap = xref.get("pdb_list")
    if pl_wrap is not None:
        if not isinstance(pl_wrap, dict):
            return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_PDB_LIST"}
        pl = pl_wrap.get("pdb_reference")
        if pl is not None:
            if not isinstance(pl, list):
                return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_PDB_REFERENCE_NOT_LIST"}
            for pref in pl:
                if not isinstance(pref, dict):
                    return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_PDB_REFERENCE_ITEM"}
                pid = str(pref.get("pdb_id") or "").strip().upper()
                if not pid:
                    return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_EMPTY_PDB_REF_ID"}
                is_fo, reason_if = _classify_pdb_reference_in_frame(pref)
                if is_fo:
                    pdb_fulloverlap.add(pid)
                else:
                    pdb_partial_or_other[pid].append(reason_if)
    # Conflict check: if any PDB appears with both FULLOVERLAP and non-FULLOVERLAP, demote out of fulloverlap!
    for pid_c in list(pdb_fulloverlap):
        if pid_c in pdb_partial_or_other:
            pdb_fulloverlap.discard(pid_c)
            pdb_partial_or_other[pid_c].append("CONFLICTING_FULL_AND_NONFULL_REFS")

    sites_obj = admin.get("sites")
    if sites_obj is not None and not isinstance(sites_obj, dict):
        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_SITES"}
    raw_site = sites_obj.get("deposition") if isinstance(sites_obj, dict) else None
    dep_site = raw_site.strip() if (type(raw_site) is str and raw_site.strip()) else None

    kdates_obj = admin.get("key_dates")
    if kdates_obj is not None and not isinstance(kdates_obj, dict):
        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_KEY_DATES"}
    raw_ddate = kdates_obj.get("deposition") if isinstance(kdates_obj, dict) else None
    dep_date_parsed = parse_strict_iso_day(raw_ddate)
    dep_date = dep_date_parsed.isoformat() if dep_date_parsed is not None else None

    authors: List[str] = []
    al_wrap = admin.get("authors_list")
    if al_wrap is not None:
        if not isinstance(al_wrap, dict):
            return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_AUTHORS_LIST"}
        al = al_wrap.get("author")
        if al is not None:
            if not isinstance(al, list):
                return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_AUTHOR_NOT_LIST"}
            for a in al:
                if not isinstance(a, dict):
                    return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_AUTHOR_ITEM"}
                if type(a.get("valueOf_")) is str and a["valueOf_"].strip():
                    authors.append(a["valueOf_"].strip())

    microscopes: List[str] = []
    n_imgs: List[int] = []
    sd_list = sdet_wrap.get("structure_determination")
    if not isinstance(sd_list, list):
        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_STRUCT_DET_LIST"}
    for sd in sd_list:
        if not isinstance(sd, dict):
            return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_STRUCT_DET_ITEM"}
        ml_wrap = sd.get("microscopy_list")
        if ml_wrap is not None:
            if not isinstance(ml_wrap, dict):
                return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_MICROSCOPY_LIST"}
            mlist = ml_wrap.get("microscopy")
            if mlist is not None:
                if not isinstance(mlist, list):
                    return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_MICROSCOPY_NOT_LIST"}
                for m in mlist:
                    if not isinstance(m, dict):
                        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_MICROSCOPY_ITEM"}
                    if type(m.get("microscope")) is str and m["microscope"].strip():
                        microscopes.append(m["microscope"].strip())
        ip_list = sd.get("image_processing")
        if ip_list is not None:
            if not isinstance(ip_list, list):
                return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_IMAGE_PROC_NOT_LIST"}
            for ip in ip_list:
                if not isinstance(ip, dict):
                    return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_IMAGE_PROC_ITEM"}
                fr = ip.get("final_reconstruction")
                if fr is not None:
                    if not isinstance(fr, dict):
                        return {"emdb_id": want_id, "parsed_ok": False, "error": "EMDB_PROV_MALFORMED_FINAL_RECON"}
                    ni = fr.get("number_images_used")
                    if type(ni) is int and ni > 0:
                        n_imgs.append(ni)
                    elif type(ni) is str and _RE_POS_INT_ASCII.fullmatch(ni):
                        n_imgs.append(int(ni))

    missing_prov_fields: List[str] = []
    if dep_site is None:
        missing_prov_fields.append("deposition_site")
    if dep_date is None:
        missing_prov_fields.append("deposition_date")
    if not authors:
        missing_prov_fields.append("authors")
    if not microscopes:
        missing_prov_fields.append("microscopes")
    if not n_imgs:
        missing_prov_fields.append("number_images_used")
    prov_complete = (len(missing_prov_fields) == 0)

    return {
        "emdb_id": want_id,
        "parsed_ok": True,
        "error": None,
        "emdb_entry_version": ed.get("version"),
        "provenance_metadata_complete": prov_complete,
        "missing_provenance_fields": missing_prov_fields,
        "citation_status": cit_status,
        "pmids": sorted(pmids),
        "dois": sorted(dois),
        "shared_lineage_emdb_ids": sorted(shared_lineage_emdbs),
        "ambiguous_lineage_refs": ambiguous_lineage_refs,
        "lineage_clause_audit": lineage_clause_audit,
        "pdb_fulloverlap_ids": sorted(pdb_fulloverlap),
        "pdb_non_fulloverlap_refs": {k: sorted(v) for k, v in sorted(pdb_partial_or_other.items())},
        "deposition_site": dep_site,
        "deposition_date": dep_date,
        "authors": authors,
        "microscopes": sorted(set(microscopes)),
        "number_images_used": sorted(set(n_imgs)),
    }


def evaluate_emdb_entry_qc_7b(
    emdb_id: str,
    ed: Dict[str, Any],
    *,
    expected_pdb_id: str,
    expected_ba1_mw_kda: Fraction,
) -> Dict[str, Any]:
    if not isinstance(ed, dict):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MALFORMED_JSON"}
    emdb_num = parse_emdb_numeric_id(emdb_id)
    if emdb_num is None:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_INVALID_EMDB_ID"}
    resp_id = str(ed.get("emdb_id") or "").strip().upper()
    if resp_id != emdb_id.upper():
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_RESPONSE_ID_MISMATCH:{resp_id}"}

    map_blk = ed.get("map")
    if not isinstance(map_blk, dict):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MISSING_MAP_BLOCK"}
    prim_map_file = str(map_blk.get("file") or "").strip()
    if prim_map_file.lower() != f"emd_{emdb_num}.map.gz":
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_PRIMARY_MAP_FILE_MISMATCH:{prim_map_file}"}

    hlist = ((ed.get("interpretation") or {}).get("half_map_list") or {}).get("half_map") or []
    if not isinstance(hlist, list) or len(hlist) != 2:
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_HALF_MAP_COUNT_NE_2:{len(hlist) if isinstance(hlist, list) else 'bad'}"}
    pat_hm = re.compile(rf"^emd_{emdb_num}_half_map_([12])\.map\.gz$", re.IGNORECASE | re.ASCII)
    hm_by_role: Dict[str, Dict[str, Any]] = {}
    for h in hlist:
        if not isinstance(h, dict):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_HALF_MAP_MALFORMED_ITEM"}
        fn = str(h.get("file") or "").strip()
        m = pat_hm.fullmatch(fn)
        if not m:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_HALF_MAP_NOT_OFFICIAL_MAP_GZ_PAIR:{fn}"}
        role = m.group(1)
        if role in hm_by_role:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_DUPLICATE_HALF_MAP_ROLE:{role}"}
        hm_by_role[role] = h
    if set(hm_by_role.keys()) != {"1", "2"}:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_HALF_MAP_PAIR_NOT_1_AND_2"}

    sd_list = (ed.get("structure_determination_list") or {}).get("structure_determination") or []
    if not isinstance(sd_list, list) or len(sd_list) == 0:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_NO_STRUCT_DET"}

    res_fracs: List[Fraction] = []
    res_methods: List[str] = []
    all_fr_details: List[str] = []
    all_ip_details: List[str] = []
    for sd in sd_list:
        if not isinstance(sd, dict):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MALFORMED_STRUCT_DET"}
        method = str(sd.get("method") or "").strip()
        if method.lower() != "singleparticle":
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_NON_SINGLE_PARTICLE:{method}"}
        ip_list = sd.get("image_processing") or []
        if not isinstance(ip_list, list) or len(ip_list) == 0:
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_NO_IMAGE_PROC"}
        for ip in ip_list:
            if not isinstance(ip, dict):
                return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MALFORMED_IMAGE_PROC"}
            all_ip_details.append(str(ip.get("details") or ""))
            fr = ip.get("final_reconstruction") or {}
            res_obj = fr.get("resolution")
            if not isinstance(res_obj, dict):
                return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_UNCERTAIN_RESOLUTION_MISSING_UNIT_OBJ"}
            res_unit = str(res_obj.get("units") or "").strip().lower()
            if res_unit not in _ALLOWED_ANGSTROM_UNITS:
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_BAD_RESOLUTION_UNIT:{res_unit}"}
            res_frac = parse_exact_positive_fraction(res_obj)
            res_method = str(fr.get("resolution_method") or "").strip()
            if res_frac is None or not _RE_STRICT_FSC0143_METHOD.fullmatch(res_method):
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_UNCERTAIN_OR_NON_FSC0143_METHOD:{res_method}"}
            if res_frac > CARD7B_MAX_FSC0143_RES_A:
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_RESOLUTION_GT_4_5A:{float(res_frac):.6f}"}
            sym = fr.get("applied_symmetry") or {}
            pg = str(sym.get("point_group") or "").strip().upper()
            if pg != "C1" or sym.get("helical_parameters") is not None:
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_NON_C1_OR_HELICAL_SYMMETRY:{pg or 'MISSING'}"}
            res_fracs.append(res_frac)
            res_methods.append(res_method)
            all_fr_details.append(str(fr.get("details") or ""))

    if len(set(res_fracs)) > 1:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_CONFLICTING_MULTI_RECONSTRUCTION_RESOLUTIONS"}
    res_frac_final = res_fracs[0]

    # Global focused/subtracted/local/multibody/composite rejection
    title_txt = str((ed.get("admin") or {}).get("title") or "")
    map_det = (str(map_blk.get("annotation_details") or "") + " " + str(map_blk.get("details") or "")).strip()
    hm1_txt = (str(hm_by_role["1"].get("annotation_details") or "") + " " + str(hm_by_role["1"].get("details") or "")).strip()
    hm2_txt = (str(hm_by_role["2"].get("annotation_details") or "") + " " + str(hm_by_role["2"].get("details") or "")).strip()
    for txt in [title_txt, map_det, hm1_txt, hm2_txt, *all_fr_details, *all_ip_details]:
        if FOCUSED_MAP_RE.search(txt):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_FOCUSED_SUBTRACTED_LOCAL_OR_COMPOSITE_MAP"}

    # Clause-aware negation-safe object-scoped processing & rawness check (§343.4 #4, §345.2 #4)
    c_hm1 = _classify_processing_clauses(hm1_txt, field_scope="half_map")
    c_hm2 = _classify_processing_clauses(hm2_txt, field_scope="half_map")
    if c_hm1["prohibited"]:
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_PROHIBITED_POSTPROC_ON_HALF_MAP_1:{c_hm1['hits']}"}
    if c_hm2["prohibited"]:
        return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_PROHIBITED_POSTPROC_ON_HALF_MAP_2:{c_hm2['hits']}"}

    shared_txts = [title_txt, *all_fr_details, *all_ip_details]
    shared_both_pos = False
    for txt_sh in shared_txts:
        c_sh = _classify_processing_clauses(txt_sh, field_scope="shared")
        if c_sh["prohibited"]:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_AMBIGUOUS_SHARED_FIELD_POSTPROC:{c_sh['hits']}"}
        if c_sh["positive_raw_both_halfmaps"]:
            shared_both_pos = True

    c_prim = _classify_processing_clauses(map_det, field_scope="primary")
    primary_map_postprocessed_flag = bool(c_prim["prohibited"])

    if (c_hm1["positive_raw"] and c_hm2["positive_raw"]) or shared_both_pos:
        half_map_raw_status = "POSITIVE_RAW_EVIDENCE"
    else:
        half_map_raw_status = "UNKNOWN"

    # Strict 3-map grid/axis/pixel_spacing/sampling/cell/origin checks
    g_prim, err_p = _validate_single_map_grid_block(map_blk, label="PRIMARY_MAP", expected_ba1_mw_kda=expected_ba1_mw_kda)
    if err_p or g_prim is None:
        return {"ok": False, "emdb_id": emdb_id, "reason": err_p or "EMDB_QC_PRIMARY_GRID_FAILED"}
    g_h1, err_h1 = _validate_single_map_grid_block(hm_by_role["1"], label="HALF_MAP_1", expected_ba1_mw_kda=expected_ba1_mw_kda)
    if err_h1 or g_h1 is None:
        return {"ok": False, "emdb_id": emdb_id, "reason": err_h1 or "EMDB_QC_HALF1_GRID_FAILED"}
    g_h2, err_h2 = _validate_single_map_grid_block(hm_by_role["2"], label="HALF_MAP_2", expected_ba1_mw_kda=expected_ba1_mw_kda)
    if err_h2 or g_h2 is None:
        return {"ok": False, "emdb_id": emdb_id, "reason": err_h2 or "EMDB_QC_HALF2_GRID_FAILED"}

    for lbl_pair, ga, gb in [("PRIM_VS_H1", g_prim, g_h1), ("PRIM_VS_H2", g_prim, g_h2), ("H1_VS_H2", g_h1, g_h2)]:
        if ga["dim_crs"] != gb["dim_crs"]:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_CROSSMAP_DIM_MISMATCH:{lbl_pair}"}
        if ga["axis_order"] != gb["axis_order"]:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_CROSSMAP_AXIS_ORDER_MISMATCH:{lbl_pair}"}
        if ga["origin_crs"] != gb["origin_crs"]:
            return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_CROSSMAP_ORIGIN_MISMATCH:{lbl_pair}"}
        for ax in ("X", "Y", "Z"):
            if _sym_rel_err(ga["pixel_spacing_xyz"][ax], gb["pixel_spacing_xyz"][ax]) > CARD7B_PIXEL_CROSSMAP_MAX_REL:
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_CROSSMAP_PIXEL_SPACING_MISMATCH:{lbl_pair}:{ax}"}

    # §343.4 #2 & §345.2 #3: Shared strict FULLOVERLAP check (conflict-aware, zero empty/missing upgrade!)
    xref_blk = ed.get("crossreferences")
    pl_blk = xref_blk.get("pdb_list") if isinstance(xref_blk, dict) else None
    pl_refs = pl_blk.get("pdb_reference") if isinstance(pl_blk, dict) else None
    if not isinstance(pl_refs, list):
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MALFORMED_PDB_LIST"}
    matched_fulloverlap = False
    for pref in pl_refs:
        if not isinstance(pref, dict):
            return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_MALFORMED_PDB_REF_ITEM"}
        if str(pref.get("pdb_id") or "").strip().upper() == expected_pdb_id.upper():
            is_fo, reason_if = _classify_pdb_reference_in_frame(pref)
            if is_fo:
                matched_fulloverlap = True
            else:
                return {"ok": False, "emdb_id": emdb_id, "reason": f"EMDB_QC_PDB_CROSSREF_NOT_FULLOVERLAP:{reason_if}"}
    if not matched_fulloverlap:
        return {"ok": False, "emdb_id": emdb_id, "reason": "EMDB_QC_PDB_CROSSREF_MISMATCH"}

    sm_ok, sm_reason, sm_audit = verify_emdb_sample_1p1r_and_mw_7b(
        ed.get("sample"), expected_ba1_mw_kda=expected_ba1_mw_kda
    )
    if not sm_ok:
        return {"ok": False, "emdb_id": emdb_id, "reason": sm_reason, "sample_audit": sm_audit}

    return {
        "ok": True,
        "emdb_id": emdb_id.upper(),
        "emdb_num": emdb_num,
        "emdb_entry_version": ed.get("version"),
        "emdb_endpoint_url": f"https://www.ebi.ac.uk/emdb/api/entry/{emdb_id.upper()}",
        "primary_map_file": prim_map_file,
        "half_map_1_file": str(hm_by_role["1"]["file"]).strip(),
        "half_map_2_file": str(hm_by_role["2"]["file"]).strip(),
        "resolution_fsc0143_exact": str(res_frac_final),
        "resolution_fsc0143_A": round(float(res_frac_final), 4),
        "resolution_method": res_methods[0],
        "point_group": "C1",
        "primary_map_postprocessed_flag": primary_map_postprocessed_flag,
        "half_map_raw_status": half_map_raw_status,
        "operational_halfmap_label": "metadata_checked_no_prohibited_halfmap_processing_observed",
        "pixel_spacing_xyz_A": [round(float(g_h1["pixel_spacing_xyz"][ax]), 6) for ax in ("X", "Y", "Z")],
        "dimensions_crs": [g_h1["dim_crs"][ax] for ax in ("col", "row", "sec")],
        "axis_order": g_h1["axis_order"],
        "origin_crs": [g_h1["origin_crs"][ax] for ax in ("col", "row", "sec")],
        "box_edges_xyz_A": [round(float(g_h1["edges_xyz"][ax]), 3) for ax in ("X", "Y", "Z")],
        "sample_and_mw_audit": sm_audit,
    }


# ---------------------------------------------------------------------------
# Strict Positive-Evidence Source Relation & 3-Edge Conflict Graph (§343.4 #1–#3)
# ---------------------------------------------------------------------------

def _collect_entry_citations_and_provenance(
    rec: Dict[str, Any],
    prov_by_emdb: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    emdbs = list(rec.get("emdb_ids") or [])
    provs = [prov_by_emdb[e] for e in emdbs if e in prov_by_emdb and prov_by_emdb[e].get("parsed_ok")]
    all_provs_ok = bool(emdbs) and (len(provs) == len(emdbs))
    # §345.2 #2: EVERY individual linked EMDB MUST itself have complete provenance fields (NEVER pieced across links!)
    all_links_provenance_complete = all_provs_ok and all(bool(p.get("provenance_metadata_complete")) for p in provs)
    missing_prov_by_emdb = {
        p["emdb_id"]: list(p.get("missing_provenance_fields") or [])
        for p in provs if not p.get("provenance_metadata_complete")
    }

    pmids: Set[str] = set()
    dois: Set[str] = set()
    rcsb_p = rec.get("rcsb_citation", {}).get("pmid")
    rcsb_d = rec.get("rcsb_citation", {}).get("doi")
    if rcsb_p:
        pmids.add(rcsb_p)
    if rcsb_d:
        dois.add(rcsb_d)

    cit_conflict = False
    lineage: Set[str] = set()
    ambiguous_lineage_targets: Set[str] = set()
    ambiguous_lineage_records: List[Dict[str, Any]] = []
    authors: Set[str] = set()
    sites: Set[str] = set()
    microscopes: Set[str] = set()
    n_imgs: Set[int] = set()
    for p in provs:
        if p.get("citation_status") == "CONFLICT":
            cit_conflict = True
        pmids.update(p.get("pmids") or [])
        dois.update(p.get("dois") or [])
        lineage.update(p.get("shared_lineage_emdb_ids") or [])
        for arec in (p.get("ambiguous_lineage_refs") or []):
            ambiguous_lineage_records.append(arec)
            ambiguous_lineage_targets.update(arec.get("targets") or [])
        authors.update(a.lower() for a in (p.get("authors") or []))
        if p.get("deposition_site"):
            sites.add(p["deposition_site"])
        microscopes.update(p.get("microscopes") or [])
        n_imgs.update(p.get("number_images_used") or [])
    if len(pmids) > 1 or len(dois) > 1:
        cit_conflict = True

    return {
        "emdbs": set(emdbs),
        "all_provs_ok": all_provs_ok,
        "all_links_provenance_complete": all_links_provenance_complete,
        "missing_prov_by_emdb": missing_prov_by_emdb,
        "pmids": pmids,
        "dois": dois,
        "cit_conflict": cit_conflict,
        "lineage": lineage,
        "ambiguous_lineage_targets": ambiguous_lineage_targets,
        "ambiguous_lineage_records": ambiguous_lineage_records,
        "authors": authors,
        "sites": sites,
        "microscopes": microscopes,
        "n_imgs": n_imgs,
    }


def classify_pairwise_source_relation(
    pdb_a: str,
    pdb_b: str,
    rec_a: Dict[str, Any],
    rec_b: Dict[str, Any],
    prov_by_emdb: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    §343.4 #3 & §345.2 #2:
      - `CONFIRMED_SHARED` checked first (shared linked EMDB or verified shared lineage);
      - `shared_primary_citation` computed independently from normalized PMID/DOI overlap only;
      - Per-link provenance completeness required on EVERY linked EMDB of BOTH entries BEFORE
        `CONFIRMED_DISTINCT` (different PMIDs/DOIs NEVER bypass missing per-link provenance!).
    """
    ia = _collect_entry_citations_and_provenance(rec_a, prov_by_emdb)
    ib = _collect_entry_citations_and_provenance(rec_b, prov_by_emdb)

    shared_pmids = sorted(ia["pmids"] & ib["pmids"])
    shared_dois = sorted(ia["dois"] & ib["dois"])
    shared_cit = bool(shared_pmids or shared_dois)

    shared_emdbs = sorted(ia["emdbs"] & ib["emdbs"])
    if shared_emdbs:
        return {
            "relation": "CONFIRMED_SHARED",
            "reason": f"shared_linked_emdb:{shared_emdbs}",
            "shared_primary_citation": shared_cit,
            "shared_pmids": shared_pmids,
            "shared_dois": shared_dois,
        }

    shared_lin = sorted((ia["emdbs"] & ib["lineage"]) | (ib["emdbs"] & ia["lineage"]) | (ia["lineage"] & ib["lineage"]))
    if shared_lin:
        return {
            "relation": "CONFIRMED_SHARED",
            "reason": f"shared_verified_reconstruction_lineage:{shared_lin}",
            "shared_primary_citation": shared_cit,
            "shared_pmids": shared_pmids,
            "shared_dois": shared_dois,
        }

    # §347.3 A: Ambiguous substantive lineage cue between entries blocks CONFIRMED_DISTINCT (NEVER bypassed by diff PMIDs!)
    ambig_overlap = sorted(
        (ia["emdbs"] & ib["ambiguous_lineage_targets"])
        | (ib["emdbs"] & ia["ambiguous_lineage_targets"])
        | (ia["ambiguous_lineage_targets"] & ib["ambiguous_lineage_targets"])
        | (ia["lineage"] & ib["ambiguous_lineage_targets"])
        | (ib["lineage"] & ia["ambiguous_lineage_targets"])
    )
    if ambig_overlap:
        return {
            "relation": "SOURCE_UNKNOWN",
            "reason": f"ambiguous_lineage_cue_blocks_distinct_classification:{ambig_overlap}",
            "ambiguous_lineage_a": ia["ambiguous_lineage_records"],
            "ambiguous_lineage_b": ib["ambiguous_lineage_records"],
            "shared_primary_citation": shared_cit,
            "shared_pmids": shared_pmids,
            "shared_dois": shared_dois,
        }

    if not ia["all_provs_ok"] or not ib["all_provs_ok"]:
        return {
            "relation": "SOURCE_UNKNOWN",
            "reason": "incomplete_emdb_provenance",
            "shared_primary_citation": shared_cit,
            "shared_pmids": shared_pmids,
            "shared_dois": shared_dois,
        }

    if not ia["all_links_provenance_complete"] or not ib["all_links_provenance_complete"]:
        return {
            "relation": "SOURCE_UNKNOWN",
            "reason": "missing_required_per_link_provenance_fields",
            "missing_prov_a": ia["missing_prov_by_emdb"],
            "missing_prov_b": ib["missing_prov_by_emdb"],
            "shared_primary_citation": shared_cit,
            "shared_pmids": shared_pmids,
            "shared_dois": shared_dois,
        }

    if ia["cit_conflict"] or ib["cit_conflict"]:
        return {
            "relation": "SOURCE_UNKNOWN",
            "reason": "citation_conflict_within_entry",
            "shared_primary_citation": shared_cit,
            "shared_pmids": shared_pmids,
            "shared_dois": shared_dois,
        }

    if shared_cit:
        return {
            "relation": "SOURCE_UNKNOWN",
            "reason": "same_primary_citation_without_distinct_dataset_proof",
            "shared_primary_citation": True,
            "shared_pmids": shared_pmids,
            "shared_dois": shared_dois,
        }

    # Criterion A: comparable SAME-TYPE normalized primary citations (ONLY after per-link provenance completeness!)
    comparable_pmid_distinct = bool(ia["pmids"] and ib["pmids"] and not (ia["pmids"] & ib["pmids"]))
    comparable_doi_distinct = bool(ia["dois"] and ib["dois"] and not (ia["dois"] & ib["dois"]))
    if comparable_pmid_distinct or comparable_doi_distinct:
        return {
            "relation": "CONFIRMED_DISTINCT",
            "reason": "comparable_disjoint_primary_citations_and_complete_per_link_provenance",
            "shared_primary_citation": False,
        }

    # Criterion B: complete multi-axis deposition distinctness when NOT blocked by incomparable cross-ID-type citations
    ia_has_cit = bool(ia["pmids"] or ia["dois"])
    ib_has_cit = bool(ib["pmids"] or ib["dois"])
    if (
        not (ia_has_cit and ib_has_cit)
        and ia["authors"] and ib["authors"] and not (ia["authors"] & ib["authors"])
        and ia["sites"] and ib["sites"] and not (ia["sites"] & ib["sites"])
        and ia["microscopes"] and ib["microscopes"]
        and ia["n_imgs"] and ib["n_imgs"] and not (ia["n_imgs"] & ib["n_imgs"])
    ):
        return {
            "relation": "CONFIRMED_DISTINCT",
            "reason": "disjoint_authors_sites_and_particle_counts_with_complete_per_link_provenance",
            "shared_primary_citation": False,
        }

    return {
        "relation": "SOURCE_UNKNOWN",
        "reason": "insufficient_comparable_positive_distinct_source_evidence",
        "shared_primary_citation": False,
    }


def build_candidate_conflict_clusters(
    vcand_pdbs: Sequence[str],
    entries_by_pdb: Dict[str, Dict[str, Any]],
    graph_info: Dict[str, Any],
    prov_by_emdb: Dict[str, Dict[str, Any]],
    *,
    prefix: str = "C7B_FAM",
) -> Dict[str, Any]:
    """Strictly 3 RC3 L114–117 conflict edges: (1) shared S-comp, (2) direct Pfam, (3) confirmed shared source."""
    nodes = sorted(set(vcand_pdbs))
    par = {p: p for p in nodes}

    def find(x: str) -> str:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    edge_witnesses: List[Dict[str, Any]] = []

    def union(a: str, b: str, reason: str) -> None:
        if a == b:
            return
        u, v = (a, b) if a <= b else (b, a)
        edge_witnesses.append({"u": u, "v": v, "reason": reason})
        ra, rb = find(u), find(v)
        if ra != rb:
            if ra < rb:
                par[rb] = ra
            else:
                par[ra] = rb

    ek_to_s_comp = graph_info["ek_to_s_comp"]
    eks_by_pdb = graph_info["eks_by_pdb"]
    entity_nodes = graph_info["entity_nodes"]

    by_scomp: Dict[str, List[str]] = defaultdict(list)
    by_pfam: Dict[str, List[str]] = defaultdict(list)
    by_emdb: Dict[str, List[str]] = defaultdict(list)

    for pid in nodes:
        for ek in eks_by_pdb[pid]:
            by_scomp[ek_to_s_comp[ek]].append(pid)
            for pf in entity_nodes[ek]["pfam"]:
                by_pfam[pf].append(pid)
        for em in (entries_by_pdb[pid].get("emdb_ids") or []):
            by_emdb[em].append(pid)

    for sc, pids in sorted(by_scomp.items()):
        uniq = sorted(set(pids))
        for px in uniq[1:]:
            union(uniq[0], px, f"shared_s_comp:{sc}")
    for pf, pids in sorted(by_pfam.items()):
        uniq = sorted(set(pids))
        for px in uniq[1:]:
            union(uniq[0], px, f"direct_shared_pfam:{pf}")
    for em, pids in sorted(by_emdb.items()):
        uniq = sorted(set(pids))
        for px in uniq[1:]:
            union(uniq[0], px, f"shared_linked_emdb:{em}")

    unverifiable_source_pairs: List[Dict[str, str]] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            pa, pb = nodes[i], nodes[j]
            sr = classify_pairwise_source_relation(pa, pb, entries_by_pdb[pa], entries_by_pdb[pb], prov_by_emdb)
            if sr["relation"] == "CONFIRMED_SHARED":
                union(pa, pb, sr["reason"])
            elif sr["reason"] == "incomplete_emdb_provenance":
                unverifiable_source_pairs.append({"pdb_a": pa, "pdb_b": pb, "reason": sr["reason"]})

    comps_raw: Dict[str, List[str]] = defaultdict(list)
    for pid in nodes:
        comps_raw[find(pid)].append(pid)
    comp_list = sorted((sorted(m) for m in comps_raw.values()), key=lambda m: (-len(m), m[0]))
    pdb_to_fam: Dict[str, str] = {}
    fam_members: Dict[str, List[str]] = {}
    for idx, mem in enumerate(comp_list, 1):
        fid = f"{prefix}_{idx:04d}"
        fam_members[fid] = mem
        for m in mem:
            pdb_to_fam[m] = fid

    return {
        "n_vcand_entries": len(nodes),
        "vcand_pdb_ids": nodes,
        "n_conflict_components": len(comp_list),
        "largest_conflict_component_entries": len(comp_list[0]) if comp_list else 0,
        "pdb_to_family_id": pdb_to_fam,
        "family_members": fam_members,
        "edge_witnesses": edge_witnesses,
        "unverifiable_source_pairs": unverifiable_source_pairs,
    }


# ---------------------------------------------------------------------------
# Hardened Global Mismap Derangement Planner (RC3 §4.3)
# ---------------------------------------------------------------------------

def plan_cross_family_mismap_derangement_7b(
    targets: Sequence[Dict[str, Any]],
    *,
    source_relation_matrix: Optional[Dict[Tuple[str, str], str]] = None,
) -> Dict[str, Any]:
    n = len(targets)
    if n < 2:
        return {"status": "UNIDENTIFIED_NO_DERANGEMENT", "assignment": None, "total_log_cost": None}

    seen_tids: Set[str] = set()
    cleaned: List[Dict[str, Any]] = []
    for item in targets:
        tid = item.get("target_id")
        fam = item.get("family_id")
        emdb = item.get("emdb_id")
        tok = item.get("total_tokens")
        if type(tid) is not str or not tid.strip() or tid in seen_tids:
            raise ValueError(f"ERR_INVALID_OR_DUP_TARGET_ID:{tid!r}")
        seen_tids.add(tid)
        if type(fam) is not str or not fam.strip():
            raise ValueError(f"ERR_INVALID_FAMILY_ID:{fam!r}")
        if type(emdb) is not str or not emdb.strip():
            raise ValueError(f"ERR_INVALID_EMDB_ID:{emdb!r}")
        if isinstance(tok, bool) or not isinstance(tok, (int, np.integer)) or int(tok) <= 0:
            raise ValueError(f"ERR_INVALID_TOTAL_TOKENS:{tok!r}")
        cleaned.append({"target_id": tid, "family_id": fam, "emdb_id": emdb, "total_tokens": int(tok)})

    t_sorted = sorted(cleaned, key=lambda x: x["target_id"])
    tids = [x["target_id"] for x in t_sorted]
    fams = [x["family_id"] for x in t_sorted]
    emdbs = [x["emdb_id"] for x in t_sorted]
    toks = [x["total_tokens"] for x in t_sorted]

    allowed = np.zeros((n, n), dtype=bool)
    BIG = 1e12
    cost = np.full((n, n), BIG, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j or fams[i] == fams[j] or emdbs[i] == emdbs[j]:
                continue
            if source_relation_matrix is not None:
                rel = source_relation_matrix.get((tids[i], tids[j]))
                if rel is None:
                    rel = source_relation_matrix.get((tids[j], tids[i]))
                if rel != "CONFIRMED_DISTINCT":
                    continue
            allowed[i, j] = True
            cost[i, j] = math.log(max(toks[i], toks[j]))

    r0, c0 = linear_sum_assignment(cost)
    if not all(allowed[i, j] for i, j in zip(r0, c0)):
        return {"status": "UNIDENTIFIED_NO_DERANGEMENT", "assignment": None, "total_log_cost": None}

    opt_prod = 1
    opt_log_abs = 0.0
    for i, j in zip(r0, c0):
        opt_prod *= max(toks[i], toks[j])
        opt_log_abs += abs(math.log(toks[i] / toks[j]))

    chosen = [-1] * n
    used_cols: Set[int] = set()
    for i in range(n):
        rem_rows = [r for r in range(i + 1, n)]
        for j in range(n):
            if j in used_cols or not allowed[i, j]:
                continue
            rem_cols = [c for c in range(n) if c != j and c not in used_cols]
            if not rem_rows:
                prod_c = 1
                for rr, cc in enumerate(chosen[:i] + [j]):
                    prod_c *= max(toks[rr], toks[cc])
                if prod_c == opt_prod:
                    chosen[i] = j; used_cols.add(j); break
            else:
                sr, sc = linear_sum_assignment(cost[np.ix_(rem_rows, rem_cols)])
                if all(allowed[rem_rows[a], rem_cols[b]] for a, b in zip(sr, sc)):
                    prod_c = 1
                    for rr in range(i):
                        prod_c *= max(toks[rr], toks[chosen[rr]])
                    prod_c *= max(toks[i], toks[j])
                    for a, b in zip(sr, sc):
                        prod_c *= max(toks[rem_rows[a]], toks[rem_cols[b]])
                    if prod_c == opt_prod:
                        chosen[i] = j; used_cols.add(j); break
        if chosen[i] < 0:
            raise RuntimeError(f"ERR_DERANGEMENT_TIEBREAK_FAILED_AT_ROW_{i}")

    if len(set(chosen)) != n or any(chosen[i] == i or not allowed[i, chosen[i]] for i in range(n)):
        raise RuntimeError("ERR_DERANGEMENT_POSTCHECK_FAILED")

    return {
        "status": "OK",
        "assignment": {tids[i]: tids[chosen[i]] for i in range(n)},
        "donor_indices": list(chosen),
        "total_log_cost": round(opt_log_abs, 8),
        "exact_max_token_product": str(opt_prod),
    }


# ---------------------------------------------------------------------------
# Exact v7 Separate RNA Homology Annotation + Real Rfam 14.9 `frozen_dir` (§343.3 #3)
# ---------------------------------------------------------------------------

def _rna_global_align_ident_frac(s1: str, s2: str) -> Tuple[int, int]:
    m, n = len(s1), len(s2)
    if m == 0 or n == 0:
        return 0, max(m, n, 1)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = -i
    for j in range(n + 1):
        dp[0][j] = -j
    for i in range(1, m + 1):
        ci = s1[i - 1]
        row = dp[i]
        prow = dp[i - 1]
        for j in range(1, n + 1):
            sc = prow[j - 1] + (1 if ci == s2[j - 1] else -1)
            up = prow[j] - 1
            lt = row[j - 1] - 1
            row[j] = sc if (sc >= up and sc >= lt) else (up if up >= lt else lt)
    i, j = m, n
    matches = 0
    aln_len = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (1 if s1[i - 1] == s2[j - 1] else -1):
            if s1[i - 1] == s2[j - 1]:
                matches += 1
            aln_len += 1; i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] - 1:
            aln_len += 1; i -= 1
        else:
            aln_len += 1; j -= 1
    return matches, aln_len


def parse_cmscan_rfam_strict(
    tbl_text: str,
    stdout_text: str,
    expected_query_lens: Dict[str, int],
    *,
    cmscan_exit_code: int,
    cmscan_stderr: str = "",
    max_evalue: float = CARD7B_RFAM_MAX_EVALUE,
) -> Dict[str, Dict[str, Any]]:
    """
    Strict v7 L1628–1685 parser (§353.3 #3):
      - Distinguishes `SUBPROCESS_NONZERO_RC` from `OUTPUT_PARSE_OR_VALIDATION_ERROR` (`rc == 0`);
      - Preserves COMPLETE `cmscan_stderr` verbatim (zero 400-char truncation!) + `stderr_sha256`.
    """
    if cmscan_exit_code != 0:
        err_full = str(cmscan_stderr)
        err_sha = sha256_bytes(err_full.encode("utf-8"))
        raise Gate1Card7BError(f"ERR_CMSCAN_SUBPROCESS_NONZERO_RC:{cmscan_exit_code}:stderr_sha256={err_sha}:stderr={err_full}")
    stdout_ne = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    if [i for i, ln in enumerate(stdout_ne) if ln == "[ok]"] != [len(stdout_ne) - 1]:
        raise Gate1Card7BError("ERR_CMSCAN_PARSE_STDOUT_MISSING_TERMINAL_OK")
    exec_q: Dict[str, int] = {}
    for ln in stdout_ne:
        m = _RE_CMSCAN_QUERY.match(ln)
        if m:
            qid, ql = m.group(1), int(m.group(2))
            if qid in exec_q:
                raise Gate1Card7BError(f"ERR_CMSCAN_PARSE_DUP_QUERY:{qid}")
            exec_q[qid] = ql
    if exec_q != expected_query_lens:
        raise Gate1Card7BError(f"ERR_CMSCAN_PARSE_QUERY_COVERAGE_MISMATCH:{exec_q}!={expected_query_lens}")

    tbl_ne = [ln.strip() for ln in tbl_text.splitlines() if ln.strip()]
    if [i for i, ln in enumerate(tbl_ne) if ln == "# [ok]"] != [len(tbl_ne) - 1]:
        raise Gate1Card7BError("ERR_CMSCAN_PARSE_TBLOUT_MISSING_TERMINAL_OK")

    hits_by_q: Dict[str, Dict[str, float]] = {q: {} for q in expected_query_lens}
    for s in tbl_ne[:-1]:
        if s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) < 18:
            raise Gate1Card7BError("ERR_CMSCAN_PARSE_TBLOUT_MALFORMED_ROW")
        acc, qname, inc = toks[1], toks[2], toks[16]
        if not _RE_RFAM_ACC.fullmatch(acc) or inc not in ("!", "?"):
            raise Gate1Card7BError(f"ERR_CMSCAN_PARSE_BAD_ROW_TOKENS:{acc}/{inc}")
        sc_f, ev_f = float(toks[14]), float(toks[15])
        if (not math.isfinite(sc_f)) or (not math.isfinite(ev_f)) or ev_f < 0.0:
            raise Gate1Card7BError("ERR_CMSCAN_PARSE_NONFINITE_SCORE_OR_EVALUE")
        if qname not in expected_query_lens:
            raise Gate1Card7BError(f"ERR_CMSCAN_PARSE_UNEXPECTED_QUERY_ID:{qname}")
        if ev_f <= max_evalue:
            prev = hits_by_q[qname].get(acc)
            if prev is None or ev_f < prev:
                hits_by_q[qname][acc] = ev_f

    return {
        q: {
            "status": "RFAM_HIT_NONEMPTY" if hits_by_q[q] else "RFAM_CONFIRMED_ZERO_HITS",
            "rfam_accessions": sorted(hits_by_q[q].keys()),
            "best_evalue_by_acc": {k: hits_by_q[q][k] for k in sorted(hits_by_q[q].keys())},
            "stdout_query_len_verified": expected_query_lens[q],
        }
        for q in expected_query_lens
    }


def _wrap_fasta_record(uid: str, seq: str, width: int = 80) -> str:
    lines = [seq[i : i + width] for i in range(0, len(seq), width)]
    return f">{uid}\n" + "\n".join(lines) + "\n"


def _sanitize_hist80_rna_for_cmscan(raw_seq: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Maps non-IUPAC chars outside Infernal's 18-letter RNA alphabet -> 'N' with COMPLETE per-position audit."""
    clean = re.sub(r"\s+", "", str(raw_seq)).upper()
    out_chars: List[str] = []
    repls: List[Dict[str, Any]] = []
    for idx, ch in enumerate(clean):
        if ch in CMSCAN_ACCEPTED_IUPAC_RNA:
            out_chars.append(ch)
        else:
            out_chars.append("N")
            repls.append({"pos": idx, "orig_char": ch, "mapped_to": "N"})
    return "".join(out_chars), repls


def annotate_separate_rna_homology(
    track1_rnas_by_pdb: Dict[str, str],
    exposed80_rnas_by_pdb: Dict[str, List[str]],
    *,
    run_cmscan: bool = True,
    cmscan_bin: Path = PINNED_CMSCAN_BIN,
    cmscan_sha: str = PINNED_CMSCAN_SHA256,
    rfam_ledger_path: Path = PINNED_RFAM_LEDGER,
    rfam_ledger_sha: str = PINNED_RFAM_LEDGER_SHA256,
    cmscan_runner: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """
    Separate descriptive RNA homology table (Pre-Lock v2.0 §2.3 L99; NEVER modifies S/P/G!).
    Closes 100% of Codex #1 §353.3:
      - Track-1 enrolled RNAs: strictly canonical ACGU, fail-closed `cmscan` FIRST.
      - Historical-80 RNAs:
          * `< 10 nt` RNAs explicitly logged in `hist80_short_skipped_rnas` (`RFAM_UNSCREENED_TOO_SHORT_LT_10NT`)
            and propagated into `rfam_unscreened_hist80_pdbs` (audit & per-target) & non-COMPLETED status!
          * Complete untruncated per-position `replacements` + `replacements_sha256` on non-IUPAC sanitization.
          * Complete untruncated `stderr_full` + `stderr_sha256`, distinguishing `SUBPROCESS_NONZERO_RC` vs
            `OUTPUT_PARSE_OR_VALIDATION_ERROR`.
          * Complete `cmscan_invocations_audit` for EVERY batch & isolated invocation; canonical `query_fa_sha256`
            & `tblout_data_rows_sha256` cover ALL adopted queries & adopted result rows across BOTH batch AND
            per-sequence isolated recovery (deduplicated by uid, sorted deterministically; failed queries recorded
            separately via `failed_query_fa_sha256` & `hist80_failed_isolation_audit`).
    """
    if not track1_rnas_by_pdb:
        return {"by_pdb_id": {}, "cmscan_audit": {"status": "SKIPPED_EMPTY_ENROLLED_COHORT"}}
    rfam_hits_by_uid: Dict[str, Dict[str, Any]] = {}
    uid_by_label: Dict[str, str] = {}
    unscreened_hist80_pdbs: Set[str] = set()
    cmscan_audit: Dict[str, Any] = {"status": "SKIPPED_EXPLICIT_FLAG"}
    runner = subprocess.run if cmscan_runner is None else cmscan_runner

    if run_cmscan:
        if not cmscan_bin.is_file() or sha256_file(cmscan_bin) != cmscan_sha.lower():
            raise Gate1Card7BError("ERR_CMSCAN_SHA_MISMATCH")
        if not rfam_ledger_path.is_file() or sha256_file(rfam_ledger_path) != rfam_ledger_sha.lower():
            raise Gate1Card7BError("ERR_RFAM_LEDGER_SHA_MISMATCH")
        rfam_led = json.loads(rfam_ledger_path.read_text(encoding="utf-8"))
        rfam_dir = Path(rfam_led["frozen_dir"])
        led_files = rfam_led["files"]
        verified_cm_shas: Dict[str, str] = {}
        for req_f in REQUIRED_RFAM_CM_FILES:
            fp = rfam_dir / req_f
            if not fp.is_file():
                raise Gate1Card7BError(f"ERR_MISSING_RFAM_FILE_{req_f}")
            exp_sz = int(led_files[req_f]["bytes"])
            exp_sh = str(led_files[req_f]["sha256"]).lower()
            if fp.stat().st_size != exp_sz or sha256_file(fp) != exp_sh:
                raise Gate1Card7BError(f"ERR_RFAM_FILE_INTEGRITY_MISMATCH_{req_f}")
            verified_cm_shas[req_f] = exp_sh

        # 1. Validate & build Track-1 canonical ACGU unique query dict (strict fail-closed!)
        t1_unique_seq: Dict[str, str] = {}
        t1_unique_len: Dict[str, int] = {}
        for p, s in sorted(track1_rnas_by_pdb.items()):
            s_clean = re.sub(r"\s+", "", str(s)).upper()
            if not s_clean or not set(s_clean).issubset(CANONICAL_RNA_4):
                raise Gate1Card7BError(f"ERR_TRACK1_RNA_NON_CANONICAL_ACGU:{p}")
            uid = "RSEQ_" + sha256_bytes(s_clean.encode("utf-8"))[:16]
            if uid in t1_unique_seq and t1_unique_seq[uid] != s_clean:
                raise Gate1Card7BError(f"ERR_RNA_UID_COLLISION:{uid}")
            t1_unique_seq[uid] = s_clean
            t1_unique_len[uid] = len(s_clean)
            uid_by_label[f"T1_{p}"] = uid

        # 2. Build sanitized historical-80 query dict with COMPLETE per-position sanitization & <10nt unscreened logging!
        h80_unique_seq: Dict[str, str] = {}
        h80_unique_len: Dict[str, int] = {}
        h80_uid_to_pdbs: Dict[str, Set[str]] = defaultdict(set)
        sanitization_audit: List[Dict[str, Any]] = []
        short_skipped_hist_rnas: List[Dict[str, Any]] = []
        unsearchable_hist_rnas: List[Dict[str, Any]] = []

        for ep, slist in sorted(exposed80_rnas_by_pdb.items()):
            for idx, s in enumerate(slist):
                s_raw = re.sub(r"\s+", "", str(s)).upper()
                raw_sha = sha256_bytes(s_raw.encode("utf-8"))
                if len(s_raw) < 10:
                    short_skipped_hist_rnas.append({
                        "pdb_id": ep, "entity_idx": idx, "seq_len": len(s_raw),
                        "raw_seq_sha256": raw_sha, "status": "RFAM_UNSCREENED_TOO_SHORT_LT_10NT",
                    })
                    unscreened_hist80_pdbs.add(ep)
                    continue
                s_san, repls = _sanitize_hist80_rna_for_cmscan(s_raw)
                if repls:
                    repls_json = json.dumps(repls, sort_keys=True, ensure_ascii=False).encode("utf-8")
                    sanitization_audit.append({
                        "pdb_id": ep, "entity_idx": idx, "seq_len": len(s_raw),
                        "raw_seq_sha256": raw_sha, "n_chars_mapped_to_N": len(repls),
                        "replacements_sha256": sha256_bytes(repls_json),
                        "replacements": repls,
                    })
                if not any(ch in "ACGUT" for ch in s_san):
                    unsearchable_hist_rnas.append({
                        "pdb_id": ep, "entity_idx": idx, "seq_len": len(s_raw),
                        "raw_seq_sha256": raw_sha, "status": "RFAM_UNSEARCHABLE_NO_CANONICAL_BASES",
                    })
                    unscreened_hist80_pdbs.add(ep)
                    continue
                uid = "RSEQ_" + sha256_bytes(s_san.encode("utf-8"))[:16]
                uid_by_label[f"EXP_{ep}_{idx}"] = uid
                h80_uid_to_pdbs[uid].add(ep)
                if uid not in t1_unique_seq:
                    if uid in h80_unique_seq and h80_unique_seq[uid] != s_san:
                        raise Gate1Card7BError(f"ERR_RNA_UID_COLLISION:{uid}")
                    h80_unique_seq[uid] = s_san
                    h80_unique_len[uid] = len(s_san)

        cmscan_invocations_audit: List[Dict[str, Any]] = []
        adopted_fa_by_uid: Dict[str, str] = {}
        adopted_tbl_rows_by_uid: Dict[str, List[str]] = defaultdict(list)
        failed_fa_by_uid: Dict[str, str] = {}

        def _extract_tbl_data_rows(tbl_txt: str) -> List[str]:
            return [ln for ln in tbl_txt.splitlines() if ln.strip() and not ln.startswith("#")]

        def _exec_cmscan_call(
            td: Path, tag: str, mode: str, seq_map: Dict[str, str], len_map: Dict[str, int]
        ) -> Tuple[Optional[Dict[str, Dict[str, Any]]], Dict[str, Any], Optional[Gate1Card7BError], str]:
            uids_sorted = sorted(seq_map.keys())
            fa = td / f"{tag}.fa"
            fa_txt = "".join(_wrap_fasta_record(u, seq_map[u]) for u in uids_sorted)
            fa.write_text(fa_txt, encoding="utf-8")
            tbl = td / f"{tag}.tblout"
            cmd = [
                str(cmscan_bin), "--rfam", "--nohmmonly", "--cpu", "1",
                "--mxsize", "2048", "--smxsize", "2048",
                "-E", "1e-5", "--incE", "1e-5", "--tblout", str(tbl),
                str(rfam_dir / "Rfam.cm"), str(fa),
            ]
            proc = runner(cmd, capture_output=True, text=True)
            tbl_txt = tbl.read_text(encoding="utf-8") if tbl.is_file() else ""
            stderr_full = str(proc.stderr or "")
            stderr_sha = sha256_bytes(stderr_full.encode("utf-8"))
            tbl_rows = _extract_tbl_data_rows(tbl_txt)
            inv_rec: Dict[str, Any] = {
                "tag": tag,
                "mode": mode,
                "uids": uids_sorted,
                "n_queries": len(uids_sorted),
                "returncode": int(proc.returncode),
                "query_fa_sha256": sha256_bytes(fa_txt.encode("utf-8")),
                "tblout_data_rows_sha256": sha256_bytes("\n".join(tbl_rows).encode("utf-8")),
                "stderr_sha256": stderr_sha,
                "stderr_full": stderr_full,
                "adopted": False,
                "failure_kind": None,
                "error": None,
            }
            try:
                parsed = parse_cmscan_rfam_strict(
                    tbl_txt, proc.stdout, len_map,
                    cmscan_exit_code=proc.returncode, cmscan_stderr=stderr_full,
                )
                inv_rec["adopted"] = True
                cmscan_invocations_audit.append(inv_rec)
                return parsed, inv_rec, None, tbl_txt
            except Gate1Card7BError as exc:
                inv_rec["failure_kind"] = (
                    "SUBPROCESS_NONZERO_RC" if proc.returncode != 0 else "OUTPUT_PARSE_OR_VALIDATION_ERROR"
                )
                inv_rec["error"] = str(exc)
                cmscan_invocations_audit.append(inv_rec)
                return None, inv_rec, exc, tbl_txt

        def _adopt_results(seq_map: Dict[str, str], tbl_txt: str) -> None:
            for u in sorted(seq_map.keys()):
                adopted_fa_by_uid[u] = _wrap_fasta_record(u, seq_map[u])
            for row in _extract_tbl_data_rows(tbl_txt):
                toks = row.split()
                if len(toks) >= 3:
                    adopted_tbl_rows_by_uid[toks[2]].append(row)

        with tempfile.TemporaryDirectory(prefix="c7b_g1v7_cmscan_") as td_s:
            td = Path(td_s)
            # Step A: Track-1 enrolled RNAs FIRST (strict fail-closed!)
            t1_parsed, _, t1_err, t1_tbl_txt = _exec_cmscan_call(td, "track1_rnas", "track1_batch", t1_unique_seq, t1_unique_len)
            if t1_err is not None or t1_parsed is None:
                raise (t1_err if t1_err is not None else Gate1Card7BError("ERR_TRACK1_CMSCAN_FAILED"))
            rfam_hits_by_uid.update(t1_parsed)
            _adopt_results(t1_unique_seq, t1_tbl_txt)

            # Step B: Historical-80 unique RNAs (batch first; per-sequence recovery ONLY if batch fails!)
            h80_batch_failure: Optional[Dict[str, Any]] = None
            h80_failed_isolation: List[Dict[str, Any]] = []
            h80_recovered_via_isolation = False
            if h80_unique_seq:
                h80_parsed, h80_inv, h80_err, h80_tbl_txt = _exec_cmscan_call(td, "hist80_rnas", "hist80_batch", h80_unique_seq, h80_unique_len)
                if h80_err is None and h80_parsed is not None:
                    rfam_hits_by_uid.update(h80_parsed)
                    _adopt_results(h80_unique_seq, h80_tbl_txt)
                else:
                    h80_batch_failure = {
                        "failure_kind": h80_inv["failure_kind"],
                        "returncode": h80_inv["returncode"],
                        "stderr_sha256": h80_inv["stderr_sha256"],
                        "stderr_full": h80_inv["stderr_full"],
                        "error": h80_inv["error"],
                    }
                    for uid in sorted(h80_unique_seq.keys()):
                        one_p, one_inv, one_err, one_tbl_txt = _exec_cmscan_call(
                            td, f"iso_{uid}", "hist80_isolated_single",
                            {uid: h80_unique_seq[uid]}, {uid: h80_unique_len[uid]},
                        )
                        if one_err is None and one_p is not None:
                            rfam_hits_by_uid.update(one_p)
                            _adopt_results({uid: h80_unique_seq[uid]}, one_tbl_txt)
                        else:
                            rfam_hits_by_uid[uid] = {
                                "status": "RFAM_SEARCH_FAILED_UNKNOWN",
                                "rfam_accessions": [],
                                "best_evalue_by_acc": {},
                                "failure_kind": one_inv["failure_kind"],
                                "error": one_inv["error"],
                            }
                            failed_fa_by_uid[uid] = _wrap_fasta_record(uid, h80_unique_seq[uid])
                            aff_pdbs = sorted(h80_uid_to_pdbs[uid])
                            unscreened_hist80_pdbs.update(aff_pdbs)
                            h80_failed_isolation.append({
                                "uid": uid, "pdb_ids": aff_pdbs,
                                "seq_len": h80_unique_len[uid],
                                "sanitized_seq_sha256": sha256_bytes(h80_unique_seq[uid].encode("utf-8")),
                                "failure_kind": one_inv["failure_kind"],
                                "returncode": one_inv["returncode"],
                                "stderr_sha256": one_inv["stderr_sha256"],
                                "stderr_full": one_inv["stderr_full"],
                                "error": one_inv["error"],
                            })
                    if not h80_failed_isolation:
                        h80_recovered_via_isolation = True

            # Canonical deduplicated adopted FASTA & adopted tblout rows across ALL adopted invocations!
            adopted_fa_txt = "".join(adopted_fa_by_uid[u] for u in sorted(adopted_fa_by_uid.keys()))
            adopted_tbl_rows_canonical: List[str] = []
            for u in sorted(adopted_fa_by_uid.keys()):
                adopted_tbl_rows_canonical.extend(adopted_tbl_rows_by_uid.get(u, []))
            failed_fa_txt = "".join(failed_fa_by_uid[u] for u in sorted(failed_fa_by_uid.keys()))

            if h80_failed_isolation or unsearchable_hist_rnas or short_skipped_hist_rnas:
                overall_cm_status = "PARTIAL_HIST80_CMSCAN_EXPLICITLY_UNSCREENED"
            elif h80_recovered_via_isolation:
                overall_cm_status = "COMPLETED_PINNED_RFAM_14_9_VIA_ISOLATED_RECOVERY"
            else:
                overall_cm_status = "COMPLETED_PINNED_RFAM_14_9"

            cmscan_audit = {
                "status": overall_cm_status,
                "frozen_dir": str(rfam_dir),
                "verified_cm_files_sha256": verified_cm_shas,
                "cmscan_mxsize_mb": 2048,
                "cmscan_smxsize_mb": 2048,
                "n_track1_unique_rnas_queried": len(t1_unique_seq),
                "n_hist80_unique_rnas_queried": len(h80_unique_seq),
                "n_unique_rnas_adopted": len(adopted_fa_by_uid),
                "n_unique_rnas_failed": len(failed_fa_by_uid),
                "n_unique_rnas_queried": len(t1_unique_seq) + len(h80_unique_seq),
                "n_hit_nonempty": sum(1 for v in rfam_hits_by_uid.values() if v["status"] == "RFAM_HIT_NONEMPTY"),
                "n_confirmed_zero_hits": sum(1 for v in rfam_hits_by_uid.values() if v["status"] == "RFAM_CONFIRMED_ZERO_HITS"),
                "n_hist80_failed_unknown": len(h80_failed_isolation),
                "n_hist80_short_skipped_lt_10nt": len(short_skipped_hist_rnas),
                "n_hist80_unsearchable_no_bases": len(unsearchable_hist_rnas),
                "hist80_non_iupac_sanitization_audit": sanitization_audit,
                "hist80_short_skipped_rnas": short_skipped_hist_rnas,
                "hist80_unsearchable_rnas_excluded": unsearchable_hist_rnas,
                "hist80_batch_failure": h80_batch_failure,
                "hist80_failed_isolation_audit": h80_failed_isolation,
                "rfam_unscreened_hist80_pdbs": sorted(unscreened_hist80_pdbs),
                "query_fa_sha256": sha256_bytes(adopted_fa_txt.encode("utf-8")),
                "tblout_data_rows_sha256": sha256_bytes("\n".join(adopted_tbl_rows_canonical).encode("utf-8")),
                "n_adopted_tblout_data_rows": len(adopted_tbl_rows_canonical),
                "failed_query_fa_sha256": sha256_bytes(failed_fa_txt.encode("utf-8")) if failed_fa_by_uid else None,
                "cmscan_invocations_audit": cmscan_invocations_audit,
            }

    exp_rfams: Dict[str, Set[str]] = defaultdict(set)
    for lbl, uid in uid_by_label.items():
        if lbl.startswith("EXP_") and uid in rfam_hits_by_uid:
            ep = lbl.split("_")[1]
            exp_rfams[ep].update(rfam_hits_by_uid[uid]["rfam_accessions"])

    out: Dict[str, Any] = {}
    for p, seq in sorted(track1_rnas_by_pdb.items()):
        t_uid = uid_by_label.get(f"T1_{p}")
        t_rfams = set(rfam_hits_by_uid[t_uid]["rfam_accessions"]) if (t_uid and t_uid in rfam_hits_by_uid) else set()
        seq_hits_h80: List[str] = []
        rfam_shared_h80: List[str] = []
        for hp, hseqs in sorted(exposed80_rnas_by_pdb.items()):
            if t_rfams & exp_rfams.get(hp, set()):
                rfam_shared_h80.append(hp)
            for hs in hseqs:
                lo, hi = min(len(seq), len(hs)), max(len(seq), len(hs))
                if hi > 0 and (lo * CARD7B_RNA_MIN_LEN_RATIO_DEN >= hi * CARD7B_RNA_MIN_LEN_RATIO_NUM):
                    mt, al = _rna_global_align_ident_frac(seq, hs)
                    if mt * CARD7B_RNA_MIN_IDENT_DEN >= al * CARD7B_RNA_MIN_IDENT_NUM:
                        seq_hits_h80.append(hp)
                        break
        out[p] = {
            "rfam_hits": sorted(t_rfams),
            "rfam_shared_with_hist80": sorted(set(rfam_shared_h80)),
            "rfam_unscreened_hist80_pdbs": sorted(unscreened_hist80_pdbs),
            "seq_ge70pct_shared_with_hist80": sorted(set(seq_hits_h80)),
        }
    return {"by_pdb_id": out, "cmscan_audit": cmscan_audit}


# ---------------------------------------------------------------------------
# Full End-to-End Card #7B Gate 1 Pipeline (`v2`)
# ---------------------------------------------------------------------------

def run_gate1_card7b_pipeline(
    transport: Callable[[str, Optional[Dict[str, Any]]], Any],
    *,
    snapshot_date: Optional[date] = None,
    ncbi_parents: Optional[Dict[int, int]] = None,
    hist80_ledger: Optional[Dict[str, Any]] = None,
    localrel_mod: Any = None,
    sample_dict_to_features_cls: Any = None,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    mmseqs_sha: str = PINNED_MMSEQS_SHA256,
    run_cmscan: bool = True,
    rows_per_page: int = 500,
    runtime_env_audit: Optional[Dict[str, Any]] = None,
    prelock_binding: Optional[Dict[str, str]] = None,
    current_phase_contacts: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    snap_d = snapshot_date or datetime.now(timezone.utc).date()
    parents = ncbi_parents if ncbi_parents is not None else load_ncbi_nodes_dmp()
    ledger = hist80_ledger if hist80_ledger is not None else load_pinned_historical_80_ledger()

    window_ids, search_meta = fetch_exhaustive_rcsb_rnp_ids(transport, snapshot_date=snap_d, rows_per_page=rows_per_page)
    hist_canonical = set(ledger["historical_80_canonical"])
    frozen_aliases = ledger.get("frozen_aliases_by_canonical") or {}
    frozen_alias_flat = {a for alist in frozen_aliases.values() for a in alist}

    initial_fetch_ids = sorted(set(window_ids) | hist_canonical | frozen_alias_flat)
    raw_entries = fetch_reconciled_graphql_entries(transport, initial_fetch_ids)

    # §343.4 #1: Iterative multi-hop historical obs_spr alias closure to fixed point!
    hist_closure_frontier: Set[str] = set(hist_canonical) | set(frozen_alias_flat)
    hist_closure_rounds = 0
    while True:
        hist_closure_rounds += 1
        if hist_closure_rounds > 32:
            raise Gate1Card7BError("ERR_HIST_ALIAS_CLOSURE_EXCEEDED_MAX_ROUNDS")
        # Expand frontier via any already-fetched entry sharing a bidirectional obs_spr edge with frontier!
        changed = True
        while changed:
            changed = False
            for pid, ent in raw_entries.items():
                raw_obs = ent.get("pdbx_database_PDB_obs_spr")
                if raw_obs is None:
                    continue
                if not isinstance(raw_obs, list):
                    raise Gate1Card7BError(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}")
                for obs in raw_obs:
                    if not isinstance(obs, dict):
                        raise Gate1Card7BError(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}")
                    p_a = obs.get("pdb_id")
                    p_b = obs.get("replace_pdb_id")
                    if not is_clean_nonws_id(p_a) or not is_clean_nonws_id(p_b):
                        raise Gate1Card7BError(f"ERR_MALFORMED_OBS_SPR_RECORD:{pid}:{obs!r}")
                    pa_u, pb_u = str(p_a).upper(), str(p_b).upper()
                    if pa_u in hist_closure_frontier and pb_u not in hist_closure_frontier:
                        hist_closure_frontier.add(pb_u); changed = True
                    elif pb_u in hist_closure_frontier and pa_u not in hist_closure_frontier:
                        hist_closure_frontier.add(pa_u); changed = True
        missing_hist_aliases = sorted(hist_closure_frontier - set(raw_entries.keys()))
        if not missing_hist_aliases:
            break
        raw_entries.update(fetch_reconciled_graphql_entries(transport, missing_hist_aliases))

    parsed_by_pdb = {
        pid: parse_and_screen_entry_metadata_7b(ent, parents, snapshot_date=snap_d)
        for pid, ent in sorted(raw_entries.items())
    }

    graph_info = build_entity_level_protein_graph_7b(
        parsed_by_pdb,
        hist_canonical,
        frozen_aliases,
        mmseqs_bin=mmseqs_bin,
        mmseqs_sha=mmseqs_sha,
    )

    rule_keys = (
        "R1_S_H_union_P_H",
        "R2_S_H_union_S_P_S_H_PRIMARY",
        "R3_FULL_ENTITY_S_U_P_CLOSURE",
        "R4_SAME_SNAPSHOT_WHOLE_PDB_PROJECTION",
    )
    PRIMARY_RULE = "R2_S_H_union_S_P_S_H_PRIMARY"

    vcand_by_rule: Dict[str, List[str]] = {}
    for rk in rule_keys:
        exp_set = graph_info["exposed_pdbs_by_rule"][rk]
        q_set = graph_info["quarantined_pdbs"]
        vc = []
        for pid in window_ids:
            rec = parsed_by_pdb[pid]
            if not rec["post_2025_07_01"]:
                continue
            if pid in exp_set or pid in q_set:
                continue
            if rec["pre_vcand_status"] == "PASS_PRE_VCAND_1P1R":
                vc.append(pid)
        vcand_by_rule[rk] = sorted(vc)

    primary_vcand_set = set(vcand_by_rule[PRIMARY_RULE])
    primary_linked_emdbs: Set[str] = set()
    all_linked_emdbs: Set[str] = set()
    for pid in primary_vcand_set:
        if parsed_by_pdb[pid]["malformed_emdb_ids"]:
            raise Gate1Card7BError(f"ERR_PRIMARY_VCAND_MALFORMED_EMDB_ID:{pid}:{parsed_by_pdb[pid]['malformed_emdb_ids']}")
        primary_linked_emdbs.update(parsed_by_pdb[pid]["emdb_ids"])
    for rk in rule_keys:
        for pid in vcand_by_rule[rk]:
            all_linked_emdbs.update(parsed_by_pdb[pid]["emdb_ids"])

    # §343.4 #2 & §343.5: validate EMDB response identity/structure BEFORE conflict graph; NEVER swallow ClashProxyError!
    emdb_raw_cache: Dict[str, Any] = {}
    emdb_fetch_failed: Dict[str, str] = {}
    emdb_prov_cache: Dict[str, Dict[str, Any]] = {}
    for eid in sorted(all_linked_emdbs, key=lambda s: parse_emdb_numeric_id(s) or 0):
        url_e = f"https://www.ebi.ac.uk/emdb/api/entry/{eid}"
        try:
            ed = transport(url_e, None)
        except ClashProxyError:
            raise
        except Exception as exc:
            if eid in primary_linked_emdbs:
                raise Gate1Card7BError(f"ERR_PRIMARY_VCAND_EMDB_FETCH_FAILED:{eid}:{exc}") from exc
            emdb_fetch_failed[eid] = f"FETCH_ERROR:{exc}"
            emdb_prov_cache[eid] = {"emdb_id": eid, "parsed_ok": False, "error": f"FETCH_ERROR:{exc}"}
            continue

        prov = validate_and_extract_emdb_provenance(eid, ed)
        if not prov["parsed_ok"]:
            if eid in primary_linked_emdbs:
                raise Gate1Card7BError(f"ERR_PRIMARY_VCAND_EMDB_BAD_RESPONSE:{eid}:{prov['error']}")
            emdb_fetch_failed[eid] = str(prov["error"])
            emdb_prov_cache[eid] = prov
            continue

        emdb_raw_cache[eid] = ed
        emdb_prov_cache[eid] = prov

    # §347.3 A & Frozen Pre-Lock v2.0 L98: if an unresolved AMBIGUOUS_LINEAGE_CUE connects two primary R2 candidates
    # (and they are not already resolved as CONFIRMED_SHARED), fail-closed HALT before conflict clustering!
    prim_vc_sorted = vcand_by_rule[PRIMARY_RULE]
    for i in range(len(prim_vc_sorted)):
        for j in range(i + 1, len(prim_vc_sorted)):
            pa, pb = prim_vc_sorted[i], prim_vc_sorted[j]
            sr_chk = classify_pairwise_source_relation(pa, pb, parsed_by_pdb[pa], parsed_by_pdb[pb], emdb_prov_cache)
            if sr_chk["reason"].startswith("ambiguous_lineage_cue_blocks_distinct_classification:"):
                raise Gate1Card7BError(
                    f"ERR_PRIMARY_R2_AMBIGUOUS_LINEAGE_AFFECTING_CLUSTERING:{pa}<->{pb}:{sr_chk['reason']}"
                )

    conflict_by_rule: Dict[str, Dict[str, Any]] = {}
    for rk in rule_keys:
        pref = "C7B_FAM" if rk == PRIMARY_RULE else f"SENS_{rk[:2]}"
        conflict_by_rule[rk] = build_candidate_conflict_clusters(
            vcand_by_rule[rk], parsed_by_pdb, graph_info, emdb_prov_cache, prefix=pref
        )

    union_vcand = sorted({pid for rk in rule_keys for pid in vcand_by_rule[rk]})
    entry_terminal_result: Dict[str, Dict[str, Any]] = {}

    for pid in union_vcand:
        rec = parsed_by_pdb[pid]
        if rec["terminal_rcsb_status"] != "PASS_TERMINAL_RCSB_PRE_TOKENIZATION":
            entry_terminal_result[pid] = {
                "eligible": False, "status": rec["terminal_rcsb_status"], "fetch_unavailable": False,
            }
            continue
        tok_r = verify_protenix_tokenization_and_localrel_v3(
            rec["ba1_prot_seq"], rec["ba1_rna_seq"],
            localrel_mod=localrel_mod, sample_dict_to_features_cls=sample_dict_to_features_cls,
        )
        if not tok_r["ok"]:
            entry_terminal_result[pid] = {
                "eligible": False, "status": tok_r["reason"], "fetch_unavailable": False, "tok_audit": tok_r,
            }
            continue
        mw_frac = Fraction(rec["ba1_mw_kda_exact"])
        passed_emdbs: List[Dict[str, Any]] = []
        failed_emdbs: List[Dict[str, Any]] = []
        unavail_emdbs: List[str] = []
        for eid in rec["emdb_ids"]:
            if eid in emdb_fetch_failed:
                unavail_emdbs.append(eid)
                continue
            qc_r = evaluate_emdb_entry_qc_7b(
                eid, emdb_raw_cache[eid], expected_pdb_id=pid, expected_ba1_mw_kda=mw_frac
            )
            if qc_r["ok"]:
                passed_emdbs.append(qc_r)
            else:
                failed_emdbs.append(qc_r)
        if passed_emdbs:
            passed_emdbs.sort(key=lambda q: (Fraction(q["resolution_fsc0143_exact"]), int(q["emdb_num"])))
            entry_terminal_result[pid] = {
                "eligible": True, "status": "ELIGIBLE_VERIFIED",
                "best_verified_emdb": passed_emdbs[0], "all_passed_emdbs": passed_emdbs,
                "all_failed_emdbs": failed_emdbs, "unavailable_emdbs": unavail_emdbs,
                "fetch_unavailable": bool(unavail_emdbs), "tok_audit": tok_r,
            }
        elif unavail_emdbs:
            entry_terminal_result[pid] = {
                "eligible": False, "status": "FETCH_OR_SOURCE_UNAVAILABLE",
                "all_failed_emdbs": failed_emdbs, "unavailable_emdbs": unavail_emdbs, "fetch_unavailable": True,
            }
        else:
            entry_terminal_result[pid] = {
                "eligible": False, "status": "EXCLUDED_FAILED_ALL_LINKED_EMDB_QC",
                "all_failed_emdbs": failed_emdbs, "unavailable_emdbs": [], "fetch_unavailable": False,
            }

    def _select_reps_for_rule(rk: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        cinfo = conflict_by_rule[rk]
        by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        n_fetch_unavail_fams = 0
        for fid, members in sorted(cinfo["family_members"].items()):
            has_unavail = False
            for pid in members:
                tr = entry_terminal_result[pid]
                if tr["eligible"]:
                    rec = parsed_by_pdb[pid]
                    ek = f"{pid}|{rec['ba1_prot_eid']}"
                    sc = graph_info["ek_to_s_comp"][ek]
                    by_fam[fid].append({
                        "family_id": fid, "pdb_id": pid, "release_date": rec["release_date"],
                        "emdb_ids_all": rec["emdb_ids"], "best_verified_emdb": tr["best_verified_emdb"],
                        "exact_protenix_tokens": tr["tok_audit"]["exact_protenix_tokens"],
                        "localrel_topology_sha256": tr["tok_audit"]["topology_sha256"],
                        "ba1_prot_eid": rec["ba1_prot_eid"], "ba1_rna_eid": rec["ba1_rna_eid"],
                        "ba1_prot_len": rec["ba1_prot_len"], "ba1_rna_len": rec["ba1_rna_len"],
                        "ba1_mw_kda_exact": rec["ba1_mw_kda_exact"], "ba1_mw_kda": rec["ba1_mw_kda"],
                        "ba1_prot_seq_sha256": sha256_bytes(rec["ba1_prot_seq"].encode("utf-8")),
                        "ba1_rna_seq_sha256": sha256_bytes(rec["ba1_rna_seq"].encode("utf-8")),
                        "prot_s_comp": sc,
                        "contracted_pfam_dist_to_H": graph_info["entity_contracted_pfam_distance_fn"](ek),
                        "contracted_pfam_path_witness": graph_info["shortest_pfam_path_witness_fn"](sc),
                        "raw_entity_1hop_pfam_to_H": bool(ek in graph_info["P_H_eks"]),
                        "exposed_under_R1": bool(pid in graph_info["exposed_pdbs_by_rule"]["R1_S_H_union_P_H"]),
                        "exposed_under_R2": bool(pid in graph_info["exposed_pdbs_by_rule"]["R2_S_H_union_S_P_S_H_PRIMARY"]),
                        "exposed_under_R3": bool(pid in graph_info["exposed_pdbs_by_rule"]["R3_FULL_ENTITY_S_U_P_CLOSURE"]),
                        "exposed_under_R4": bool(pid in graph_info["exposed_pdbs_by_rule"]["R4_SAME_SNAPSHOT_WHOLE_PDB_PROJECTION"]),
                        "family_vcand_members": members,
                    })
                elif tr["fetch_unavailable"]:
                    has_unavail = True
            if fid not in by_fam and has_unavail:
                n_fetch_unavail_fams += 1

        reps: List[Dict[str, Any]] = []
        for fid in sorted(by_fam.keys()):
            elig = by_fam[fid]
            elig.sort(key=lambda r: (
                Fraction(r["best_verified_emdb"]["resolution_fsc0143_exact"]),
                -int(r["release_date"].replace("-", "")),
                str(r["pdb_id"]).upper(),
                int(r["best_verified_emdb"]["emdb_num"]),
            ))
            rep = dict(elig[0])
            rep["family_eligible_count"] = len(elig)
            rep["family_eligible_pdb_ids"] = sorted(m["pdb_id"] for m in elig)
            reps.append(rep)
        reps.sort(key=lambda r: (r["family_id"], r["pdb_id"]))
        meta_sum = {
            "rule": rk,
            "n_window_exposed_excluded": sum(1 for p in window_ids if p in graph_info["exposed_pdbs_by_rule"][rk]),
            "n_vcand_entries": cinfo["n_vcand_entries"],
            "vcand_pdb_ids": cinfo["vcand_pdb_ids"],
            "n_conflict_components": cinfo["n_conflict_components"],
            "largest_conflict_component_entries": cinfo["largest_conflict_component_entries"],
            "unverifiable_source_pairs": cinfo["unverifiable_source_pairs"],
            "G_verified_eligible": len(reps),
            "n_additional_fams_fetch_unavailable": n_fetch_unavail_fams,
            "G_upper_bound_if_unavail_passed": len(reps) + n_fetch_unavail_fams,
            "enrolled_rep_pdb_ids": [r["pdb_id"] for r in reps],
        }
        return reps, meta_sum

    reps_by_rule: Dict[str, List[Dict[str, Any]]] = {}
    sensitivity_four_rules: Dict[str, Dict[str, Any]] = {}
    for rk in rule_keys:
        reps_r, meta_r = _select_reps_for_rule(rk)
        reps_by_rule[rk] = reps_r
        sensitivity_four_rules[rk] = meta_r

    enrolled_reps = reps_by_rule[PRIMARY_RULE]
    g_families = len(enrolled_reps)

    exp_r2 = graph_info["exposed_pdbs_by_rule"][PRIMARY_RULE]
    q_pdbs = graph_info["quarantined_pdbs"]
    primary_cinfo = conflict_by_rule[PRIMARY_RULE]
    funnel: Dict[str, int] = defaultdict(int)
    per_entry_disp: Dict[str, Dict[str, Any]] = {}
    per_entry_emdb_audit: Dict[str, Any] = {}
    desc_non_track1_nonpoly: List[str] = []
    desc_pre2025_unexp_1p1r: List[str] = []

    for pid in window_ids:
        rec = parsed_by_pdb[pid]
        funnel["full_window_rcsb_cryoem_rnp_entries"] += 1
        if pid in exp_r2:
            funnel["drop_primary_R2_exposed_entity_or_alias"] += 1
            per_entry_disp[pid] = {"status": "EXCLUDED_PRIMARY_R2_EXPOSED"}
            continue
        if pid in q_pdbs:
            funnel["drop_quarantined_unannotated_or_unalignable_protein"] += 1
            per_entry_disp[pid] = {"status": "QUARANTINED_UNANNOTATED_OR_UNALIGNABLE_PROTEIN", "reasons": graph_info["quarantined_reasons_by_pdb"][pid]}
            continue
        if not rec["post_2025_07_01"]:
            funnel["drop_pre_2025_07_01_bridge_only"] += 1
            per_entry_disp[pid] = {"status": "EXCLUDED_PRE_2025_07_01_BRIDGE_ONLY", "pre_vcand_status": rec["pre_vcand_status"]}
            if rec["pre_vcand_status"] == "PASS_PRE_VCAND_1P1R" and rec["terminal_rcsb_status"] == "PASS_TERMINAL_RCSB_PRE_TOKENIZATION":
                desc_pre2025_unexp_1p1r.append(pid)
            continue
        funnel["post_2025_07_01_unexposed_nonquarantined_entries"] += 1
        if rec["pre_vcand_status"] != "PASS_PRE_VCAND_1P1R":
            funnel[f"drop_pre_vcand_{rec['pre_vcand_status']}"] += 1
            per_entry_disp[pid] = {"status": rec["pre_vcand_status"]}
            continue
        funnel["V_cand_R2_1p1r_entries"] += 1
        fam_id = primary_cinfo["pdb_to_family_id"][pid]
        tr = entry_terminal_result[pid]
        if rec["terminal_rcsb_status"] == "EXCLUDED_UNSUPPORTED_BA1_NONPOLYMER_LOCALREL_V3":
            desc_non_track1_nonpoly.append(pid)
        per_entry_emdb_audit[pid] = {
            "raw_emdb_ids": rec["raw_emdb_ids"],
            "linked_emdb_ids": rec["emdb_ids"],
            "terminal_status": tr["status"],
            "passed": tr.get("all_passed_emdbs", []),
            "failed": tr.get("all_failed_emdbs", []),
            "unavailable": tr.get("unavailable_emdbs", []),
        }
        if not tr["eligible"]:
            funnel[f"drop_terminal_{tr['status']}"] += 1
            per_entry_disp[pid] = {"status": tr["status"], "conflict_family_id": fam_id}
        else:
            funnel["post_2025_07_01_fully_eligible_entries"] += 1
            per_entry_disp[pid] = {
                "status": "ELIGIBLE_VERIFIED",
                "conflict_family_id": fam_id,
                "best_emdb_id": tr["best_verified_emdb"]["emdb_id"],
            }

    pairwise_source_audit: List[Dict[str, Any]] = []
    source_rel_matrix: Dict[Tuple[str, str], str] = {}
    cit_par = {r["pdb_id"]: r["pdb_id"] for r in enrolled_reps}

    def _cit_find(x: str) -> str:
        while cit_par[x] != x:
            cit_par[x] = cit_par[cit_par[x]]
            x = cit_par[x]
        return x

    rep_shared_cit_flags: Dict[str, List[str]] = defaultdict(list)
    for i in range(g_families):
        for j in range(i + 1, g_families):
            pa, pb = enrolled_reps[i]["pdb_id"], enrolled_reps[j]["pdb_id"]
            sr = classify_pairwise_source_relation(pa, pb, parsed_by_pdb[pa], parsed_by_pdb[pb], emdb_prov_cache)
            source_rel_matrix[(pa, pb)] = sr["relation"]
            source_rel_matrix[(pb, pa)] = sr["relation"]
            pairwise_source_audit.append({"pdb_a": pa, "pdb_b": pb, **sr})
            if sr.get("shared_primary_citation"):
                rep_shared_cit_flags[pa].append(pb)
                rep_shared_cit_flags[pb].append(pa)
                ra, rb = _cit_find(pa), _cit_find(pb)
                if ra != rb:
                    if ra < rb:
                        cit_par[rb] = ra
                    else:
                        cit_par[ra] = rb

    for r in enrolled_reps:
        r["shared_primary_citation_with_other_reps"] = sorted(rep_shared_cit_flags.get(r["pdb_id"], []))
        r["shared_primary_citation_flag"] = bool(r["shared_primary_citation_with_other_reps"])

    cit_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in enrolled_reps:
        cit_groups[_cit_find(r["pdb_id"])].append(r)
    cit_merged_reps: List[str] = []
    for grp in cit_groups.values():
        grp_s = sorted(grp, key=lambda r: (
            Fraction(r["best_verified_emdb"]["resolution_fsc0143_exact"]),
            -int(r["release_date"].replace("-", "")),
            str(r["pdb_id"]).upper(),
            int(r["best_verified_emdb"]["emdb_num"]),
        ))
        cit_merged_reps.append(grp_s[0]["pdb_id"])
    cit_merged_reps.sort()

    pos_raw_reps = [r["pdb_id"] for r in enrolled_reps if r["best_verified_emdb"]["half_map_raw_status"] == "POSITIVE_RAW_EVIDENCE"]
    r3_fixed_drop_reps = [r["pdb_id"] for r in enrolled_reps if not r["exposed_under_R3"]]
    r4_fixed_drop_reps = [r["pdb_id"] for r in enrolled_reps if not r["exposed_under_R4"]]

    derange_targets = [
        {
            "target_id": r["pdb_id"], "family_id": r["family_id"],
            "emdb_id": r["best_verified_emdb"]["emdb_id"],
            "total_tokens": int(r["exact_protenix_tokens"]),
        }
        for r in enrolled_reps
    ]
    derangement_plan = plan_cross_family_mismap_derangement_7b(
        derange_targets, source_relation_matrix=source_rel_matrix
    )

    t1_rnas = {r["pdb_id"]: parsed_by_pdb[r["pdb_id"]]["ba1_rna_seq"] for r in enrolled_reps}
    h80_rnas = {hp: sorted(parsed_by_pdb[hp]["rna_seqs_by_eid"].values()) for hp in sorted(hist_canonical) if hp in parsed_by_pdb}
    rna_hom = annotate_separate_rna_homology(t1_rnas, h80_rnas, run_cmscan=run_cmscan)

    if g_families >= CARD7B_MIN_CONFIRMATORY_G:
        confirmatory_status = "NECESSARY_THRESHOLD_G_GE_6_MET_ONLY"
        confirmatory_allowed = True
    elif g_families > 0:
        confirmatory_status = "FINITE_COHORT_DESCRIPTIVE_ONLY_G_LT_6"
        confirmatory_allowed = False
    else:
        confirmatory_status = "EMPTY_ESTIMAND"
        confirmatory_allowed = False

    bg_d_audit = [
        {
            "pdb_id": pid, "release_date": parsed_by_pdb[pid]["release_date"],
            "n_ent_prot_l": parsed_by_pdb[pid]["n_ent_prot_l"],
            "n_ent_prot_d": parsed_by_pdb[pid]["n_ent_prot_d"],
            "declared_ei_p": parsed_by_pdb[pid]["declared_ei_p"],
            "prot_d_entities": list(parsed_by_pdb[pid]["prot_d_entities_by_eid"].values()),
            "disposition": per_entry_disp.get(pid, {}).get("status", "HIST_ONLY"),
        }
        for pid in sorted(parsed_by_pdb.keys())
        if parsed_by_pdb[pid]["n_ent_prot_d"] > 0
    ]

    hist80_acct = [
        {
            "canonical_pdb_id": cid, "known_aliases": frozen_aliases.get(cid, []),
            "live_obs_spr_edges": parsed_by_pdb[cid]["obs_spr_edges"],
            "graph_prot_complete": parsed_by_pdb[cid]["graph_prot_complete"],
            "n_ent_prot_l": parsed_by_pdb[cid]["n_ent_prot_l"],
            "n_ent_prot_d": parsed_by_pdb[cid]["n_ent_prot_d"],
            "entity_to_prot_seq_sha256": parsed_by_pdb[cid]["entity_to_prot_seq_sha256"],
        }
        for cid in sorted(hist_canonical)
    ]

    # Full reconstructible entity evidence (§343.5)
    entity_full_evidence = {}
    for ek, erec in sorted(graph_info["entity_nodes"].items()):
        sc = graph_info["ek_to_s_comp"][ek]
        entity_full_evidence[ek] = {
            "s_comp": sc,
            "polymer_type": erec["polymer_type"],
            "evidence_status": erec["evidence_status"],
            "seq_chirality_status": erec["seq_chirality_status"],
            "seq_sha256": erec["seq_sha256"],
            "cluster30": erec["cluster30"],
            "cluster30_raw": erec["cluster30_raw"],
            "uniprot": erec["uniprot"],
            "uniprot_raw": erec["uniprot_raw"],
            "pfam": erec["pfam"],
            "pfam_raw": erec["pfam_raw"],
            "contracted_pfam_dist_to_H": graph_info["entity_contracted_pfam_distance_fn"](ek),
            "contracted_pfam_path_witness": graph_info["shortest_pfam_path_witness_fn"](sc),
        }

    wall_s = round(time.monotonic() - t0, 4)
    return {
        "schema": "phase6_card7b_stage3_gate1_cohort_screen_v7",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot_date_utc": snap_d.isoformat(),
        "wall_s": wall_s,
        "prelock_binding": prelock_binding or {
            "path": str(PINNED_PRELOCK_V2_0_MD),
            "pinned_sha256": PINNED_PRELOCK_V2_0_SHA256,
        },
        "runtime_env_audit": runtime_env_audit or {},
        "transport_audit": getattr(transport, "audit", {"mode": "injected_custom_or_mock_transport"}),
        "historical_design_phase_disclosure": (
            "Phase 6 Card #7 (Pre-Lock v1.3) permanently closed at Stage III Gate 1 v7 with N=G=0 (EMPTY_ESTIMAND), "
            "zero backfill, and Gate 2/3/3C permanently unexecuted. Card #7B (Pre-Lock v2.0, frozen 2026-12-31T10:53:19Z, "
            "sha256=fda23a4fc5bdc6590de2818615ec0f24115dddbf5fbc167dd8f6029ef578df0d) is a separate protocol formulated "
            "after observing v1.3 Gate 1 metadata funnel, G=0, 9U47/EMD-63833 parser failure, UFAM_0001 size, and a "
            "single-shot read-only public metadata GET of EMD-63833 (f613d498...). As of design freeze 2026-12-31T10:53:19Z, "
            "strictly regarding the design phase of Card #7/#7B and its candidate outcomes, zero atomic coordinates, "
            "zero cryo-EM density maps/half-maps, zero model predictions, and zero candidate response/outcome variables Y "
            "were downloaded, inspected, or computed; non-contact with Y during design does NOT eliminate feasibility-driven "
            "design selection, and Card #7B is NOT an independent fresh sample relative to v1.3's metadata frame."
        ),
        "current_phase_actual_contacts": current_phase_contacts or (
            "Gate 1 metadata-only screening (public RCSB Search/GraphQL + public EMDB REST entry JSON metadata for "
            "V_cand(R1..R4) linked EMDBs ONLY; zero atomic coordinates, zero primary/half density maps, zero GPU inference)."
        ),
        "v1_3_frame_overlap_audit": {
            "v1_3_window_start": "2021-10-01",
            "card7b_window_start": CARD7B_WINDOW_START_DATE.isoformat(),
            "card7b_snapshot_date_utc": snap_d.isoformat(),
            "note": "Overlapping RCSB Cryo-EM RNP release window [2021-10-01, snapshot_date_utc]; exact PDB overlap vs v1.3 v7 JSON computed in Gate 1 live report.",
        },
        "four_part_provenance_disclosure": {
            "1_release_window_verbatim": (
                f"Primary Track-1 release window [2025-07-01, {snap_d.isoformat()}] with full-frame homology bridge "
                f"window [2021-10-01, {snap_d.isoformat()}] (fetch-time upper bound does not guarantee absence of "
                f"subsequent same-day releases; snapshot_date_utc must match consistently between primary JSON and external ledger);"
            ),
            "2_protenix_v2_cutoff_provenance_verbatim": "Raw protenix-v2.pt (8f931f97) declared training cutoff 2025-06-30;",
            "3_local_historical_80_exposure_ledger_verbatim": (
                "Designated local historical-80 exposure ledger (exposed56=56 U card5_12=12 U card6_12=12) + "
                "bidirectional obs_spr alias closure (designated scope only; not claimed exhaustive of external literature or benchmarks);"
            ),
            "4_contemporary_msa_db_cutoff_verbatim": "Contemporary ColabFold protein MSA DB cutoff is UNKNOWN -> Track-1 is strictly a conditional post-release cohort.",
        },
        "rcsb_search_meta": search_meta,
        "historical_alias_closure_rounds": hist_closure_rounds,
        "historical_80_graph_accounting": {
            "n_canonical_historical_ids": len(hist80_acct),
            "all_resolved_with_complete_per_entity_prot_graph_evidence": all(x["graph_prot_complete"] for x in hist80_acct),
            "per_id": hist80_acct,
        },
        "background_polypeptide_d_graph_role_policy": POLYPEPTIDE_D_GRAPH_ROLE_DISCLOSURE,
        "background_polypeptide_d_audit": bg_d_audit,
        "entity_level_protein_graph_summary": {
            k: v for k, v in graph_info.items()
            if k not in ("entity_nodes", "eks_by_pdb", "ek_to_s_comp", "s_comp_dist",
                         "shortest_pfam_path_witness_fn", "entity_contracted_pfam_distance_fn",
                         "P_H_eks", "exposed_pdbs_by_rule", "quarantined_pdbs", "quarantined_reasons_by_pdb")
        },
        "entity_full_reconstructible_evidence": entity_full_evidence,
        "emdb_provenance_cache_audit": emdb_prov_cache,
        "comparator_emdb_fetch_unavailable": emdb_fetch_failed,
        "primary_R2_conflict_graph": primary_cinfo,
        "four_rule_same_snapshot_sensitivity": sensitivity_four_rules,
        "fixed_representative_sensitivities": {
            "primary_R2_enrolled_reps": [r["pdb_id"] for r in enrolled_reps],
            "citation_merged_fixed_reps": cit_merged_reps,
            "positive_raw_evidence_both_halfmaps_fixed_reps": pos_raw_reps,
            "R3_full_entity_closure_strict_drop_fixed_reps": r3_fixed_drop_reps,
            "R4_same_snapshot_whole_pdb_strict_drop_fixed_reps": r4_fixed_drop_reps,
        },
        "pairwise_enrolled_source_provenance": pairwise_source_audit,
        "mismap_derangement_feasibility": derangement_plan,
        "screening_funnel": dict(sorted(funnel.items())),
        "track1_summary": {
            "scope": "S1_PURE_CANONICAL_1P1R_LE1024_ONLY",
            "primary_deexposure_rule": PRIMARY_RULE,
            "N_entries_enrolled": g_families,
            "G_families_enrolled": g_families,
            "confirmatory_status": confirmatory_status,
            "confirmatory_necessary_G_ge_6_met": confirmatory_allowed,
            "one_vote_per_family": True,
            "zero_backfill_enforced": True,
            "s2_expansion_forbidden": True,
        },
        "track1_enrolled_representatives": enrolled_reps,
        "descriptive_non_track1_strata_NEVER_POOLED": {
            "post_2025_07_01_R2_unexposed_1p1r_excluded_for_ba1_nonpoly_NEVER_DROPPED": sorted(desc_non_track1_nonpoly),
            "pre_2025_07_01_R2_unexposed_1p1r_pre_tokenization_NEVER_POOLED": sorted(desc_pre2025_unexp_1p1r),
        },
        "separate_rna_homology_annotation": rna_hom,
        "per_entry_emdb_audit": per_entry_emdb_audit,
        "per_entry_dispositions": per_entry_disp,
    }


def _load_localrel_v3() -> Any:
    if not PINNED_LOCALREL_V3_PY.is_file() or sha256_file(PINNED_LOCALREL_V3_PY) != PINNED_LOCALREL_V3_SHA256.lower():
        raise Gate1Card7BError("ERR_LOCALREL_V3_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("localrel_v3_card7b_g1v2", str(PINNED_LOCALREL_V3_PY))
    if spec is None or spec.loader is None:
        raise Gate1Card7BError("ERR_LOCALREL_V3_IMPORT")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["localrel_v3_card7b_g1v2"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_protenix_s2f() -> Any:
    if str(PROTENIX_ROOT) not in sys.path:
        sys.path.insert(0, str(PROTENIX_ROOT))
    from protenix.data.inference.json_to_feature import SampleDictToFeatures
    return SampleDictToFeatures


def verify_pinned_prelock_v2_0() -> Dict[str, str]:
    """Always enforces the hardcoded frozen Pre-Lock v2.0 file & SHA-256 (no caller override!)."""
    if not PINNED_PRELOCK_V2_0_MD.is_file():
        raise Gate1Card7BError(f"ERR_PINNED_PRELOCK_V2_0_MISSING:{PINNED_PRELOCK_V2_0_MD}")
    got_sha = sha256_file(PINNED_PRELOCK_V2_0_MD)
    if got_sha != PINNED_PRELOCK_V2_0_SHA256:
        raise Gate1Card7BError(f"ERR_PINNED_PRELOCK_V2_0_SHA_MISMATCH:{got_sha}!={PINNED_PRELOCK_V2_0_SHA256}")
    return {"path": str(PINNED_PRELOCK_V2_0_MD), "sha256": got_sha}


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 6 Card #7B Gate 1 Live Metadata-Only Screening Engine (v7)")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--snapshot-date", type=str, default=None, help="ISO YYYY-MM-DD (default UTC today)")
    ap.add_argument("--skip-cmscan", action="store_true")
    args = ap.parse_args()

    prelock_bind = verify_pinned_prelock_v2_0()
    rt_env = verify_unprivileged_worker_env(require_nobody=True)
    rt_env["proxy_env_snapshot"] = verify_clash_proxy_env_strict(probe_tcp=True)

    snap_d = date.fromisoformat(args.snapshot_date) if args.snapshot_date else datetime.now(timezone.utc).date()
    transport = build_clash_http_transport()
    localrel_mod = _load_localrel_v3()
    s2f_cls = _load_protenix_s2f()

    succeeded = False
    try:
        res = run_gate1_card7b_pipeline(
            transport,
            snapshot_date=snap_d,
            localrel_mod=localrel_mod,
            sample_dict_to_features_cls=s2f_cls,
            run_cmscan=(not args.skip_cmscan),
            runtime_env_audit=rt_env,
            prelock_binding=prelock_bind,
        )
        payload = (json.dumps(res, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        got_sha = atomic_write_verify_readback(args.out_json, payload, mode=0o444)
        succeeded = True
        print(
            f"CARD7B_STAGE3_GATE1_V7_LIVE_DONE G={res['track1_summary']['G_families_enrolled']} "
            f"status={res['track1_summary']['confirmatory_status']} snapshot={res['snapshot_date_utc']} "
            f"sha256={got_sha}"
        )
    finally:
        if not succeeded:
            ta = getattr(transport, "audit", {})
            print(
                f"CARD7B_GATE1_V7_TRANSPORT_AUDIT_ON_FAIL {json.dumps(ta, sort_keys=True, ensure_ascii=False)}",
                file=sys.stderr,
                flush=True,
            )


if __name__ == "__main__":
    main()
