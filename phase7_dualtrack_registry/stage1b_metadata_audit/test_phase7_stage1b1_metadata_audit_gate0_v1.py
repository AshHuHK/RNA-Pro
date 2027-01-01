#!/usr/bin/env python3
"""
Phase 7 Stage-1B-1 Pure-CPU Anonymous Gate 0 Verification Suite (V1).

CRITICAL GUARANTEES:
- 100% anonymous synthetic metadata fixtures (`SYN_*`) ONLY.
- ZERO access to any real PDB/mmCIF files, real metadata JSONs, or sealed benchmark vaults.
  (Reads ONLY `card8_gate0a_local_assets_manifest_v1_0.json` tool binary/DB paths and verifies
  frozen `dualtrack_registry_v3.py` SHA-256.)
- Pure-CPU, zero-GPU (`CUDA_VISIBLE_DEVICES=""` strictly enforced), zero-network (`0` banned imports),
  zero `ast.Assert` (100% identical behavior under `-I -B`, `-O -I -B`, and `nobody -I -B`).

Test Matrix:
  1. Exact H80 partial (`18/80` `SYN_H80_*`) with H80 Protein `80/80 COMPLETE`:
     proves protein NEVER upgrades RNA-Rfam -> frozen V3 enforces `B_DEV=0, B_TEST=0`,
     `STOP_AT_ADAPTER`, `0` transfer to Track A, `A_TEST` `confirmatory_rna_independence_claim_permitted=False`,
     exact 62-ID `stage1b2_gap_manifest`, and exact 5-partition conservation.
  2. Exact H80 complete (`80/80` `SYN_H80_*`) + all 5 global conflict channels (`PROTEIN_HOMOLOGY`,
     `RNA_HOMOLOGY`, `COMPLEX_BRIDGE`, `SOURCE_BRIDGE`, `PROTECTED_BRIDGE`) across windows:
     proves `B_DEV > 0`, `B_TEST > 0`, `READY_FOR_TRACK_B_ADAPTER_HANDOFF`, cross-window &
     protected bridge whole-component quarantine, before/after local cmscan coverage transition,
     and exact 5-partition conservation across entry/component/enrolled (`token_cap=1024`) levels.
  3. Disjoint screening state & fail-closed contradiction tests:
     `MISSING_SEQUENCE`, `DUPLICATE_OR_COLLISION`, `UNSCREENED_SHORT_RNA`, `UNASSIGNABLE`,
     `TOOL_EXECUTION_FAILED` (real rc!=0 AND real timeout kill), `CONTRADICTION` (hit w/ empty
     families, no-hit w/ families, bare no-hit w/o completed cmscan, malformed tblout).
  4. Anti-leakage whitelist firewall tests:
     rejects forbidden extensions (`.cif`/`.mmcif`/`.pdb`/`.bcif`/`.mrc`/`.map`/`.pt`/`.pth`/`.ckpt`/`.h5`/`.npz`/`.cif.gz`),
     all sealed path segments (`gate0b_official_private_vault_v7`, `Sealed71`, `f1_locked_confirm`,
     `D_2025H2_Untouched70`, `E=2026`, `Lockbox`, `MC-BlindTest`, `Rfam 15.1`, `stage1a_cache/bundles`),
     forbidden JSON keys (`coords`, `atom_coords`, `gt_coords`, `pr_dockq`, `dockq`, `ground_truth`,
     `density_map`, `halfmap`, `label_dict`), undeclared fields, missing date, SHA/byte mismatch, symlinks.
  5. Real pinned local tools SHA-256 verification (reads ONLY `card8_gate0a_local_assets_manifest_v1_0.json`
     + frozen `dualtrack_registry_v3.py`) & fail-closed `--mode live-offline` gate tests.
  6. Trusted controller atomic one-shot `run_id` claim contention (repeat & concurrent race),
     fresh `--output-dir` non-mutation, deep parent verification rejecting fake-success stub child
     (`rc=0` with tampered SHA, broken conservation sum, `eacces_confirmed=False`, or illicit Track B
     under partial H80), timeout process-group kill & terminal ledger, and real `nobody (65534:65534)`
     kernel `EACCES` probe (`0700` temp vault + `gate0b_official_private_vault_v7`).
  7. Static AST hygiene (`0 ast.Assert`, `0` banned imports, `THIS_DIR` in `sys.path`, frozen V3 import),
     Markdown table validation (`0` column mismatches, `0` unescaped inner `|`), and `2x` isolated
     cold-start reproducibility (`-I -B` & `-O -I -B`) proving bit-exact identical `deterministic_payload_sha256`.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

THIS_DIR = Path(__file__).resolve().parent
REGISTRY_DIR = THIS_DIR.parent
for _p in (str(THIS_DIR), str(REGISTRY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase7_stage1b1_metadata_audit_worker_v1 as worker
import run_phase7_stage1b1_metadata_audit_controller_v1 as controller

PROTENIX_PY = controller.PROTENIX_PY
CONTROLLER_PATH = THIS_DIR / "run_phase7_stage1b1_metadata_audit_controller_v1.py"
WORKER_PATH = THIS_DIR / "phase7_stage1b1_metadata_audit_worker_v1.py"
SPEC_PATH = THIS_DIR / "PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V1.md"
TEST_PATH = THIS_DIR / "test_phase7_stage1b1_metadata_audit_gate0_v1.py"

BANNED_IMPORTS = frozenset(
    {
        "socket",
        "urllib",
        "requests",
        "http",
        "httpx",
        "aiohttp",
        "torch",
        "protenix",
        "phase1b_ranking",
        "ash_proj",
        "phase3_rnp_wetlab",
    }
)

CLEAN_PROV_SHA = "a" * 64


def _fail(msg: str) -> None:
    raise RuntimeError(f"GATE0_TEST_FAILED: {msg}")


def _expect(cond: bool, msg: str) -> None:
    if not cond:
        _fail(msg)


def _expect_raises(exc_types: Tuple[type[BaseException], ...], fn: Any, msg: str) -> str:
    try:
        fn()
    except exc_types as exc:
        return str(exc)
    _fail(f"Expected {exc_types} for: {msg}")
    return ""


def _chmod_dir_0755(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(str(path), 0o755)


def _write_json_0644(path: Path, obj: Any) -> Tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    path.write_bytes(raw)
    os.chmod(str(path), 0o644)
    return len(raw), hashlib.sha256(raw).hexdigest()


def _write_exec_0755(path: Path, text: str) -> Tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    os.chmod(str(path), 0o755)
    return len(raw), hashlib.sha256(raw).hexdigest()


# ============================================================================
# Deterministic Synthetic Tool Stubs & Synthetic Bundle Builders
# ============================================================================

SYNTHETIC_CMSCAN_STUB_SRC = f"""#!{PROTENIX_PY}
import sys
from pathlib import Path

args = sys.argv[1:]
tblout_path = None
for i, a in enumerate(args):
    if a == "--tblout" and i + 1 < len(args):
        tblout_path = Path(args[i + 1])
fasta_path = Path(args[-1])

seqs = {{}}
cur = None
for line in fasta_path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    if line.startswith(">"):
        cur = line[1:].strip()
        seqs[cur] = []
    elif cur is not None:
        seqs[cur].append(line.upper())

rows = [
    "#target name         accession query name           accession mdl mdl from   mdl to seq from   seq to strand trunc pass   gc  bias  score   E-value inc description of target",
]
for qid in sorted(seqs.keys()):
    seq = "".join(seqs[qid])
    if seq.startswith("GGGGCCCCAAAAUUUU"):
        rows.append(f"SYN_FAM_1 RF00001 {{qid}} - cm 1 40 1 40 + no 1 0.50 0.0 62.5 1.2e-12 ! synthetic_hit_1")
    elif seq.startswith("CCCCGGGGUUUUAAAA"):
        rows.append(f"SYN_FAM_5 RF00005 {{qid}} - cm 1 40 1 40 + no 1 0.50 0.0 54.0 3.4e-09 ! synthetic_hit_5")
    elif seq.startswith("AAAACCCCGGGGUUUU"):
        rows.append(f"SYN_FAM_162 RF00162 {{qid}} - cm 1 40 1 40 + no 1 0.50 0.0 48.0 5.0e-07 ! synthetic_bridge_hit")
    elif seq.startswith("UUUUGGGGCCCCAAAA"):
        # Sub-threshold hit (E > 1e-5) -> must be filtered out as SCREENED_NO_HIT
        rows.append(f"SYN_WEAK RF00999 {{qid}} - cm 1 40 1 40 + no 1 0.50 0.0 12.0 2.5e-03 ? weak_non_hit")

tblout_path.write_text("\\n".join(rows) + "\\n", encoding="utf-8")
sys.exit(0)
"""

SYNTHETIC_MMSEQS_STUB_SRC = f"""#!{PROTENIX_PY}
import collections
import sys
from pathlib import Path

args = sys.argv[1:]
# easy-cluster <fasta> <out_prefix> <tmp_dir> ...
fasta_path = Path(args[1])
out_prefix = Path(args[2])

seqs = {{}}
cur = None
for line in fasta_path.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    if line.startswith(">"):
        cur = line[1:].strip()
        seqs[cur] = []
    elif cur is not None:
        seqs[cur].append(line.upper())

groups = collections.defaultdict(list)
for qid in sorted(seqs.keys()):
    seq = "".join(seqs[qid])
    groups[seq[:20]].append(qid)

lines = []
for prefix in sorted(groups.keys()):
    members = sorted(groups[prefix])
    rep = members[0]
    for m in members:
        lines.append(f"{{rep}}\\t{{m}}")

Path(str(out_prefix) + "_cluster.tsv").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
sys.exit(0)
"""


def _make_unique_protein_seq(tag_idx: int, shared_prefix: Optional[str] = None) -> str:
    aa = "ACDEFGHIKLMNPQRSTVWY"
    if shared_prefix is not None:
        prefix = shared_prefix[:20].ljust(20, "A")
    else:
        # Bijective base-20 encoding in first 20 residues guarantees uniqueness
        chars = []
        n = tag_idx
        for _ in range(6):
            chars.append(aa[n % 20])
            n //= 20
        prefix = "M" + "".join(chars) + "G" * 13
    return prefix + "ACDEFGHIKLMNPQRSTVWY" * 2


def _create_synthetic_tools_manifest(
    root_dir: Path,
    *,
    cmscan_src: str = SYNTHETIC_CMSCAN_STUB_SRC,
    mmseqs_src: str = SYNTHETIC_MMSEQS_STUB_SRC,
) -> Path:
    tools_dir = root_dir / "syn_tools"
    _chmod_dir_0755(tools_dir)

    cmscan_p = tools_dir / "syn_cmscan"
    cm_b, cm_sha = _write_exec_0755(cmscan_p, cmscan_src)

    mmseqs_p = tools_dir / "syn_mmseqs"
    mm_b, mm_sha = _write_exec_0755(mmseqs_p, mmseqs_src)

    dummy_assets: Dict[str, Tuple[Path, int, str]] = {}
    for key, fname, content in (
        ("rfam_cm_14_9", "SYN_Rfam.cm", "SYNTHETIC_RFAM_14_9_CM_STUB\n"),
        ("Rfam.cm.i1f", "SYN_Rfam.cm.i1f", "SYNTHETIC_INDEX_I1F\n"),
        ("Rfam.cm.i1i", "SYN_Rfam.cm.i1i", "SYNTHETIC_INDEX_I1I\n"),
        ("Rfam.cm.i1m", "SYN_Rfam.cm.i1m", "SYNTHETIC_INDEX_I1M\n"),
        ("Rfam.cm.i1p", "SYN_Rfam.cm.i1p", "SYNTHETIC_INDEX_I1P\n"),
        ("nodes_dmp", "SYN_nodes.dmp", "1\t|\t1\t|\tno rank\t|\n"),
    ):
        p = tools_dir / fname
        raw = content.encode("utf-8")
        p.write_bytes(raw)
        os.chmod(str(p), 0o644)
        dummy_assets[key] = (p, len(raw), hashlib.sha256(raw).hexdigest())

    v3_st = os.lstat(str(worker.FROZEN_REGISTRY_V3_PATH))
    v3_sha = worker.sha256_file(worker.FROZEN_REGISTRY_V3_PATH)

    manifest_obj = {
        "schema": worker.TOOLS_MANIFEST_SCHEMA,
        "synthetic_stub_manifest": True,
        "assets": {
            "cmscan_bin": {"path": str(cmscan_p), "bytes": cm_b, "sha256": cm_sha},
            "mmseqs_bin": {"path": str(mmseqs_p), "bytes": mm_b, "sha256": mm_sha},
            "dualtrack_registry_v3": {
                "path": str(worker.FROZEN_REGISTRY_V3_PATH),
                "bytes": int(v3_st.st_size),
                "sha256": v3_sha,
            },
            **{
                k: {"path": str(p), "bytes": b, "sha256": s}
                for k, (p, b, s) in dummy_assets.items()
            },
        },
    }
    manifest_p = tools_dir / "tools_manifest.json"
    _write_json_0644(manifest_p, manifest_obj)
    return manifest_p


def _build_synthetic_bundle(
    root_dir: Path,
    *,
    scenario: str,
    cmscan_src: str = SYNTHETIC_CMSCAN_STUB_SRC,
    mmseqs_src: str = SYNTHETIC_MMSEQS_STUB_SRC,
) -> Tuple[Path, Path, Path]:
    """
    Build anonymous synthetic Stage-1B-1 bundle on disk.

    Scenarios:
      - 'partial_18_of_80': H80 Protein 80/80 COMPLETE, H80 RNA-Rfam 18/80 PARTIAL
        (10 SCREENED_HIT + 8 SCREENED_NO_HIT + 40 MISSING_SEQUENCE + 12 UNSCREENED_SHORT_RNA + 10 UNASSIGNABLE)
      - 'complete_80_of_80_5channels': H80 Protein 80/80 COMPLETE, H80 RNA-Rfam 80/80 COMPLETE
        (18 preexisting -> 80 after local cmscan), plus clean PRE_CUTOFF / B_TEST / A_TEST
        and ALL 5 global conflict channels bridging across windows + protected bridge.
    """
    _chmod_dir_0755(root_dir)
    data_dir = root_dir / "syn_inputs"
    _chmod_dir_0755(data_dir)

    h80_items: List[Dict[str, Any]] = []
    for idx in range(1, 81):
        hid = f"SYN_H80_{idx:03d}"
        prot_chain = {
            "chain_key": f"{hid}__P1",
            "canonical_chain_id": f"{hid}:P1",
            "sequence": _make_unique_protein_seq(1000 + idx),
        }

        if scenario == "partial_18_of_80":
            if idx <= 10:
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "canonical_chain_id": f"{hid}:R1",
                    "sequence": "GGGGCCCCAAAAUUUU" + "ACGU" * 6,
                    "preexisting_status": "SCREENED_HIT",
                    "preexisting_rfam_families": ["RF00001"],
                    "preexisting_cmscan_completed": True,
                }
            elif idx <= 18:
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "canonical_chain_id": f"{hid}:R1",
                    "sequence": "UUUUGGGGCCCCAAAA" + "ACGU" * 6,
                    "preexisting_status": "SCREENED_NO_HIT",
                    "preexisting_rfam_families": [],
                    "preexisting_cmscan_completed": True,
                }
            elif idx <= 58:
                # 40 MISSING_SEQUENCE
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "canonical_chain_id": f"{hid}:R1",
                    "sequence": None,
                }
            elif idx <= 70:
                # 12 UNSCREENED_SHORT_RNA (< 15 nt)
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "canonical_chain_id": f"{hid}:R1",
                    "sequence": "ACGUACGUAC",
                }
            else:
                # 10 UNASSIGNABLE
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "canonical_chain_id": None,
                    "sequence": "ACACACACACACACACACAC",
                    "unassignable": True,
                }
        elif scenario == "complete_80_of_80_5channels":
            if idx <= 18:
                # Already screened preexisting
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "canonical_chain_id": f"{hid}:R1",
                    "sequence": ("GGGGCCCCAAAAUUUU" if idx <= 10 else "UUUUGGGGCCCCAAAA") + "ACGU" * 6,
                    "preexisting_status": "SCREENED_HIT" if idx <= 10 else "SCREENED_NO_HIT",
                    "preexisting_rfam_families": ["RF00001"] if idx <= 10 else [],
                    "preexisting_cmscan_completed": True,
                }
            elif idx <= 50:
                # Newly resolved by local cmscan as SCREENED_HIT (RF00005)
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "canonical_chain_id": f"{hid}:R1",
                    "sequence": "CCCCGGGGUUUUAAAA" + "ACGU" * 6,
                }
            else:
                # Newly resolved by local cmscan as SCREENED_NO_HIT
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "canonical_chain_id": f"{hid}:R1",
                    "sequence": "AUGCAUGCAUGCAUGCAUGCAUGC",
                }
        else:
            _fail(f"Unknown synthetic scenario: {scenario}")

        h80_items.append(
            {
                "h80_id": hid,
                "protein_chains": [prot_chain],
                "rna_chains": [rna_chain],
            }
        )

    def _clean_candidate(
        entry_id: str,
        release_date: str,
        token_count: int,
        prot_idx: int,
        rna_seq: str,
        *,
        shared_prot_prefix: Optional[str] = None,
        complex_group_ids: Optional[List[str]] = None,
        source_group_ids: Optional[List[str]] = None,
        protected_bridge_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return {
            "entry_id": entry_id,
            "release_date": release_date,
            "token_count": token_count,
            "known_h80_shared": False,
            "protected_and_cross_track_audit": "PROVEN_DISJOINT",
            "protected_audit_observation": "AUDITED_NO_CONFLICT",
            "provenance_manifest_sha256": CLEAN_PROV_SHA,
            "dedup_evidence_id": f"SYN_DEDUP_{entry_id}",
            "card5_card6_conflict": False,
            "card5_card6_audit_status": "AUDITED_NO_CONFLICT",
            "protein_chains": [
                {
                    "chain_key": f"{entry_id}__P1",
                    "canonical_chain_id": f"{entry_id}:P1",
                    "sequence": _make_unique_protein_seq(prot_idx, shared_prefix=shared_prot_prefix),
                }
            ],
            "rna_chains": [
                {
                    "chain_key": f"{entry_id}__R1",
                    "canonical_chain_id": f"{entry_id}:R1",
                    "sequence": rna_seq,
                }
            ],
            "complex_group_ids": complex_group_ids or [],
            "source_group_ids": source_group_ids or [],
            "protected_bridge_ids": protected_bridge_ids or [],
        }

    candidates: List[Dict[str, Any]] = []
    # 8 clean PRE_CUTOFF candidates -> 4 A_DEV + 4 B_DEV (in complete mode)
    for i in range(1, 9):
        candidates.append(
            _clean_candidate(
                f"SYN_PRE_{i:02d}",
                f"2020-0{min(i, 9)}-15",
                420 + i * 10,
                2000 + i,
                "AUGCAUGCAUGCAUGCAUGCAAAA",
            )
        )
    # 7 clean B_TEST_WINDOW candidates (6 <= 1024 enrolled + 1 > 1024 over-cap)
    for i in range(1, 8):
        candidates.append(
            _clean_candidate(
                f"SYN_BTST_{i:02d}",
                f"2023-0{i}-10",
                500 + i * 20 if i <= 6 else 1280,
                3000 + i,
                "AUGCAUGCAUGCAUGCAUGCCCCC",
            )
        )
    # 4 clean A_TEST_WINDOW candidates
    for i in range(1, 5):
        candidates.append(
            _clean_candidate(
                f"SYN_ATST_{i:02d}",
                f"2025-0{7 + (i % 3)}-12",
                512 + i * 16,
                4000 + i,
                "AUGCAUGCAUGCAUGCAUGCGGGG",
            )
        )

    explicit_edges: List[Dict[str, Any]] = []
    if scenario == "complete_80_of_80_5channels":
        # Channel 1: PROTEIN_HOMOLOGY cross-window bridge (PRE_CUTOFF <-> B_TEST_WINDOW via mmseqs2)
        shared_prot = "MYYYYYYYYYYYYYYYYYYY"
        candidates.append(
            _clean_candidate(
                "SYN_BR_PROT_PRE",
                "2021-01-10",
                400,
                5001,
                "AUGCAUGCAUGCAUGCAUGCUUUU",
                shared_prot_prefix=shared_prot,
            )
        )
        candidates.append(
            _clean_candidate(
                "SYN_BR_PROT_BTST",
                "2022-05-10",
                410,
                5002,
                "AUGCAUGCAUGCAUGCAUGCUUUU",
                shared_prot_prefix=shared_prot,
            )
        )
        # Channel 2: RNA_HOMOLOGY cross-window bridge (B_TEST_WINDOW <-> A_TEST_WINDOW via cmscan RF00162)
        candidates.append(
            _clean_candidate(
                "SYN_BR_RNA_BTST",
                "2023-08-10",
                430,
                5003,
                "AAAACCCCGGGGUUUU" + "ACGU" * 5,
            )
        )
        candidates.append(
            _clean_candidate(
                "SYN_BR_RNA_ATST",
                "2025-10-10",
                440,
                5004,
                "AAAACCCCGGGGUUUU" + "ACGU" * 5,
            )
        )
        # Channel 3: COMPLEX_BRIDGE cross-window bridge (PRE_CUTOFF <-> A_TEST_WINDOW)
        candidates.append(
            _clean_candidate(
                "SYN_BR_CPLX_PRE",
                "2019-06-15",
                450,
                5005,
                "AUGCAUGCAUGCAUGCAUGCAACC",
                complex_group_ids=["SYN_CPLX_G1"],
            )
        )
        candidates.append(
            _clean_candidate(
                "SYN_BR_CPLX_ATST",
                "2025-11-15",
                460,
                5006,
                "AUGCAUGCAUGCAUGCAUGCAACC",
                complex_group_ids=["SYN_CPLX_G1"],
            )
        )
        # Channel 4: SOURCE_BRIDGE cross-window bridge (PRE_CUTOFF <-> B_TEST_WINDOW via explicit edge + group)
        candidates.append(
            _clean_candidate(
                "SYN_BR_SRC_PRE",
                "2020-11-01",
                470,
                5007,
                "AUGCAUGCAUGCAUGCAUGCGGAA",
                source_group_ids=["SYN_SRC_G1"],
            )
        )
        candidates.append(
            _clean_candidate(
                "SYN_BR_SRC_BTST",
                "2024-02-01",
                480,
                5008,
                "AUGCAUGCAUGCAUGCAUGCGGAA",
                source_group_ids=["SYN_SRC_G1"],
            )
        )
        explicit_edges.append(
            {
                "source_id": "SYN_BR_SRC_PRE",
                "target_id": "SYN_BR_SRC_BTST",
                "edge_type": "SOURCE_BRIDGE",
                "evidence_id": "SYN_EV_SRC_01",
            }
        )
        # Channel 5: PROTECTED_BRIDGE quarantine
        candidates.append(
            _clean_candidate(
                "SYN_BR_PROTSEAL",
                "2025-09-01",
                490,
                5009,
                "AUGCAUGCAUGCAUGCAUGCGGCC",
                protected_bridge_ids=["SYN_PROTECTED_BRIDGE_01"],
            )
        )

    h80_file = data_dir / "syn_h80_panel.json"
    h80_bytes, h80_sha = _write_json_0644(h80_file, {"items": h80_items})

    cand_file = data_dir / "syn_candidates.json"
    cand_bytes, cand_sha = _write_json_0644(cand_file, {"records": candidates})

    edges_file = data_dir / "syn_edges.json"
    edges_bytes, edges_sha = _write_json_0644(edges_file, {"edges": explicit_edges})

    whitelist_obj = {
        "schema": worker.WHITELIST_MANIFEST_SCHEMA,
        "manifest_id": f"SYN_MANIFEST_{scenario.upper()}",
        "created_date_iso": "2027-01-01",
        "entries": [
            {
                "source_id": "SYN_H80_PANEL",
                "path": str(h80_file),
                "source_date_iso": "2027-01-01",
                "sha256": h80_sha,
                "bytes": h80_bytes,
                "role": "H80_PANEL_MANIFEST",
                "allowed_fields": ["h80_id", "protein_chains", "rna_chains"],
            },
            {
                "source_id": "SYN_CANDIDATES",
                "path": str(cand_file),
                "source_date_iso": "2027-01-01",
                "sha256": cand_sha,
                "bytes": cand_bytes,
                "role": "CANDIDATE_METADATA_TABLE",
                "allowed_fields": [
                    "entry_id",
                    "release_date",
                    "token_count",
                    "known_h80_shared",
                    "protected_and_cross_track_audit",
                    "protected_audit_observation",
                    "provenance_manifest_sha256",
                    "dedup_evidence_id",
                    "card5_card6_conflict",
                    "card5_card6_audit_status",
                    "protein_chains",
                    "rna_chains",
                    "complex_group_ids",
                    "source_group_ids",
                    "protected_bridge_ids",
                ],
            },
            {
                "source_id": "SYN_EXPLICIT_EDGES",
                "path": str(edges_file),
                "source_date_iso": "2027-01-01",
                "sha256": edges_sha,
                "bytes": edges_bytes,
                "role": "EXPLICIT_CONFLICT_EDGES_TABLE",
                "allowed_fields": ["source_id", "target_id", "edge_type", "evidence_id"],
            },
        ],
    }
    whitelist_p = data_dir / "whitelist_manifest.json"
    _write_json_0644(whitelist_p, whitelist_obj)

    tools_p = _create_synthetic_tools_manifest(
        root_dir, cmscan_src=cmscan_src, mmseqs_src=mmseqs_src
    )

    bundle_p = root_dir / "synthetic_bundle.json"
    _write_json_0644(
        bundle_p,
        {
            "whitelist_manifest": str(whitelist_p),
            "tools_manifest": str(tools_p),
            "allow_synthetic_tool_stubs": True,
            "require_exact_80": True,
        },
    )
    return bundle_p, whitelist_p, tools_p


# ============================================================================
# Gate 0 Test 1: Exact H80 Partial (18/80) with H80 Protein Complete (80/80)
# ============================================================================


def test_1_h80_partial_18_of_80(tmp_base: Path) -> str:
    work = tmp_base / "t1_partial_18_of_80"
    bundle_p, wl_p, tools_p = _build_synthetic_bundle(work, scenario="partial_18_of_80")
    out_report = work / "out" / "worker_report.json"

    report = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_p,
        tools_manifest_path=tools_p,
        output_path=out_report,
        run_id="SYN_GATE0_T1_PARTIAL",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )
    det = report["deterministic_payload"]
    _expect(det["audit_verdict"] == "AUDIT_PASS_CLEAN", f"T1 verdict: {det['audit_verdict']}")
    _expect(
        det["registry_v3_sha256"] == worker.EXPECTED_REGISTRY_V3_SHA256,
        "T1 V3 SHA mismatch",
    )

    h80 = det["h80_reconciliation"]
    _expect(h80["h80_protein"]["assessed_count"] == 80, "T1 H80 protein assessed != 80")
    _expect(h80["h80_protein"]["effective_coverage"] == "COMPLETE", "T1 H80 protein != COMPLETE")
    _expect(h80["h80_rna_rfam"]["assessed_count"] == 18, "T1 H80 RNA assessed != 18")
    _expect(h80["h80_rna_rfam"]["unresolved_count"] == 62, "T1 H80 RNA unresolved != 62")
    _expect(h80["h80_rna_rfam"]["effective_coverage"] == "PARTIAL", "T1 H80 RNA != PARTIAL")

    # Track B MUST STOP_AT_ADAPTER with 0 B_DEV and 0 B_TEST, 0 transfer to Track A!
    tb = det["track_b_pretest_admissibility"]
    _expect(tb["pretest_adapter_status"] == "STOP_AT_ADAPTER", "T1 Track B did not STOP_AT_ADAPTER")
    _expect(tb["b_dev_admissible_components_count"] == 0, "T1 B_DEV != 0")
    _expect(tb["b_test_admissible_components_count"] == 0, "T1 B_TEST != 0")
    _expect(tb["track_a_borrowing_permitted"] is False, "T1 Track A borrowing not False")
    _expect(tb["matrix_relaxation_permitted"] is False, "T1 matrix relaxation not False")
    _expect(tb["zero_transfer_to_track_a_verified"] is True, "T1 zero transfer flag not True")

    # Track A retains its own A_DEV (4) and A_TEST (4), ZERO transfer from quarantined B_DEV (4) or B_TEST (7)
    pc = det["partition_conservation"]
    cb = pc["component_level"]["by_partition"]
    _expect(cb["A_DEV"] == 4, f"T1 A_DEV expected 4, got {cb['A_DEV']}")
    _expect(cb["B_DEV"] == 0, f"T1 B_DEV expected 0, got {cb['B_DEV']}")
    _expect(cb["B_TEST"] == 0, f"T1 B_TEST expected 0, got {cb['B_TEST']}")
    _expect(cb["A_TEST"] == 4, f"T1 A_TEST expected 4, got {cb['A_TEST']}")
    _expect(cb["QUARANTINED"] == 11, f"T1 QUARANTINED expected 11, got {cb['QUARANTINED']}")
    _expect(sum(cb.values()) == pc["component_level"]["total_components"] == 19, "T1 comp conservation")
    _expect(
        sum(pc["entry_level"]["by_partition"].values()) == pc["entry_level"]["total_entries"] == 19,
        "T1 entry conservation",
    )

    # Track A exposure disclosure prohibits confirmatory RNA-independence claim!
    ta = det["track_a_exposure_disclosure"]
    _expect(
        ta["confirmatory_rna_independence_claim_permitted"] is False,
        "T1 confirmatory_rna_independence_claim_permitted must be False",
    )

    # Machine-readable Stage-1B-2 factual gap manifest: exact 62 unresolved IDs (40 + 12 + 10)
    gm = det["stage1b2_gap_manifest"]
    _expect(gm["zero_outcome_based_selection_confirmed"] is True, "T1 gap manifest flag")
    rg = gm["h80_rna_rfam_gaps"]
    _expect(len(rg["missing_h80_rna_ids"]) == 40, "T1 missing_h80_rna_ids != 40")
    _expect(len(rg["unscreened_short_h80_rna_ids"]) == 12, "T1 unscreened_short_h80_rna_ids != 12")
    _expect(len(rg["unassignable_h80_rna_ids"]) == 10, "T1 unassignable_h80_rna_ids != 10")
    _expect(len(rg["all_unresolved_h80_rna_ids"]) == 62, "T1 all_unresolved_h80_rna_ids != 62")
    _expect(bundle_p.is_file(), "T1 bundle missing")

    return report["deterministic_payload_sha256"]


# ============================================================================
# Gate 0 Test 2: Exact H80 Complete (80/80) + All 5 Global Conflict Channels
# ============================================================================


def test_2_h80_complete_80_of_80_and_5channels(tmp_base: Path) -> str:
    work = tmp_base / "t2_complete_80_of_80"
    _bundle_p, wl_p, tools_p = _build_synthetic_bundle(
        work, scenario="complete_80_of_80_5channels"
    )
    out_report = work / "out" / "worker_report.json"

    report = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_p,
        tools_manifest_path=tools_p,
        output_path=out_report,
        run_id="SYN_GATE0_T2_COMPLETE",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )
    det = report["deterministic_payload"]
    _expect(det["audit_verdict"] == "AUDIT_PASS_CLEAN", f"T2 verdict: {det['audit_verdict']}")

    h80 = det["h80_reconciliation"]
    _expect(h80["h80_protein"]["assessed_count"] == 80, "T2 H80 protein != 80")
    _expect(h80["h80_protein"]["effective_coverage"] == "COMPLETE", "T2 H80 protein != COMPLETE")
    _expect(h80["h80_rna_rfam"]["assessed_count"] == 80, "T2 H80 RNA != 80")
    _expect(h80["h80_rna_rfam"]["effective_coverage"] == "COMPLETE", "T2 H80 RNA != COMPLETE")

    # Verify before vs after local cmscan coverage transition (18/80 -> 80/80, 62 newly resolved)
    trans = h80["h80_rna_rfam"]["coverage_transition"]
    _expect(trans["before_local_cmscan"]["assessed_count"] == 18, "T2 before_local_cmscan != 18")
    _expect(trans["after_local_cmscan"]["assessed_count"] == 80, "T2 after_local_cmscan != 80")
    _expect(trans["newly_resolved_count"] == 62, "T2 newly_resolved_count != 62")

    # Track B admitted: 4 B_DEV enrolled, 6 B_TEST enrolled (+1 over-cap = 7 total B_TEST components)
    tb = det["track_b_pretest_admissibility"]
    _expect(
        tb["pretest_adapter_status"] == "READY_FOR_TRACK_B_ADAPTER_HANDOFF",
        f"T2 Track B status: {tb['pretest_adapter_status']}",
    )
    _expect(tb["b_dev_enrolled_components_count"] == 4, f"T2 B_DEV enrolled != 4: {tb['b_dev_enrolled_components_count']}")
    _expect(tb["b_test_enrolled_components_count"] == 6, f"T2 B_TEST enrolled != 6: {tb['b_test_enrolled_components_count']}")

    # All 5 global bridge/protected components quarantined!
    # 4 cross-window bridges (PROTEIN_HOMOLOGY, RNA_HOMOLOGY, COMPLEX_BRIDGE, SOURCE_BRIDGE) = 8 entries -> 4 components
    # + 1 PROTECTED_BRIDGE component (1 entry) = 5 quarantined components, 9 quarantined entries!
    pc = det["partition_conservation"]
    cb = pc["component_level"]["by_partition"]
    eb = pc["entry_level"]["by_partition"]
    enr = pc["enrolled_representative_level"]

    _expect(cb["A_DEV"] == 4 and cb["B_DEV"] == 4, f"T2 dev split mismatch: {cb}")
    _expect(cb["B_TEST"] == 7, f"T2 B_TEST components expected 7, got {cb['B_TEST']}")
    _expect(cb["A_TEST"] == 4, f"T2 A_TEST components expected 4, got {cb['A_TEST']}")
    _expect(cb["QUARANTINED"] == 5, f"T2 QUARANTINED components expected 5, got {cb['QUARANTINED']}")
    _expect(eb["QUARANTINED"] == 9, f"T2 QUARANTINED entries expected 9, got {eb['QUARANTINED']}")
    _expect(sum(cb.values()) == pc["component_level"]["total_components"] == 24, "T2 comp sum")
    _expect(sum(eb.values()) == pc["entry_level"]["total_entries"] == 28, "T2 entry sum")
    _expect(
        enr["total_enrolled_components"] == 18
        and enr["total_over_cap_components"] == 1
        and enr["total_quarantined_components"] == 5,
        f"T2 enrolled split mismatch: {enr}",
    )
    _expect(
        det["quarantine_reason_counts"]["CROSS_TIME_WINDOW_BRIDGE"]["component_count"] == 4,
        "T2 cross-window bridge quarantine count != 4",
    )
    _expect(
        det["quarantine_reason_counts"]["PROTECTED_BRIDGE_DETECTED"]["component_count"] == 1,
        "T2 protected bridge quarantine count != 1",
    )

    # Gap manifest for H80 RNA-Rfam is empty
    _expect(
        len(det["stage1b2_gap_manifest"]["h80_rna_rfam_gaps"]["all_unresolved_h80_rna_ids"]) == 0,
        "T2 H80 RNA gaps should be empty",
    )
    return report["deterministic_payload_sha256"]


# ============================================================================
# Gate 0 Test 3: Disjoint Screening States & Fail-Closed Contradictions
# ============================================================================


def test_3_disjoint_screening_and_contradictions(tmp_base: Path) -> None:
    work = tmp_base / "t3_contradictions"
    _chmod_dir_0755(work)

    # 3a. Bare "no hit" WITHOUT cmscan_completed=True -> CONTRADICTION (NEVER SCREENED_NO_HIT!)
    ev_bare = worker.evaluate_rna_chain_record(
        {
            "chain_key": "SYN_C__R1",
            "canonical_chain_id": "SYN_C:R1",
            "sequence": None,
            "preexisting_status": "SCREENED_NO_HIT",
            "preexisting_rfam_families": [],
            "preexisting_cmscan_completed": False,
        },
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
    )
    _expect(ev_bare["status"] == "CONTRADICTION", f"Bare no-hit should be CONTRADICTION: {ev_bare}")

    # 3b. SCREENED_HIT with empty Rfam families -> CONTRADICTION
    ev_empty_hit = worker.evaluate_rna_chain_record(
        {
            "chain_key": "SYN_C__R2",
            "canonical_chain_id": "SYN_C:R2",
            "sequence": "AUGCAUGCAUGCAUGCAUGC",
            "preexisting_status": "SCREENED_HIT",
            "preexisting_rfam_families": [],
            "preexisting_cmscan_completed": True,
        },
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
    )
    _expect(ev_empty_hit["status"] == "CONTRADICTION", f"Empty hit should be CONTRADICTION: {ev_empty_hit}")

    # 3c. SCREENED_NO_HIT with non-empty Rfam families -> CONTRADICTION
    ev_nohit_fams = worker.evaluate_rna_chain_record(
        {
            "chain_key": "SYN_C__R3",
            "canonical_chain_id": "SYN_C:R3",
            "sequence": "AUGCAUGCAUGCAUGCAUGC",
            "preexisting_status": "SCREENED_NO_HIT",
            "preexisting_rfam_families": ["RF00001"],
            "preexisting_cmscan_completed": True,
        },
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
    )
    _expect(ev_nohit_fams["status"] == "CONTRADICTION", f"No-hit w/ fams should be CONTRADICTION: {ev_nohit_fams}")

    # 3d. Real subprocess cmscan failure (rc=2) -> TOOL_EXECUTION_FAILED (NEVER SCREENED_NO_HIT!)
    fail_cmscan = work / "cmscan_fail_rc2"
    _write_exec_0755(
        fail_cmscan,
        f"#!{PROTENIX_PY}\nimport sys\nsys.stderr.write('simulated crash\\n')\nsys.exit(2)\n",
    )
    hits_f, rec_f = worker.run_local_cmscan_rfam(
        {"SYN_Q1": "AUGCAUGCAUGCAUGCAUGC"},
        cmscan_bin=fail_cmscan,
        rfam_cm_path=work / "dummy.cm",
        limits=worker.ToolResourceLimits(max_cmscan_wall_s=5, threads=1),
        work_dir=work / "rc2_run",
        batch_label="rc2",
    )
    _expect(rec_f["completed"] is False and rec_f["error_code"] == "ERR_CMSCAN_NONZERO_RC", f"rc2 receipt: {rec_f}")
    ev_fail = worker.evaluate_rna_chain_record(
        {"chain_key": "SYN_Q1", "canonical_chain_id": "SYN_Q1", "sequence": "AUGCAUGCAUGCAUGCAUGC"},
        local_cmscan_hits=hits_f,
        local_cmscan_receipt=rec_f,
    )
    _expect(ev_fail["status"] == "TOOL_EXECUTION_FAILED", f"rc2 chain status: {ev_fail}")

    # 3e. Real subprocess cmscan timeout -> process group killed -> TIMEOUT -> TOOL_EXECUTION_FAILED!
    slow_cmscan = work / "cmscan_timeout"
    _write_exec_0755(
        slow_cmscan,
        f"#!{PROTENIX_PY}\nimport time\ntime.sleep(30)\n",
    )
    hits_t, rec_t = worker.run_local_cmscan_rfam(
        {"SYN_Q2": "AUGCAUGCAUGCAUGCAUGC"},
        cmscan_bin=slow_cmscan,
        rfam_cm_path=work / "dummy.cm",
        limits=worker.ToolResourceLimits(max_cmscan_wall_s=1, threads=1),
        work_dir=work / "timeout_run",
        batch_label="timeout",
    )
    _expect(rec_t["completed"] is False and rec_t["timed_out"] is True and rec_t["status"] == "TIMEOUT", f"timeout receipt: {rec_t}")
    ev_t = worker.evaluate_rna_chain_record(
        {"chain_key": "SYN_Q2", "canonical_chain_id": "SYN_Q2", "sequence": "AUGCAUGCAUGCAUGCAUGC"},
        local_cmscan_hits=hits_t,
        local_cmscan_receipt=rec_t,
    )
    _expect(ev_t["status"] == "TOOL_EXECUTION_FAILED", f"timeout chain status: {ev_t}")

    # 3f. Malformed tblout (NaN E-value / unknown query) -> PARSE_CONTRADICTION -> CONTRADICTION!
    bad_tblout_cmscan = work / "cmscan_bad_tblout"
    _write_exec_0755(
        bad_tblout_cmscan,
        (
            f"#!{PROTENIX_PY}\nimport sys\nfrom pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "tbl = Path(args[args.index('--tblout') + 1])\n"
            "tbl.write_text('FAM RF00001 UNKNOWN_Q - cm 1 20 1 20 + no 1 0.5 0.0 50.0 NaN ! bad\\n', encoding='utf-8')\n"
        ),
    )
    hits_b, rec_b = worker.run_local_cmscan_rfam(
        {"SYN_Q3": "AUGCAUGCAUGCAUGCAUGC"},
        cmscan_bin=bad_tblout_cmscan,
        rfam_cm_path=work / "dummy.cm",
        limits=worker.ToolResourceLimits(max_cmscan_wall_s=5, threads=1),
        work_dir=work / "bad_tblout_run",
        batch_label="bad_tbl",
    )
    _expect(rec_b["completed"] is False and rec_b["status"] == "PARSE_CONTRADICTION", f"bad tblout receipt: {rec_b}")
    ev_b = worker.evaluate_rna_chain_record(
        {"chain_key": "SYN_Q3", "canonical_chain_id": "SYN_Q3", "sequence": "AUGCAUGCAUGCAUGCAUGC"},
        local_cmscan_hits=hits_b,
        local_cmscan_receipt=rec_b,
    )
    _expect(ev_b["status"] == "CONTRADICTION", f"bad tblout chain status: {ev_b}")

    # 3g. Reconcile small synthetic panel containing ALL disjoint non-complete statuses -> NEVER COMPLETE!
    all_states_panel = [
        {
            "h80_id": "SYN_S_01",
            "protein_chains": [{"chain_key": "P1", "canonical_chain_id": "P1", "sequence": "M" * 30, "preexisting_protein_cluster_id": "PC1", "preexisting_mmseqs_completed": True}],
            "rna_chains": [{"chain_key": "R1", "canonical_chain_id": "R1", "sequence": None}],
        },
        {
            "h80_id": "SYN_S_02",
            "protein_chains": [{"chain_key": "P2", "canonical_chain_id": "P2", "sequence": "M" * 30, "preexisting_protein_cluster_id": "PC2", "preexisting_mmseqs_completed": True}],
            "rna_chains": [{"chain_key": "R2", "canonical_chain_id": "R2", "sequence": "ACGUACGU"}],
        },
        {
            "h80_id": "SYN_S_03",
            "protein_chains": [{"chain_key": "P3", "canonical_chain_id": "P3", "sequence": "M" * 30, "preexisting_protein_cluster_id": "PC3", "preexisting_mmseqs_completed": True}],
            "rna_chains": [{"chain_key": "R3", "canonical_chain_id": None, "sequence": "ACGU" * 10, "unassignable": True}],
        },
        {
            "h80_id": "SYN_S_04",
            "protein_chains": [{"chain_key": "P4", "canonical_chain_id": "P4", "sequence": "M" * 30, "preexisting_protein_cluster_id": "PC4", "preexisting_mmseqs_completed": True}],
            "rna_chains": [{"chain_key": "R4", "canonical_chain_id": "R4", "sequence": "ACGU" * 10, "duplicate_or_collision": True}],
        },
        {
            "h80_id": "SYN_S_05",
            "protein_chains": [{"chain_key": "P5", "canonical_chain_id": "P5", "sequence": "M" * 30, "preexisting_protein_cluster_id": "PC5", "preexisting_mmseqs_completed": True}],
            "rna_chains": [{"chain_key": "SYN_Q1", "canonical_chain_id": "R5", "sequence": "ACGU" * 10}],
        },
        {
            "h80_id": "SYN_S_06",
            "protein_chains": [{"chain_key": "P6", "canonical_chain_id": "P6", "sequence": "M" * 30, "preexisting_protein_cluster_id": "PC6", "preexisting_mmseqs_completed": True}],
            "rna_chains": [{"chain_key": "R6", "canonical_chain_id": "R6", "sequence": None, "preexisting_status": "SCREENED_NO_HIT", "preexisting_rfam_families": [], "preexisting_cmscan_completed": False}],
        },
    ]
    rec_mix, _rf, _pc = worker.reconcile_h80_panel(
        all_states_panel,
        local_cmscan_hits=hits_f,
        local_cmscan_receipt=rec_f,
        local_mmseqs_clusters=None,
        local_mmseqs_receipt=None,
        require_exact_80=False,
    )
    sc = rec_mix["h80_rna_rfam"]["entry_status_counts"]
    _expect(rec_mix["h80_rna_rfam"]["assessed_count"] == 0, f"Should have 0 complete: {sc}")
    _expect(rec_mix["h80_rna_rfam"]["effective_coverage"] == "UNKNOWN", "Should be UNKNOWN")
    for required_st in (
        "MISSING_SEQUENCE",
        "UNSCREENED_SHORT_RNA",
        "UNASSIGNABLE",
        "DUPLICATE_OR_COLLISION",
        "TOOL_EXECUTION_FAILED",
        "CONTRADICTION",
    ):
        _expect(sc[required_st] == 1, f"Missing disjoint count for {required_st}: {sc}")


# ============================================================================
# Gate 0 Test 4: Anti-Leakage Whitelist Firewall
# ============================================================================


def test_4_anti_leakage_whitelist_firewall(tmp_base: Path) -> None:
    work = tmp_base / "t4_firewall"
    _chmod_dir_0755(work)

    def _run_wl(entry_override: Dict[str, Any], payload: Any = None, fname: str = "meta.json") -> None:
        fpath = work / fname
        if payload is not None:
            b, s = _write_json_0644(fpath, payload)
        else:
            b, s = _write_json_0644(fpath, {"records": [{"entry_id": "SYN_1"}]})
        entry = {
            "source_id": "SYN_TEST_SRC",
            "path": str(fpath),
            "source_date_iso": "2027-01-01",
            "sha256": s,
            "bytes": b,
            "role": "CANDIDATE_METADATA_TABLE",
            "allowed_fields": ["entry_id"],
        }
        entry.update(entry_override)
        wl_p = work / "wl_test.json"
        _write_json_0644(
            wl_p,
            {
                "schema": worker.WHITELIST_MANIFEST_SCHEMA,
                "manifest_id": "SYN_FW_TEST",
                "created_date_iso": "2027-01-01",
                "entries": [entry],
            },
        )
        worker.validate_input_whitelist_manifest(wl_p, mode="synthetic-gate0")

    # 4a. Forbidden extensions (including compressed .cif.gz)
    for ext in (".cif", ".mmcif", ".pdb", ".bcif", ".mrc", ".map", ".pt", ".pth", ".ckpt", ".h5", ".npz", ".cif.gz"):
        bad_f = work / f"syn_bad{ext}"
        bad_f.write_bytes(b"{}")
        os.chmod(str(bad_f), 0o644)
        err = _expect_raises(
            (ValueError, RuntimeError),
            lambda p=bad_f: _run_wl(
                {"path": str(p), "bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}
            ),
            f"forbidden extension {ext}",
        )
        _expect("FORBIDDEN_EXTENSION" in err, f"Expected FORBIDDEN_EXTENSION for {ext}, got {err}")

    # 4b. Forbidden sealed/protected path segments
    for seg in (
        "gate0b_official_private_vault_v7",
        "Sealed71",
        "f1_locked_confirm",
        "D_2025H2_Untouched70",
        "E=2026",
        "Lockbox",
        "MC-BlindTest",
        "Rfam 15.1",
        "stage1a_cache/bundles",
    ):
        sealed_dir = work / "sealed_sim" / seg
        sealed_dir.mkdir(parents=True, exist_ok=True)
        sf = sealed_dir / "meta.json"
        b, s = _write_json_0644(sf, {"records": [{"entry_id": "SYN_1"}]})
        err = _expect_raises(
            (ValueError, RuntimeError),
            lambda p=sf, bb=b, ss=s: _run_wl({"path": str(p), "bytes": bb, "sha256": ss}),
            f"forbidden sealed path {seg}",
        )
        _expect("FORBIDDEN_SEALED_PATH" in err, f"Expected FORBIDDEN_SEALED_PATH for {seg}, got {err}")

    # 4c. Forbidden coordinate/map/label keys (including nested!)
    for bad_key in (
        "coords",
        "atom_coords",
        "gt_coords",
        "pr_dockq",
        "dockq",
        "ground_truth",
        "density_map",
        "halfmap",
        "label_dict",
    ):
        err = _expect_raises(
            (ValueError, RuntimeError),
            lambda k=bad_key: _run_wl(
                {"allowed_fields": ["entry_id", "nested"]},
                payload={"records": [{"entry_id": "SYN_1", "nested": {k: [1, 2, 3]}}]},
                fname=f"bad_key_{bad_key}.json",
            ),
            f"forbidden key {bad_key}",
        )
        _expect("FORBIDDEN_RECORD_KEY" in err, f"Expected FORBIDDEN_RECORD_KEY for {bad_key}, got {err}")

    # 4d. Undeclared field outside allowed_fields
    err_uf = _expect_raises(
        (ValueError, RuntimeError),
        lambda: _run_wl(
            {"allowed_fields": ["entry_id"]},
            payload={"records": [{"entry_id": "SYN_1", "undeclared_extra": "x"}]},
            fname="undeclared.json",
        ),
        "undeclared field",
    )
    _expect("DISALLOWED_FIELD" in err_uf, f"Unexpected undeclared field err: {err_uf}")

    # 4e. Missing/bad source_date_iso
    _expect_raises(
        (ValueError, RuntimeError),
        lambda: _run_wl({"source_date_iso": "2027-99-99"}),
        "invalid source_date_iso",
    )

    # 4f. SHA-256 mismatch
    err_sha = _expect_raises(
        (ValueError, RuntimeError),
        lambda: _run_wl({"sha256": "0" * 64}),
        "SHA-256 mismatch",
    )
    _expect("SHA256_MISMATCH" in err_sha, f"Unexpected sha mismatch err: {err_sha}")

    # 4g. Byte mismatch
    err_b = _expect_raises(
        (ValueError, RuntimeError),
        lambda: _run_wl({"bytes": 999999}),
        "byte mismatch",
    )
    _expect("BYTES_MISMATCH" in err_b, f"Unexpected bytes mismatch err: {err_b}")

    # 4h. Symlink rejection
    real_target = work / "real_target.json"
    tb, ts = _write_json_0644(real_target, {"records": [{"entry_id": "SYN_1"}]})
    sym_p = work / "symlink_input.json"
    os.symlink(str(real_target), str(sym_p))
    err_sym = _expect_raises(
        (ValueError, RuntimeError),
        lambda: _run_wl({"path": str(sym_p), "bytes": tb, "sha256": ts}),
        "symlink input",
    )
    _expect("SYMLINK_FORBIDDEN" in err_sym, f"Unexpected symlink err: {err_sym}")


# ============================================================================
# Gate 0 Test 5: Real Pinned Local Assets SHA-256 + Fail-Closed live-offline
# ============================================================================


def test_5_real_pinned_tools_and_fail_closed_live_mode(tmp_base: Path) -> None:
    # 5a. Verify ALL 9 real pinned local tools/DBs/indexes/V3 SHA-256 on disk
    #     (reads ONLY card8_gate0a_local_assets_manifest_v1_0.json & tool binaries — ZERO PDB/metadata!)
    real_assets = worker.verify_real_pinned_local_assets(verify_on_disk_sha256=True)
    _expect(
        real_assets["all_pinned_real_assets_verified"] is True
        and real_assets["verified_count"] == 9,
        f"Pinned real assets verification failed: {real_assets}",
    )
    _expect(
        real_assets["assets"]["dualtrack_registry_v3"]["sha256"]
        == worker.EXPECTED_REGISTRY_V3_SHA256,
        "V3 SHA mismatch in real assets check",
    )

    # 5b. Fail-closed --mode live-offline checks
    work = tmp_base / "t5_live_failclosed"
    _bundle_p, wl_p, tools_p = _build_synthetic_bundle(work, scenario="partial_18_of_80")
    out_live = work / "out_live" / "worker_report.json"

    # Synthetic stubs forbidden in live-offline
    err_stub = _expect_raises(
        RuntimeError,
        lambda: worker.execute_stage1b1_metadata_audit(
            mode="live-offline",
            whitelist_manifest_path=wl_p,
            tools_manifest_path=tools_p,
            output_path=out_live,
            run_id="SYN_LIVE_DENY_1",
            limits=worker.ToolResourceLimits(threads=1),
            allow_synthetic_tool_stubs=True,
        ),
        "live-offline with synthetic stubs",
    )
    _expect("ERR_LIVE_MODE_FORBIDS_SYNTHETIC_STUBS" in err_stub, f"Unexpected err: {err_stub}")

    # Missing authorization receipt (or wrong UID if root) fails closed
    err_no_rec = _expect_raises(
        RuntimeError,
        lambda: worker.execute_stage1b1_metadata_audit(
            mode="live-offline",
            whitelist_manifest_path=wl_p,
            tools_manifest_path=worker.LOCAL_ASSETS_MANIFEST_PATH,
            output_path=out_live,
            run_id="SYN_LIVE_DENY_2",
            limits=worker.ToolResourceLimits(threads=1),
            allow_synthetic_tool_stubs=False,
            authorization_receipt_path=None,
            ledger_dir=work / "ledger",
        ),
        "live-offline without authorization receipt / wrong UID",
    )
    _expect(
        "ERR_LIVE_MODE_REQUIRES_NOBODY" in err_no_rec
        or "ERR_LIVE_MODE_MISSING_AUTHORIZATION_RECEIPT" in err_no_rec,
        f"Unexpected live deny err: {err_no_rec}",
    )

    # Tampered receipt validation unit test
    ledger_dir = work / "ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    valid_receipt = {
        "schema": worker.AUTH_RECEIPT_SCHEMA,
        "authorization_status": worker.AUTH_STATUS_REQUIRED,
        "zero_coordinates_confirmed": True,
        "zero_network_confirmed": True,
        "zero_gpu_confirmed": True,
        "run_id": "SYN_LIVE_REC_TEST",
        "worker_sha256": worker.sha256_file(WORKER_PATH),
        "controller_sha256": worker.sha256_file(CONTROLLER_PATH),
        "spec_sha256": worker.sha256_file(SPEC_PATH),
        "registry_v3_sha256": worker.EXPECTED_REGISTRY_V3_SHA256,
        "whitelist_manifest_sha256": worker.sha256_file(wl_p),
        "tools_manifest_sha256": worker.sha256_file(worker.LOCAL_ASSETS_MANIFEST_PATH),
        "output_dir": str(out_live.parent.resolve()),
        "ledger_dir": str(ledger_dir.resolve()),
        "max_wall_s": 3600,
    }
    rec_ok_p = work / "receipt_ok.json"
    _write_json_0644(rec_ok_p, valid_receipt)
    verified_rec = worker.verify_live_offline_authorization_receipt(
        rec_ok_p,
        run_id="SYN_LIVE_REC_TEST",
        worker_path=WORKER_PATH,
        controller_path=CONTROLLER_PATH,
        spec_path=SPEC_PATH,
        registry_v3_sha256=worker.EXPECTED_REGISTRY_V3_SHA256,
        whitelist_manifest_sha256=worker.sha256_file(wl_p),
        tools_manifest_sha256=worker.sha256_file(worker.LOCAL_ASSETS_MANIFEST_PATH),
        output_dir=out_live.parent.resolve(),
        ledger_dir=ledger_dir.resolve(),
        limits=worker.ToolResourceLimits(max_total_wall_s=3600),
    )
    _expect(verified_rec["verified"] is True, "Valid receipt verification failed")

    # Every critical tamper field must reject
    for field, bad_val in (
        ("authorization_status", "DENIED"),
        ("zero_coordinates_confirmed", False),
        ("zero_network_confirmed", False),
        ("zero_gpu_confirmed", False),
        ("run_id", "WRONG_RUN_ID"),
        ("worker_sha256", "0" * 64),
        ("registry_v3_sha256", "f" * 64),
        ("max_wall_s", 10),
    ):
        tampered = dict(valid_receipt)
        tampered[field] = bad_val
        tp = work / f"receipt_bad_{field}.json"
        _write_json_0644(tp, tampered)
        _expect_raises(
            RuntimeError,
            lambda p=tp: worker.verify_live_offline_authorization_receipt(
                p,
                run_id="SYN_LIVE_REC_TEST",
                worker_path=WORKER_PATH,
                controller_path=CONTROLLER_PATH,
                spec_path=SPEC_PATH,
                registry_v3_sha256=worker.EXPECTED_REGISTRY_V3_SHA256,
                whitelist_manifest_sha256=worker.sha256_file(wl_p),
                tools_manifest_sha256=worker.sha256_file(worker.LOCAL_ASSETS_MANIFEST_PATH),
                output_dir=out_live.parent.resolve(),
                ledger_dir=ledger_dir.resolve(),
                limits=worker.ToolResourceLimits(max_total_wall_s=3600),
            ),
            f"tampered receipt field {field}",
        )


# ============================================================================
# Gate 0 Test 6: Controller Atomic Claim, Deep Verification, Timeout Kill, EACCES
# ============================================================================


def _run_controller_cli(
    extra_args: List[str],
    *,
    optimize: bool = False,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    flags = ["-I", "-B", "-O"] if optimize else ["-I", "-B"]
    cmd = [PROTENIX_PY, *flags, str(CONTROLLER_PATH), *extra_args]
    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        close_fds=True,
        check=False,
    )


def test_6_controller_claim_deep_verify_timeout_eacces(tmp_base: Path) -> None:
    work = tmp_base / "t6_controller"
    _chmod_dir_0755(work)
    bundle_partial, _wl1, _tl1 = _build_synthetic_bundle(
        work / "b_partial", scenario="partial_18_of_80"
    )
    bundle_complete, _wl2, _tl2 = _build_synthetic_bundle(
        work / "b_complete", scenario="complete_80_of_80_5channels"
    )

    ledger_dir = work / "ledger_parent_only"
    out_ok = work / "out_ok_1"

    # 6a. Real controller end-to-end run with real kernel EACCES probe on gate0b_official_private_vault_v7!
    proc_ok = _run_controller_cli(
        [
            "--mode",
            "synthetic-gate0",
            "--run-id",
            "SYN_CTRL_RUN_001",
            "--ledger-dir",
            str(ledger_dir),
            "--output-dir",
            str(out_ok),
            "--synthetic-bundle",
            str(bundle_partial),
            "--require-eacces-probe",
            "--threads",
            "1",
        ]
    )
    _expect(
        proc_ok.returncode == 0,
        f"T6a controller failed: rc={proc_ok.returncode}, stderr={proc_ok.stderr}",
    )

    # Verify ledger_dir permissions (`0700 0:0` when root, `0700` always)
    st_ld = os.lstat(str(ledger_dir))
    _expect((st_ld.st_mode & 0o777) == 0o700, f"T6a ledger_dir mode != 0700: {oct(st_ld.st_mode)}")
    if os.geteuid() == 0:
        _expect(st_ld.st_uid == 0 and st_ld.st_gid == 0, "T6a ledger_dir not 0:0")
        st_out = os.lstat(str(out_ok))
        _expect(
            st_out.st_uid == 65534 and st_out.st_gid == 65534,
            f"T6a output_dir not nobody-owned: {st_out.st_uid}:{st_out.st_gid}",
        )

    rep_ok = json.loads((out_ok / "worker_report.json").read_text(encoding="utf-8"))
    _expect(
        rep_ok["operational_metadata"]["eacces_probe"]["eacces_confirmed"] is True
        and rep_ok["operational_metadata"]["eacces_probe"]["errno_name"] == "EACCES",
        f"T6a EACCES not confirmed on real vault: {rep_ok['operational_metadata']['eacces_probe']}",
    )
    led_ok = json.loads((ledger_dir / "ledger_SYN_CTRL_RUN_001.json").read_text(encoding="utf-8"))
    _expect(led_ok["terminal_status"] == "VERIFIED_PASS", f"T6a ledger status: {led_ok}")

    # 6b. Real kernel EACCES probe on temp 0700 (when root) or 0000 (when nobody) vault
    temp_vault = work / "temp_vault_eacces"
    temp_vault.mkdir(parents=True, exist_ok=True)
    os.chmod(str(temp_vault), 0o700 if os.geteuid() == 0 else 0o000)
    out_tv = work / "out_temp_vault"
    proc_tv = _run_controller_cli(
        [
            "--mode",
            "synthetic-gate0",
            "--run-id",
            "SYN_CTRL_TEMPVAULT",
            "--ledger-dir",
            str(ledger_dir),
            "--output-dir",
            str(out_tv),
            "--synthetic-bundle",
            str(bundle_complete),
            "--vault-probe-path",
            str(temp_vault),
            "--require-eacces-probe",
            "--threads",
            "1",
        ]
    )
    os.chmod(str(temp_vault), 0o755)  # restore so cleanup works cleanly
    _expect(
        proc_tv.returncode == 0,
        f"T6b temp vault controller failed: rc={proc_tv.returncode}, stderr={proc_tv.stderr}",
    )
    rep_tv = json.loads((out_tv / "worker_report.json").read_text(encoding="utf-8"))
    _expect(
        rep_tv["operational_metadata"]["eacces_probe"]["eacces_confirmed"] is True,
        "T6b temp vault EACCES not confirmed",
    )

    # 6c. Repeat same run_id -> ERR_RUN_ID_ALREADY_CLAIMED, zero child spawned, output_dir NOT created!
    out_dup = work / "out_dup_should_not_exist"
    proc_dup = _run_controller_cli(
        [
            "--mode",
            "synthetic-gate0",
            "--run-id",
            "SYN_CTRL_RUN_001",
            "--ledger-dir",
            str(ledger_dir),
            "--output-dir",
            str(out_dup),
            "--synthetic-bundle",
            str(bundle_partial),
        ]
    )
    _expect(proc_dup.returncode != 0, "T6c duplicate run_id should fail")
    _expect("ERR_RUN_ID_ALREADY_CLAIMED" in proc_dup.stderr, f"T6c stderr: {proc_dup.stderr}")
    _expect(not out_dup.exists(), "T6c duplicate run_id must not create output_dir")

    # 6d. Concurrent 2-process race on identical run_id -> exact 1 winner, exact 1 ERR_RUN_ID_ALREADY_CLAIMED
    env_race = dict(os.environ)
    env_race["CUDA_VISIBLE_DEVICES"] = ""
    out_r1 = work / "out_race_1"
    out_r2 = work / "out_race_2"
    p1 = subprocess.Popen(
        [
            PROTENIX_PY,
            "-I",
            "-B",
            str(CONTROLLER_PATH),
            "--mode",
            "synthetic-gate0",
            "--run-id",
            "SYN_CTRL_RACE_001",
            "--ledger-dir",
            str(ledger_dir),
            "--output-dir",
            str(out_r1),
            "--synthetic-bundle",
            str(bundle_partial),
            "--threads",
            "1",
        ],
        env=env_race,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        close_fds=True,
    )
    p2 = subprocess.Popen(
        [
            PROTENIX_PY,
            "-I",
            "-B",
            str(CONTROLLER_PATH),
            "--mode",
            "synthetic-gate0",
            "--run-id",
            "SYN_CTRL_RACE_001",
            "--ledger-dir",
            str(ledger_dir),
            "--output-dir",
            str(out_r2),
            "--synthetic-bundle",
            str(bundle_partial),
            "--threads",
            "1",
        ],
        env=env_race,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        close_fds=True,
    )
    o1, e1 = p1.communicate(timeout=30)
    o2, e2 = p2.communicate(timeout=30)
    rcs = sorted([p1.returncode, p2.returncode])
    _expect(rcs[0] == 0 and rcs[1] != 0, f"T6d race expected (0, nonzero), got {(p1.returncode, p2.returncode)}")
    loser_err = e1 if p1.returncode != 0 else e2
    _expect("ERR_RUN_ID_ALREADY_CLAIMED" in loser_err, f"T6d loser err: {loser_err}")
    _expect((out_r1.exists() ^ out_r2.exists()), "T6d exactly one output_dir must exist")

    # 6e. Pre-existing output_dir rejected without mutating existing sentinel file
    pre_out = work / "pre_existing_out"
    _chmod_dir_0755(pre_out)
    sentinel_file = pre_out / "keep_me.txt"
    sentinel_file.write_text("UNTOUCHED", encoding="utf-8")
    proc_pre = _run_controller_cli(
        [
            "--mode",
            "synthetic-gate0",
            "--run-id",
            "SYN_CTRL_PREEXIST_OUT",
            "--ledger-dir",
            str(ledger_dir),
            "--output-dir",
            str(pre_out),
            "--synthetic-bundle",
            str(bundle_partial),
        ]
    )
    _expect(proc_pre.returncode != 0, "T6e pre-existing output_dir must fail")
    _expect(sentinel_file.read_text(encoding="utf-8") == "UNTOUCHED", "T6e existing dir mutated")
    _expect(not (pre_out / "worker_report.json").exists(), "T6e child should not have spawned")

    # 6f. Deep parent verification REJECTS fake-success stub children exiting rc=0!
    base_good_report = copy.deepcopy(rep_ok)

    def _run_fake_success_child(case_name: str, mutated_report: Dict[str, Any]) -> Dict[str, Any]:
        payload_file = work / f"fake_payload_{case_name}.json"
        _write_json_0644(payload_file, mutated_report)
        stub_worker = work / f"fake_worker_{case_name}.py"
        _write_exec_0755(
            stub_worker,
            (
                f"#!{PROTENIX_PY}\n"
                "import shutil, sys\n"
                "from pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "out = Path(args[args.index('--output') + 1])\n"
                f"shutil.copyfile({str(payload_file)!r}, str(out))\n"
                "sys.exit(0)\n"
            ),
        )
        run_id = f"SYN_FAKE_{case_name}"
        proc = _run_controller_cli(
            [
                "--mode",
                "synthetic-gate0",
                "--run-id",
                run_id,
                "--ledger-dir",
                str(ledger_dir),
                "--output-dir",
                str(work / f"out_fake_{case_name}"),
                "--synthetic-bundle",
                str(bundle_partial),
                "--worker-script",
                str(stub_worker),
                "--require-eacces-probe",
            ]
        )
        _expect(proc.returncode != 0, f"T6f fake-success {case_name} was erroneously accepted!")
        led = json.loads((ledger_dir / f"ledger_{run_id}.json").read_text(encoding="utf-8"))
        _expect(
            led["terminal_status"] == "PARENT_VERIFICATION_FAILED",
            f"T6f {case_name} wrong ledger status: {led['terminal_status']}",
        )
        return led

    # Fake case 1: tampered deterministic_payload_sha256
    r_bad_sha = copy.deepcopy(base_good_report)
    r_bad_sha["operational_metadata"]["run_id"] = "SYN_FAKE_BADSHA"
    r_bad_sha["deterministic_payload_sha256"] = "0" * 64
    led1 = _run_fake_success_child("BADSHA", r_bad_sha)
    _expect(any("SHA_MISMATCH" in e for e in led1["verification_errors"]), f"T6f BADSHA errs: {led1['verification_errors']}")

    # Fake case 2: broken 5-partition entry conservation sum (even with recomputed valid SHA!)
    r_bad_sum = copy.deepcopy(base_good_report)
    r_bad_sum["operational_metadata"]["run_id"] = "SYN_FAKE_BADSUM"
    r_bad_sum["deterministic_payload"]["partition_conservation"]["entry_level"]["by_partition"]["A_DEV"] += 5
    r_bad_sum["deterministic_payload_sha256"] = controller.canonical_json_sha256(
        r_bad_sum["deterministic_payload"]
    )
    led2 = _run_fake_success_child("BADSUM", r_bad_sum)
    _expect(
        any("ENTRY_CONSERVATION_SUM_MISMATCH" in e for e in led2["verification_errors"]),
        f"T6f BADSUM errs: {led2['verification_errors']}",
    )

    # Fake case 3: eacces_confirmed == False
    r_no_eacces = copy.deepcopy(base_good_report)
    r_no_eacces["operational_metadata"]["run_id"] = "SYN_FAKE_NOEACCES"
    r_no_eacces["operational_metadata"]["eacces_probe"]["eacces_confirmed"] = False
    led3 = _run_fake_success_child("NOEACCES", r_no_eacces)
    _expect(
        any("EACCES_NOT_CONFIRMED" in e for e in led3["verification_errors"]),
        f"T6f NOEACCES errs: {led3['verification_errors']}",
    )

    # Fake case 4: illicit B_DEV > 0 under partial 18/80 H80 RNA-Rfam (with valid SHA!)
    r_bad_tb = copy.deepcopy(base_good_report)
    r_bad_tb["operational_metadata"]["run_id"] = "SYN_FAKE_BADTB"
    r_bad_tb["deterministic_payload"]["track_b_pretest_admissibility"]["pretest_adapter_status"] = "READY_FOR_TRACK_B_ADAPTER_HANDOFF"
    r_bad_tb["deterministic_payload_sha256"] = controller.canonical_json_sha256(
        r_bad_tb["deterministic_payload"]
    )
    led4 = _run_fake_success_child("BADTB", r_bad_tb)
    _expect(
        any("INCOMPLETE_H80_MUST_STOP_AT_ADAPTER" in e for e in led4["verification_errors"]),
        f"T6f BADTB errs: {led4['verification_errors']}",
    )

    # 6g. Timeout process-group kill & terminal ledger (verifies grandchild is dead & zero auto-retry!)
    timeout_stub = work / "timeout_stub_worker.py"
    _write_exec_0755(
        timeout_stub,
        (
            f"#!{PROTENIX_PY}\n"
            "import subprocess, sys, time\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "out_dir = Path(args[args.index('--output') + 1]).parent\n"
            f"gc = subprocess.Popen([{PROTENIX_PY!r}, '-I', '-B', '-c', 'import time; time.sleep(60)'])\n"
            "(out_dir / 'grandchild.pid').write_text(str(gc.pid), encoding='utf-8')\n"
            "time.sleep(60)\n"
        ),
    )
    out_to = work / "out_timeout_kill"
    proc_to = _run_controller_cli(
        [
            "--mode",
            "synthetic-gate0",
            "--run-id",
            "SYN_CTRL_TIMEOUT_001",
            "--ledger-dir",
            str(ledger_dir),
            "--output-dir",
            str(out_to),
            "--synthetic-bundle",
            str(bundle_partial),
            "--worker-script",
            str(timeout_stub),
            "--timeout-s",
            "2",
        ]
    )
    _expect(proc_to.returncode == 124, f"T6g timeout expected rc=124, got {proc_to.returncode}")
    led_to = json.loads((ledger_dir / "ledger_SYN_CTRL_TIMEOUT_001.json").read_text(encoding="utf-8"))
    _expect(
        led_to["terminal_status"] == "TIMEOUT_KILLED"
        and led_to["process_group_killed"] is True
        and led_to["zero_auto_retry"] is True,
        f"T6g timeout ledger mismatch: {led_to}",
    )
    gc_pid_file = out_to / "grandchild.pid"
    if gc_pid_file.is_file():
        gcpid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        # Wait briefly for OS reaper
        dead = False
        for _ in range(20):
            try:
                os.kill(gcpid, 0)
                time.sleep(0.05)
            except ProcessLookupError:
                dead = True
                break
            except PermissionError:
                dead = False
                break
        _expect(dead, f"T6g grandchild pid {gcpid} survived process-group kill!")


# ============================================================================
# Gate 0 Test 7: Static AST Hygiene, Markdown Tables, & 2x Cold-Start Invariance
# ============================================================================


def test_7_ast_markdown_and_cold_start_reproducibility(
    tmp_base: Path,
    expected_partial_sha: str,
    expected_complete_sha: str,
) -> Dict[str, str]:
    # 7a. Static AST hygiene across ALL .py files in stage1b_metadata_audit/
    py_files = sorted(THIS_DIR.glob("*.py"))
    _expect(len(py_files) == 3, f"Expected 3 .py files in {THIS_DIR}, found {[p.name for p in py_files]}")

    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                _fail(f"Forbidden ast.Assert found in {pf.name}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in BANNED_IMPORTS:
                        _fail(f"Banned import {alias.name!r} in {pf.name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    if top in BANNED_IMPORTS:
                        _fail(f"Banned from-import {node.module!r} in {pf.name}:{node.lineno}")
        _expect("THIS_DIR" in src and "sys.path.insert" in src, f"Missing THIS_DIR sys.path in {pf.name}")

    # Verify worker invokes frozen dualtrack_registry_v3.py
    worker_src = WORKER_PATH.read_text(encoding="utf-8")
    _expect("dualtrack_registry_v3.py" in worker_src, "Worker must reference dualtrack_registry_v3.py")
    _expect(worker.EXPECTED_REGISTRY_V3_SHA256 in worker_src, "Worker must pin V3 SHA-256")
    _expect("build_dualtrack_registry" in worker_src, "Worker must invoke build_dualtrack_registry")

    # 7b. Markdown table validation (0 column mismatches & 0 unescaped inner '|')
    md_lines = SPEC_PATH.read_text(encoding="utf-8").splitlines()
    table_blocks: List[List[Tuple[int, str]]] = []
    current: List[Tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(md_lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            if current:
                table_blocks.append(current)
                current = []
            continue
        if in_fence:
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            current.append((idx, stripped))
        else:
            if current:
                table_blocks.append(current)
                current = []
    if current:
        table_blocks.append(current)

    _expect(len(table_blocks) >= 5, f"Expected >=5 Markdown tables in spec, found {len(table_blocks)}")
    for block in table_blocks:
        col_counts = []
        for lineno, row in block:
            # Count unescaped pipes (replace escaped \| first)
            clean_row = row.replace("\\|", "")
            cells = clean_row.split("|")[1:-1]
            for c in cells:
                if "|" in c:
                    _fail(f"Unescaped inner '|' in {SPEC_PATH.name}:{lineno}")
            col_counts.append((lineno, len(cells)))
        expected_cols = col_counts[0][1]
        for lineno, cnt in col_counts[1:]:
            if cnt != expected_cols:
                _fail(
                    f"Markdown table column mismatch at {SPEC_PATH.name}:{lineno}: "
                    f"got {cnt}, expected {expected_cols}"
                )

    # 7c. 2x isolated cold-start subprocesses (-I -B and -O -I -B) on SEPARATE temp bundle dirs
    #     proving bit-exact identical deterministic_payload_sha256!
    work = tmp_base / "t7_coldstart"
    _chmod_dir_0755(work)
    ledger_dir = work / "cold_ledger"

    cold_shas: Dict[str, str] = {}
    for label, scenario, opt, expected_sha in (
        ("partial_IB_1", "partial_18_of_80", False, expected_partial_sha),
        ("partial_OIB_2", "partial_18_of_80", True, expected_partial_sha),
        ("complete_IB_1", "complete_80_of_80_5channels", False, expected_complete_sha),
        ("complete_OIB_2", "complete_80_of_80_5channels", True, expected_complete_sha),
    ):
        b_dir = work / f"bundle_{label}"
        bundle_p, _wl, _tl = _build_synthetic_bundle(b_dir, scenario=scenario)
        out_dir = work / f"out_{label}"
        proc = _run_controller_cli(
            [
                "--mode",
                "synthetic-gate0",
                "--run-id",
                f"SYN_COLD_{label}",
                "--ledger-dir",
                str(ledger_dir),
                "--output-dir",
                str(out_dir),
                "--synthetic-bundle",
                str(bundle_p),
                "--require-eacces-probe",
                "--threads",
                "1",
            ],
            optimize=opt,
        )
        _expect(
            proc.returncode == 0,
            f"T7c cold-start {label} failed: rc={proc.returncode}, stderr={proc.stderr}",
        )
        got_sha = proc.stdout.strip().splitlines()[-1].strip()
        _expect(
            got_sha == expected_sha,
            f"T7c cold-start {label} SHA mismatch: got={got_sha}, expected={expected_sha}",
        )
        cold_shas[label] = got_sha

    _expect(
        cold_shas["partial_IB_1"] == cold_shas["partial_OIB_2"],
        "T7c partial -I -B vs -O -I -B mismatch",
    )
    _expect(
        cold_shas["complete_IB_1"] == cold_shas["complete_OIB_2"],
        "T7c complete -I -B vs -O -I -B mismatch",
    )
    return cold_shas


def main() -> int:
    worker.enforce_zero_gpu_environment()
    with tempfile.TemporaryDirectory(prefix="phase7_stage1b1_gate0_") as tmp_str:
        tmp_base = Path(tmp_str)
        os.chmod(str(tmp_base), 0o755)

        sha_partial = test_1_h80_partial_18_of_80(tmp_base)
        sha_complete = test_2_h80_complete_80_of_80_and_5channels(tmp_base)
        test_3_disjoint_screening_and_contradictions(tmp_base)
        test_4_anti_leakage_whitelist_firewall(tmp_base)
        test_5_real_pinned_tools_and_fail_closed_live_mode(tmp_base)
        test_6_controller_claim_deep_verify_timeout_eacces(tmp_base)
        cold_shas = test_7_ast_markdown_and_cold_start_reproducibility(
            tmp_base, sha_partial, sha_complete
        )

    summary = {
        "gate0_status": "ALL_7_TESTS_PASSED",
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "gid": os.getgid(),
        "egid": os.getegid(),
        "groups": sorted(os.getgroups()),
        "sys_flags": {
            "isolated": int(sys.flags.isolated),
            "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
            "optimize": int(sys.flags.optimize),
        },
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "partial_18_of_80_deterministic_payload_sha256": sha_partial,
        "complete_80_of_80_deterministic_payload_sha256": sha_complete,
        "cold_start_shas": cold_shas,
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
