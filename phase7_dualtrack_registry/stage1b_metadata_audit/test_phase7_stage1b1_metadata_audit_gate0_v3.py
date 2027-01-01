#!/usr/bin/env python3
"""
Phase 7 Stage-1B-1 Pure-CPU Anonymous Gate 0 Verification Suite (V3).

CRITICAL GUARANTEES:
- 100% anonymous synthetic metadata fixtures (`SYN_*`) ONLY.
- ZERO access to any real PDB/mmCIF files, real metadata JSONs, or sealed benchmark vaults.
  (Verifies ONLY `card8_gate0a_local_assets_manifest_v1_0.json` tool/DB/index binaries and
  frozen `dualtrack_registry_v3.py` SHA-256.)
- Pure-CPU, zero-GPU (`CUDA_VISIBLE_DEVICES=""`), zero-network (`0` banned imports),
  zero cross-version `_v1`/`_v2` imports, zero `ast.Assert` (100% identical across `-I -B`,
  `-O -I -B`, and `nobody -I -B`).

V3 Test Matrix (Preserves ALL V1/V2 Invariants + Closes ALL `Akeys.py` & `Codex #1 s465.3 #1-#2` Items):
  1. Exact H80 partial (`18/80` `SYN_H80_*`) + H80 Protein `80/80 COMPLETE`: `STOP_AT_ADAPTER`,
     `B_DEV=0, B_TEST=0`, `0` transfer to Track A, exact 62-ID gap manifest, `19` components (`4/0/0/4/11`).
  2. Exact H80 complete (`80/80` `SYN_H80_*`, `18 -> 80`) + all 5 conflict channels:
     `READY_FOR_TRACK_B_ADAPTER_HANDOFF`, `B_DEV=4, B_TEST=6` enrolled, `28` entries -> `24` components (`4/4/7/4/5`).
  3. Candidate Required-Chain & Full-Graph Completeness Gate + Exact Per-Scenario Counts:
     `T3a` (`protein_chains=[]`) -> exact `25` quarantined components; `T3b` (`rna_chains=[]`) -> exact `24`
     quarantined components; `T3c` (unaudited `COMPLEX_BRIDGE`) -> exact `24` quarantined components.
  4. V3 Closure #1 (`s465.3 #1`) — Global Identity & Query-Key Uniqueness Audit (Pre-Tool):
     - `T4a` (`Akeys.py` exact attack: 27 unique RNA `query_key`s across 28 candidates with identical `seq_sha256`)
       -> `AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION`, `graph_complete=False`, `STOP_AT_ADAPTER`, `B_DEV=0, B_TEST=0`,
       all `26` components quarantined, zero screening subprocesses executed!
     - `T4b` (Cross-domain `H80`-vs-candidate `query_key` & `canonical_chain_id` collisions) -> rejected identically.
     - `T4c` (Alias mismatch `chain_key != query_key`) -> rejected identically.
     - `T4d` (Cross-modality protein-vs-RNA `query_key` collision & duplicate candidate `entry_id`) -> rejected identically.
     - `T4e` (Positive Same-Content Control: identical RNA & protein `seq_sha256` with distinct unique
       `canonical_chain_id` & distinct unique `query_key`) -> PASSES cleanly (`AUDIT_PASS_CLEAN`, `graph_complete=True`,
       `READY_FOR_TRACK_B_ADAPTER_HANDOFF`, `B_DEV=4, B_TEST=6`).
  5. ALL 5 `Amore.py` `reconcile_h80_panel` bypasses + alias mismatch + roster mismatch + strict
     `cmscan`/`mmseqs` output completeness + worker tool timeout grandchild `/proc` reap +
     unified `wall_clock_deadline` + exact integer RSS `MEMORY_CEILING_EXCEEDED`.
  6. Anti-leakage whitelist firewall tests.
  7. V3 Closure #2 (`s465.3 #2`) — Real pinned local assets + Mandatory independent frozen
     `--approval-manifest` + Authorize-Before-Touch + **Zero-TOCTOU Pre-Member-Access 3-Manifest
     Verification proving `tool_asset_reads == 0` AND `payload_member_reads == 0` on ANY of the 3
     manifest digest mismatches** (and `manifest_raw_reads == 3` with zero re-open on clean pass!).
  8. Trusted controller V3 tests: real kernel `seccomp-bpf`, `nobody` vault `EACCES`, atomic claim
     contention & race, post-claim exception `terminal_<run_id>.json` guarantee, deep V3 parent verification
     rejecting fake-success children, and timeout PGID kill proof with real grandchild.
  9. Static AST hygiene (`0 ast.Assert`, `0` banned imports, `0` `_v1`/`_v2` imports, `THIS_DIR` + `REGISTRY_DIR`),
     Markdown table validation (`0` mismatches), and `2x` isolated cold-start bit-exact invariance
     (`-I -B` & `-O -I -B`) for both `partial_18_of_80` and `complete_80_of_80_5channels`!
"""
from __future__ import annotations

import ast
import copy
import errno
import hashlib
import json
import os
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

import phase7_stage1b1_metadata_audit_worker_v3 as worker
import run_phase7_stage1b1_metadata_audit_controller_v3 as controller

PROTENIX_PY = controller.PROTENIX_PY
CONTROLLER_PATH = THIS_DIR / "run_phase7_stage1b1_metadata_audit_controller_v3.py"
WORKER_PATH = THIS_DIR / "phase7_stage1b1_metadata_audit_worker_v3.py"
SPEC_PATH = THIS_DIR / "PHASE7_STAGE1B1_METADATA_AUDIT_SPEC_V3.md"
TEST_PATH = THIS_DIR / "test_phase7_stage1b1_metadata_audit_gate0_v3.py"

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
SYN_PRE_RECEIPT_OUTPUT_SHA = "b" * 64
SYN_GIT_COMMIT_40HEX = "1" * 40


def _fail(msg: str) -> None:
    raise RuntimeError(f"GATE0_V3_TEST_FAILED: {msg}")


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


def _seq_sha(seq: str, *, is_rna: bool) -> str:
    norm = seq.strip().upper().replace("T", "U") if is_rna else seq.strip().upper()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


# ============================================================================
# Deterministic Synthetic Tool Stubs (Infernal 1.1.3 Header + # [ok] +
# Stdout Query Accounting & Complete mmseqs Cluster TSV)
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
    "#------------------- --------- -------------------- --------- --- -------- -------- -------- -------- ------ ----- ---- ---- ----- ------ --------- --- ---------------------",
]
stdout_lines = ["# cmscan :: synthetic infernal 1.1.3 stub"]
for qid in sorted(seqs.keys()):
    seq = "".join(seqs[qid])
    stdout_lines.append(f"Query:       {{qid}}  [L={{len(seq)}}]")
    if seq.startswith("GGGGCCCCAAAAUUUU"):
        rows.append(f"SYN_FAM_1 RF00001 {{qid}} - cm 1 40 1 40 + no 1 0.50 0.0 62.5 1.2e-12 ! synthetic_hit_1")
    elif seq.startswith("CCCCGGGGUUUUAAAA"):
        rows.append(f"SYN_FAM_5 RF00005 {{qid}} - cm 1 40 1 40 + no 1 0.50 0.0 54.0 3.4e-09 ! synthetic_hit_5")
    elif seq.startswith("AAAACCCCGGGGUUUU"):
        rows.append(f"SYN_FAM_162 RF00162 {{qid}} - cm 1 40 1 40 + no 1 0.50 0.0 48.0 5.0e-07 ! synthetic_bridge_hit")
    elif seq.startswith("UUUUGGGGCCCCAAAA"):
        rows.append(f"SYN_WEAK RF00999 {{qid}} - cm 1 40 1 40 + no 1 0.50 0.0 12.0 2.5e-03 ? weak_non_hit")

rows.append("#")
rows.append("# Program:         cmscan")
rows.append("# Version:         1.1.3 (synthetic)")
rows.append("# [ok]")
stdout_lines.append("[ok]")

tblout_path.write_text("\\n".join(rows) + "\\n", encoding="utf-8")
sys.stdout.write("\\n".join(stdout_lines) + "\\n")
sys.exit(0)
"""

SYNTHETIC_MMSEQS_STUB_SRC = f"""#!{PROTENIX_PY}
import collections
import sys
from pathlib import Path

args = sys.argv[1:]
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
) -> Tuple[Path, Path, Path, Path]:
    """
    Build anonymous synthetic Stage-1B-1 V3 bundle on disk.
    Returns `(bundle_path, whitelist_path, tools_path, expected_h80_roster_path)`.
    """
    _chmod_dir_0755(root_dir)
    data_dir = root_dir / "syn_inputs"
    _chmod_dir_0755(data_dir)

    expected_roster_map: Dict[str, Dict[str, List[str]]] = {}
    preexisting_cmscan_query_keys: List[str] = []
    h80_items: List[Dict[str, Any]] = []

    for idx in range(1, 81):
        hid = f"SYN_H80_{idx:03d}"
        p_canon = f"{hid}:P1"
        r_canon = f"{hid}:R1"
        expected_roster_map[hid] = {
            "required_protein_chain_ids": [p_canon],
            "required_rna_chain_ids": [r_canon],
        }
        p_seq = _make_unique_protein_seq(1000 + idx)
        prot_chain = {
            "chain_key": f"{hid}__P1",
            "query_key": f"{hid}__P1",
            "canonical_chain_id": p_canon,
            "sequence": p_seq,
            "seq_sha256": _seq_sha(p_seq, is_rna=False),
            "source_id": "SYN_H80_PANEL",
        }

        if scenario == "partial_18_of_80":
            if idx <= 10:
                r_seq = "GGGGCCCCAAAAUUUU" + "ACGU" * 6
                qk = f"{hid}__R1"
                preexisting_cmscan_query_keys.append(qk)
                rna_chain: Dict[str, Any] = {
                    "chain_key": qk,
                    "query_key": qk,
                    "canonical_chain_id": r_canon,
                    "sequence": r_seq,
                    "seq_sha256": _seq_sha(r_seq, is_rna=True),
                    "source_id": "SYN_H80_PANEL",
                    "tool_version": "infernal-1.1.3",
                    "db_version": "Rfam-14.9",
                    "receipt_id": "SYN_PRE_CMSCAN_RECEIPT_01",
                    "preexisting_status": "SCREENED_HIT",
                    "preexisting_rfam_families": ["RF00001"],
                    "preexisting_cmscan_completed": True,
                }
            elif idx <= 18:
                r_seq = "UUUUGGGGCCCCAAAA" + "ACGU" * 6
                qk = f"{hid}__R1"
                preexisting_cmscan_query_keys.append(qk)
                rna_chain = {
                    "chain_key": qk,
                    "query_key": qk,
                    "canonical_chain_id": r_canon,
                    "sequence": r_seq,
                    "seq_sha256": _seq_sha(r_seq, is_rna=True),
                    "source_id": "SYN_H80_PANEL",
                    "tool_version": "infernal-1.1.3",
                    "db_version": "Rfam-14.9",
                    "receipt_id": "SYN_PRE_CMSCAN_RECEIPT_01",
                    "preexisting_status": "SCREENED_NO_HIT",
                    "preexisting_rfam_families": [],
                    "preexisting_cmscan_completed": True,
                }
            elif idx <= 58:
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "query_key": f"{hid}__R1",
                    "canonical_chain_id": r_canon,
                    "sequence": None,
                    "seq_sha256": None,
                    "source_id": "SYN_H80_PANEL",
                }
            elif idx <= 70:
                short_seq = "ACGUACGUAC"
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "query_key": f"{hid}__R1",
                    "canonical_chain_id": r_canon,
                    "sequence": short_seq,
                    "seq_sha256": _seq_sha(short_seq, is_rna=True),
                    "source_id": "SYN_H80_PANEL",
                }
            else:
                unass_seq = "ACACACACACACACACACAC"
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "query_key": f"{hid}__R1",
                    "canonical_chain_id": None,
                    "sequence": unass_seq,
                    "seq_sha256": _seq_sha(unass_seq, is_rna=True),
                    "source_id": "SYN_H80_PANEL",
                    "unassignable": True,
                }
        elif scenario == "complete_80_of_80_5channels":
            if idx <= 18:
                r_seq = ("GGGGCCCCAAAAUUUU" if idx <= 10 else "UUUUGGGGCCCCAAAA") + "ACGU" * 6
                qk = f"{hid}__R1"
                preexisting_cmscan_query_keys.append(qk)
                rna_chain = {
                    "chain_key": qk,
                    "query_key": qk,
                    "canonical_chain_id": r_canon,
                    "sequence": r_seq,
                    "seq_sha256": _seq_sha(r_seq, is_rna=True),
                    "source_id": "SYN_H80_PANEL",
                    "tool_version": "infernal-1.1.3",
                    "db_version": "Rfam-14.9",
                    "receipt_id": "SYN_PRE_CMSCAN_RECEIPT_01",
                    "preexisting_status": "SCREENED_HIT" if idx <= 10 else "SCREENED_NO_HIT",
                    "preexisting_rfam_families": ["RF00001"] if idx <= 10 else [],
                    "preexisting_cmscan_completed": True,
                }
            elif idx <= 50:
                r_seq = "CCCCGGGGUUUUAAAA" + "ACGU" * 6
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "query_key": f"{hid}__R1",
                    "canonical_chain_id": r_canon,
                    "sequence": r_seq,
                    "seq_sha256": _seq_sha(r_seq, is_rna=True),
                    "source_id": "SYN_H80_PANEL",
                }
            else:
                r_seq = "AUGCAUGCAUGCAUGCAUGCAUGC"
                rna_chain = {
                    "chain_key": f"{hid}__R1",
                    "query_key": f"{hid}__R1",
                    "canonical_chain_id": r_canon,
                    "sequence": r_seq,
                    "seq_sha256": _seq_sha(r_seq, is_rna=True),
                    "source_id": "SYN_H80_PANEL",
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
        p_seq = _make_unique_protein_seq(prot_idx, shared_prefix=shared_prot_prefix)
        has_prot_br = bool(protected_bridge_ids)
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
                    "query_key": f"{entry_id}__P1",
                    "canonical_chain_id": f"{entry_id}:P1",
                    "sequence": p_seq,
                    "seq_sha256": _seq_sha(p_seq, is_rna=False),
                    "source_id": "SYN_CANDIDATES",
                }
            ],
            "rna_chains": [
                {
                    "chain_key": f"{entry_id}__R1",
                    "query_key": f"{entry_id}__R1",
                    "canonical_chain_id": f"{entry_id}:R1",
                    "sequence": rna_seq,
                    "seq_sha256": _seq_sha(rna_seq, is_rna=True),
                    "source_id": "SYN_CANDIDATES",
                }
            ],
            "complex_group_ids": complex_group_ids or [],
            "source_group_ids": source_group_ids or [],
            "protected_bridge_ids": protected_bridge_ids or [],
            "bridge_channel_audit": {
                "PROTEIN_HOMOLOGY": "AUDITED_NO_CONFLICT",
                "RNA_HOMOLOGY": "AUDITED_NO_CONFLICT",
                "COMPLEX_BRIDGE": "AUDITED_CONFLICT" if complex_group_ids else "AUDITED_NO_CONFLICT",
                "SOURCE_BRIDGE": "AUDITED_CONFLICT" if source_group_ids else "AUDITED_NO_CONFLICT",
                "PROTECTED_BRIDGE": "AUDITED_CONFLICT" if has_prot_br else "AUDITED_NO_CONFLICT",
            },
        }

    candidates: List[Dict[str, Any]] = []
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

    roster_file = data_dir / "syn_expected_h80_roster.json"
    _write_json_0644(
        roster_file,
        {
            "schema": worker.EXPECTED_H80_ROSTER_SCHEMA,
            "roster_id": f"SYN_ROSTER_{scenario.upper()}",
            "roster": expected_roster_map,
        },
    )

    pre_receipts_file = data_dir / "syn_preexisting_tool_receipts.json"
    pre_b, pre_sha = _write_json_0644(
        pre_receipts_file,
        {
            "schema": worker.PREEXISTING_RECEIPTS_SCHEMA,
            "receipts": [
                {
                    "receipt_id": "SYN_PRE_CMSCAN_RECEIPT_01",
                    "tool": "cmscan",
                    "tool_version": "infernal-1.1.3",
                    "db_version": "Rfam-14.9",
                    "completed": True,
                    "returncode": 0,
                    "output_eof_verified": True,
                    "output_sha256": SYN_PRE_RECEIPT_OUTPUT_SHA,
                    "screened_query_keys": sorted(preexisting_cmscan_query_keys),
                }
            ],
        },
    )

    h80_file = data_dir / "syn_h80_panel.json"
    h80_bytes, h80_sha = _write_json_0644(h80_file, {"items": h80_items})

    cand_file = data_dir / "syn_candidates.json"
    cand_bytes, cand_sha = _write_json_0644(cand_file, {"records": candidates})

    edges_file = data_dir / "syn_edges.json"
    edges_bytes, edges_sha = _write_json_0644(edges_file, {"edges": explicit_edges})

    whitelist_obj = {
        "schema": worker.WHITELIST_MANIFEST_SCHEMA,
        "manifest_id": f"SYN_MANIFEST_V3_{scenario.upper()}",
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
                "source_id": "SYN_PREEXISTING_RECEIPTS",
                "path": str(pre_receipts_file),
                "source_date_iso": "2027-01-01",
                "sha256": pre_sha,
                "bytes": pre_b,
                "role": "PREEXISTING_TOOL_RECEIPTS_MANIFEST",
                "allowed_fields": [
                    "receipt_id",
                    "tool",
                    "tool_version",
                    "db_version",
                    "completed",
                    "returncode",
                    "output_eof_verified",
                    "output_sha256",
                    "screened_query_keys",
                ],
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
                    "bridge_channel_audit",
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
            "expected_h80_roster": str(roster_file),
            "allow_synthetic_tool_stubs": True,
            "require_exact_80": True,
        },
    )
    return bundle_p, whitelist_p, tools_p, roster_file


def _mutate_candidates_in_bundle(
    wl_p: Path,
    mutator: Any,
) -> None:
    """Apply a mutation callback to `SYN_CANDIDATES` records and re-hash whitelist manifest."""
    wl_obj = json.loads(wl_p.read_text(encoding="utf-8"))
    cand_entry = [e for e in wl_obj["entries"] if e["source_id"] == "SYN_CANDIDATES"][0]
    cand_path = Path(cand_entry["path"])
    cand_data = json.loads(cand_path.read_text(encoding="utf-8"))
    mutator(cand_data["records"])
    cand_entry["bytes"], cand_entry["sha256"] = _write_json_0644(cand_path, cand_data)
    _write_json_0644(wl_p, wl_obj)


# ============================================================================
# Gate 0 V3 Test 1: Exact H80 Partial (18/80) with H80 Protein Complete (80/80)
# ============================================================================


def test_1_h80_partial_18_of_80(tmp_base: Path) -> str:
    work = tmp_base / "t1_partial_18_of_80"
    bundle_p, wl_p, tools_p, roster_p = _build_synthetic_bundle(work, scenario="partial_18_of_80")
    out_report = work / "out" / "worker_report.json"

    report = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_p,
        tools_manifest_path=tools_p,
        expected_h80_roster_path=roster_p,
        output_path=out_report,
        run_id="SYN_GATE0_V3_T1_PARTIAL",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )
    det = report["deterministic_payload"]
    _expect(det["schema"] == worker.WORKER_REPORT_SCHEMA, f"T1 schema: {det['schema']}")
    _expect(det["audit_verdict"] == "AUDIT_PASS_CLEAN", f"T1 verdict: {det['audit_verdict']}")
    _expect(det["registry_v3_sha256"] == worker.EXPECTED_REGISTRY_V3_SHA256, "T1 V3 SHA mismatch")
    _expect(
        det["global_identity_uniqueness_audit"]["identity_uniqueness_verified"] is True,
        f"T1 global identity audit failed: {det['global_identity_uniqueness_audit']}",
    )
    _expect(
        det["candidate_graph_completeness_audit"]["graph_complete"] is True,
        f"T1 candidate graph incomplete: {det['candidate_graph_completeness_audit']}",
    )

    h80 = det["h80_reconciliation"]
    _expect(h80["roster_equality_audit"]["roster_equality_verified"] is True, "T1 roster equality failed")
    _expect(h80["global_chain_uniqueness_verified"] is True, "T1 global chain uniqueness failed")
    _expect(h80["h80_protein"]["assessed_count"] == 80, "T1 H80 protein assessed != 80")
    _expect(h80["h80_protein"]["effective_coverage"] == "COMPLETE", "T1 H80 protein != COMPLETE")
    _expect(h80["h80_rna_rfam"]["assessed_count"] == 18, "T1 H80 RNA assessed != 18")
    _expect(h80["h80_rna_rfam"]["unresolved_count"] == 62, "T1 H80 RNA unresolved != 62")
    _expect(h80["h80_rna_rfam"]["effective_coverage"] == "PARTIAL", "T1 H80 RNA != PARTIAL")

    tb = det["track_b_pretest_admissibility"]
    _expect(tb["pretest_adapter_status"] == "STOP_AT_ADAPTER", "T1 Track B did not STOP_AT_ADAPTER")
    _expect(tb["b_dev_admissible_components_count"] == 0, "T1 B_DEV != 0")
    _expect(tb["b_test_admissible_components_count"] == 0, "T1 B_TEST != 0")
    _expect(tb["track_a_borrowing_permitted"] is False, "T1 Track A borrowing not False")
    _expect(tb["matrix_relaxation_permitted"] is False, "T1 matrix relaxation not False")
    _expect(tb["zero_transfer_to_track_a_verified"] is True, "T1 zero transfer flag not True")

    pc = det["partition_conservation"]
    cb = pc["component_level"]["by_partition"]
    _expect(cb == {"A_DEV": 4, "B_DEV": 0, "B_TEST": 0, "A_TEST": 4, "QUARANTINED": 11}, f"T1 cb mismatch: {cb}")
    _expect(sum(cb.values()) == pc["component_level"]["total_components"] == 19, "T1 comp conservation")
    _expect(
        sum(pc["entry_level"]["by_partition"].values()) == pc["entry_level"]["total_entries"] == 19,
        "T1 entry conservation",
    )

    ta = det["track_a_exposure_disclosure"]
    _expect(ta["confirmatory_rna_independence_claim_permitted"] is False, "T1 A_TEST confirmatory must be False")

    gm = det["stage1b2_gap_manifest"]
    rg = gm["h80_rna_rfam_gaps"]
    _expect(len(rg["missing_h80_rna_ids"]) == 40, "T1 missing_h80_rna_ids != 40")
    _expect(len(rg["unscreened_short_h80_rna_ids"]) == 12, "T1 unscreened_short_h80_rna_ids != 12")
    _expect(len(rg["unassignable_h80_rna_ids"]) == 10, "T1 unassignable_h80_rna_ids != 10")
    _expect(len(rg["all_unresolved_h80_rna_ids"]) == 62, "T1 all_unresolved_h80_rna_ids != 62")
    _expect(bundle_p.is_file(), "T1 bundle missing")

    return report["deterministic_payload_sha256"]


# ============================================================================
# Gate 0 V3 Test 2: Exact H80 Complete (80/80) + All 5 Global Conflict Channels
# ============================================================================


def test_2_h80_complete_80_of_80_and_5channels(tmp_base: Path) -> str:
    work = tmp_base / "t2_complete_80_of_80"
    _bundle_p, wl_p, tools_p, roster_p = _build_synthetic_bundle(
        work, scenario="complete_80_of_80_5channels"
    )
    out_report = work / "out" / "worker_report.json"

    report = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_p,
        tools_manifest_path=tools_p,
        expected_h80_roster_path=roster_p,
        output_path=out_report,
        run_id="SYN_GATE0_V3_T2_COMPLETE",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )
    det = report["deterministic_payload"]
    _expect(det["audit_verdict"] == "AUDIT_PASS_CLEAN", f"T2 verdict: {det['audit_verdict']}")
    _expect(
        det["global_identity_uniqueness_audit"]["identity_uniqueness_verified"] is True,
        "T2 global identity audit failed",
    )

    h80 = det["h80_reconciliation"]
    _expect(h80["h80_protein"]["assessed_count"] == 80, "T2 H80 protein != 80")
    _expect(h80["h80_protein"]["effective_coverage"] == "COMPLETE", "T2 H80 protein != COMPLETE")
    _expect(h80["h80_rna_rfam"]["assessed_count"] == 80, "T2 H80 RNA != 80")
    _expect(h80["h80_rna_rfam"]["effective_coverage"] == "COMPLETE", "T2 H80 RNA != COMPLETE")

    trans = h80["h80_rna_rfam"]["coverage_transition"]
    _expect(trans["before_local_cmscan"]["assessed_count"] == 18, "T2 before_local_cmscan != 18")
    _expect(trans["after_local_cmscan"]["assessed_count"] == 80, "T2 after_local_cmscan != 80")
    _expect(trans["newly_resolved_count"] == 62, "T2 newly_resolved_count != 62")

    tb = det["track_b_pretest_admissibility"]
    _expect(tb["pretest_adapter_status"] == "READY_FOR_TRACK_B_ADAPTER_HANDOFF", f"T2 status: {tb['pretest_adapter_status']}")
    _expect(tb["b_dev_enrolled_components_count"] == 4, "T2 B_DEV enrolled != 4")
    _expect(tb["b_test_enrolled_components_count"] == 6, "T2 B_TEST enrolled != 6")

    pc = det["partition_conservation"]
    cb = pc["component_level"]["by_partition"]
    eb = pc["entry_level"]["by_partition"]
    enr = pc["enrolled_representative_level"]

    # Exact baseline component count: 28 entries -> 24 components (4/4/7/4/5)
    _expect(cb == {"A_DEV": 4, "B_DEV": 4, "B_TEST": 7, "A_TEST": 4, "QUARANTINED": 5}, f"T2 cb: {cb}")
    _expect(eb["QUARANTINED"] == 9, f"T2 QUARANTINED entries != 9: {eb}")
    _expect(sum(cb.values()) == pc["component_level"]["total_components"] == 24, "T2 comp sum")
    _expect(sum(eb.values()) == pc["entry_level"]["total_entries"] == 28, "T2 entry sum")
    _expect(
        enr["total_enrolled_components"] == 18
        and enr["total_over_cap_components"] == 1
        and enr["total_quarantined_components"] == 5,
        f"T2 enrolled split: {enr}",
    )
    _expect(det["quarantine_reason_counts"]["CROSS_TIME_WINDOW_BRIDGE"]["component_count"] == 4, "T2 cross-window")
    _expect(det["quarantine_reason_counts"]["PROTECTED_BRIDGE_DETECTED"]["component_count"] == 1, "T2 protected bridge")
    return report["deterministic_payload_sha256"]


# ============================================================================
# Gate 0 V3 Test 3: Candidate Required-Chain & Full-Graph Gate + Exact
#                   Per-Scenario Quarantined Component Counts (T3a=25, T3b=24, T3c=24)
# ============================================================================


def test_3_amore_candidate_empty_protein_chains_and_exact_scenario_counts(tmp_base: Path) -> None:
    # 3a. EXACT Amore.py scenario: clearing candidate protein_chains=[] on all 28 candidates
    #     removes PROTEIN_HOMOLOGY merge -> 28 entries -> EXACT 25 quarantined components!
    work = tmp_base / "t3a_amore_empty_prot"
    _bundle_p, wl_p, tools_p, roster_p = _build_synthetic_bundle(
        work, scenario="complete_80_of_80_5channels"
    )

    def _clear_all_prot(recs: List[Dict[str, Any]]) -> None:
        _expect(len(recs) == 28, f"Expected 28 candidates, got {len(recs)}")
        for row in recs:
            row["protein_chains"] = []

    _mutate_candidates_in_bundle(wl_p, _clear_all_prot)
    report = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_p,
        tools_manifest_path=tools_p,
        expected_h80_roster_path=roster_p,
        output_path=work / "out" / "worker_report.json",
        run_id="SYN_V3_T3A_EMPTY_PROT",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )
    det = report["deterministic_payload"]
    cgc = det["candidate_graph_completeness_audit"]
    tb = det["track_b_pretest_admissibility"]
    cb = det["partition_conservation"]["component_level"]["by_partition"]
    total_comps = det["partition_conservation"]["component_level"]["total_components"]

    _expect(
        det["audit_verdict"] == "AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH",
        f"T3a verdict mismatch: {det['audit_verdict']}",
    )
    _expect(cgc["graph_complete"] is False, "T3a graph_complete must be False")
    _expect(cgc["conflict_graph_edge_audit"] == "MISSING_EDGE", f"T3a edge audit: {cgc['conflict_graph_edge_audit']}")
    _expect(cgc["missing_candidate_protein_count"] == 28, "T3a missing_candidate_protein_count != 28")
    _expect(tb["pretest_adapter_status"] == "STOP_AT_ADAPTER", "T3a Track B must STOP_AT_ADAPTER")
    _expect(tb["b_dev_enrolled_components_count"] == 0 and tb["b_test_enrolled_components_count"] == 0, "T3a enrolled != 0")
    _expect(total_comps == 25, f"T3a MUST have exact 25 components (28 entries), got {total_comps}")
    _expect(
        cb == {"A_DEV": 0, "B_DEV": 0, "B_TEST": 0, "A_TEST": 0, "QUARANTINED": 25},
        f"T3a exact 25 quarantined components mismatch: {cb}",
    )
    _expect(
        det["quarantine_reason_counts"]["GRAPH_EDGE_AUDIT_MISSING_EDGE"]["component_count"] == 25,
        "T3a V3 GRAPH_EDGE_AUDIT_MISSING_EDGE must cover exact 25 components",
    )

    # 3b. Missing candidate RNA chain (rna_chains=[]) on 1 candidate -> EXACT 24 quarantined components!
    work_b = tmp_base / "t3b_missing_cand_rna"
    _b2, wl_b, tools_b, roster_b = _build_synthetic_bundle(work_b, scenario="complete_80_of_80_5channels")

    def _clear_one_rna(recs: List[Dict[str, Any]]) -> None:
        recs[0]["rna_chains"] = []

    _mutate_candidates_in_bundle(wl_b, _clear_one_rna)
    det_b = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_b,
        tools_manifest_path=tools_b,
        expected_h80_roster_path=roster_b,
        output_path=work_b / "out" / "worker_report.json",
        run_id="SYN_V3_T3B_MISSING_RNA",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )["deterministic_payload"]
    cb_b = det_b["partition_conservation"]["component_level"]["by_partition"]
    _expect(det_b["audit_verdict"] == "AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH", f"T3b verdict: {det_b['audit_verdict']}")
    _expect(det_b["candidate_graph_completeness_audit"]["missing_candidate_rna_count"] == 1, "T3b missing RNA != 1")
    _expect(det_b["track_b_pretest_admissibility"]["pretest_adapter_status"] == "STOP_AT_ADAPTER", "T3b STOP_AT_ADAPTER")
    _expect(
        det_b["partition_conservation"]["component_level"]["total_components"] == 24
        and cb_b == {"A_DEV": 0, "B_DEV": 0, "B_TEST": 0, "A_TEST": 0, "QUARANTINED": 24},
        f"T3b MUST have exact 24 quarantined components, got {cb_b}",
    )

    # 3c. Unaudited bridge channel (COMPLEX_BRIDGE=UNAUDITED) -> EXACT 24 quarantined components!
    work_c = tmp_base / "t3c_unaudited_bridge"
    _b3, wl_c, tools_c, roster_c = _build_synthetic_bundle(work_c, scenario="complete_80_of_80_5channels")

    def _mark_bridge_unaudited(recs: List[Dict[str, Any]]) -> None:
        recs[0]["bridge_channel_audit"]["COMPLEX_BRIDGE"] = "UNAUDITED"

    _mutate_candidates_in_bundle(wl_c, _mark_bridge_unaudited)
    det_c = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_c,
        tools_manifest_path=tools_c,
        expected_h80_roster_path=roster_c,
        output_path=work_c / "out" / "worker_report.json",
        run_id="SYN_V3_T3C_UNAUDITED_BRIDGE",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )["deterministic_payload"]
    cb_c = det_c["partition_conservation"]["component_level"]["by_partition"]
    _expect(det_c["audit_verdict"] == "AUDIT_FAIL_INCOMPLETE_CONFLICT_GRAPH", f"T3c verdict: {det_c['audit_verdict']}")
    _expect(det_c["candidate_graph_completeness_audit"]["conflict_graph_edge_audit"] == "UNAUDITED", "T3c expected UNAUDITED")
    _expect(det_c["candidate_graph_completeness_audit"]["missing_bridge_audit_count"] == 1, "T3c bridge gap != 1")
    _expect(det_c["track_b_pretest_admissibility"]["pretest_adapter_status"] == "STOP_AT_ADAPTER", "T3c STOP_AT_ADAPTER")
    _expect(
        det_c["partition_conservation"]["component_level"]["total_components"] == 24
        and cb_c == {"A_DEV": 0, "B_DEV": 0, "B_TEST": 0, "A_TEST": 0, "QUARANTINED": 24},
        f"T3c MUST have exact 24 quarantined components, got {cb_c}",
    )


# ============================================================================
# Gate 0 V3 Test 4: V3 Closure #1 (`Codex #1 s465.3 #1`) — Global Identity &
#                   Query-Key Uniqueness Audit (Akeys.py Attack, Cross-Domain,
#                   Alias Mismatch, Cross-Modality, & Positive Same-Content Control)
# ============================================================================


def test_4_v3_closure1_global_identity_and_query_key_uniqueness(tmp_base: Path) -> None:
    # 4a. EXACT Akeys.py attack: 2 candidate entries with IDENTICAL seq_sha256,
    #     DISTINCT canonical_chain_id, and IDENTICAL query_key (27 unique RNA query_keys across 28)!
    work_a = tmp_base / "t4a_akeys_dup_query_key"
    _b1, wl_a, tools_a, roster_a = _build_synthetic_bundle(work_a, scenario="complete_80_of_80_5channels")
    collided_info: Dict[str, Any] = {}

    def _inject_akeys_attack(recs: List[Dict[str, Any]]) -> None:
        seen_sha: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for row in recs:
            x = row["rna_chains"][0]
            key = x["seq_sha256"]
            if key in seen_sha:
                first_eid, first = seen_sha[key]
                _expect(
                    first["canonical_chain_id"] != x["canonical_chain_id"]
                    and first["query_key"] != x["query_key"],
                    "T4a fixture sanity",
                )
                x["query_key"] = x["chain_key"] = first["query_key"]
                collided_info["entry_ids"] = sorted([first_eid, row["entry_id"]])
                collided_info["canonical_chain_ids"] = sorted(
                    [first["canonical_chain_id"], x["canonical_chain_id"]]
                )
                collided_info["query_key"] = first["query_key"]
                break
            seen_sha[key] = (row["entry_id"], x)
        _expect("query_key" in collided_info, "T4a failed to find same-seq_sha256 pair")
        unique_qks = {r["rna_chains"][0]["query_key"] for r in recs}
        _expect(len(unique_qks) == 27 and len(recs) == 28, f"T4a expected 27/28 unique keys, got {len(unique_qks)}/{len(recs)}")

    _mutate_candidates_in_bundle(wl_a, _inject_akeys_attack)
    rep_a = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_a,
        tools_manifest_path=tools_a,
        expected_h80_roster_path=roster_a,
        output_path=work_a / "out" / "worker_report.json",
        run_id="SYN_V3_T4A_AKEYS_DUP_KEY",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )
    det_a = rep_a["deterministic_payload"]
    gia_a = det_a["global_identity_uniqueness_audit"]
    cgc_a = det_a["candidate_graph_completeness_audit"]
    tb_a = det_a["track_b_pretest_admissibility"]
    cb_a = det_a["partition_conservation"]["component_level"]["by_partition"]
    receipts_a = rep_a["operational_metadata"]["tool_execution_receipts"]

    _expect(
        det_a["audit_verdict"] == "AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION",
        f"T4a Akeys verdict mismatch: {det_a['audit_verdict']}",
    )
    _expect(gia_a["identity_uniqueness_verified"] is False, "T4a identity_uniqueness_verified must be False")
    _expect(
        "INTRA_DOMAIN_QUERY_KEY_COLLISION_SAME_CONTENT" in gia_a["collision_kinds"],
        f"T4a collision_kinds missing same-content query_key collision: {gia_a['collision_kinds']}",
    )
    _expect(gia_a["offending_entry_ids"] == collided_info["entry_ids"], f"T4a offending_entry_ids: {gia_a['offending_entry_ids']}")
    _expect(
        gia_a["offending_canonical_chain_ids"] == collided_info["canonical_chain_ids"],
        f"T4a offending_canonical_chain_ids: {gia_a['offending_canonical_chain_ids']}",
    )
    _expect(gia_a["offending_query_keys"] == [collided_info["query_key"]], f"T4a offending_query_keys: {gia_a['offending_query_keys']}")
    _expect(cgc_a["graph_complete"] is False, "T4a graph_complete must be False")
    _expect(cgc_a["conflict_graph_edge_audit"] == "UNAUDITED", f"T4a edge audit: {cgc_a['conflict_graph_edge_audit']}")
    _expect(tb_a["pretest_adapter_status"] == "STOP_AT_ADAPTER", f"T4a must STOP_AT_ADAPTER: {tb_a}")
    _expect(
        tb_a["b_dev_enrolled_components_count"] == 0 and tb_a["b_test_enrolled_components_count"] == 0,
        f"T4a Track B enrollment must be 0/0: {tb_a}",
    )
    _expect(
        det_a["partition_conservation"]["component_level"]["total_components"] == 26
        and cb_a == {"A_DEV": 0, "B_DEV": 0, "B_TEST": 0, "A_TEST": 0, "QUARANTINED": 26},
        f"T4a pre-tool halted quarantine must quarantine all 26 components: {cb_a}",
    )
    _expect(
        all(r.get("executed_subprocess") is False for r in receipts_a),
        f"T4a screening tools MUST NOT execute when pre-tool identity gate fails: {receipts_a}",
    )

    # 4b. Cross-domain H80-vs-candidate query_key collision -> rejected identically!
    work_b = tmp_base / "t4b_cross_domain_h80_vs_cand"
    _b2, wl_b, tools_b, roster_b = _build_synthetic_bundle(work_b, scenario="complete_80_of_80_5channels")

    def _inject_cross_domain_qk(recs: List[Dict[str, Any]]) -> None:
        recs[0]["rna_chains"][0]["query_key"] = "SYN_H80_001__R1"
        recs[0]["rna_chains"][0]["chain_key"] = "SYN_H80_001__R1"

    _mutate_candidates_in_bundle(wl_b, _inject_cross_domain_qk)
    det_b = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_b,
        tools_manifest_path=tools_b,
        expected_h80_roster_path=roster_b,
        output_path=work_b / "out" / "worker_report.json",
        run_id="SYN_V3_T4B_CROSS_DOMAIN_QK",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )["deterministic_payload"]
    gia_b = det_b["global_identity_uniqueness_audit"]
    tb_b = det_b["track_b_pretest_admissibility"]
    _expect(det_b["audit_verdict"] == "AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION", f"T4b verdict: {det_b['audit_verdict']}")
    _expect(
        "CROSS_DOMAIN_H80_VS_CANDIDATE_QUERY_KEY_COLLISION" in gia_b["collision_kinds"],
        f"T4b collision_kinds: {gia_b['collision_kinds']}",
    )
    _expect("SYN_H80_001" in gia_b["offending_h80_ids"], f"T4b offending_h80_ids: {gia_b['offending_h80_ids']}")
    _expect(det_b["candidate_graph_completeness_audit"]["graph_complete"] is False, "T4b graph_complete")
    _expect(
        tb_b["pretest_adapter_status"] == "STOP_AT_ADAPTER"
        and tb_b["b_dev_enrolled_components_count"] == 0
        and tb_b["b_test_enrolled_components_count"] == 0,
        f"T4b Track B must stop with 0/0 enrolled: {tb_b}",
    )

    # 4c. Alias mismatch (`chain_key != query_key`) -> rejected identically!
    work_c = tmp_base / "t4c_alias_mismatch"
    _b3, wl_c, tools_c, roster_c = _build_synthetic_bundle(work_c, scenario="complete_80_of_80_5channels")

    def _inject_alias_mismatch(recs: List[Dict[str, Any]]) -> None:
        recs[0]["rna_chains"][0]["chain_key"] = "SYN_PRE_01__R1_CONTRADICTORY_ALIAS"

    _mutate_candidates_in_bundle(wl_c, _inject_alias_mismatch)
    det_c = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_c,
        tools_manifest_path=tools_c,
        expected_h80_roster_path=roster_c,
        output_path=work_c / "out" / "worker_report.json",
        run_id="SYN_V3_T4C_ALIAS_MISMATCH",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )["deterministic_payload"]
    gia_c = det_c["global_identity_uniqueness_audit"]
    tb_c = det_c["track_b_pretest_admissibility"]
    _expect(det_c["audit_verdict"] == "AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION", f"T4c verdict: {det_c['audit_verdict']}")
    _expect("ALIAS_MISMATCH_CHAIN_KEY_NE_QUERY_KEY" in gia_c["collision_kinds"], f"T4c collision_kinds: {gia_c['collision_kinds']}")
    _expect(len(gia_c["alias_mismatches"]) == 1, f"T4c alias_mismatches: {gia_c['alias_mismatches']}")
    _expect(det_c["candidate_graph_completeness_audit"]["graph_complete"] is False, "T4c graph_complete")
    _expect(
        tb_c["pretest_adapter_status"] == "STOP_AT_ADAPTER"
        and tb_c["b_dev_enrolled_components_count"] == 0
        and tb_c["b_test_enrolled_components_count"] == 0,
        f"T4c Track B must stop with 0/0 enrolled: {tb_c}",
    )

    # 4d. Cross-modality protein-vs-RNA query_key collision + duplicate candidate entry_id -> BOTH rejected!
    work_d1 = tmp_base / "t4d1_cross_modality"
    _bd1, wl_d1, tools_d1, roster_d1 = _build_synthetic_bundle(work_d1, scenario="complete_80_of_80_5channels")

    def _inject_prot_vs_rna_qk(recs: List[Dict[str, Any]]) -> None:
        shared_qk = recs[0]["protein_chains"][0]["query_key"]
        recs[0]["rna_chains"][0]["query_key"] = shared_qk
        recs[0]["rna_chains"][0]["chain_key"] = shared_qk

    _mutate_candidates_in_bundle(wl_d1, _inject_prot_vs_rna_qk)
    det_d1 = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_d1,
        tools_manifest_path=tools_d1,
        expected_h80_roster_path=roster_d1,
        output_path=work_d1 / "out" / "worker_report.json",
        run_id="SYN_V3_T4D1_CROSS_MODALITY",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )["deterministic_payload"]
    _expect(
        det_d1["audit_verdict"] == "AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION"
        and "CROSS_MODALITY_PROTEIN_VS_RNA_QUERY_KEY_COLLISION" in det_d1["global_identity_uniqueness_audit"]["collision_kinds"]
        and det_d1["candidate_graph_completeness_audit"]["graph_complete"] is False
        and det_d1["track_b_pretest_admissibility"]["pretest_adapter_status"] == "STOP_AT_ADAPTER",
        f"T4d1 cross-modality failed: {det_d1['global_identity_uniqueness_audit']['collision_kinds']}",
    )

    work_d2 = tmp_base / "t4d2_dup_entry_id"
    _bd2, wl_d2, tools_d2, roster_d2 = _build_synthetic_bundle(work_d2, scenario="complete_80_of_80_5channels")

    def _inject_dup_entry_id(recs: List[Dict[str, Any]]) -> None:
        dup_copy = copy.deepcopy(recs[0])
        dup_copy["protein_chains"][0]["canonical_chain_id"] = "SYN_DUP_COPY:P1"
        dup_copy["protein_chains"][0]["query_key"] = "SYN_DUP_COPY__P1"
        dup_copy["protein_chains"][0]["chain_key"] = "SYN_DUP_COPY__P1"
        dup_copy["rna_chains"][0]["canonical_chain_id"] = "SYN_DUP_COPY:R1"
        dup_copy["rna_chains"][0]["query_key"] = "SYN_DUP_COPY__R1"
        dup_copy["rna_chains"][0]["chain_key"] = "SYN_DUP_COPY__R1"
        recs.append(dup_copy)

    _mutate_candidates_in_bundle(wl_d2, _inject_dup_entry_id)
    det_d2 = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_d2,
        tools_manifest_path=tools_d2,
        expected_h80_roster_path=roster_d2,
        output_path=work_d2 / "out" / "worker_report.json",
        run_id="SYN_V3_T4D2_DUP_ENTRY_ID",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )["deterministic_payload"]
    _expect(
        det_d2["audit_verdict"] == "AUDIT_FAIL_IDENTITY_OR_QUERY_KEY_COLLISION"
        and "DUPLICATE_CANDIDATE_ENTRY_ID" in det_d2["global_identity_uniqueness_audit"]["collision_kinds"]
        and det_d2["candidate_graph_completeness_audit"]["graph_complete"] is False
        and det_d2["track_b_pretest_admissibility"]["pretest_adapter_status"] == "STOP_AT_ADAPTER"
        and det_d2["track_b_pretest_admissibility"]["b_dev_enrolled_components_count"] == 0
        and det_d2["track_b_pretest_admissibility"]["b_test_enrolled_components_count"] == 0,
        f"T4d2 duplicate entry_id failed: {det_d2['global_identity_uniqueness_audit']['collision_kinds']}",
    )

    # 4e. POSITIVE SAME-CONTENT CONTROL:
    #     Two distinct candidate entries with IDENTICAL RNA seq_sha256 AND IDENTICAL protein
    #     seq_sha256, with DISTINCT unique canonical_chain_ids AND DISTINCT unique query_keys
    #     -> MUST PASS CLEANLY (`AUDIT_PASS_CLEAN`, `graph_complete == True`, Track B ready)!
    work_e = tmp_base / "t4e_positive_same_content_control"
    _be, wl_e, tools_e, roster_e = _build_synthetic_bundle(work_e, scenario="complete_80_of_80_5channels")

    def _verify_and_enrich_same_content(recs: List[Dict[str, Any]]) -> None:
        # Make SYN_BR_PROT_PRE and SYN_BR_PROT_BTST have literally identical full protein & RNA seq_sha256
        # while keeping distinct unique canonical_chain_ids and distinct unique query_keys!
        by_id = {r["entry_id"]: r for r in recs}
        r1 = by_id["SYN_BR_PROT_PRE"]
        r2 = by_id["SYN_BR_PROT_BTST"]
        r2["protein_chains"][0]["sequence"] = r1["protein_chains"][0]["sequence"]
        r2["protein_chains"][0]["seq_sha256"] = r1["protein_chains"][0]["seq_sha256"]
        _expect(
            r1["protein_chains"][0]["seq_sha256"] == r2["protein_chains"][0]["seq_sha256"]
            and r1["rna_chains"][0]["seq_sha256"] == r2["rna_chains"][0]["seq_sha256"]
            and r1["protein_chains"][0]["canonical_chain_id"] != r2["protein_chains"][0]["canonical_chain_id"]
            and r1["protein_chains"][0]["query_key"] != r2["protein_chains"][0]["query_key"]
            and r1["rna_chains"][0]["canonical_chain_id"] != r2["rna_chains"][0]["canonical_chain_id"]
            and r1["rna_chains"][0]["query_key"] != r2["rna_chains"][0]["query_key"],
            "T4e positive same-content fixture invariant",
        )

    _mutate_candidates_in_bundle(wl_e, _verify_and_enrich_same_content)
    det_e = worker.execute_stage1b1_metadata_audit(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_e,
        tools_manifest_path=tools_e,
        expected_h80_roster_path=roster_e,
        output_path=work_e / "out" / "worker_report.json",
        run_id="SYN_V3_T4E_SAME_CONTENT_PASS",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
    )["deterministic_payload"]
    gia_e = det_e["global_identity_uniqueness_audit"]
    tb_e = det_e["track_b_pretest_admissibility"]
    _expect(det_e["audit_verdict"] == "AUDIT_PASS_CLEAN", f"T4e positive same-content verdict: {det_e['audit_verdict']}")
    _expect(gia_e["identity_uniqueness_verified"] is True, f"T4e identity audit failed: {gia_e}")
    _expect(
        gia_e["same_content_distinct_identity_group_count"] >= 2,
        f"T4e expected >=2 legal same-content groups: {gia_e['same_content_distinct_identity_group_count']}",
    )
    _expect(det_e["candidate_graph_completeness_audit"]["graph_complete"] is True, "T4e graph_complete must be True")
    _expect(
        tb_e["pretest_adapter_status"] == "READY_FOR_TRACK_B_ADAPTER_HANDOFF"
        and tb_e["b_dev_enrolled_components_count"] == 4
        and tb_e["b_test_enrolled_components_count"] == 6,
        f"T4e Track B admissibility mismatch: {tb_e}",
    )


# ============================================================================
# Gate 0 V3 Test 5: ALL 5 Amore.py reconcile_h80_panel Bypasses, Strict cmscan/
#                   mmseqs Output Verification, & Resource Accounting
# ============================================================================


def _build_verified_80_panel_and_roster() -> Tuple[
    List[Dict[str, Any]], Dict[str, Dict[str, List[str]]], Dict[str, Dict[str, Any]]
]:
    panel: List[Dict[str, Any]] = []
    roster: Dict[str, Dict[str, List[str]]] = {}
    prot_qks: List[str] = []
    rna_qks: List[str] = []
    for i in range(80):
        hid = f"SYN_ADMIN_{i:02d}"
        pid = f"P{i}"
        rid = f"R{i}"
        pqk = f"{hid}__{pid}"
        rqk = f"{hid}__{rid}"
        pseq = _make_unique_protein_seq(7000 + i)
        rseq = "AUGCAUGCAUGCAUGCAUGCAUGC"
        roster[hid] = {"required_protein_chain_ids": [pid], "required_rna_chain_ids": [rid]}
        prot_qks.append(pqk)
        rna_qks.append(rqk)
        panel.append(
            {
                "h80_id": hid,
                "protein_chains": [
                    {
                        "chain_key": pqk,
                        "query_key": pqk,
                        "canonical_chain_id": pid,
                        "sequence": pseq,
                        "seq_sha256": _seq_sha(pseq, is_rna=False),
                        "source_id": "SYN_ADMIN_SRC",
                        "tool_version": "mmseqs2-pinned",
                        "db_version": "self-easy-cluster-id0.30-cov0.80",
                        "receipt_id": "SYN_REC_MMSEQS_80",
                        "preexisting_protein_cluster_id": f"C{i}",
                        "preexisting_mmseqs_completed": True,
                    }
                ],
                "rna_chains": [
                    {
                        "chain_key": rqk,
                        "query_key": rqk,
                        "canonical_chain_id": rid,
                        "sequence": rseq,
                        "seq_sha256": _seq_sha(rseq, is_rna=True),
                        "source_id": "SYN_ADMIN_SRC",
                        "tool_version": "infernal-1.1.3",
                        "db_version": "Rfam-14.9",
                        "receipt_id": "SYN_REC_CMSCAN_80",
                        "preexisting_status": "SCREENED_NO_HIT",
                        "preexisting_rfam_families": [],
                        "preexisting_cmscan_completed": True,
                    }
                ],
            }
        )
    receipts = {
        "SYN_REC_MMSEQS_80": {
            "receipt_id": "SYN_REC_MMSEQS_80",
            "tool": "mmseqs",
            "tool_version": "mmseqs2-pinned",
            "db_version": "self-easy-cluster-id0.30-cov0.80",
            "completed": True,
            "returncode": 0,
            "output_eof_verified": True,
            "output_sha256": "c" * 64,
            "screened_query_keys": prot_qks,
        },
        "SYN_REC_CMSCAN_80": {
            "receipt_id": "SYN_REC_CMSCAN_80",
            "tool": "cmscan",
            "tool_version": "infernal-1.1.3",
            "db_version": "Rfam-14.9",
            "completed": True,
            "returncode": 0,
            "output_eof_verified": True,
            "output_sha256": "d" * 64,
            "screened_query_keys": rna_qks,
        },
    }
    return panel, roster, receipts


def test_5_amore_h80_bypasses_and_tool_completeness(tmp_base: Path) -> None:
    work = tmp_base / "t5_amore_h80_and_tools"
    _chmod_dir_0755(work)

    verified_panel, roster, pre_receipts = _build_verified_80_panel_and_roster()

    # Baseline sanity
    h_ok, _rf_ok, _pc_ok = worker.reconcile_h80_panel(
        verified_panel,
        expected_h80_roster=roster,
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
        local_mmseqs_clusters=None,
        local_mmseqs_receipt=None,
        preexisting_tool_receipts=pre_receipts,
        require_exact_80=True,
    )
    _expect(
        h_ok["h80_rna_rfam"]["assessed_count"] == 80
        and h_ok["h80_rna_rfam"]["effective_coverage"] == "COMPLETE"
        and h_ok["h80_protein"]["assessed_count"] == 80
        and h_ok["h80_protein"]["effective_coverage"] == "COMPLETE"
        and h_ok["contradiction_count"] == 0,
        f"T5 baseline verified 80 failed: {h_ok['h80_rna_rfam']['assessed_count']}",
    )

    # 5a. only_flags -> 0/80 UNKNOWN
    only_flags_panel = [
        {
            "h80_id": f"SYN_ADMIN_{i:02d}",
            "protein_chains": [
                {
                    "canonical_chain_id": f"P{i}",
                    "preexisting_protein_cluster_id": f"C{i}",
                    "preexisting_mmseqs_completed": True,
                }
            ],
            "rna_chains": [
                {
                    "canonical_chain_id": f"R{i}",
                    "preexisting_status": "SCREENED_NO_HIT",
                    "preexisting_cmscan_completed": True,
                }
            ],
        }
        for i in range(80)
    ]
    h_flags, _rf1, _pc1 = worker.reconcile_h80_panel(
        only_flags_panel,
        expected_h80_roster=roster,
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
        local_mmseqs_clusters=None,
        local_mmseqs_receipt=None,
        preexisting_tool_receipts=None,
        require_exact_80=True,
    )
    _expect(
        h_flags["h80_rna_rfam"]["assessed_count"] == 0
        and h_flags["h80_rna_rfam"]["effective_coverage"] == "UNKNOWN"
        and h_flags["h80_protein"]["assessed_count"] == 0
        and h_flags["h80_protein"]["effective_coverage"] == "UNKNOWN",
        "T5a only_flags MUST be 0/80 UNKNOWN",
    )

    # 5b. empty_one -> 79/80 PARTIAL
    q_empty = copy.deepcopy(verified_panel)
    q_empty[0]["rna_chains"] = []
    h_empty, _rf2, _pc2 = worker.reconcile_h80_panel(
        q_empty,
        expected_h80_roster=roster,
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
        local_mmseqs_clusters=None,
        local_mmseqs_receipt=None,
        preexisting_tool_receipts=pre_receipts,
        require_exact_80=True,
    )
    _expect(
        h_empty["h80_rna_rfam"]["assessed_count"] == 79
        and h_empty["h80_rna_rfam"]["effective_coverage"] == "PARTIAL"
        and h_empty["h80_rna_rfam"]["entry_status_counts"]["MISSING_REQUIRED_CHAIN"] == 1,
        "T5b empty_one MUST be 79/80 PARTIAL",
    )

    # 5c. reuse -> BOTH DUPLICATE_OR_COLLISION + contradiction_count > 0
    q_reuse = copy.deepcopy(verified_panel)
    q_reuse[1]["protein_chains"] = copy.deepcopy(q_reuse[0]["protein_chains"])
    q_reuse[1]["rna_chains"] = copy.deepcopy(q_reuse[0]["rna_chains"])
    h_reuse, _rf3, _pc3 = worker.reconcile_h80_panel(
        q_reuse,
        expected_h80_roster=roster,
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
        local_mmseqs_clusters=None,
        local_mmseqs_receipt=None,
        preexisting_tool_receipts=pre_receipts,
        require_exact_80=True,
    )
    _expect(
        h_reuse["h80_rna_rfam"]["entry_status_counts"]["DUPLICATE_OR_COLLISION"] == 2
        and h_reuse["h80_protein"]["entry_status_counts"]["DUPLICATE_OR_COLLISION"] == 2
        and h_reuse["global_chain_uniqueness_verified"] is False
        and h_reuse["contradiction_count"] > 0,
        "T5c reuse failed",
    )

    # 5d. blank_family -> CONTRADICTION
    q_blank = copy.deepcopy(verified_panel)
    q_blank[0]["rna_chains"][0].update(
        preexisting_status="SCREENED_HIT", preexisting_rfam_families=["  "]
    )
    h_blank, _rf4, _pc4 = worker.reconcile_h80_panel(
        q_blank,
        expected_h80_roster=roster,
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
        local_mmseqs_clusters=None,
        local_mmseqs_receipt=None,
        preexisting_tool_receipts=pre_receipts,
        require_exact_80=True,
    )
    _expect(
        h_blank["h80_rna_rfam"]["entry_status_counts"]["CONTRADICTION"] == 1
        and h_blank["contradiction_count"] > 0,
        "T5d blank_family failed",
    )

    # 5e. empty_table -> parse_ok=False, eof_ok=False
    empty_res = worker.parse_cmscan_tblout("", {"SYN_ID"})
    _expect(
        empty_res["parse_ok"] is False
        and empty_res["eof_ok"] is False
        and "EMPTY_OR_TRUNCATED_TBLOUT_MISSING_HEADER_OR_OK_TRAILER" in empty_res["parse_errors"],
        f"T5e empty_table failed: {empty_res}",
    )

    # 5f. Standalone evaluate_rna_chain_record rejects alias mismatch (`chain_key != query_key`)
    ev_alias = worker.evaluate_rna_chain_record(
        {
            "chain_key": "SYN_C__WRONG_ALIAS",
            "query_key": "SYN_C__R1",
            "canonical_chain_id": "SYN_C:R1",
            "sequence": "AUGCAUGCAUGCAUGCAUGC",
            "seq_sha256": _seq_sha("AUGCAUGCAUGCAUGCAUGC", is_rna=True),
        },
        local_cmscan_hits=None,
        local_cmscan_receipt=None,
    )
    _expect(
        ev_alias["status"] == "CONTRADICTION"
        and "ALIAS_MISMATCH" in ev_alias["reason"],
        f"T5f alias mismatch must be CONTRADICTION: {ev_alias}",
    )

    # 5g. Truncated cmscan output (rc=0, empty tblout) -> TOOL_OUTPUT_INCOMPLETE
    empty_cmscan = work / "cmscan_empty_rc0"
    _write_exec_0755(
        empty_cmscan,
        (
            f"#!{PROTENIX_PY}\nimport sys\nfrom pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "Path(args[args.index('--tblout') + 1]).write_text('', encoding='utf-8')\n"
            "sys.exit(0)\n"
        ),
    )
    _h_e, rec_e = worker.run_local_cmscan_rfam(
        {"SYN_Q1": "AUGCAUGCAUGCAUGCAUGC"},
        cmscan_bin=empty_cmscan,
        rfam_cm_path=work / "dummy.cm",
        limits=worker.ToolResourceLimits(max_cmscan_wall_s=5, threads=1),
        work_dir=work / "empty_cmscan_run",
        batch_label="empty_rc0",
    )
    _expect(
        rec_e["completed"] is False
        and rec_e["error_code"] == "TOOL_OUTPUT_INCOMPLETE"
        and rec_e["output_eof_verified"] is False,
        f"T5g empty cmscan rc=0 receipt: {rec_e}",
    )

    # 5h. mmseqs incomplete query coverage -> TOOL_OUTPUT_INCOMPLETE
    partial_mmseqs = work / "mmseqs_incomplete"
    _write_exec_0755(
        partial_mmseqs,
        (
            f"#!{PROTENIX_PY}\nimport sys\nfrom pathlib import Path\n"
            "out_prefix = Path(sys.argv[3])\n"
            "Path(str(out_prefix) + '_cluster.tsv').write_text('SYN_P1\\tSYN_P1\\n', encoding='utf-8')\n"
            "sys.exit(0)\n"
        ),
    )
    _c_m, rec_m = worker.run_local_mmseqs_protein_clustering(
        {"SYN_P1": "M" * 30, "SYN_P2": "A" * 30},
        mmseqs_bin=partial_mmseqs,
        limits=worker.ToolResourceLimits(max_mmseqs_wall_s=5, threads=1),
        work_dir=work / "mmseqs_inc_run",
        batch_label="inc",
    )
    _expect(
        rec_m["completed"] is False
        and rec_m["error_code"] == "TOOL_OUTPUT_INCOMPLETE"
        and rec_m["output_eof_verified"] is False,
        f"T5h mmseqs incomplete receipt: {rec_m}",
    )

    # 5i. Internal worker tool timeout with grandchild -> /proc descendant reap verified!
    gc_pid_file = work / "tool_timeout_gc.pid"
    slow_cmscan = work / "cmscan_timeout_gc"
    _write_exec_0755(
        slow_cmscan,
        (
            f"#!{PROTENIX_PY}\nimport subprocess, time\nfrom pathlib import Path\n"
            f"gc = subprocess.Popen([{PROTENIX_PY!r}, '-I', '-B', '-c', 'import time; time.sleep(60)'])\n"
            f"Path({str(gc_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
            "time.sleep(60)\n"
        ),
    )
    _h_t, rec_t = worker.run_local_cmscan_rfam(
        {"SYN_Q2": "AUGCAUGCAUGCAUGCAUGC"},
        cmscan_bin=slow_cmscan,
        rfam_cm_path=work / "dummy.cm",
        limits=worker.ToolResourceLimits(max_cmscan_wall_s=1, threads=1),
        work_dir=work / "timeout_gc_run",
        batch_label="timeout_gc",
    )
    _expect(
        rec_t["completed"] is False
        and rec_t["timed_out"] is True
        and rec_t["descendants_reaped_verified"] is True,
        f"T5i worker internal tool timeout reap failed: {rec_t}",
    )
    if gc_pid_file.is_file():
        gcpid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        _expect(not worker._is_pid_alive_nonzombie(gcpid), f"T5i tool grandchild {gcpid} survived!")

    # 5j. Unified wall-clock deadline + exact integer RSS accounting
    _h_dl, rec_dl = worker.run_local_cmscan_rfam(
        {"SYN_Q_DL": "AUGCAUGCAUGCAUGCAUGC"},
        cmscan_bin=slow_cmscan,
        rfam_cm_path=work / "dummy.cm",
        limits=worker.ToolResourceLimits(max_cmscan_wall_s=5, max_total_wall_s=5, threads=1),
        work_dir=work / "deadline_run",
        batch_label="deadline",
        wall_clock_deadline=time.monotonic() - 1.0,
    )
    _expect(rec_dl["error_code"] == "TOTAL_WALL_CLOCK_EXCEEDED", f"T5j deadline: {rec_dl}")

    mem_fail = worker.measure_and_check_memory_accounting(
        256, _override_rss_kib=(200 * 1024, 100 * 1024)
    )
    _expect(
        mem_fail["memory_ceiling_exceeded"] is True
        and mem_fail["error_code"] == "MEMORY_CEILING_EXCEEDED",
        f"T5j mem_fail: {mem_fail}",
    )


# ============================================================================
# Gate 0 V3 Test 6: Anti-Leakage Whitelist Firewall
# ============================================================================


def test_6_anti_leakage_whitelist_firewall(tmp_base: Path) -> None:
    work = tmp_base / "t6_firewall"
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
                "manifest_id": "SYN_FW_TEST_V3",
                "created_date_iso": "2027-01-01",
                "entries": [entry],
            },
        )
        worker.validate_input_whitelist_manifest(wl_p, mode="synthetic-gate0")

    for ext in (".cif", ".mmcif", ".pdb", ".bcif", ".mrc", ".map", ".pt", ".pth", ".ckpt", ".h5", ".npz", ".cif.gz"):
        bad_f = work / f"syn_bad{ext}"
        bad_f.write_bytes(b"{}")
        os.chmod(str(bad_f), 0o644)
        err = _expect_raises(
            (ValueError, RuntimeError),
            lambda p=bad_f: _run_wl({"path": str(p), "bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}),
            f"forbidden extension {ext}",
        )
        _expect("FORBIDDEN_EXTENSION" in err, f"Expected FORBIDDEN_EXTENSION for {ext}, got {err}")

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

    for bad_key in ("coords", "atom_coords", "gt_coords", "pr_dockq", "dockq", "ground_truth", "density_map", "halfmap", "label_dict"):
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

    real_target = work / "real_target.json"
    tb, ts = _write_json_0644(real_target, {"records": [{"entry_id": "SYN_1"}]})
    sym_p = work / "symlink_input.json"
    os.symlink(str(real_target), str(sym_p))
    _expect("SYMLINK_FORBIDDEN" in _expect_raises((ValueError, RuntimeError), lambda: _run_wl({"path": str(sym_p), "bytes": tb, "sha256": ts}), "symlink"), "symlink err")


# ============================================================================
# Gate 0 V3 Test 7: V3 Closure #2 (`Codex #1 s465.3 #2`) — Real Pinned Tools,
#                   Mandatory External Frozen `--approval-manifest`, & Zero-TOCTOU
#                   Pre-Member-Access 3-Manifest Read-Counter Proofs!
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


def _write_matching_receipt_and_approval_v3(
    work_dir: Path,
    *,
    run_id: str,
    out_dir: Path,
    ledger_dir: Path,
    wl_sha: str,
    tools_sha: str,
    roster_sha: str,
    suffix: str = "ok",
    receipt_override: Optional[Dict[str, Any]] = None,
    approval_override: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    core: Dict[str, Any] = {
        "run_id": run_id,
        "approved_git_commit": SYN_GIT_COMMIT_40HEX,
        "worker_sha256": worker.sha256_file(WORKER_PATH),
        "controller_sha256": worker.sha256_file(CONTROLLER_PATH),
        "spec_sha256": worker.sha256_file(SPEC_PATH),
        "gate0_test_sha256": worker.sha256_file(TEST_PATH),
        "dualtrack_registry_v3_sha256": worker.EXPECTED_REGISTRY_V3_SHA256,
        "whitelist_manifest_sha256": wl_sha,
        "tools_manifest_sha256": tools_sha,
        "expected_h80_roster_sha256": roster_sha,
        "output_dir": str(out_dir.resolve()),
        "ledger_dir": str(ledger_dir.resolve()),
        "max_total_wall_s": 3600,
        "max_cmscan_wall_s": 1800,
        "max_mmseqs_wall_s": 900,
        "max_mem_mib": 16384,
        "threads": 4,
    }
    approval_obj: Dict[str, Any] = {
        "schema": worker.APPROVAL_MANIFEST_SCHEMA,
        "approval_status": worker.APPROVAL_STATUS_REQUIRED,
        "approved_by": "SYN_GATE0_REVIEWER",
        **core,
    }
    if approval_override:
        approval_obj.update(approval_override)
    approval_p = work_dir / f"approval_manifest_{suffix}.json"
    _ab, approval_sha = _write_json_0644(approval_p, approval_obj)

    receipt_obj: Dict[str, Any] = {
        "schema": worker.AUTH_RECEIPT_SCHEMA,
        "authorization_status": worker.AUTH_STATUS_REQUIRED,
        "authorized_by": "SYN_GATE0_AUTHORIZER",
        "zero_coordinates_confirmed": True,
        "zero_network_confirmed": True,
        "zero_gpu_confirmed": True,
        "approval_manifest_path": str(approval_p.resolve()),
        "approval_manifest_sha256": approval_sha,
        **core,
    }
    if receipt_override:
        receipt_obj.update(receipt_override)
    receipt_p = work_dir / f"authorization_receipt_{suffix}.json"
    _write_json_0644(receipt_p, receipt_obj)
    return receipt_p, approval_p


def test_7_v3_closure2_pinned_tools_approval_manifest_and_pre_member_manifest_reads(
    tmp_base: Path,
) -> None:
    # 7a. Verify ALL 9 real pinned local tools/DBs/indexes/V3 SHA-256 on disk
    real_assets = worker.verify_real_pinned_local_assets(verify_on_disk_sha256=True)
    _expect(
        real_assets["all_pinned_real_assets_verified"] is True
        and real_assets["verified_count"] == 9
        and real_assets["assets"]["dualtrack_registry_v3"]["sha256"] == worker.EXPECTED_REGISTRY_V3_SHA256,
        f"T7a pinned real assets failed: {real_assets}",
    )

    work = tmp_base / "t7_closure2_pre_member_and_auth"
    _chmod_dir_0755(work)
    ledger_dir = work / "ledger"
    out_dir = work / "out_live"

    rec_ok_p, app_ok_p = _write_matching_receipt_and_approval_v3(
        work,
        run_id="SYN_LIVE_V3_AUTH",
        out_dir=out_dir,
        ledger_dir=ledger_dir,
        wl_sha="1" * 64,
        tools_sha="2" * 64,
        roster_sha="3" * 64,
        suffix="ok",
    )

    # 7b. Mandatory external frozen --approval-manifest validation & tamper matrix
    val_ok = worker.validate_live_offline_authorization_receipt_v3(
        rec_ok_p,
        approval_manifest_path=app_ok_p,
        run_id="SYN_LIVE_V3_AUTH",
        worker_path=WORKER_PATH,
        controller_path=CONTROLLER_PATH,
        spec_path=SPEC_PATH,
        gate0_test_path=TEST_PATH,
        registry_v3_sha256=worker.EXPECTED_REGISTRY_V3_SHA256,
        output_dir=out_dir.resolve(),
        ledger_dir=ledger_dir.resolve(),
        limits=worker.ToolResourceLimits(threads=4),
    )
    _expect(
        val_ok["pretouch_verified"] is True
        and val_ok["approval_manifest_verification"]["independent_manifest_file_verified"] is True,
        f"T7b valid V3 receipt + approval manifest failed: {val_ok}",
    )

    # Missing --approval-manifest MUST fail closed (zero optional fallback!)
    err_no_app = _expect_raises(
        RuntimeError,
        lambda: worker.validate_live_offline_authorization_receipt_v3(
            rec_ok_p,
            approval_manifest_path=None,
            run_id="SYN_LIVE_V3_AUTH",
            worker_path=WORKER_PATH,
            controller_path=CONTROLLER_PATH,
            spec_path=SPEC_PATH,
            gate0_test_path=TEST_PATH,
            registry_v3_sha256=worker.EXPECTED_REGISTRY_V3_SHA256,
            output_dir=out_dir.resolve(),
            ledger_dir=ledger_dir.resolve(),
            limits=worker.ToolResourceLimits(threads=4),
        ),
        "missing approval manifest",
    )
    _expect("ERR_LIVE_MODE_MISSING_APPROVAL_MANIFEST" in err_no_app, f"T7b missing approval err: {err_no_app}")

    # Approval manifest SHA mismatch & approval field mismatch MUST fail closed
    rec_bad_app_sha, app_bad_sha = _write_matching_receipt_and_approval_v3(
        work,
        run_id="SYN_LIVE_V3_AUTH",
        out_dir=out_dir,
        ledger_dir=ledger_dir,
        wl_sha="1" * 64,
        tools_sha="2" * 64,
        roster_sha="3" * 64,
        suffix="bad_app_sha",
        receipt_override={"approval_manifest_sha256": "0" * 64},
    )
    err_app_sha = _expect_raises(
        RuntimeError,
        lambda: worker.validate_live_offline_authorization_receipt_v3(
            rec_bad_app_sha,
            approval_manifest_path=app_bad_sha,
            run_id="SYN_LIVE_V3_AUTH",
            worker_path=WORKER_PATH,
            controller_path=CONTROLLER_PATH,
            spec_path=SPEC_PATH,
            gate0_test_path=TEST_PATH,
            registry_v3_sha256=worker.EXPECTED_REGISTRY_V3_SHA256,
            output_dir=out_dir.resolve(),
            ledger_dir=ledger_dir.resolve(),
            limits=worker.ToolResourceLimits(threads=4),
        ),
        "approval manifest sha mismatch",
    )
    _expect("ERR_APPROVAL_MANIFEST_SHA_MISMATCH" in err_app_sha, f"T7b app sha err: {err_app_sha}")

    rec_bad_app_field, app_bad_field = _write_matching_receipt_and_approval_v3(
        work,
        run_id="SYN_LIVE_V3_AUTH",
        out_dir=out_dir,
        ledger_dir=ledger_dir,
        wl_sha="1" * 64,
        tools_sha="2" * 64,
        roster_sha="3" * 64,
        suffix="bad_app_field",
        approval_override={"threads": 2},
    )
    err_app_fld = _expect_raises(
        RuntimeError,
        lambda: worker.validate_live_offline_authorization_receipt_v3(
            rec_bad_app_field,
            approval_manifest_path=app_bad_field,
            run_id="SYN_LIVE_V3_AUTH",
            worker_path=WORKER_PATH,
            controller_path=CONTROLLER_PATH,
            spec_path=SPEC_PATH,
            gate0_test_path=TEST_PATH,
            registry_v3_sha256=worker.EXPECTED_REGISTRY_V3_SHA256,
            output_dir=out_dir.resolve(),
            ledger_dir=ledger_dir.resolve(),
            limits=worker.ToolResourceLimits(threads=4),
        ),
        "approval manifest field mismatch",
    )
    _expect("ERR_APPROVAL_MANIFEST_FIELD_MISMATCH" in err_app_fld, f"T7b app field err: {err_app_fld}")

    # 7c. Authorize-Before-Touch proof (bad receipt with nonexistent manifests fails BEFORE touching!)
    nonexist_wl = work / "DOES_NOT_EXIST_wl.json"
    nonexist_tools = work / "DOES_NOT_EXIST_tools.json"
    nonexist_roster = work / "DOES_NOT_EXIST_roster.json"
    rec_denied, app_denied = _write_matching_receipt_and_approval_v3(
        work,
        run_id="SYN_LIVE_V3_AUTH",
        out_dir=out_dir,
        ledger_dir=ledger_dir,
        wl_sha="1" * 64,
        tools_sha="2" * 64,
        roster_sha="3" * 64,
        suffix="denied",
        receipt_override={"authorization_status": "DENIED_BY_REVIEW"},
    )
    err_w_abt = _expect_raises(
        RuntimeError,
        lambda: worker.execute_stage1b1_metadata_audit(
            mode="live-offline",
            whitelist_manifest_path=nonexist_wl,
            tools_manifest_path=nonexist_tools,
            expected_h80_roster_path=nonexist_roster,
            output_path=out_dir / "worker_report.json",
            run_id="SYN_LIVE_V3_AUTH",
            limits=worker.ToolResourceLimits(threads=1),
            authorization_receipt_path=rec_denied,
            approval_manifest_path=app_denied,
            ledger_dir=ledger_dir,
        ),
        "worker authorize-before-touch",
    )
    _expect("ERR_AUTH_RECEIPT_STATUS_DENIED" in err_w_abt, f"T7c worker abt err: {err_w_abt}")

    proc_c_abt = _run_controller_cli(
        [
            "--mode", "live-offline",
            "--run-id", "SYN_LIVE_V3_AUTH",
            "--ledger-dir", str(ledger_dir),
            "--output-dir", str(out_dir),
            "--whitelist-manifest", str(nonexist_wl),
            "--tools-manifest", str(nonexist_tools),
            "--expected-h80-roster", str(nonexist_roster),
            "--authorization-receipt", str(rec_denied),
            "--approval-manifest", str(app_denied),
            "--threads", "1",
        ]
    )
    _expect(
        proc_c_abt.returncode != 0
        and "ERR_AUTH_RECEIPT_STATUS_DENIED" in proc_c_abt.stderr
        and not ledger_dir.exists()
        and not out_dir.exists(),
        f"T7c controller abt failed: rc={proc_c_abt.returncode}, stderr={proc_c_abt.stderr}",
    )

    # 7d. ZERO-TOCTOU PRE-MEMBER-ACCESS 3-MANIFEST READ-COUNTER PROOF (`Codex #1 s465.3 #2`)!
    #     Prove that when ANY one of the 3 manifests mismatches its expected SHA-256:
    #       - Fails IMMEDIATELY with ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS
    #       - tool_asset_reads == 0 AND payload_member_reads == 0!
    #       - Even when manifests point to nonexistent/poisoned member paths!
    #     AND on matching digests:
    #       - manifest_raw_reads == 3 (ZERO re-open of the 3 manifests!)
    #       - tool_asset_reads == 9, payload_member_reads == 4!
    bundle_dir = work / "pre_member_bundle"
    _bp, wl_p, tools_p, roster_p = _build_synthetic_bundle(
        bundle_dir, scenario="complete_80_of_80_5channels"
    )
    true_digests = {
        "whitelist_manifest_sha256": worker.sha256_file(wl_p),
        "tools_manifest_sha256": worker.sha256_file(tools_p),
        "expected_h80_roster_sha256": worker.sha256_file(roster_p),
    }

    # Build poisoned manifests referencing nonexistent member paths so OS access would also fail!
    poison_dir = work / "poison_manifests"
    _chmod_dir_0755(poison_dir)
    poison_wl_p = poison_dir / "poison_wl.json"
    _write_json_0644(
        poison_wl_p,
        {
            "schema": worker.WHITELIST_MANIFEST_SCHEMA,
            "manifest_id": "SYN_POISON_WL",
            "created_date_iso": "2027-01-01",
            "entries": [
                {
                    "source_id": "SYN_POISON_MEMBER",
                    "path": str(poison_dir / "NONEXISTENT_PAYLOAD.json"),
                    "source_date_iso": "2027-01-01",
                    "sha256": "0" * 64,
                    "bytes": 1,
                    "role": "H80_PANEL_MANIFEST",
                    "allowed_fields": ["h80_id"],
                }
            ],
        },
    )
    poison_tools_p = poison_dir / "poison_tools.json"
    _write_json_0644(
        poison_tools_p,
        {
            "schema": worker.TOOLS_MANIFEST_SCHEMA,
            "synthetic_stub_manifest": True,
            "assets": {
                k: {"path": str(poison_dir / f"NONEXISTENT_TOOL_{k}"), "bytes": 1, "sha256": "0" * 64}
                for k in worker.REQUIRED_TOOL_ASSET_KEYS
            },
        },
    )

    for mismatch_key in (
        "whitelist_manifest_sha256",
        "tools_manifest_sha256",
        "expected_h80_roster_sha256",
    ):
        bad_digests = dict(true_digests)
        bad_digests[mismatch_key] = "f" * 64
        counters = worker.MemberReadCounters()
        err_mm = _expect_raises(
            RuntimeError,
            lambda bd=bad_digests, cnt=counters: worker.execute_stage1b1_with_member_read_counters(
                mode="synthetic-gate0",
                whitelist_manifest_path=poison_wl_p if mismatch_key == "whitelist_manifest_sha256" else wl_p,
                tools_manifest_path=poison_tools_p if mismatch_key == "tools_manifest_sha256" else tools_p,
                expected_h80_roster_path=roster_p,
                output_path=work / f"out_mismatch_{mismatch_key}" / "worker_report.json",
                run_id=f"SYN_MISMATCH_{mismatch_key}",
                limits=worker.ToolResourceLimits(threads=1),
                require_exact_80=True,
                allow_synthetic_tool_stubs=True,
                expected_manifest_digests=bd,
                read_counters=cnt,
            ),
            f"pre-member manifest mismatch on {mismatch_key}",
        )
        _expect(
            f"ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS:{mismatch_key}" in err_mm,
            f"T7d wrong error for {mismatch_key}: {err_mm}",
        )
        _expect(
            counters.manifest_raw_reads == 3,
            f"T7d expected exact 3 manifest raw reads on {mismatch_key}, got {counters.manifest_raw_reads}",
        )
        _expect(
            counters.tool_asset_reads == 0 and counters.payload_member_reads == 0,
            f"T7d MUST have ZERO member reads on {mismatch_key} mismatch: {counters.to_dict()}",
        )

    # Matching digests succeed cleanly with manifest_raw_reads == 3 (zero re-open!), 9 tool assets, 4 payloads!
    clean_counters = worker.MemberReadCounters()
    clean_rep = worker.execute_stage1b1_with_member_read_counters(
        mode="synthetic-gate0",
        whitelist_manifest_path=wl_p,
        tools_manifest_path=tools_p,
        expected_h80_roster_path=roster_p,
        output_path=work / "out_pre_member_clean" / "worker_report.json",
        run_id="SYN_PRE_MEMBER_CLEAN_PASS",
        limits=worker.ToolResourceLimits(threads=1),
        require_exact_80=True,
        allow_synthetic_tool_stubs=True,
        expected_manifest_digests=true_digests,
        read_counters=clean_counters,
    )
    pmv = clean_rep["operational_metadata"]["preauthorized_manifest_verification"]
    _expect(
        clean_rep["deterministic_payload"]["audit_verdict"] == "AUDIT_PASS_CLEAN"
        and pmv["manifest_digests_verified_pre_member_access"] is True
        and pmv["parsed_from_verified_raw_bytes_only"] is True
        and clean_counters.manifest_raw_reads == 3
        and clean_counters.tool_asset_reads == 9
        and clean_counters.payload_member_reads == 4,
        f"T7d clean pre-member verification mismatch: {pmv}, counters={clean_counters.to_dict()}",
    )

    # 7e. Live-offline controller check:
    #     - Root: valid receipt + valid approval manifest + mismatched manifest SHA -> fails at
    #       ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS before claim/output creation!
    #     - Non-root (nobody): valid receipt + valid approval manifest -> fails at
    #       ERR_LIVE_MODE_CONTROLLER_REQUIRES_ROOT_PARENT_SEPARATION before touching manifests!
    live_led = work / "live_pre_member_ledger"
    live_out = work / "live_pre_member_out"
    rec_live_mm, app_live_mm = _write_matching_receipt_and_approval_v3(
        work,
        run_id="SYN_LIVE_V3_PRE_MEMBER_MM",
        out_dir=live_out,
        ledger_dir=live_led,
        wl_sha="e" * 64,
        tools_sha=true_digests["tools_manifest_sha256"],
        roster_sha=true_digests["expected_h80_roster_sha256"],
        suffix="live_mm",
    )
    proc_live_mm = _run_controller_cli(
        [
            "--mode", "live-offline",
            "--run-id", "SYN_LIVE_V3_PRE_MEMBER_MM",
            "--ledger-dir", str(live_led),
            "--output-dir", str(live_out),
            "--whitelist-manifest", str(poison_wl_p),
            "--tools-manifest", str(poison_tools_p),
            "--expected-h80-roster", str(roster_p),
            "--authorization-receipt", str(rec_live_mm),
            "--approval-manifest", str(app_live_mm),
            "--threads", "1",
        ]
    )
    _expect(proc_live_mm.returncode != 0, "T7e live-offline mismatch/nonroot must fail")
    _expect(not live_led.exists() and not live_out.exists(), "T7e must not create ledger/out dirs")
    if os.geteuid() == 0:
        _expect(
            "ERR_MANIFEST_SHA_MISMATCH_PRE_MEMBER_ACCESS:whitelist_manifest_sha256" in proc_live_mm.stderr,
            f"T7e root controller expected pre-member manifest mismatch err: {proc_live_mm.stderr}",
        )
    else:
        _expect(
            "ERR_LIVE_MODE_CONTROLLER_REQUIRES_ROOT_PARENT_SEPARATION" in proc_live_mm.stderr,
            f"T7e non-root controller expected separation err: {proc_live_mm.stderr}",
        )


# ============================================================================
# Gate 0 V3 Test 8: Controller seccomp-bpf, nobody EACCES, Atomic Claim,
#                   Post-Claim Exception Guarantee, Deep V3 Verify, PGID Reap
# ============================================================================


def test_8_controller_seccomp_eacces_claim_postclaim_pgid_kill(tmp_base: Path) -> None:
    work = tmp_base / "t8_controller"
    _chmod_dir_0755(work)
    bundle_partial, _wl1, _tl1, _r1 = _build_synthetic_bundle(
        work / "b_partial", scenario="partial_18_of_80"
    )
    bundle_complete, _wl2, _tl2, _r2 = _build_synthetic_bundle(
        work / "b_complete", scenario="complete_80_of_80_5channels"
    )

    ledger_dir = work / "ledger_parent_only"
    out_ok = work / "out_ok_1"

    # 8a. End-to-end controller run: seccomp-bpf + vault EACCES + terminal_<run_id>.json
    proc_ok = _run_controller_cli(
        [
            "--mode", "synthetic-gate0",
            "--run-id", "SYN_CTRL_V3_001",
            "--ledger-dir", str(ledger_dir),
            "--output-dir", str(out_ok),
            "--synthetic-bundle", str(bundle_partial),
            "--require-eacces-probe",
            "--threads", "1",
        ]
    )
    _expect(proc_ok.returncode == 0, f"T8a controller failed: rc={proc_ok.returncode}, stderr={proc_ok.stderr}")

    st_ld = os.lstat(str(ledger_dir))
    _expect((st_ld.st_mode & 0o777) == 0o700, f"T8a ledger mode != 0700: {oct(st_ld.st_mode)}")
    if os.geteuid() == 0:
        _expect(st_ld.st_uid == 0 and st_ld.st_gid == 0, "T8a ledger not 0:0")
        st_out = os.lstat(str(out_ok))
        _expect(st_out.st_uid == 65534 and st_out.st_gid == 65534, "T8a output_dir not nobody")

    rep_ok = json.loads((out_ok / "worker_report.json").read_text(encoding="utf-8"))
    op = rep_ok["operational_metadata"]

    net = op["network_isolation"]
    _expect(
        net["network_isolation_verified"] is True
        and net["no_new_privs"] == 1
        and net["seccomp_mode"] == 2
        and net["seccomp_filters"] >= 1
        and net["af_inet_blocked"] is True
        and net["af_inet_errno"] == errno.EACCES
        and net["af_inet6_blocked"] is True
        and net["af_inet6_errno"] == errno.EACCES
        and net["af_packet_blocked"] is True
        and net["af_packet_errno"] == errno.EACCES
        and net["af_vsock_blocked"] is True
        and net["af_vsock_errno"] == errno.EACCES
        and net["af_unix_allowed"] is True,
        f"T8a seccomp-bpf failed: {net}",
    )
    _expect(
        op["eacces_probe"]["eacces_confirmed"] is True and op["eacces_probe"]["errno_name"] == "EACCES",
        f"T8a EACCES not confirmed: {op['eacces_probe']}",
    )
    _expect(
        op["preauthorized_manifest_verification"]["parsed_from_verified_raw_bytes_only"] is True
        and op["preauthorized_manifest_verification"]["member_read_counters"]["manifest_raw_reads"] == 3,
        f"T8a preauthorized manifest metadata invalid: {op['preauthorized_manifest_verification']}",
    )

    led_ok = json.loads((ledger_dir / "terminal_SYN_CTRL_V3_001.json").read_text(encoding="utf-8"))
    _expect(
        led_ok["schema"] == controller.LEDGER_SCHEMA
        and led_ok["terminal_status"] == "VERIFIED_PASS"
        and led_ok["retry_attempted"] is False
        and (ledger_dir / "claim_SYN_CTRL_V3_001.json").is_file(),
        f"T8a terminal ledger invalid: {led_ok}",
    )

    # 8b. Repeat run_id -> ERR_RUN_ID_ALREADY_CLAIMED
    out_dup = work / "out_dup"
    proc_dup = _run_controller_cli(
        [
            "--mode", "synthetic-gate0", "--run-id", "SYN_CTRL_V3_001",
            "--ledger-dir", str(ledger_dir), "--output-dir", str(out_dup),
            "--synthetic-bundle", str(bundle_partial),
        ]
    )
    _expect(proc_dup.returncode != 0 and "ERR_RUN_ID_ALREADY_CLAIMED" in proc_dup.stderr and not out_dup.exists(), "T8b dup failed")

    # 8c. Concurrent 2-process race -> exact 1 winner, exact 1 ERR_RUN_ID_ALREADY_CLAIMED
    env_race = dict(os.environ)
    env_race["CUDA_VISIBLE_DEVICES"] = ""
    out_r1 = work / "out_race_1"
    out_r2 = work / "out_race_2"
    p1 = subprocess.Popen(
        [
            PROTENIX_PY, "-I", "-B", str(CONTROLLER_PATH),
            "--mode", "synthetic-gate0", "--run-id", "SYN_CTRL_V3_RACE",
            "--ledger-dir", str(ledger_dir), "--output-dir", str(out_r1),
            "--synthetic-bundle", str(bundle_partial), "--threads", "1",
        ],
        env=env_race, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, close_fds=True,
    )
    p2 = subprocess.Popen(
        [
            PROTENIX_PY, "-I", "-B", str(CONTROLLER_PATH),
            "--mode", "synthetic-gate0", "--run-id", "SYN_CTRL_V3_RACE",
            "--ledger-dir", str(ledger_dir), "--output-dir", str(out_r2),
            "--synthetic-bundle", str(bundle_partial), "--threads", "1",
        ],
        env=env_race, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, close_fds=True,
    )
    _o1, e1 = p1.communicate(timeout=30)
    _o2, e2 = p2.communicate(timeout=30)
    rcs = sorted([p1.returncode, p2.returncode])
    _expect(rcs[0] == 0 and rcs[1] != 0, f"T8c race rcs: {(p1.returncode, p2.returncode)}")
    _expect("ERR_RUN_ID_ALREADY_CLAIMED" in (e1 if p1.returncode != 0 else e2), "T8c race loser err")
    _expect(out_r1.exists() ^ out_r2.exists(), "T8c exact 1 output_dir")

    # 8d. Post-claim controller exception guarantee -> terminal_<run_id>.json ALWAYS written!
    parser = controller.build_arg_parser()
    exc_args = parser.parse_args(
        [
            "--mode", "synthetic-gate0", "--run-id", "SYN_CTRL_V3_POSTCLAIM_EXC",
            "--ledger-dir", str(ledger_dir), "--output-dir", str(work / "out_postclaim_exc"),
            "--synthetic-bundle", str(bundle_complete), "--threads", "1",
        ]
    )

    def _boom(_out: Path) -> None:
        raise RuntimeError("SIMULATED_POST_CLAIM_CRASH_V3")

    rc_exc, led_exc = controller.run_controller(exc_args, _test_post_claim_hook=_boom)
    _expect(
        rc_exc != 0
        and (ledger_dir / "claim_SYN_CTRL_V3_POSTCLAIM_EXC.json").is_file()
        and (ledger_dir / "terminal_SYN_CTRL_V3_POSTCLAIM_EXC.json").is_file()
        and led_exc["terminal_status"] == "POST_CLAIM_CONTROLLER_EXCEPTION"
        and led_exc["retry_attempted"] is False,
        f"T8d post-claim guarantee failed: {led_exc}",
    )

    # 8e. Deep parent verification REJECTS fake-success stub children exiting rc=0!
    base_good = copy.deepcopy(rep_ok)

    def _run_fake_child(case_name: str, mutated: Dict[str, Any]) -> Dict[str, Any]:
        payload_f = work / f"fake_payload_{case_name}.json"
        _write_json_0644(payload_f, mutated)
        stub_w = work / f"fake_worker_{case_name}.py"
        _write_exec_0755(
            stub_w,
            (
                f"#!{PROTENIX_PY}\nimport shutil, sys\nfrom pathlib import Path\n"
                "args = sys.argv[1:]\n"
                "out = Path(args[args.index('--output') + 1])\n"
                f"shutil.copyfile({str(payload_f)!r}, str(out))\n"
                "sys.exit(0)\n"
            ),
        )
        run_id = f"SYN_FAKE_V3_{case_name}"
        proc = _run_controller_cli(
            [
                "--mode", "synthetic-gate0", "--run-id", run_id,
                "--ledger-dir", str(ledger_dir), "--output-dir", str(work / f"out_fake_{case_name}"),
                "--synthetic-bundle", str(bundle_partial), "--worker-script", str(stub_w),
                "--require-eacces-probe",
            ]
        )
        _expect(proc.returncode != 0, f"T8e fake {case_name} was accepted!")
        led = json.loads((ledger_dir / f"terminal_{run_id}.json").read_text(encoding="utf-8"))
        _expect(led["terminal_status"] == "PARENT_VERIFICATION_FAILED", f"T8e {case_name} status: {led['terminal_status']}")
        return led

    r_bad_ident = copy.deepcopy(base_good)
    r_bad_ident["operational_metadata"]["run_id"] = "SYN_FAKE_V3_BADIDENT"
    r_bad_ident["deterministic_payload"]["global_identity_uniqueness_audit"]["identity_uniqueness_verified"] = False
    r_bad_ident["deterministic_payload_sha256"] = controller.canonical_json_sha256(r_bad_ident["deterministic_payload"])
    led_bi = _run_fake_child("BADIDENT", r_bad_ident)
    _expect(any("GLOBAL_IDENTITY_UNIQUENESS_FAILED" in e for e in led_bi["verification_errors"]), f"T8e BADIDENT: {led_bi['verification_errors']}")

    r_bad_mreads = copy.deepcopy(base_good)
    r_bad_mreads["operational_metadata"]["run_id"] = "SYN_FAKE_V3_BADMREADS"
    r_bad_mreads["operational_metadata"]["preauthorized_manifest_verification"]["member_read_counters"]["manifest_raw_reads"] = 6
    led_bm = _run_fake_child("BADMREADS", r_bad_mreads)
    _expect(any("MANIFEST_RAW_READS_NOT_3" in e for e in led_bm["verification_errors"]), f"T8e BADMREADS: {led_bm['verification_errors']}")

    r_no_seccomp = copy.deepcopy(base_good)
    r_no_seccomp["operational_metadata"]["run_id"] = "SYN_FAKE_V3_NOSECCOMP"
    r_no_seccomp["operational_metadata"]["network_isolation"]["network_isolation_verified"] = False
    led_ns = _run_fake_child("NOSECCOMP", r_no_seccomp)
    _expect(any("NETWORK_ISOLATION_NOT_VERIFIED" in e for e in led_ns["verification_errors"]), f"T8e NOSECCOMP: {led_ns['verification_errors']}")

    # 8f. Controller timeout PGID kill proof with real grandchild!
    timeout_stub = work / "timeout_stub_worker_v3.py"
    _write_exec_0755(
        timeout_stub,
        (
            f"#!{PROTENIX_PY}\nimport os, subprocess, sys, time\nfrom pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "out_dir = Path(args[args.index('--output') + 1]).parent\n"
            f"gc = subprocess.Popen([{PROTENIX_PY!r}, '-I', '-B', '-c', 'import time; time.sleep(60)'])\n"
            "(out_dir / 'pids.json').write_text(f'{{\"worker_pid\": {os.getpid()}, \"grandchild_pid\": {gc.pid}}}', encoding='utf-8')\n"
            "time.sleep(60)\n"
        ),
    )
    out_to = work / "out_timeout_pgid"
    proc_to = _run_controller_cli(
        [
            "--mode", "synthetic-gate0", "--run-id", "SYN_CTRL_V3_TIMEOUT",
            "--ledger-dir", str(ledger_dir), "--output-dir", str(out_to),
            "--synthetic-bundle", str(bundle_partial),
            "--worker-script", str(timeout_stub),
            "--timeout-s", "2",
        ]
    )
    _expect(proc_to.returncode == 124, f"T8f timeout expected rc=124, got {proc_to.returncode}")
    led_to = json.loads((ledger_dir / "terminal_SYN_CTRL_V3_TIMEOUT.json").read_text(encoding="utf-8"))
    _expect(
        led_to["terminal_status"] == "TIMEOUT_KILLED"
        and led_to["process_group_killed"] is True
        and led_to["descendants_reaped_verified"] is True
        and led_to["surviving_pgid_pids"] == []
        and led_to["retry_attempted"] is False,
        f"T8f timeout ledger mismatch: {led_to}",
    )
    pids_obj = json.loads((out_to / "pids.json").read_text(encoding="utf-8"))
    _expect(not worker._is_pid_alive_nonzombie(int(pids_obj["worker_pid"])), "T8f worker alive!")
    _expect(not worker._is_pid_alive_nonzombie(int(pids_obj["grandchild_pid"])), "T8f grandchild survived!")


# ============================================================================
# Gate 0 V3 Test 9: Static AST Hygiene (0 Assert, 0 Banned, 0 _v1/_v2),
#                   Markdown Tables, & 2x Cold-Start Bit-Exact Reproducibility
# ============================================================================


def test_9_ast_markdown_and_cold_start_reproducibility(
    tmp_base: Path,
    expected_partial_sha: str,
    expected_complete_sha: str,
) -> Dict[str, str]:
    v3_py_files = [WORKER_PATH, CONTROLLER_PATH, TEST_PATH]
    for pf in v3_py_files:
        _expect(pf.is_file(), f"Missing V3 file: {pf}")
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
                    if "_v1" in alias.name or "_v2" in alias.name:
                        _fail(f"Forbidden cross-version import {alias.name!r} in {pf.name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".")[0]
                    if top in BANNED_IMPORTS:
                        _fail(f"Banned from-import {node.module!r} in {pf.name}:{node.lineno}")
                    if "_v1" in node.module or "_v2" in node.module:
                        _fail(f"Forbidden cross-version from-import {node.module!r} in {pf.name}:{node.lineno}")
        _expect(
            "THIS_DIR" in src and "REGISTRY_DIR" in src and "sys.path.insert" in src,
            f"Missing THIS_DIR/REGISTRY_DIR sys.path in {pf.name}",
        )

    worker_src = WORKER_PATH.read_text(encoding="utf-8")
    _expect("dualtrack_registry_v3.py" in worker_src, "Worker V3 must reference dualtrack_registry_v3.py")
    _expect(worker.EXPECTED_REGISTRY_V3_SHA256 in worker_src, "Worker V3 must pin V3 SHA-256")
    _expect("build_dualtrack_registry" in worker_src, "Worker V3 must invoke build_dualtrack_registry")

    # Markdown table validation (0 column mismatches & 0 unescaped inner '|')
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

    _expect(len(table_blocks) >= 6, f"Expected >=6 Markdown tables in SPEC_V3, found {len(table_blocks)}")
    for block in table_blocks:
        col_counts = []
        for lineno, row in block:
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

    # 2x isolated cold-start subprocesses (-I -B and -O -I -B) on SEPARATE temp dirs
    work = tmp_base / "t9_coldstart"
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
        bundle_p, _wl, _tl, _rs = _build_synthetic_bundle(b_dir, scenario=scenario)
        out_dir = work / f"out_{label}"
        proc = _run_controller_cli(
            [
                "--mode", "synthetic-gate0",
                "--run-id", f"SYN_COLD_V3_{label}",
                "--ledger-dir", str(ledger_dir),
                "--output-dir", str(out_dir),
                "--synthetic-bundle", str(bundle_p),
                "--require-eacces-probe",
                "--threads", "1",
            ],
            optimize=opt,
        )
        _expect(proc.returncode == 0, f"T9 cold-start {label} failed: rc={proc.returncode}, stderr={proc.stderr}")
        got_sha = proc.stdout.strip().splitlines()[-1].strip()
        _expect(got_sha == expected_sha, f"T9 cold-start {label} SHA mismatch: got={got_sha}, expected={expected_sha}")
        cold_shas[label] = got_sha

    _expect(cold_shas["partial_IB_1"] == cold_shas["partial_OIB_2"], "T9 partial -I -B vs -O -I -B mismatch")
    _expect(cold_shas["complete_IB_1"] == cold_shas["complete_OIB_2"], "T9 complete -I -B vs -O -I -B mismatch")
    return cold_shas


def main() -> int:
    worker.enforce_zero_gpu_environment()
    with tempfile.TemporaryDirectory(prefix="phase7_stage1b1_gate0_v3_") as tmp_str:
        tmp_base = Path(tmp_str)
        os.chmod(str(tmp_base), 0o755)

        sha_partial = test_1_h80_partial_18_of_80(tmp_base)
        sha_complete = test_2_h80_complete_80_of_80_and_5channels(tmp_base)
        test_3_amore_candidate_empty_protein_chains_and_exact_scenario_counts(tmp_base)
        test_4_v3_closure1_global_identity_and_query_key_uniqueness(tmp_base)
        test_5_amore_h80_bypasses_and_tool_completeness(tmp_base)
        test_6_anti_leakage_whitelist_firewall(tmp_base)
        test_7_v3_closure2_pinned_tools_approval_manifest_and_pre_member_manifest_reads(tmp_base)
        test_8_controller_seccomp_eacces_claim_postclaim_pgid_kill(tmp_base)
        cold_shas = test_9_ast_markdown_and_cold_start_reproducibility(
            tmp_base, sha_partial, sha_complete
        )

    summary = {
        "gate0_v3_status": "ALL_9_TESTS_PASSED",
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
