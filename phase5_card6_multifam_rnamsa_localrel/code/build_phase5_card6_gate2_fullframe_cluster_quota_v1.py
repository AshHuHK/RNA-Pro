#!/usr/bin/env python3
"""
Phase 5 Card #6 Gate 2 (Step 2A) — Full-Frame Blind Polymer Sequence Fetch, Homology/Rfam Union
Cluster Graph (`M` Eligible Pool Nodes), Deterministic Round-Robin `k = 2` Quota (`N_cap = 12`),
and Zero-Leak Blind Model View Split (`v1`).

Aligned 1-to-1 with `PHASE5_CARD6_PRELOCK_v1.0.md` §1.3 + `ERRATA v1.1` E2:
  1. Loads and cryptographically verifies frozen Card #6 Gate 1 `v2` receipt (`a47591b0...`, `47`
     pre-quota deduplicated eligible entries in live mode, or mock anchors in `--mock_self_test`).
  2. Multi-batch blind GraphQL fetch (batch size = 25, strictly over Clash proxy `127.0.0.1:7890`,
     reusing verified `FROZEN_GATE2_BLIND12_QUERY`, strict closed schema, SIGALRM watchdog, streaming
     byte caps, and zero coordinates/matrices/titles/resolved-masks!). Reconciles EVERY entry against
     Gate 1 anchors: exact revision binding, exact BA1 copy vector, exact canonical AA/RNA sequences
     (`full == can`), exact recomputed `composition_sig_sha256`, `total_ba1_len <= 2000`, `max_rna_len >= 25`.
  3. Full-Frame `M`-Node Undirected Union Cluster Graph (NEVER post-quota induced subgraph!):
     - Protein `MMseqs2` (`d6d1bf1b`, `--threads 1 -s 7.5 -e 10.0 --max-seqs 1000`): deduplicated by
       `PSEQ_<sha[:16]>` with live sequence-SHA verification; **Card #6 locked thresholds**:
       `fident >= 0.30` AND exact bidirectional coverage `qcov >= 0.50` & `tcov >= 0.50`
       (`2*(qend-qstart+1) >= qlen` & `2*(tend-tstart+1) >= tlen`) AND `evalue <= 1e-3`;
     - Global Affine-Gap RNA Needleman-Wunsch (exact algorithm from pinned `989987bd`, deduplicated by
       `RSEQ_<sha[:16]>`, O(1) skip when `min(L1,L2)*10 < max(L1,L2)*7`): **Card #6 locked thresholds**:
       exact integer `exact_matches * 10 >= aln_cols * 7` (`>= 70%`) AND `min(L1,L2)*10 >= max(L1,L2)*7` (`>= 70%`);
     - Shared `Rfam 14.9` `cmscan` (`e66dfff1`, `--rfam --nohmmonly --cpu 1 -E 1e-5 --incE 1e-5`) on
       pinned `Rfam.cm` (`3d288954`): deduplicated by `RSEQ_<sha[:16]>`, strict stdout `[L=len]` +
       terminal `[ok]` + tblout `# [ok]` last-line + exact `evalue <= 1e-5` + `query_seq_sha256` binding!
  4. Deterministic Round-Robin `k = 2` Quota up to `N_cap = 12` Preserving Original Full-Frame Cluster Labels:
     - Components sorted by earliest member's `(release_day_utc, pdb_id)`; members within each component
       sorted by `(release_day_utc, pdb_id)`;
     - Round 1 enrolls 1st member of each component; Round 2 enrolls 2nd member until `N = 12` or exhausted;
     - Enrolled targets `T01..T{N:02d}` permanently retain their original full-frame cluster labels
       `C01..C_G_frame`, exact primary cluster-equal rational weights `w_i = 1 / (G_enrolled * n_g_enrolled)`,
       and target-equal weights `1 / N`.
  5. Strict Blind Model View Separation:
     - `card6_gate2_reconciliation_and_cluster_graph_v1_nobody.json` (reconciliation side: PDB IDs, full
       `M`-node graph, pair evidence, round-robin table, `T01..T{N:02d}` mapping, weights);
     - `card6_gate2_blind_model_view_v1_nobody.json` (STRICTLY opaque `T01..T{N:02d}` ONLY — verified
       with strict whitelist + zero PDB IDs / zero ISO dates / zero forbidden keys across ALL `M` pool IDs
       + trusted anchor binding!).

Modes:
  - `--mock_self_test --out_dir <dir>` (STRICTLY OFFLINE, network hard-blocked, zero real Card #6 data!)
  - `--run_gate2_step2a_real --confirm_gate2_clash_only ...` (ONLY after Codex #1 approval!)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import http.client
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

if not __debug__:
    raise RuntimeError("ERR_PYTHON_OPTIMIZE_FORBIDDEN")
if os.getuid() != 65534 or os.getgid() != 65534:
    raise RuntimeError(f"ERR_MUST_RUN_AS_NOBODY_GOT_{os.getuid()}:{os.getgid()}")
if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
    raise RuntimeError("ERR_CUDA_VISIBLE_DEVICES_MUST_BE_EMPTY")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
CARD6_DIR = ROOT / "RFM_rnp_exec" / "phase5_card6_multifam_rnamsa_localrel"

PINNED_C5_G2V4_PATH = CARD5_DIR / "build_phase5_card5_gate2_blind_inputs_v4.py"
PINNED_C5_G2V4_SHA256 = "989987bd28503ec377cd538b4c3532a3aee457d98e5a7bd46330f51329f7d569"

PINNED_C6_GATE1_LIVE_PATH = CARD6_DIR / "live_gate1_v2_out" / "card6_gate1_full_window_live_v2_nobody.json"
PINNED_C6_GATE1_LIVE_SHA256 = "a47591b075f512c199aa134cf5f411f4025617b9b4adc21c03b7a4a84765b50c"

PINNED_RFAM_LEDGER_PATH = CARD5_DIR / "gate2_rfam14_9_provenance_ledger.json"
PINNED_RFAM_LEDGER_SHA256 = "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92"

PINNED_MMSEQS_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "openfold3" / "bin" / "mmseqs"
PINNED_MMSEQS_SHA256 = "d6d1bf1b50c095eb0cb66f685a7fb1d9b8b69497e1e88416fd48f28e313cc773"
PINNED_CMSCAN_BIN = ROOT / "rmsa" / "builds" / "infernal-1.1.3-native" / "bin" / "cmscan"
PINNED_CMSCAN_SHA256 = "e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23"

# Card #6 Standalone Locked Cluster Graph & Quota Thresholds (Pre-Lock v1.0 §1.3 + Errata v1.1 E2)
CARD6_GQL_BATCH_SIZE = 25
CARD6_PROT_MIN_FIDENT = 0.30
CARD6_PROT_MIN_COV_NUM = 1     # >= 1/2 = 0.50 exact bidirectional coverage!
CARD6_PROT_MIN_COV_DEN = 2
CARD6_PROT_MAX_EVALUE = 1e-3
CARD6_RNA_MIN_IDENT_NUM = 7    # >= 7/10 = 0.70 exact!
CARD6_RNA_MIN_IDENT_DEN = 10
CARD6_RNA_MIN_LEN_RATIO_NUM = 7  # >= 7/10 = 0.70 exact!
CARD6_RNA_MIN_LEN_RATIO_DEN = 10
CARD6_RFAM_MAX_EVALUE = 1e-5
CARD6_N_CAP = 12
CARD6_PER_CLUSTER_CAP = 2

_RE_RFAM_ACC = re.compile(r"^RF[0-9]{5}$")
_RE_CMSCAN_QUERY = re.compile(r"^Query:\s+(\S+)\s+\[L=(\d+)\]\s*$")
_RE_OPAQUE_TID = re.compile(r"^T[0-9]{2}$")
_RE_ISO_DATE = re.compile(r"\b20[0-9]{2}-[0-9]{2}-[0-9]{2}\b")
_RE_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_c5_g2v4() -> Any:
    if _sha256_file(PINNED_C5_G2V4_PATH) != PINNED_C5_G2V4_SHA256:
        raise RuntimeError("ERR_C5_G2V4_SHA_MISMATCH")
    spec = importlib.util.spec_from_file_location("c5_g2v4_verified", str(PINNED_C5_G2V4_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("ERR_IMPORT_C5_G2V4")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json_atomic_verified(path: Path, obj: Any) -> str:
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"ERR_OUTPUT_ALREADY_EXISTS_{path.name}")
    data = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    expected_sha = _sha256_bytes(data)
    fd, tmp_s = tempfile.mkstemp(prefix=".tmp_c6g2_", dir=str(path.parent))
    tmp_p = Path(tmp_s)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp_p, path)
    finally:
        try:
            tmp_p.unlink(missing_ok=True)
        except OSError:
            pass
    if _sha256_file(path) != expected_sha:
        raise RuntimeError("ERR_ATOMIC_WRITE_VERIFY_MISMATCH")
    return expected_sha


# =============================================================================
# 1. LOAD GATE 1 v2 FULL-FRAME POOL ANCHORS & MULTI-BATCH BLIND GRAPHQL FETCH
# =============================================================================
def load_card6_gate1_pool_anchors(gate1_path: Path, expected_sha256: str) -> Dict[str, Any]:
    raw = gate1_path.read_bytes()
    if _sha256_bytes(raw) != expected_sha256.lower():
        raise RuntimeError("ERR_C6_GATE1_SHA_MISMATCH")
    obj = json.loads(raw.decode("utf-8", errors="strict"))
    if obj.get("schema") != "phase5_card6_gate1_full_window_result_v2" or obj.get("overall_pass") is not True:
        raise RuntimeError("ERR_C6_GATE1_NOT_VALID")
    t2 = obj["track2_ledger68_desc"]
    pool_ids: List[str] = list(t2["pre_quota_dedup_eligible_ids"])
    if len(pool_ids) != t2["pre_quota_dedup_eligible_count"] or len(pool_ids) != len(set(pool_ids)):
        raise RuntimeError("ERR_C6_GATE1_POOL_IDS_INCONSISTENT")
    by_id = {r["pdb_id"]: r for r in obj["per_entry_audit"]}
    rev_map = obj["pass1_audit"]["revision_bindings"]
    anchors_by_id: Dict[str, Dict[str, Any]] = {}
    for cid in pool_ids:
        r = by_id[cid]
        if r["track2_final_disposition"] != "QUALIFIED_FULL_FRAME_POOL":
            raise RuntimeError(f"ERR_C6_GATE1_ROW_NOT_QUALIFIED_{cid}")
        if r["total_ba1_len"] > 2000 or r["max_rna_len"] < 25:
            raise RuntimeError(f"ERR_C6_GATE1_HARD_CAP_VIOLATION_{cid}")
        anchors_by_id[cid] = {
            "pdb_id": cid,
            "initial_release_utc": r["initial_release_utc"],
            "release_day_utc": r["release_day_utc"],
            "revision_binding": list(rev_map[cid]),
            "ba1_proof_mode": r["ba1_proof_mode"],
            "ba1_proof_digest_sha256": r["ba1_proof_digest_sha256"],
            "ba1_copy_vector": dict(r["ba1_copy_vector"]),
            "n_prot_entities_pos": int(r["n_prot_entities_pos"]),
            "n_rna_entities_pos": int(r["n_rna_entities_pos"]),
            "total_ba1_chains": int(r["total_ba1_chains"]),
            "perm_budget": int(r["perm_budget"]),
            "total_ba1_len": int(r["total_ba1_len"]),
            "max_rna_len": int(r["max_rna_len"]),
            "composition_sig_sha256": r["composition_sig_sha256"],
            "prior_contact_primary_tier": r["prior_contact_primary_tier"],
        }
    return {
        "gate1_sha256": expected_sha256.lower(),
        "pool_ids": pool_ids,
        "anchors_by_id": anchors_by_id,
    }


def fetch_and_reconcile_pool_sequences(
    *,
    g2v4: Any,
    conn_factory: Callable[..., Any],
    env: Dict[str, str],
    pool_ids: Sequence[str],
    anchors_by_id: Dict[str, Dict[str, Any]],
    batch_size: int = CARD6_GQL_BATCH_SIZE,
    total_budget_s: float = 180.0,
    clock_fn: Callable[[], float] = time.monotonic,
    wall_utc_fn: Optional[Callable[[], str]] = None,
    arm_os_hard_watchdog: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fetches blind polymer sequences (zero coords/matrices/titles) in deterministic batches and
    verifies 100% reconciliation against Gate 1 anchors (revision, BA1 copy vector, comp_sig, len)."""
    if wall_utc_fn is None:
        wall_utc_fn = g2v4._default_now_utc
    g2v4.validate_proxy_environment(env)

    deadline = clock_fn() + total_budget_s
    old_handler = None
    if arm_os_hard_watchdog:
        def _abort(_s: int, _f: Any) -> None:
            raise g2v4.Gate2SafeError("ERR_WALLCLOCK_HARD_ABORT")
        old_handler = signal.signal(signal.SIGALRM, _abort)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, float(total_budget_s)))

    raw_by_id: Dict[str, Dict[str, Any]] = {}
    batch_logs: List[Dict[str, Any]] = []
    try:
        for b_idx, b0 in enumerate(range(0, len(pool_ids), batch_size)):
            batch = list(pool_ids[b0 : b0 + batch_size])
            req_payload = {"query": g2v4.FROZEN_GATE2_BLIND12_QUERY, "variables": {"ids": batch}}
            req_bytes = json.dumps(req_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            req_sha = _sha256_bytes(req_bytes)
            st, raw_bytes, p_sent, p_utc = g2v4._execute_single_blind_post(
                conn_factory, req_bytes, deadline, clock_fn, wall_utc_fn
            )
            try:
                parsed = g2v4.strict_json_loads(raw_bytes)
                g2v4.validate_strict_schema(parsed, g2v4.RAW_BLIND12_SCHEMA)
            except (ValueError, RecursionError) as e:
                raise g2v4.Gate2SafeError("ERR_GATE2_RESPONSE_PARSE_ERROR") from e
            entries = parsed["data"]["entries"]
            got_ids = [g2v4.normalize_pdb_id(e["rcsb_id"]) for e in entries]
            if len(got_ids) != len(batch) or len(set(got_ids)) != len(got_ids) or set(got_ids) != set(batch):
                raise g2v4.Gate2SafeError("ERR_GATE2_BATCH_1TO1_MISMATCH")
            for ent, cid in zip(entries, got_ids):
                if cid in raw_by_id:
                    raise g2v4.Gate2SafeError("ERR_GATE2_DUP_ID_ACROSS_BATCHES")
                raw_by_id[cid] = ent
            batch_logs.append({
                "batch_idx": b_idx, "count": len(batch), "http_status": st,
                "post_sent": p_sent, "post_sent_utc": p_utc,
                "req_sha256": req_sha, "raw_bytes_len": len(raw_bytes),
                "raw_sha256": _sha256_bytes(raw_bytes),
            })
    finally:
        if arm_os_hard_watchdog:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)

    # Reconcile every entry strictly against Gate 1 anchor!
    reconciled_pool: List[Dict[str, Any]] = []
    for cid in pool_ids:
        anc = anchors_by_id[cid]
        ent = raw_by_id[cid]
        cids = ent["rcsb_entry_container_identifiers"]
        if g2v4.normalize_pdb_id(cids["entry_id"]) != cid:
            raise g2v4.Gate2SafeError("ERR_GATE2_CONTAINER_ID_MISMATCH")
        acc = ent["rcsb_accession_info"]
        st_obj = ent["pdbx_database_status"]
        obs_rev = [
            st_obj["status_code"] if st_obj is not None else None,
            acc["initial_release_date"], acc["revision_date"],
            acc["major_revision"], acc["minor_revision"],
        ]
        if obs_rev != anc["revision_binding"]:
            raise g2v4.Gate2SafeError(f"ERR_GATE2_REVISION_DRIFT_{cid}")

        asm1_list = [a for a in (ent["assemblies"] or []) if a["rcsb_assembly_container_identifiers"]["assembly_id"] == "1"]
        if len(asm1_list) != 1:
            raise g2v4.Gate2SafeError(f"ERR_GATE2_MISSING_UNIQUE_BA1_{cid}")
        ainfo = asm1_list[0]["rcsb_assembly_info"]
        c_ent = ainfo["polymer_entity_count"]
        c_tot = ainfo["polymer_entity_instance_count"]
        c_p = ainfo["polymer_entity_instance_count_protein"]
        c_r = ainfo["polymer_entity_instance_count_RNA"]
        c_dna = ainfo["polymer_entity_instance_count_DNA"]
        c_hyb = ainfo["polymer_entity_instance_count_nucleic_acid_hybrid"]
        if c_dna != 0 or c_hyb != 0 or (c_p + c_r) != c_tot or c_tot != anc["total_ba1_chains"]:
            raise g2v4.Gate2SafeError(f"ERR_GATE2_BA1_COUNTS_MISMATCH_{cid}")

        pes = ent["polymer_entities"] or []
        pe_by_eid = {pe["rcsb_polymer_entity_container_identifiers"]["entity_id"]: pe for pe in pes}
        cvec = anc["ba1_copy_vector"]
        if set(pe_by_eid.keys()) != set(cvec.keys()):
            raise g2v4.Gate2SafeError(f"ERR_GATE2_ENTITY_KEYSET_MISMATCH_{cid}")
        if sum(1 for v in cvec.values() if v > 0) != c_ent or sum(cvec.values()) != c_tot:
            raise g2v4.Gate2SafeError(f"ERR_GATE2_COPY_VEC_COUNT_MISMATCH_{cid}")

        # Build canonical entity list sorted by (norm_poly_type: proteinChain first, then rcsb_entity_id)
        parsed_ents: List[Dict[str, Any]] = []
        obs_p = obs_r = 0
        for eid in sorted(pe_by_eid.keys()):
            pe = pe_by_eid[eid]
            ep = pe["entity_poly"]
            pt = ep["type"] if ep is not None else None
            if pt == "polypeptide(L)":
                norm_pt = "proteinChain"; allowed_alph = g2v4.ALLOWED_CANONICAL_AA
            elif pt == "polyribonucleotide":
                norm_pt = "rnaSequence"; allowed_alph = g2v4.ALLOWED_CANONICAL_RNA
            else:
                raise g2v4.Gate2SafeError(f"ERR_GATE2_FORBIDDEN_POLY_TYPE_{cid}_{eid}")
            copies = int(cvec[eid])
            if copies == 0:
                continue
            if norm_pt == "proteinChain":
                obs_p += copies
            else:
                obs_r += copies
            full_clean = g2v4.strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code"])
            can_clean = g2v4.strip_ascii_ws_upper(ep["pdbx_seq_one_letter_code_can"])
            if full_clean is None or can_clean is None or full_clean != can_clean or not set(can_clean).issubset(allowed_alph):
                raise g2v4.Gate2SafeError(f"ERR_GATE2_NONCANONICAL_OR_MISSING_SEQ_{cid}_{eid}")
            parsed_ents.append({
                "rcsb_entity_id": eid,
                "norm_poly_type": norm_pt,
                "ba1_copies": copies,
                "seq_len": len(can_clean),
                "canonical_seq": can_clean,
                "canonical_seq_sha256": hashlib.sha256(can_clean.encode("utf-8")).hexdigest(),
            })
        if obs_p != c_p or obs_r != c_r:
            raise g2v4.Gate2SafeError(f"ERR_GATE2_TYPE_COPIES_MISMATCH_{cid}")

        # Stable local ordering: proteinChain first, then rnaSequence, then rcsb_entity_id
        parsed_ents.sort(key=lambda e: (0 if e["norm_poly_type"] == "proteinChain" else 1, e["rcsb_entity_id"]))
        for l_idx, e in enumerate(parsed_ents, start=1):
            e["local_entity_idx"] = l_idx

        obs_sig, obs_len = g2v4.compute_complex_comp_sig_and_len(parsed_ents)
        if obs_sig != anc["composition_sig_sha256"] or obs_len != anc["total_ba1_len"] or obs_len > 2000:
            raise g2v4.Gate2SafeError(f"ERR_GATE2_COMP_SIG_OR_LEN_MISMATCH_{cid}")
        obs_max_rna = max(e["seq_len"] for e in parsed_ents if e["norm_poly_type"] == "rnaSequence")
        if obs_max_rna != anc["max_rna_len"] or obs_max_rna < 25:
            raise g2v4.Gate2SafeError(f"ERR_GATE2_MAX_RNA_LEN_MISMATCH_{cid}")

        reconciled_pool.append({
            "pdb_id": cid,
            "initial_release_utc": anc["initial_release_utc"],
            "release_day_utc": anc["release_day_utc"],
            "revision_binding": obs_rev,
            "ba1_proof_mode": anc["ba1_proof_mode"],
            "ba1_proof_digest_sha256": anc["ba1_proof_digest_sha256"],
            "ba1_total_instances": c_tot,
            "ba1_protein_instances": c_p,
            "ba1_rna_instances": c_r,
            "total_ba1_len": obs_len,
            "max_rna_len": obs_max_rna,
            "perm_budget": anc["perm_budget"],
            "composition_sig_sha256": obs_sig,
            "prior_contact_primary_tier": anc["prior_contact_primary_tier"],
            "entities": parsed_ents,
        })
    return reconciled_pool, batch_logs


# =============================================================================
# 2. CARD #6 FULL-FRAME CLUSTER GRAPH (MMSEQS >=30%/50%, RNA NW >=70%/70%, RFAM E<=1e-5)
# =============================================================================
def run_card6_mmseqs2_prot_edges(
    prot_seqs_by_ek: Dict[str, str],
    *,
    mmseqs_bin: Path = PINNED_MMSEQS_BIN,
    expected_sha: str = PINNED_MMSEQS_SHA256,
) -> Dict[str, Any]:
    if _sha256_file(mmseqs_bin) != expected_sha.lower():
        raise RuntimeError("ERR_MMSEQS_SHA_MISMATCH")
    unique_seq_by_uid: Dict[str, str] = {}
    unique_sha_by_uid: Dict[str, str] = {}
    entity_to_uid: Dict[str, str] = {}
    for ek in sorted(prot_seqs_by_ek.keys()):
        seq = prot_seqs_by_ek[ek]
        full_sha = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        uid = "PSEQ_" + full_sha[:16]
        unique_seq_by_uid[uid] = seq
        unique_sha_by_uid[uid] = full_sha
        entity_to_uid[ek] = uid

    td = Path(tempfile.mkdtemp(prefix="c6_g2_mmseqs_"))
    try:
        fa = td / "unique_prots.fa"
        fa.write_text("".join(f">{u}\n{unique_seq_by_uid[u]}\n" for u in sorted(unique_seq_by_uid.keys())), encoding="utf-8")
        out_tsv = td / "res.tsv"
        tmp_sub = td / "tmp"; tmp_sub.mkdir()
        cmd = [
            str(mmseqs_bin), "easy-search", str(fa), str(fa), str(out_tsv), str(tmp_sub),
            "--threads", "1", "-s", "7.5", "-e", "10.0", "--max-seqs", "1000",
            "--format-output", "query,target,fident,alnlen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0 or not out_tsv.is_file():
            raise RuntimeError("ERR_MMSEQS_EXECUTION_FAILED")

        best_dir: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for line in out_tsv.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) != 12:
                raise RuntimeError("ERR_MMSEQS_TSV_FORMAT")
            q, t = parts[0], parts[1]
            if q not in unique_seq_by_uid or t not in unique_seq_by_uid:
                raise RuntimeError("ERR_MMSEQS_UNKNOWN_ID")
            fident, alnlen = float(parts[2]), int(parts[3])
            qstart, qend, qlen = int(parts[4]), int(parts[5]), int(parts[6])
            tstart, tend, tlen = int(parts[7]), int(parts[8]), int(parts[9])
            evalue, bits = float(parts[10]), float(parts[11])
            # Exact integer bidirectional coverage >= 50% (CARD6_PROT_MIN_COV = 1/2)!
            qspan, tspan = (qend - qstart + 1), (tend - tstart + 1)
            qcov_ok = (qspan * CARD6_PROT_MIN_COV_DEN >= qlen * CARD6_PROT_MIN_COV_NUM)
            tcov_ok = (tspan * CARD6_PROT_MIN_COV_DEN >= tlen * CARD6_PROT_MIN_COV_NUM)
            qual = (fident >= CARD6_PROT_MIN_FIDENT) and qcov_ok and tcov_ok and (evalue <= CARD6_PROT_MAX_EVALUE)
            rank_key = (-bits, evalue, -fident, qstart, qend, tstart, tend)
            cur = best_dir.get((q, t))
            if cur is None or rank_key < cur["_rank_key"]:
                best_dir[(q, t)] = {
                    "_rank_key": rank_key, "fident": round(fident, 8), "alnlen": alnlen,
                    "qcov": round(qspan / qlen, 8), "tcov": round(tspan / tlen, 8),
                    "evalue": evalue, "bits": bits, "qualifies": bool(qual),
                }
        for v in best_dir.values():
            v.pop("_rank_key", None)
        return {
            "search_completed_ok": True,
            "mmseqs_sha256": expected_sha.lower(),
            "n_entity_keys": len(entity_to_uid),
            "n_unique_proteins": len(unique_seq_by_uid),
            "entity_to_unique_prot_id": entity_to_uid,
            "unique_prot_seq_sha256": unique_sha_by_uid,
            "unique_pair_directed_hits": best_dir,
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def parse_card6_cmscan_rfam_e1e5_strict(
    tbl_text: Optional[str],
    cmscan_stdout_text: Optional[str],
    expected_query_lens: Dict[str, int],
    *,
    cmscan_exit_code: int,
    query_seq_sha256_by_id: Dict[str, str],
    max_evalue: float = CARD6_RFAM_MAX_EVALUE,
) -> Dict[str, Dict[str, Any]]:
    """Strict cmscan parser for Card #6 locked Rfam 14.9 `E <= 1e-5` union-graph rule:
    enforces exit_code==0, stdout per-query `[L=len]` + terminal `[ok]`, tblout `# [ok]` last line,
    finite non-negative E-values, and selects hits strictly with `evalue <= 1e-5`!"""
    if type(cmscan_exit_code) is not int or cmscan_exit_code != 0 or not tbl_text or not tbl_text.strip():
        raise RuntimeError("ERR_CMSCAN_INCOMPLETE_OR_FAILED")
    if not expected_query_lens or set(query_seq_sha256_by_id.keys()) != set(expected_query_lens.keys()):
        raise RuntimeError("ERR_CMSCAN_QUERY_KEYSET_MISMATCH")
    for q_sha in query_seq_sha256_by_id.values():
        if type(q_sha) is not str or not _RE_SHA256_HEX.fullmatch(q_sha):
            raise RuntimeError("ERR_CMSCAN_BAD_QUERY_SHA")

    if not cmscan_stdout_text or not cmscan_stdout_text.strip():
        raise RuntimeError("ERR_CMSCAN_MISSING_STDOUT")
    stdout_ne = [ln.strip() for ln in cmscan_stdout_text.splitlines() if ln.strip()]
    if [i for i, ln in enumerate(stdout_ne) if ln == "[ok]"] != [len(stdout_ne) - 1]:
        raise RuntimeError("ERR_CMSCAN_STDOUT_MISSING_TERMINAL_OK")
    exec_q: Dict[str, int] = {}
    for ln in stdout_ne:
        m = _RE_CMSCAN_QUERY.match(ln)
        if m:
            qid, ql = m.group(1), int(m.group(2))
            if qid in exec_q:
                raise RuntimeError("ERR_CMSCAN_DUP_QUERY_STDOUT")
            exec_q[qid] = ql
    if exec_q != expected_query_lens:
        raise RuntimeError("ERR_CMSCAN_STDOUT_QUERY_LENS_MISMATCH")

    tbl_ne = [ln.strip() for ln in tbl_text.splitlines() if ln.strip()]
    ok_idxs = [i for i, ln in enumerate(tbl_ne) if ln == "# [ok]"]
    if ok_idxs != [len(tbl_ne) - 1]:
        raise RuntimeError("ERR_CMSCAN_TBLOUT_MISSING_OR_MISPLACED_OK")

    q_set = set(expected_query_lens.keys())
    hits_by_q: Dict[str, Dict[str, float]] = {q: {} for q in expected_query_lens}
    for s in tbl_ne[:-1]:
        if s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) < 18:
            raise RuntimeError("ERR_CMSCAN_TBLOUT_MALFORMED_ROW")
        acc, qname, inc = toks[1], toks[2], toks[16]
        if not _RE_RFAM_ACC.fullmatch(acc):
            raise RuntimeError("ERR_CMSCAN_INVALID_RFAM_ACC")
        if inc not in ("!", "?"):
            raise RuntimeError("ERR_CMSCAN_INVALID_INC_FLAG")
        sc_f, ev_f = float(toks[14]), float(toks[15])
        if (not math.isfinite(sc_f)) or (not math.isfinite(ev_f)) or ev_f < 0.0:
            raise RuntimeError("ERR_CMSCAN_INVALID_SCORE_OR_EVALUE")
        if qname not in q_set:
            raise RuntimeError("ERR_CMSCAN_UNEXPECTED_QUERY_ID")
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
            "query_seq_sha256": query_seq_sha256_by_id[q],
        }
        for q in expected_query_lens
    }


def run_card6_cmscan_dedup_rfam14_9(
    rna_seqs_by_ek: Dict[str, str],
    *,
    cmscan_bin: Path = PINNED_CMSCAN_BIN,
    expected_cmscan_sha: str = PINNED_CMSCAN_SHA256,
    rfam_ledger_path: Path = PINNED_RFAM_LEDGER_PATH,
    expected_rfam_ledger_sha: str = PINNED_RFAM_LEDGER_SHA256,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    if _sha256_file(cmscan_bin) != expected_cmscan_sha.lower():
        raise RuntimeError("ERR_CMSCAN_SHA_MISMATCH")
    if _sha256_file(rfam_ledger_path) != expected_rfam_ledger_sha.lower():
        raise RuntimeError("ERR_RFAM_LEDGER_SHA_MISMATCH")
    rfam_led = json.loads(rfam_ledger_path.read_text(encoding="utf-8"))
    rfam_cm = Path(rfam_led["frozen_dir"]) / "Rfam.cm"
    if _sha256_file(rfam_cm) != rfam_led["files"]["Rfam.cm"]["sha256"]:
        raise RuntimeError("ERR_RFAM_CM_SHA_MISMATCH")

    unique_seq: Dict[str, str] = {}
    unique_len: Dict[str, int] = {}
    unique_sha: Dict[str, str] = {}
    ek_to_uid: Dict[str, str] = {}
    for ek in sorted(rna_seqs_by_ek.keys()):
        seq = rna_seqs_by_ek[ek]
        sh = hashlib.sha256(seq.encode("utf-8")).hexdigest()
        uid = "RSEQ_" + sh[:16]
        unique_seq[uid] = seq; unique_len[uid] = len(seq); unique_sha[uid] = sh
        ek_to_uid[ek] = uid

    td = Path(tempfile.mkdtemp(prefix="c6_g2_cmscan_"))
    try:
        q_fa = td / "unique_rnas.fa"
        q_txt = "".join(f">{u}\n{unique_seq[u]}\n" for u in sorted(unique_seq.keys()))
        q_fa.write_text(q_txt, encoding="utf-8")
        tbl_p = td / "cmscan.tblout"
        cmd = [
            str(cmscan_bin), "--rfam", "--nohmmonly", "--cpu", "1",
            "-E", "1e-5", "--incE", "1e-5", "--tblout", str(tbl_p),
            str(rfam_cm), str(q_fa),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        tbl_txt = tbl_p.read_text(encoding="utf-8") if tbl_p.is_file() else ""
        parsed_u = parse_card6_cmscan_rfam_e1e5_strict(
            tbl_txt, p.stdout, unique_len, cmscan_exit_code=p.returncode, query_seq_sha256_by_id=unique_sha,
        )
        by_ek = {ek: dict(parsed_u[uid]) for ek, uid in ek_to_uid.items()}
        meta = {
            "cmscan_sha256": expected_cmscan_sha.lower(),
            "rfam_cm_sha256": rfam_led["files"]["Rfam.cm"]["sha256"],
            "n_unique_rnas": len(unique_seq),
            "query_fa_sha256": _sha256_bytes(q_txt.encode("utf-8")),
            "tblout_sha256": _sha256_bytes(tbl_txt.encode("utf-8")),
            "stdout_sha256": _sha256_bytes(p.stdout.encode("utf-8")),
            "unique_rna_rfam_hits": {u: parsed_u[u]["rfam_accessions"] for u in sorted(parsed_u.keys()) if parsed_u[u]["rfam_accessions"]},
        }
        return by_ek, meta
    finally:
        shutil.rmtree(td, ignore_errors=True)


def card6_rna_nw_edge_exact(g2v4: Any, seq1: str, seq2: str) -> Dict[str, Any]:
    """Exact Card #6 RNA global NW edge rule: identity >= 70% AND length_ratio >= 70% (exact integer!)."""
    l1, l2 = len(seq1), len(seq2)
    mn, mx = (l1, l2) if l1 <= l2 else (l2, l1)
    if mn * CARD6_RNA_MIN_LEN_RATIO_DEN < mx * CARD6_RNA_MIN_LEN_RATIO_NUM:
        return {
            "len_1": l1, "len_2": l2, "length_ratio": round(mn / mx, 8),
            "skipped_by_len_ratio_lt_070": True, "edge_qualifies": False,
        }
    if seq1 == seq2:
        return {
            "len_1": l1, "len_2": l2, "length_ratio": 1.0,
            "exact_matches": l1, "aln_cols_with_gaps": l1, "identity_with_gaps": 1.0,
            "skipped_by_len_ratio_lt_070": False, "edge_qualifies": True,
        }
    nw = g2v4.rna_global_nw_affine_exact(seq1, seq2)
    em, cols = int(nw["exact_matches"]), int(nw["aln_cols_with_gaps"])
    ident_ok = (em * CARD6_RNA_MIN_IDENT_DEN >= cols * CARD6_RNA_MIN_IDENT_NUM)
    return {
        "len_1": l1, "len_2": l2, "length_ratio": round(mn / mx, 8),
        "exact_matches": em, "aln_cols_with_gaps": cols,
        "identity_with_gaps": round(em / cols, 8),
        "skipped_by_len_ratio_lt_070": False,
        "edge_qualifies": bool(ident_ok),
    }


def build_full_frame_graph_and_round_robin_quota(
    *,
    g2v4: Any,
    pool_entries: Sequence[Dict[str, Any]],
    mmseqs_bundle: Dict[str, Any],
    rfam_by_rna_ek: Dict[str, Dict[str, Any]],
    n_cap: int = CARD6_N_CAP,
    per_cluster_cap: int = CARD6_PER_CLUSTER_CAP,
) -> Dict[str, Any]:
    """Builds the FULL-FRAME `M`-node union graph FIRST (preserving late-arriving bridges!),
    runs deterministic round-robin `k=2` quota up to `N_cap=12`, and permanently locks original
    full-frame cluster labels + exact rational CE/TE weights (Pre-Lock v1.0 §1.3!)."""
    n_pool = len(pool_entries)
    if n_pool == 0:
        return {"n_pool": 0, "G_frame": 0, "enrolled_ids": [], "G_enrolled": 0, "estimand_status": "NO_ESTIMAND"}

    # Validate live protein & RNA sequence-SHA bindings across ALL pool nodes!
    ent_to_uid: Dict[str, str] = mmseqs_bundle["entity_to_unique_prot_id"]
    uid_to_sha: Dict[str, str] = mmseqs_bundle["unique_prot_seq_sha256"]
    uid_dir_hits: Dict[Tuple[str, str], Dict[str, Any]] = mmseqs_bundle["unique_pair_directed_hits"]

    prot_ek_set: Set[str] = set()
    rna_ek_set: Set[str] = set()
    for t in pool_entries:
        cid = t["pdb_id"]
        for e in t["entities"]:
            ek = f"{cid}|E{e['rcsb_entity_id']}"
            sh = e["canonical_seq_sha256"]
            if e["norm_poly_type"] == "proteinChain":
                prot_ek_set.add(ek)
                uid = ent_to_uid.get(ek)
                if uid != ("PSEQ_" + sh[:16]) or uid_to_sha.get(uid) != sh:
                    raise RuntimeError(f"ERR_MMSEQS_LIVE_SHA_MISMATCH_{ek}")
            else:
                rna_ek_set.add(ek)
                rrec = rfam_by_rna_ek.get(ek)
                if rrec is None or rrec.get("query_seq_sha256") != sh or rrec.get("stdout_query_len_verified") != e["seq_len"]:
                    raise RuntimeError(f"ERR_RFAM_LIVE_SHA_OR_LEN_MISMATCH_{ek}")
    if set(ent_to_uid.keys()) != prot_ek_set:
        raise RuntimeError("ERR_MMSEQS_KEYSET_EXTRA_OR_MISSING")
    if set(rfam_by_rna_ek.keys()) != rna_ek_set:
        raise RuntimeError("ERR_RFAM_KEYSET_EXTRA_OR_MISSING")

    ordered = sorted(pool_entries, key=lambda t: (t["release_day_utc"], t["pdb_id"]))
    ids = [t["pdb_id"] for t in ordered]
    by_id = {t["pdb_id"]: t for t in ordered}
    adj: Dict[str, Set[str]] = {cid: set() for cid in ids}
    rna_nw_cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    positive_edges_evidence: List[Dict[str, Any]] = []
    n_pairs_checked = 0

    for i in range(n_pool):
        for j in range(i + 1, n_pool):
            n_pairs_checked += 1
            a_id, b_id = ids[i], ids[j]
            ta, tb = by_id[a_id], by_id[b_id]
            p_a = [e for e in ta["entities"] if e["norm_poly_type"] == "proteinChain"]
            p_b = [e for e in tb["entities"] if e["norm_poly_type"] == "proteinChain"]
            r_a = [e for e in ta["entities"] if e["norm_poly_type"] == "rnaSequence"]
            r_b = [e for e in tb["entities"] if e["norm_poly_type"] == "rnaSequence"]

            prot_edge = False
            prot_hits: List[Dict[str, Any]] = []
            for ea in p_a:
                for eb in p_b:
                    ka, kb = f"{a_id}|E{ea['rcsb_entity_id']}", f"{b_id}|E{eb['rcsb_entity_id']}"
                    ua, ub = ent_to_uid[ka], ent_to_uid[kb]
                    if ua == ub:
                        h_s = uid_dir_hits.get((ua, ua))
                        if h_s is None or not h_s["qualifies"]:
                            raise RuntimeError(f"ERR_MMSEQS_MISSING_SELF_HIT_{ua}")
                        prot_edge = True
                        prot_hits.append({"pair": [ka, kb], "identical_uid": ua, "fident": 1.0, "qcov": 1.0, "tcov": 1.0})
                    else:
                        h_ab, h_ba = uid_dir_hits.get((ua, ub)), uid_dir_hits.get((ub, ua))
                        q_ab = bool(h_ab and h_ab["qualifies"])
                        q_ba = bool(h_ba and h_ba["qualifies"])
                        if q_ab or q_ba:
                            prot_edge = True
                            prot_hits.append({"pair": [ka, kb], "a_to_b": h_ab if q_ab else None, "b_to_a": h_ba if q_ba else None})

            rna_edge = False
            rna_hits: List[Dict[str, Any]] = []
            rfam_edge = False
            rfam_shared: Set[str] = set()
            for ea in r_a:
                for eb in r_b:
                    ka, kb = f"{a_id}|E{ea['rcsb_entity_id']}", f"{b_id}|E{eb['rcsb_entity_id']}"
                    sa, sb = ea["canonical_seq"], eb["canonical_seq"]
                    ck = (ea["canonical_seq_sha256"], eb["canonical_seq_sha256"]) if ea["canonical_seq_sha256"] <= eb["canonical_seq_sha256"] else (eb["canonical_seq_sha256"], ea["canonical_seq_sha256"])
                    if ck not in rna_nw_cache:
                        rna_nw_cache[ck] = card6_rna_nw_edge_exact(g2v4, sa, sb)
                    nw = rna_nw_cache[ck]
                    if nw["edge_qualifies"]:
                        rna_edge = True
                        rna_hits.append({"pair": [ka, kb], **nw})
                    ra, rb = rfam_by_rna_ek[ka], rfam_by_rna_ek[kb]
                    if ra["status"] == "RFAM_HIT_NONEMPTY" and rb["status"] == "RFAM_HIT_NONEMPTY":
                        sh = set(ra["rfam_accessions"]).intersection(set(rb["rfam_accessions"]))
                        if sh:
                            rfam_edge = True
                            rfam_shared.update(sh)

            if prot_edge or rna_edge or rfam_edge:
                adj[a_id].add(b_id); adj[b_id].add(a_id)
                positive_edges_evidence.append({
                    "pair": [a_id, b_id],
                    "protein_edge": prot_edge, "rna_nw_edge": rna_edge, "rfam_family_edge": rfam_edge,
                    "shared_rfam_accessions": sorted(rfam_shared),
                    "protein_hits": prot_hits, "rna_nw_hits": rna_hits,
                })

    # Full-frame connected components sorted by earliest member's (release_day_utc, pdb_id)
    visited: Set[str] = set()
    raw_comps: List[List[str]] = []
    for cid in ids:
        if cid in visited:
            continue
        comp, stack = [], [cid]
        visited.add(cid)
        while stack:
            cur = stack.pop(); comp.append(cur)
            for nb in sorted(adj[cur]):
                if nb not in visited:
                    visited.add(nb); stack.append(nb)
        comp.sort(key=lambda x: (by_id[x]["release_day_utc"], x))
        raw_comps.append(comp)
    raw_comps.sort(key=lambda c: (by_id[c[0]]["release_day_utc"], c[0]))

    full_frame_clusters: List[Dict[str, Any]] = []
    pdb_to_orig_cluster: Dict[str, str] = {}
    for g_idx, comp in enumerate(raw_comps, start=1):
        cl_lbl = f"C{g_idx:02d}"
        for m in comp:
            pdb_to_orig_cluster[m] = cl_lbl
        full_frame_clusters.append({
            "cluster_id": cl_lbl,
            "full_frame_size": len(comp),
            "earliest_day_utc": by_id[comp[0]]["release_day_utc"],
            "members_ordered": comp,
        })

    # Deterministic Round-Robin k=2 quota up to N_cap=12!
    enrolled_records: List[Dict[str, Any]] = []
    for r_idx in range(per_cluster_cap):
        for cl in full_frame_clusters:
            if len(enrolled_records) >= n_cap:
                break
            if r_idx < len(cl["members_ordered"]):
                pid = cl["members_ordered"][r_idx]
                enrolled_records.append({
                    "opaque_target_id": f"T{len(enrolled_records) + 1:02d}",
                    "pdb_id": pid,
                    "release_day_utc": by_id[pid]["release_day_utc"],
                    "enrollment_round": r_idx + 1,
                    "original_full_frame_cluster_id": cl["cluster_id"],
                })

    n_enr = len(enrolled_records)
    enr_by_cl: Dict[str, List[str]] = defaultdict(list)
    for rec in enrolled_records:
        enr_by_cl[rec["original_full_frame_cluster_id"]].append(rec["pdb_id"])
    g_enr = len(enr_by_cl)

    ce_sum = Fraction(0)
    te_sum = Fraction(0)
    for rec in enrolled_records:
        cl_id = rec["original_full_frame_cluster_id"]
        n_g = len(enr_by_cl[cl_id])
        w_ce = Fraction(1, g_enr * n_g)
        w_te = Fraction(1, n_enr)
        ce_sum += w_ce; te_sum += w_te
        rec["n_g_enrolled_in_orig_cluster"] = n_g
        rec["weight_ce_exact"] = str(w_ce)
        rec["weight_ce_fp64"] = float(w_ce)
        rec["weight_te_exact"] = str(w_te)
        rec["weight_te_fp64"] = float(w_te)
    assert ce_sum == Fraction(1) and te_sum == Fraction(1)

    return {
        "n_pool": n_pool,
        "n_pairs_checked": n_pairs_checked,
        "n_positive_edges": len(positive_edges_evidence),
        "G_frame": len(full_frame_clusters),
        "full_frame_clusters": full_frame_clusters,
        "positive_edges_evidence": positive_edges_evidence,
        "n_cap": n_cap,
        "per_cluster_cap": per_cluster_cap,
        "N_enrolled": n_enr,
        "G_enrolled": g_enr,
        "max_cluster_share_enrolled": str(Fraction(max(len(v) for v in enr_by_cl.values()), n_enr)) if n_enr > 0 else None,
        "enrolled_ids": [r["pdb_id"] for r in enrolled_records],
        "enrolled_table": enrolled_records,
        "estimand_status": "ENROLLED_FULL_FRAME_QUOTA_LOCKED_PENDING_GATE2B_MSA",
    }


def build_and_verify_card6_blind_model_view(
    *,
    enrolled_table: Sequence[Dict[str, Any]],
    pool_by_id: Dict[str, Dict[str, Any]],
    all_pool_pdb_ids: Sequence[str],
    all_pool_dates: Sequence[str],
) -> Dict[str, Any]:
    """Builds minimal zero-leak blind model view (`T01..T{N:02d}` ONLY) and scans against ALL `M` pool
    PDB IDs, ALL ISO dates, and forbidden metadata keys!"""
    targets_out: List[Dict[str, Any]] = []
    for rec in enrolled_table:
        tid = rec["opaque_target_id"]
        src = pool_by_id[rec["pdb_id"]]
        mv_ents = [
            {
                "local_entity_idx": int(e["local_entity_idx"]),
                "norm_poly_type": e["norm_poly_type"],
                "ba1_copies": int(e["ba1_copies"]),
                "seq_len": int(e["seq_len"]),
                "canonical_seq": e["canonical_seq"],
            }
            for e in src["entities"]
        ]
        targets_out.append({
            "opaque_target_id": tid,
            "ba1_total_instances": int(src["ba1_total_instances"]),
            "total_ba1_len": int(src["total_ba1_len"]),
            "max_rna_len": int(src["max_rna_len"]),
            "entities": mv_ents,
        })

    mv = {
        "schema": "phase5_card6_gate2_blind_model_view_v1",
        "track_name": "track2_ledger68_desc",
        "contains_source_pdb_ids_or_dates_or_clusters": False,
        "n_targets": len(targets_out),
        "targets": targets_out,
    }

    # Strict leak scan over ENTIRE model view against ALL M pool PDB IDs & dates!
    forb_ids = {p.upper() for p in all_pool_pdb_ids}
    forb_dates = {d for d in all_pool_dates if d}
    forb_keys = {"pdb_id", "rcsb_id", "entry_id", "initial_release_utc", "release_day_utc", "revision_binding",
                 "rcsb_entity_id", "composition_sig_sha256", "canonical_seq_sha256", "cluster_id", "original_full_frame_cluster_id"}

    def _scan(node: Any, kname: str = "") -> None:
        if type(node) is dict:
            for k, v in node.items():
                if k.lower() in forb_keys:
                    raise RuntimeError(f"ERR_BLIND_MV_FORBIDDEN_KEY_{k}")
                _scan(v, k)
        elif type(node) is list:
            for el in node:
                _scan(el, kname)
        elif type(node) is str and kname != "canonical_seq":
            up = node.upper()
            for pid in forb_ids:
                if pid in up:
                    raise RuntimeError(f"ERR_BLIND_MV_PDB_ID_LEAK_{pid}")
            if _RE_ISO_DATE.search(node) is not None or any(dt in node for dt in forb_dates):
                raise RuntimeError("ERR_BLIND_MV_DATE_LEAK")

    _scan(mv)
    return mv


# =============================================================================
# 3. OFFLINE MOCK SELF-TEST (REAL PINNED MMSEQS + EXACT RNA NW + STRICT CMSCAN PARSER)
# =============================================================================
def run_card6_gate2_step2a_mock_self_test(g2v4: Any) -> Dict[str, Any]:
    """Tests multi-batch blind fetch, Card #6 0.50 prot cov (real mmseqs!), Card #6 0.70/0.70 RNA NW,
    strict Rfam E<=1e-5 parser, full-frame A—B—C late-bridge preservation, round-robin k=2 quota,
    and zero-leak blind model view — 100% OFFLINE with ZERO real Card #6 data!"""
    P_TAG = "polypeptide(L)"
    R_TAG = "polyribonucleotide"
    import random
    aa20 = "ACDEFGHIKLMNPQRSTVWY"
    def _rand_prot(seed: int, L: int) -> str:
        rng = random.Random(seed)
        return "".join(rng.choice(aa20) for _ in range(L))

    p_base = _rand_prot(101, 120)
    # p_dom shares exact 72-AA core with p_base + distinct 48-AA tail -> 60% bidir cov (PASSES Card #6 >=50%, fails Card #5 80%!)
    p_dom = p_base[:72] + _rand_prot(102, 48)
    p_iso1 = _rand_prot(201, 120)
    p_iso2 = _rand_prot(202, 120)
    p_iso3 = _rand_prot(203, 120)

    # RNA sequences: r_a (40 nt) & r_b (40 nt, 75% identical -> PASSES Card #6 >=70%!), distinct others
    r_a = "GCGAUUCGGACCUUAGCUAGGCUAAUCGGAUCCGAUUGCA"
    r_b = "GCGAUUCGGACCUUAGCUAGGCUAAUCGGAUUUUUUUUUU"  # 30/40 = 75% identical to r_a!
    r_c = "AACCGGUUAACCGGUUAACCGGUUAACCGGUUAACCGGUU"
    r_d = "UUUUAAAACCCCGGGGUUUUAAAACCCCGGGGUUUUAAAACCCCGGGGUUUUAAAACCCC"
    r_e = "CACACACACACACACACACACACACACACACACACACACA"
    r_f = "UGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUGUG"

    p_iso4 = _rand_prot(204, 120)
    p_iso5 = _rand_prot(205, 120)

    def mk_ent(pid: str, day: str, ents_spec: List[Tuple[str, str, str, int]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        pes = []
        cvec: Dict[str, int] = {}
        c_p = c_r = 0
        mv_like = []
        for idx, (eid, pt, seq, copies) in enumerate(ents_spec):
            npt = "proteinChain" if pt == P_TAG else "rnaSequence"
            cvec[eid] = copies
            if npt == "proteinChain":
                c_p += copies
            else:
                c_r += copies
            pes.append({
                "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": [chr(ord("A") + idx)]},
                "entity_poly": {"type": pt, "pdbx_seq_one_letter_code": seq, "pdbx_seq_one_letter_code_can": seq},
            })
            mv_like.append({"norm_poly_type": npt, "ba1_copies": copies, "canonical_seq": seq})
        csig, tlen = g2v4.compute_complex_comp_sig_and_len(mv_like)
        max_r = max(len(s) for _, pt, s, c in ents_spec if pt == R_TAG and c > 0)
        rel = f"{day}T00:00:00Z"
        gql_ent = {
            "rcsb_id": pid,
            "rcsb_entry_container_identifiers": {"entry_id": pid, "assembly_ids": ["1"], "polymer_entity_ids": [e[0] for e in ents_spec]},
            "pdbx_database_status": {"status_code": "REL"},
            "rcsb_accession_info": {"initial_release_date": rel, "revision_date": rel, "major_revision": 1, "minor_revision": 0},
            "assemblies": [{
                "rcsb_assembly_container_identifiers": {"assembly_id": "1"},
                "rcsb_assembly_info": {
                    "polymer_entity_count": len(ents_spec), "polymer_entity_instance_count": c_p + c_r,
                    "polymer_entity_instance_count_protein": c_p, "polymer_entity_instance_count_RNA": c_r,
                    "polymer_entity_instance_count_DNA": 0, "polymer_entity_instance_count_nucleic_acid_hybrid": 0,
                },
            }],
            "polymer_entities": pes,
        }
        anc = {
            "pdb_id": pid, "initial_release_utc": rel, "release_day_utc": day,
            "revision_binding": ["REL", rel, rel, 1, 0],
            "ba1_proof_mode": "PROVEN_PATH_P2_PURE_COUNT_UNIQUE",
            "ba1_proof_digest_sha256": "0" * 64,
            "ba1_copy_vector": cvec,
            "n_prot_entities_pos": sum(1 for _, pt, _, c in ents_spec if pt == P_TAG and c > 0),
            "n_rna_entities_pos": sum(1 for _, pt, _, c in ents_spec if pt == R_TAG and c > 0),
            "total_ba1_chains": c_p + c_r,
            "perm_budget": 1, "total_ba1_len": tlen, "max_rna_len": max_r,
            "composition_sig_sha256": csig,
            "prior_contact_primary_tier": "T2_MACHINE_PROCESSED_PUBLIC_CONTENT_CARD5_GATE1",
        }
        return gql_ent, anc

    specs = [
        ("9AA1", "2025-12-01", [("1", P_TAG, p_base, 1), ("2", R_TAG, r_e, 1)]),
        ("9AA3", "2025-12-02", [("1", P_TAG, p_iso1, 1), ("2", R_TAG, r_a, 1)]),
        ("9BB1", "2025-12-03", [("1", P_TAG, p_iso2, 1), ("2", P_TAG, p_iso3, 1), ("3", R_TAG, r_d, 1)]),
        ("9CC1", "2025-12-04", [("1", P_TAG, p_iso4, 1), ("2", R_TAG, r_c, 1)]),
        ("9BB2", "2025-12-05", [("1", P_TAG, p_iso5, 1), ("2", R_TAG, r_f, 1), ("3", R_TAG, "ACGUACGUACGU", 1)]),
        ("9AA2", "2025-12-20", [("1", P_TAG, p_dom,  1), ("2", R_TAG, r_b, 1)]),  # LATE BRIDGE between 9AA1 & 9AA3!
    ]
    gql_by_id: Dict[str, Dict[str, Any]] = {}
    anc_by_id: Dict[str, Dict[str, Any]] = {}
    pool_ids: List[str] = []
    for pid, day, es in specs:
        ge, an = mk_ent(pid, day, es)
        gql_by_id[pid] = ge; anc_by_id[pid] = an; pool_ids.append(pid)

    # Multi-batch fake transport (batch_size=3 -> 2 GraphQL batches)
    class _FakeResp:
        def __init__(self, b: bytes) -> None:
            self.status = 200; self._bio = io.BytesIO(b)
            self._h = {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(b))}
        def getheader(self, k: str, d: Any = None) -> Any:
            return self._h.get(k, d)
        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)
        def close(self) -> None:
            pass

    class _FakeConn:
        def __init__(self, host: str, port: int, timeout: float = 30.0, context: Any = None) -> None:
            assert host == "127.0.0.1" and port == 7890
            self._b = b""
        def set_tunnel(self, h: str, p: int, headers: Any = None) -> None:
            pass
        def request(self, m: str, p: str, body: bytes = b"", headers: Any = None) -> None:
            req = json.loads(body.decode("utf-8"))
            ids = req["variables"]["ids"]
            self._b = json.dumps({"data": {"entries": [gql_by_id[x] for x in ids]}}, separators=(",", ":")).encode("utf-8")
        def getresponse(self) -> _FakeResp:
            return _FakeResp(self._b)
        def close(self) -> None:
            pass

    env_ok = {"HTTP_PROXY": g2v4.LOCKED_PROXY_URL, "HTTPS_PROXY": g2v4.LOCKED_PROXY_URL, "http_proxy": g2v4.LOCKED_PROXY_URL, "https_proxy": g2v4.LOCKED_PROXY_URL, "NO_PROXY": "localhost,127.0.0.1,::1", "no_proxy": "localhost,127.0.0.1,::1"}
    pool_entries, bl = fetch_and_reconcile_pool_sequences(
        g2v4=g2v4, conn_factory=_FakeConn, env=env_ok,
        pool_ids=pool_ids, anchors_by_id=anc_by_id, batch_size=3,
        wall_utc_fn=lambda: "2026-12-30T00:00:00Z", arm_os_hard_watchdog=False,
    )
    assert len(pool_entries) == 6 and len(bl) == 2

    # Run REAL pinned MMseqs2 binary (`d6d1bf1b`) on the 7 mock protein entities!
    prot_ek = {f"{t['pdb_id']}|E{e['rcsb_entity_id']}": e["canonical_seq"] for t in pool_entries for e in t["entities"] if e["norm_poly_type"] == "proteinChain"}
    mm_b = run_card6_mmseqs2_prot_edges(prot_ek)

    # Synthetic strict cmscan output testing E<=1e-5 inclusion (RF00005 on 9BB1|E3 & 9BB2|E2 at 1e-6) AND E=2e-5 exclusion (RF00001 on 9CC1|E2)!
    rna_ek = {f"{t['pdb_id']}|E{e['rcsb_entity_id']}": e["canonical_seq"] for t in pool_entries for e in t["entities"] if e["norm_poly_type"] == "rnaSequence"}
    rna_lens = {k: len(v) for k, v in rna_ek.items()}
    rna_shas = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in rna_ek.items()}
    mock_stdout = "\n".join([f"Query: {k}  [L={rna_lens[k]}]" for k in sorted(rna_lens.keys())] + ["[ok]"]) + "\n"
    mock_tbl = (
        f"tRNA RF00005 9BB1|E3 - cm 1 60 1 60 + no 1 0.5 0.0 55.0 1.0e-6 ! mock\n"
        f"tRNA RF00005 9BB2|E2 - cm 1 40 1 40 + no 1 0.5 0.0 52.0 2.0e-6 ! mock\n"
        f"5S   RF00001 9CC1|E2 - cm 1 40 1 40 + no 1 0.5 0.0 18.0 2.0e-5 ? mock\n"  # E > 1e-5 MUST BE EXCLUDED!
        f"# [ok]\n"
    )
    rfam_parsed = parse_card6_cmscan_rfam_e1e5_strict(mock_tbl, mock_stdout, rna_lens, cmscan_exit_code=0, query_seq_sha256_by_id=rna_shas)
    assert rfam_parsed["9BB1|E3"]["rfam_accessions"] == ["RF00005"]
    assert rfam_parsed["9BB2|E2"]["rfam_accessions"] == ["RF00005"]
    assert rfam_parsed["9CC1|E2"]["rfam_accessions"] == []  # 2e-5 cleanly excluded!

    # Test 4 negative controls on strict cmscan parser (missing query, wrong len, data after # [ok], bad exit code)
    cm_errs = 0
    for fn in [
        lambda: parse_card6_cmscan_rfam_e1e5_strict(mock_tbl, "[ok]\n", rna_lens, cmscan_exit_code=0, query_seq_sha256_by_id=rna_shas),
        lambda: parse_card6_cmscan_rfam_e1e5_strict(mock_tbl + "tRNA RF00005 9CC1|E2 - cm 1 40 1 40 + no 1 0.5 0.0 55.0 1e-7 ! late\n", mock_stdout, rna_lens, cmscan_exit_code=0, query_seq_sha256_by_id=rna_shas),
        lambda: parse_card6_cmscan_rfam_e1e5_strict(mock_tbl, mock_stdout, rna_lens, cmscan_exit_code=1, query_seq_sha256_by_id=rna_shas),
        lambda: parse_card6_cmscan_rfam_e1e5_strict(mock_tbl, mock_stdout, {**rna_lens, "9CC1|E2": 99}, cmscan_exit_code=0, query_seq_sha256_by_id=rna_shas),
    ]:
        try:
            fn()
        except RuntimeError:
            cm_errs += 1
    assert cm_errs == 4

    # Build full-frame 6-node graph + round-robin k=2 quota with N_cap=4!
    # Expected full-frame clusters:
    #   C01 = [9AA1 (12-01), 9AA3 (12-02), 9AA2 (12-20)] (late bridge 9AA2 links 9AA1 via 60% prot cov + 9AA3 via 75% RNA NW!)
    #   C02 = [9BB1 (12-03), 9BB2 (12-05)] (Rfam RF00005 E<=1e-5!)
    #   C03 = [9CC1 (12-04)] (singleton!)
    # Round 1 -> 9AA1 (C01), 9BB1 (C02), 9CC1 (C03); Round 2 (N_cap=4) -> 9AA3 (C01)!
    # Enrolled original cluster labels preserved: 9AA1 & 9AA3 BOTH stay C01 even though bridge 9AA2 was NOT enrolled!!
    gr = build_full_frame_graph_and_round_robin_quota(
        g2v4=g2v4, pool_entries=pool_entries, mmseqs_bundle=mm_b, rfam_by_rna_ek=rfam_parsed,
        n_cap=4, per_cluster_cap=2,
    )
    assert gr["G_frame"] == 3
    assert [c["members_ordered"] for c in gr["full_frame_clusters"]] == [["9AA1", "9AA3", "9AA2"], ["9BB1", "9BB2"], ["9CC1"]]
    assert gr["enrolled_ids"] == ["9AA1", "9BB1", "9CC1", "9AA3"]
    enr_by_pid = {r["pdb_id"]: r for r in gr["enrolled_table"]}
    assert enr_by_pid["9AA1"]["original_full_frame_cluster_id"] == "C01" and enr_by_pid["9AA3"]["original_full_frame_cluster_id"] == "C01"
    assert enr_by_pid["9AA1"]["weight_ce_exact"] == "1/6" and enr_by_pid["9BB1"]["weight_ce_exact"] == "1/3" and enr_by_pid["9CC1"]["weight_ce_exact"] == "1/3"

    # Build & verify zero-leak blind model view
    pool_by_id = {t["pdb_id"]: t for t in pool_entries}
    mv = build_and_verify_card6_blind_model_view(
        enrolled_table=gr["enrolled_table"], pool_by_id=pool_by_id,
        all_pool_pdb_ids=pool_ids, all_pool_dates=[t["release_day_utc"] for t in pool_entries],
    )
    assert mv["n_targets"] == 4 and [t["opaque_target_id"] for t in mv["targets"]] == ["T01", "T02", "T03", "T04"]

    return {
        "schema": "phase5_card6_gate2_step2a_offline_mock_audit_v1",
        "evaluation_state": "NOT_YET_EXECUTED",
        "real_card6_data_touched": False,
        "mmseqs_bin_sha256": PINNED_MMSEQS_SHA256,
        "cmscan_bin_sha256": PINNED_CMSCAN_SHA256,
        "mock_pool_count": len(pool_entries),
        "mock_batches_fetched": len(bl),
        "mock_G_frame": gr["G_frame"],
        "mock_full_frame_clusters": [c["members_ordered"] for c in gr["full_frame_clusters"]],
        "mock_late_bridge_9AA2_preserved_C01_without_enrolling_bridge": (
            "9AA2" not in gr["enrolled_ids"] and enr_by_pid["9AA1"]["original_full_frame_cluster_id"] == enr_by_pid["9AA3"]["original_full_frame_cluster_id"] == "C01"
        ),
        "mock_enrolled_ids_round_robin": gr["enrolled_ids"],
        "mock_enrolled_weights_ce": {r["opaque_target_id"]: r["weight_ce_exact"] for r in gr["enrolled_table"]},
        "cmscan_negative_controls_caught": cm_errs,
        "blind_model_view_zero_leak_verified": True,
        "ALL_CARD6_GATE2_STEP2A_MOCK_PASS": True,
    }


def run_live_card6_gate2_step2a(
    *,
    g2v4: Any,
    expected_script_sha256: str,
    gate1_json: Path,
    out_dir: Path,
) -> Dict[str, Any]:
    actual_self_sha = _sha256_file(Path(__file__).resolve())
    if actual_self_sha != expected_script_sha256.lower():
        raise RuntimeError("ERR_SCRIPT_SELF_SHA_MISMATCH")
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    g1 = load_card6_gate1_pool_anchors(gate1_json, PINNED_C6_GATE1_LIVE_SHA256)
    pool_entries, batch_logs = fetch_and_reconcile_pool_sequences(
        g2v4=g2v4, conn_factory=http.client.HTTPSConnection, env=dict(os.environ),
        pool_ids=g1["pool_ids"], anchors_by_id=g1["anchors_by_id"],
        batch_size=CARD6_GQL_BATCH_SIZE, total_budget_s=180.0, arm_os_hard_watchdog=True,
    )
    prot_ek = {f"{t['pdb_id']}|E{e['rcsb_entity_id']}": e["canonical_seq"] for t in pool_entries for e in t["entities"] if e["norm_poly_type"] == "proteinChain"}
    rna_ek = {f"{t['pdb_id']}|E{e['rcsb_entity_id']}": e["canonical_seq"] for t in pool_entries for e in t["entities"] if e["norm_poly_type"] == "rnaSequence"}

    mm_bundle = run_card6_mmseqs2_prot_edges(prot_ek)
    rfam_by_ek, rfam_meta = run_card6_cmscan_dedup_rfam14_9(rna_ek)
    graph_quota = build_full_frame_graph_and_round_robin_quota(
        g2v4=g2v4, pool_entries=pool_entries, mmseqs_bundle=mm_bundle, rfam_by_rna_ek=rfam_by_ek,
        n_cap=CARD6_N_CAP, per_cluster_cap=CARD6_PER_CLUSTER_CAP,
    )

    pool_by_id = {t["pdb_id"]: t for t in pool_entries}
    blind_mv = build_and_verify_card6_blind_model_view(
        enrolled_table=graph_quota["enrolled_table"], pool_by_id=pool_by_id,
        all_pool_pdb_ids=g1["pool_ids"], all_pool_dates=[t["release_day_utc"] for t in pool_entries],
    )
    mv_path = out_dir / "card6_gate2_blind_model_view_v1_nobody.json"
    mv_sha = _write_json_atomic_verified(mv_path, blind_mv)

    # Strip raw sequences from reconciliation ledger (only keep digests & metadata!)
    recon_pool_summary = []
    for t in pool_entries:
        recon_pool_summary.append({
            "pdb_id": t["pdb_id"], "release_day_utc": t["release_day_utc"],
            "revision_binding": t["revision_binding"],
            "ba1_total_instances": t["ba1_total_instances"], "total_ba1_len": t["total_ba1_len"],
            "max_rna_len": t["max_rna_len"], "perm_budget": t["perm_budget"],
            "composition_sig_sha256": t["composition_sig_sha256"],
            "prior_contact_primary_tier": t["prior_contact_primary_tier"],
            "entity_digest_map": [
                {k: e[k] for k in ("local_entity_idx", "rcsb_entity_id", "norm_poly_type", "ba1_copies", "seq_len", "canonical_seq_sha256")}
                for e in t["entities"]
            ],
        })

    recon_obj = {
        "schema": "phase5_card6_gate2_reconciliation_and_cluster_graph_v1",
        "evaluation_state": "NOT_YET_EXECUTED",
        "overall_pass": True,
        "script_sha256": actual_self_sha,
        "anchors": {
            "card6_gate1_v2_sha256": PINNED_C6_GATE1_LIVE_SHA256,
            "card5_g2v4_module_sha256": PINNED_C5_G2V4_SHA256,
            "mmseqs_bin_sha256": PINNED_MMSEQS_SHA256,
            "cmscan_bin_sha256": PINNED_CMSCAN_SHA256,
            "rfam_ledger_sha256": PINNED_RFAM_LEDGER_SHA256,
            "blind_model_view_disk_sha256": mv_sha,
        },
        "thresholds": {
            "prot_mmseqs_min_fident": CARD6_PROT_MIN_FIDENT,
            "prot_mmseqs_min_bidir_cov": "1/2 (0.50 exact)",
            "prot_mmseqs_max_evalue": CARD6_PROT_MAX_EVALUE,
            "rna_nw_min_ident": "7/10 (0.70 exact)",
            "rna_nw_min_len_ratio": "7/10 (0.70 exact)",
            "rfam14_9_cmscan_max_evalue": CARD6_RFAM_MAX_EVALUE,
            "n_cap": CARD6_N_CAP,
            "per_cluster_cap": CARD6_PER_CLUSTER_CAP,
        },
        "fetch_batch_logs": batch_logs,
        "mmseqs_summary": {
            "n_entity_keys": mm_bundle["n_entity_keys"],
            "n_unique_proteins": mm_bundle["n_unique_proteins"],
        },
        "rfam_cmscan_summary": rfam_meta,
        "full_frame_cluster_and_quota": graph_quota,
        "reconciled_pool_digests": recon_pool_summary,
    }
    rec_path = out_dir / "card6_gate2_reconciliation_and_cluster_graph_v1_nobody.json"
    rec_sha = _write_json_atomic_verified(rec_path, recon_obj)
    return {
        "CARD6_GATE2_STEP2A_LIVE_OK": True,
        "N_pool": graph_quota["n_pool"],
        "G_frame": graph_quota["G_frame"],
        "N_enrolled": graph_quota["N_enrolled"],
        "G_enrolled": graph_quota["G_enrolled"],
        "enrolled_ids": graph_quota["enrolled_ids"],
        "blind_model_view_sha256": mv_sha,
        "reconciliation_sha256": rec_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock_self_test", action="store_true")
    ap.add_argument("--run_gate2_step2a_real", action="store_true")
    ap.add_argument("--confirm_gate2_clash_only", action="store_true")
    ap.add_argument("--expected_script_sha256", type=str, default=None)
    ap.add_argument("--gate1_json", type=str, default=str(PINNED_C6_GATE1_LIVE_PATH))
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()

    g2v4 = _load_verified_c5_g2v4()
    if bool(args.mock_self_test) == bool(args.run_gate2_step2a_real):
        raise RuntimeError("ERR_EXACTLY_ONE_MODE_REQUIRED")

    out_dir = Path(args.out_dir)
    if args.mock_self_test:
        g2v4._block_network_for_offline_mode()
        out_dir.mkdir(parents=True, exist_ok=True)
        res = run_card6_gate2_step2a_mock_self_test(g2v4)
        out_p = out_dir / "card6_gate2_step2a_offline_mock_v1_nobody.json"
        sha = _write_json_atomic_verified(out_p, res)
        print(json.dumps({"ALL_CARD6_GATE2_STEP2A_MOCK_PASS": True, "out_path": str(out_p), "sha256": sha}, indent=2))
        return

    if not (args.confirm_gate2_clash_only and args.expected_script_sha256):
        raise RuntimeError("ERR_LIVE_CONFIRMATION_FLAGS_REQUIRED")
    res = run_live_card6_gate2_step2a(
        g2v4=g2v4,
        expected_script_sha256=args.expected_script_sha256,
        gate1_json=Path(args.gate1_json),
        out_dir=out_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
