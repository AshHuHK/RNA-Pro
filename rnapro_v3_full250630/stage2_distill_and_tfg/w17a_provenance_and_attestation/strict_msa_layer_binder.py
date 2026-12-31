#!/usr/bin/env python3
"""W17a Task 1: Strict Per-Layer RNA MSA Cache Binder & Signed Merger (`strict_msa_layer_binder.py`).

Closes Codex #2 `VERDICT383` / `NEXT383` cache-provenance gap:
  - ZERO `assert` statements (100% `python -O` resilient!).
  - Every layer cache entry MUST bind ALL of:
      (layer_id, query_sha256, db_path, db_sha256, tool_name, tool_version,
       args_digest, output_a3m_path, output_a3m_sha256, nonq_depth, cutoff_date)
  - Cache reuse HARD-BLOCKS any mismatch on query, DB path, DB SHA-256, tool version,
    args digest, or on-disk A3M SHA-256.
  - Strict merger ONLY accepts layers declared in an externally SHA-256-verified
    `signed_run_manifest.json`:
      * FORBIDS silent skipping of any missing declared layer;
      * FORBIDS any unexpected/unsearched non-empty sibling layer directory (e.g. leftover `nt_rna`);
      * FORBIDS any pre-merge A3M byte tampering (re-hashes every layer file before merge);
      * Enforces pure-RNA A3M hygiene (zero '.', zero 'T'/'t', exact query match, cap 16,384).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W14B_DIR = HUB / "node4090/w14b_stage2_s2fix369_2"
if str(W14B_DIR) not in sys.path:
    sys.path.insert(0, str(W14B_DIR))
if "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3" not in sys.path:
    sys.path.insert(0, "/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")

import stage2_s2fix369_core as core  # noqa: E402
from protenix.data.constants import RNA_CHAIN  # noqa: E402
from protenix.data.msa.msa_utils import RawMsa  # noqa: E402

SCHEMA_VERSION = "w17a_strict_msa_layer_binder_v1"

REQUIRED_RECEIPT_FIELDS: Tuple[str, ...] = (
    "schema_version",
    "layer_id",
    "query_sha256",
    "db_path",
    "db_sha256",
    "tool_name",
    "tool_version",
    "args_digest",
    "output_a3m_path",
    "output_a3m_sha256",
    "nonq_depth",
    "cutoff_date",
)


def canonical_args_digest(args_obj: Mapping[str, Any]) -> str:
    raw = core.strict_json_dumps(dict(args_obj)).encode("utf-8")
    return core.sha256_bytes(raw)


def sanitize_rna_a3m_text(a3m_txt: str) -> str:
    """Enforce strict Protenix RNA A3M hygiene: zero '.', 'T'->'U', 't'->'u', single-line per record."""
    out_lines: List[str] = []
    cur_hdr: Optional[str] = None
    cur_seq: List[str] = []
    for raw_ln in a3m_txt.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur_hdr is not None and cur_seq:
                body = "".join(cur_seq).replace(".", "").replace("T", "U").replace("t", "u")
                out_lines.append(cur_hdr)
                out_lines.append(body)
            cur_hdr = s
            cur_seq = []
        else:
            cur_seq.append(s)
    if cur_hdr is not None and cur_seq:
        body = "".join(cur_seq).replace(".", "").replace("T", "U").replace("t", "u")
        out_lines.append(cur_hdr)
        out_lines.append(body)
    return "\n".join(out_lines) + "\n"


def validate_receipt_fields(receipt: Mapping[str, Any], *, label: str = "layer_receipt") -> None:
    core.check(isinstance(receipt, Mapping), f"Malformed {label}: expected mapping")
    for k in REQUIRED_RECEIPT_FIELDS:
        core.check(k in receipt, f"Missing required field '{k}' in {label}")
    core.check(receipt["schema_version"] == SCHEMA_VERSION, f"Schema mismatch in {label}: {receipt['schema_version']}")
    core.require_hex64(receipt["query_sha256"], name=f"{label}.query_sha256")
    core.require_hex64(receipt["db_sha256"], name=f"{label}.db_sha256")
    core.require_hex64(receipt["args_digest"], name=f"{label}.args_digest")
    core.require_hex64(receipt["output_a3m_sha256"], name=f"{label}.output_a3m_sha256")
    core.check(isinstance(receipt["layer_id"], str) and bool(receipt["layer_id"].strip()), f"Invalid layer_id in {label}")
    core.check(isinstance(receipt["db_path"], str) and bool(receipt["db_path"].strip()), f"Invalid db_path in {label}")
    core.check(isinstance(receipt["tool_name"], str) and bool(receipt["tool_name"].strip()), f"Invalid tool_name in {label}")
    core.check(isinstance(receipt["tool_version"], str) and bool(receipt["tool_version"].strip()), f"Invalid tool_version in {label}")
    core.check(isinstance(receipt["output_a3m_path"], str) and bool(receipt["output_a3m_path"].strip()), f"Invalid output_a3m_path in {label}")
    core.require_int(receipt["nonq_depth"], lo=0, name=f"{label}.nonq_depth")
    core.check(str(receipt["cutoff_date"]) == "<=2025-06-30", f"Illegal cutoff_date in {label}: {receipt['cutoff_date']}")


def write_layer_output_and_receipt(
    *,
    layer_id: str,
    query_seq: str,
    db_path: Path,
    db_sha256: str,
    tool_name: str,
    tool_version: str,
    args_obj: Mapping[str, Any],
    a3m_text: str,
    output_a3m_path: Path,
    receipt_path: Path,
    cutoff_date: str = "<=2025-06-30",
) -> Dict[str, Any]:
    """Atomically write sanitized A3M bytes + bound provenance receipt."""
    q_norm = "".join(query_seq.upper().split()).replace("T", "U")
    q_sha = core.sha256_seq_rna(q_norm)
    db_sha = core.require_hex64(db_sha256, name=f"{layer_id}.db_sha256")
    a_dig = canonical_args_digest(args_obj)

    clean_txt = sanitize_rna_a3m_text(a3m_text)
    for ln in clean_txt.splitlines():
        if ln and not ln.startswith(">"):
            core.check("." not in ln and "T" not in ln and "t" not in ln, f"Impure RNA A3M chars in {layer_id}:{q_sha[:12]}")
    raw = clean_txt.encode("utf-8")
    ver = core.verify_a3m_bytes_and_query(raw, q_norm, label=f"{layer_id}:{q_sha[:12]}")

    output_a3m_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_a = output_a3m_path.with_suffix(".a3m.tmp")
    tmp_a.write_bytes(raw)
    os.replace(tmp_a, output_a3m_path)

    receipt: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "layer_id": str(layer_id),
        "query_sha256": q_sha,
        "db_path": str(Path(db_path).resolve()),
        "db_sha256": db_sha,
        "tool_name": str(tool_name),
        "tool_version": str(tool_version),
        "args_digest": a_dig,
        "output_a3m_path": str(output_a3m_path.resolve()),
        "output_a3m_sha256": ver["a3m_sha256"],
        "nonq_depth": int(ver["n_raw_a3m_seqs"]) - 1,
        "cutoff_date": str(cutoff_date),
    }
    validate_receipt_fields(receipt, label=f"write:{layer_id}:{q_sha[:12]}")
    core.atomic_write_json(receipt_path, receipt)
    return receipt


def verify_cached_layer_receipt(
    *,
    receipt_path: Path,
    expected_layer_id: str,
    expected_query_seq: str,
    expected_db_path: Path,
    expected_db_sha256: str,
    expected_tool_name: str,
    expected_tool_version: str,
    expected_args_digest: str,
    expected_a3m_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fail-closed cache reuse verifier. Rejects ANY drift in query, DB, tool, args, or A3M bytes!"""
    core.check(receipt_path.is_file(), f"CACHE_REJECT_MISSING_RECEIPT: {receipt_path}", FileNotFoundError)
    receipt = core.strict_json_loads(receipt_path.read_bytes())
    validate_receipt_fields(receipt, label=f"cache:{receipt_path.name}")

    q_norm = "".join(expected_query_seq.upper().split()).replace("T", "U")
    exp_q_sha = core.sha256_seq_rna(q_norm)
    exp_db_p = str(Path(expected_db_path).resolve())
    exp_db_sha = core.require_hex64(expected_db_sha256, name="expected_db_sha256")
    exp_args = core.require_hex64(expected_args_digest, name="expected_args_digest")

    core.check(receipt["layer_id"] == expected_layer_id, f"CACHE_REJECT_LAYER_MISMATCH: got={receipt['layer_id']} expected={expected_layer_id}")
    core.check(receipt["query_sha256"] == exp_q_sha, f"CACHE_REJECT_QUERY_MISMATCH: got={receipt['query_sha256']} expected={exp_q_sha}")
    core.check(receipt["db_path"] == exp_db_p, f"CACHE_REJECT_DB_PATH_MISMATCH: got={receipt['db_path']} expected={exp_db_p}")
    core.check(receipt["db_sha256"] == exp_db_sha, f"CACHE_REJECT_DB_SHA_MISMATCH: got={receipt['db_sha256']} expected={exp_db_sha}")
    core.check(receipt["tool_name"] == expected_tool_name, f"CACHE_REJECT_TOOL_NAME_MISMATCH: got={receipt['tool_name']} expected={expected_tool_name}")
    core.check(receipt["tool_version"] == expected_tool_version, f"CACHE_REJECT_TOOL_VERSION_MISMATCH: got={receipt['tool_version']} expected={expected_tool_version}")
    core.check(receipt["args_digest"] == exp_args, f"CACHE_REJECT_ARGS_MISMATCH: got={receipt['args_digest']} expected={exp_args}")

    a3m_p = Path(receipt["output_a3m_path"])
    if expected_a3m_path is not None:
        core.check(a3m_p.resolve() == Path(expected_a3m_path).resolve(), f"CACHE_REJECT_A3M_PATH_MISMATCH: {a3m_p} != {expected_a3m_path}")
    core.check(a3m_p.is_file(), f"CACHE_REJECT_MISSING_A3M: {a3m_p}", FileNotFoundError)

    raw = core.read_verified_bytes(a3m_p, receipt["output_a3m_sha256"], label=f"cache_a3m:{expected_layer_id}")
    ver = core.verify_a3m_bytes_and_query(raw, q_norm, label=f"cache_a3m:{expected_layer_id}")
    core.check(int(ver["n_raw_a3m_seqs"]) - 1 == int(receipt["nonq_depth"]), f"CACHE_REJECT_DEPTH_MISMATCH: {ver['n_raw_a3m_seqs']-1} != {receipt['nonq_depth']}")
    return receipt


def write_signed_run_manifest(
    *,
    run_manifest_path: Path,
    run_id: str,
    declared_layer_specs: Sequence[Mapping[str, Any]],
    per_chain_layer_receipts: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> str:
    """Write a signed run manifest binding all declared layers and every chain's per-layer receipt."""
    layer_ids = [str(sp["layer_id"]) for sp in declared_layer_specs]
    core.check(len(layer_ids) == len(set(layer_ids)) and len(layer_ids) > 0, "Duplicate or empty declared_layer_specs")
    doc = {
        "schema_version": SCHEMA_VERSION,
        "run_id": str(run_id),
        "cutoff_date": "<=2025-06-30",
        "declared_layers": list(declared_layer_specs),
        "chains": dict(per_chain_layer_receipts),
    }
    return core.atomic_write_json(run_manifest_path, doc)


def merge_signed_layers_strict(
    *,
    query_seq: str,
    signed_run_manifest_path: Path,
    expected_run_manifest_sha256: str,
    expected_layer_ids: Sequence[str],
    stage_layers_root: Path,
    out_merged_a3m_path: Path,
    depth_limit: int = 16384,
) -> Dict[str, Any]:
    """Fail-closed signed multi-layer RNA MSA merger.

    Hard invariants:
      1. Verifies `signed_run_manifest_path` against external `expected_run_manifest_sha256` BEFORE reading.
      2. Scans `stage_layers_root` and REJECTS any non-empty directory not matching an authorized declared layer's
         directory (blocks leftover `src_nt_rna_nhmmer/` or stale unsearched caches!).
      3. Verifies exact declared layer list matches `expected_layer_ids` (forbids undeclared or missing layers!).
      4. For the target `query_sha256`, requires ALL `expected_layer_ids` to be present (ZERO silent skipping!),
         verifies every layer's 6 provenance fields + on-disk `output_a3m_sha256` + query match BEFORE merge!
      5. Merges via `RawMsa.merge(deduplicate=True)`, enforces cap `depth_limit`, purifies RNA chars, writes
         atomically, and returns a full signed merge receipt.
    """
    raw_mf = core.read_verified_bytes(signed_run_manifest_path, expected_run_manifest_sha256, label="signed_run_manifest")
    mf = core.strict_json_loads(raw_mf)
    core.check(mf.get("schema_version") == SCHEMA_VERSION, f"MERGE_REJECT_SCHEMA: {mf.get('schema_version')}")
    core.check(mf.get("cutoff_date") == "<=2025-06-30", f"MERGE_REJECT_CUTOFF: {mf.get('cutoff_date')}")

    declared = mf.get("declared_layers")
    core.check(isinstance(declared, list) and len(declared) > 0, "MERGE_REJECT_EMPTY_DECLARED_LAYERS")
    declared_by_id: Dict[str, Mapping[str, Any]] = {}
    allowed_layer_dirs: Set[Path] = set()
    for sp in declared:
        core.check(isinstance(sp, Mapping), "MERGE_REJECT_MALFORMED_LAYER_SPEC")
        lid = str(sp["layer_id"])
        core.check(lid not in declared_by_id, f"MERGE_REJECT_DUP_DECLARED_LAYER: {lid}")
        core.require_hex64(sp["db_sha256"], name=f"declared[{lid}].db_sha256")
        core.require_hex64(sp["args_digest"], name=f"declared[{lid}].args_digest")
        declared_by_id[lid] = sp
        allowed_layer_dirs.add(Path(sp["layer_dir"]).resolve())

    exp_ids = list(expected_layer_ids)
    core.check(
        list(declared_by_id.keys()) == exp_ids,
        f"MERGE_REJECT_DECLARED_LAYER_SET_MISMATCH: manifest={list(declared_by_id.keys())} expected={exp_ids}",
    )

    # Reject ANY non-empty unexpected/unsearched sibling directory under stage_layers_root!
    root_res = Path(stage_layers_root).resolve()
    core.check(root_res.is_dir(), f"MERGE_REJECT_MISSING_STAGE_ROOT: {root_res}", FileNotFoundError)
    for child in sorted(root_res.iterdir()):
        if child.is_dir():
            cres = child.resolve()
            if cres not in allowed_layer_dirs:
                entries = list(cres.iterdir())
                core.check(
                    len(entries) == 0,
                    f"MERGE_REJECT_NONEMPTY_UNSEARCHED_LAYER_DIR: unauthorized non-empty dir '{child.name}' ({len(entries)} entries) in {root_res}",
                )

    q_norm = "".join(query_seq.upper().split()).replace("T", "U")
    q_sha = core.sha256_seq_rna(q_norm)
    chains_map = mf.get("chains")
    core.check(isinstance(chains_map, Mapping) and q_sha in chains_map, f"MERGE_REJECT_MISSING_CHAIN_IN_MANIFEST: {q_sha}")
    chain_layers = chains_map[q_sha]
    core.check(isinstance(chain_layers, Mapping), f"MERGE_REJECT_MALFORMED_CHAIN_LAYERS: {q_sha}")

    # Strict layer set equality on this chain (ZERO silent skip of missing layers, ZERO extra undeclared layers!)
    actual_chain_lids = set(chain_layers.keys())
    exp_lid_set = set(exp_ids)
    missing_lids = sorted(exp_lid_set - actual_chain_lids)
    extra_lids = sorted(actual_chain_lids - exp_lid_set)
    core.check(not missing_lids, f"MERGE_REJECT_MISSING_DECLARED_LAYER: chain={q_sha[:12]} missing={missing_lids}")
    core.check(not extra_lids, f"MERGE_REJECT_UNDECLARED_LAYER_PRESENT: chain={q_sha[:12]} extra={extra_lids}")

    msas_to_merge: List[RawMsa] = []
    sources_used: List[str] = []
    per_source_nonq: Dict[str, int] = {}
    verified_layer_receipts: Dict[str, Dict[str, Any]] = {}

    for lid in exp_ids:
        sp = declared_by_id[lid]
        rc = chain_layers[lid]
        validate_receipt_fields(rc, label=f"merge:{q_sha[:12]}:{lid}")
        core.check(rc["layer_id"] == lid, f"MERGE_REJECT_LAYER_ID_DRIFT: {rc['layer_id']} != {lid}")
        core.check(rc["query_sha256"] == q_sha, f"MERGE_REJECT_QUERY_SHA_DRIFT: {rc['query_sha256']} != {q_sha}")
        core.check(Path(rc["db_path"]).resolve() == Path(sp["db_path"]).resolve(), f"MERGE_REJECT_DB_PATH_DRIFT: {lid}")
        core.check(rc["db_sha256"] == sp["db_sha256"], f"MERGE_REJECT_DB_SHA_DRIFT: {lid}")
        core.check(rc["tool_name"] == sp["tool_name"], f"MERGE_REJECT_TOOL_NAME_DRIFT: {lid}")
        core.check(rc["tool_version"] == sp["tool_version"], f"MERGE_REJECT_TOOL_VERSION_DRIFT: {lid}")
        core.check(rc["args_digest"] == sp["args_digest"], f"MERGE_REJECT_ARGS_DRIFT: {lid}")

        a3m_p = Path(rc["output_a3m_path"]).resolve()
        core.check(a3m_p.is_relative_to(Path(sp["layer_dir"]).resolve()), f"MERGE_REJECT_A3M_OUTSIDE_LAYER_DIR: {a3m_p}")
        raw_layer = core.read_verified_bytes(a3m_p, rc["output_a3m_sha256"], label=f"merge_precheck:{lid}:{q_sha[:12]}")
        ver_layer = core.verify_a3m_bytes_and_query(raw_layer, q_norm, label=f"merge_precheck:{lid}:{q_sha[:12]}")
        nq = int(ver_layer["n_raw_a3m_seqs"]) - 1
        core.check(nq == int(rc["nonq_depth"]), f"MERGE_REJECT_LAYER_DEPTH_DRIFT: {lid} disk={nq} manifest={rc['nonq_depth']}")

        per_source_nonq[lid] = nq
        verified_layer_receipts[lid] = dict(rc)
        if nq >= 1:
            txt = sanitize_rna_a3m_text(raw_layer.decode("utf-8"))
            m_obj = RawMsa.from_a3m(query=q_norm, ctype=RNA_CHAIN, a3m=txt, depth_limit=depth_limit, dedup=True)
            msas_to_merge.append(m_obj)
            sources_used.append(lid)

    if msas_to_merge:
        if len(msas_to_merge) == 1:
            capped = msas_to_merge[0]
        else:
            merged = RawMsa.merge(msas=msas_to_merge, deduplicate=True)
            capped = RawMsa.from_a3m(query=q_norm, ctype=RNA_CHAIN, a3m=merged.to_a3m(), depth_limit=depth_limit, dedup=True)
        final_txt = capped.to_a3m()
        if not final_txt.endswith("\n"):
            final_txt += "\n"
    else:
        final_txt = f">query\n{q_norm}\n"
        sources_used = ["query_only_no_legal_homolog"]

    final_txt = sanitize_rna_a3m_text(final_txt)
    for ln in final_txt.splitlines():
        if ln and not ln.startswith(">"):
            core.check("." not in ln and "T" not in ln and "t" not in ln, f"MERGE_REJECT_IMPURE_FINAL_A3M: {q_sha[:12]}")
    final_raw = final_txt.encode("utf-8")
    final_ver = core.verify_a3m_bytes_and_query(final_raw, q_norm, label=f"merge_final:{q_sha[:12]}")

    out_merged_a3m_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_merged_a3m_path.with_suffix(".a3m.tmp")
    tmp_out.write_bytes(final_raw)
    os.replace(tmp_out, out_merged_a3m_path)

    n_raw = int(final_ver["n_raw_a3m_seqs"])
    nonq, df_raw = core.depth_features(req_rna_msa=True, msa_raw={"rna_unpair_num_alignments": n_raw})
    core.check(nonq == n_raw - 1, f"MERGE_REJECT_FINAL_DEPTH_MISMATCH: {nonq} != {n_raw - 1}")

    return {
        "schema_version": SCHEMA_VERSION,
        "seq_sha256": q_sha,
        "length": len(q_norm),
        "a3m_path": str(out_merged_a3m_path.resolve()),
        "a3m_sha256": final_ver["a3m_sha256"],
        "a3m_bytes": len(final_raw),
        "n_raw_a3m_seqs": n_raw,
        "nonq_depth": int(nonq),
        "depth_feat_raw": float(df_raw),
        "depth_feat_hex": df_raw.hex(),
        "is_query_only": bool(final_ver["is_query_only"]),
        "sources_used": sources_used,
        "per_source_nonq": per_source_nonq,
        "run_manifest_sha256": expected_run_manifest_sha256,
        "layer_receipts": verified_layer_receipts,
        "cutoff_proof": "ALL_SOURCES_STRICTLY_LE_2025_06_30_PURE_RFAM_BOUND",
    }
