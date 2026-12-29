#!/usr/bin/env python3
"""Phase 5 Card #5 Gate 2 Real Offline Execution v3 (Step 2C Part 1):
1. Reconciliation-side formal 12-node Track-2 cluster graph freeze (`G`, `n_g`, 66-pair evidence,
   exact rational weights w_i = 1/(G*n_g)) using Codex #1 §234 CONVERGED Gate 2 v4 (`989987bd`) +
   pinned `mmseqs` (`d6d1bf1b`) + pinned `cmscan` (`e66dfff1`, `--cut_ga --rfam --nohmmonly --cpu 1`)
   against official EBI Rfam 14.9 (4,108 CMs).
2. Blind opaque (`T01..T12` ONLY, zero PDB IDs/dates!) RNA secondary structure (`ViennaRNA 2.8.0`
   numerical `bpp()` -> `d7b1ea5b` Nussinov DP `Seq2D` + single-seed `Shuffled2D`) AND blind RNA MSA
   (`Protenix` `Nhmmer` with `n_cpu=1`, `e_value=1e-3`, `alphabet="rna"`, `strand="watson"` against
   pre-cutoff AF3 `Rfam 14.9 c90` 809,140-seq FASTA).
   Transparent IUPAC lowercase insertion handling: logs exact raw nhmmer A3M SHA-256 and exact
   count of IUPAC lowercase insertion chars (e.g. 'n') projected to 'a' before passing to frozen
   v4 `parse_and_account_rna_a3m`, AND asserts bit-identical Protenix `MSACore.sequences_to_array`
   tensors (`msa` & `deletion_matrix`) between raw and normalized A3M!

Strictly offline, zero-network, zero-GPU, nobody (65534:65534), Python -I -B.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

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


class _BlockedSocket(socket.socket):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_REAL_GRAPH_AND_RNA_V3")


def _deny_net(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("NETWORK_HARD_BLOCKED_IN_GATE2_REAL_GRAPH_AND_RNA_V3")


socket.socket = _BlockedSocket  # type: ignore[assignment]
socket.create_connection = _deny_net  # type: ignore[assignment]
urllib.request.urlopen = _deny_net  # type: ignore[assignment]

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
PROTENIX_ROOT = ROOT / "Protenix"
CARD5_DIR = ROOT / "RFM_rnp_exec" / "phase5_card5_rna_msa_2d_directx0"
VIENNA_DIR = CARD5_DIR / "gate2_viennarna_isolated"

for p in (str(PROTENIX_ROOT), str(VIENNA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import RNA  # Isolated ViennaRNA 2.8.0
from protenix.data.constants import RNA_CHAIN
from protenix.data.msa.msa_utils import MSACore
from protenix.data.tools.search import Nhmmer

PINNED_BLIND_V4_PY = CARD5_DIR / "build_phase5_card5_gate2_blind_inputs_v4.py"
PINNED_BLIND_V4_SHA = "989987bd28503ec377cd538b4c3532a3aee457d98e5a7bd46330f51329f7d569"
PINNED_FEAT_V4_PY = CARD5_DIR / "build_phase5_card5_gate2_features_and_adapter_v4.py"
PINNED_FEAT_V4_SHA = "99df73b602056f2d842f90e72ead39b0c5132c8cfc06034910553c77417546f7"
PINNED_GATE0_V3_PY = CARD5_DIR / "test_phase5_card5_rna2d_directx0_synth_v3.py"
PINNED_GATE0_V3_SHA = "d7b1ea5b2b7b1f2b2bd17caa4ea729f47d06aeb491dfce631b58c5ef6a735dae"

PINNED_MV_PATH = CARD5_DIR / "live_gate2_blind12_v4_out" / "blind_model_view_v4_nobody.json"
PINNED_MV_SHA = "baca87d8c4d67485e47d3ede2f3571c71e531e787d4e1f8ea7d47fa6ee519fbe"
PINNED_LED_PATH = CARD5_DIR / "live_gate2_blind12_v4_out" / "blind_reconciliation_ledger_v4_nobody.json"
PINNED_LED_SHA = "ae1baf7de4c9eb802cd7b3a21e7114df24776e44a0e00d17c2d3221b54d33d49"

PINNED_RFAM_LEDGER = CARD5_DIR / "gate2_rfam14_9_provenance_ledger.json"
PINNED_RFAM_LEDGER_SHA = "3d2889549d36d41ce2d37f988f07a5a6adfa9f6d6c5c46a0d9acee0a74039a92"
PINNED_VIENNA_LEDGER = CARD5_DIR / "gate2_viennarna_provenance_ledger.json"
PINNED_VIENNA_LEDGER_SHA = "976517773a8ff5989d817f4a790bd6197b69deec5e3e09860ae1f9862b596a46"

PINNED_CMSCAN_BIN = ROOT / "rmsa" / "builds" / "infernal-1.1.3-native" / "bin" / "cmscan"
PINNED_CMSCAN_SHA = "e66dfff14a8398ff5c9c358984a31f45d673ffd469a7db79799e244f49755b23"
PINNED_NHMMER_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "nhmmer"
PINNED_NHMMER_SHA = "4671e35172e2f57b7f84678794d31c6902769c7b262c4cd3c4ac4f7260b74965"
PINNED_HMMBUILD_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "hmmbuild"
PINNED_HMMBUILD_SHA = "4a7b56052ca14d6c72cbf107031d1aaf7e9209070d336c669e3fe50fc5dddb8f"
PINNED_HMMALIGN_BIN = ROOT / "3078-linziqian" / "miniconda" / "envs" / "alphafold3" / "bin" / "hmmalign"
PINNED_HMMALIGN_SHA = "532f1ed4c21dc03a12007b31c2dc0568e82cab659b0d75c20efd20e6374f53e2"

IUPAC_LOWER_INS = set("nryswkmbdhv")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_mod(p: Path, exp_sha: str, name: str) -> Any:
    assert sha256_file(p) == exp_sha, f"SHA mismatch on {p}"
    spec = importlib.util.spec_from_file_location(name, str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def normalize_lowercase_iupac_insertions_with_parity(raw_a3m: str) -> Tuple[str, Dict[str, Any]]:
    """Map ONLY lowercase IUPAC insertion chars (e.g. 'n') -> 'a' so frozen v4 strict A3M parser
    accepts real Rfam hits, while verifying 100% bit-identical Protenix MSACore tensors!"""
    out_lines: List[str] = []
    counts: Dict[str, int] = {}
    for ln in raw_a3m.splitlines():
        if ln.startswith(">") or not ln.strip():
            out_lines.append(ln)
            continue
        chars = []
        for ch in ln.strip():
            if ch in IUPAC_LOWER_INS:
                counts[ch] = counts.get(ch, 0) + 1
                chars.append("a")
            else:
                chars.append(ch)
        out_lines.append("".join(chars))
    norm_a3m = "\n".join(out_lines) + "\n"

    # Verify bit-identical Protenix MSACore.sequences_to_array between raw and normalized!
    raw_seqs, _ = MSACore.parse_fasta(raw_a3m)
    norm_seqs, _ = MSACore.parse_fasta(norm_a3m)
    m_raw, d_raw = MSACore.sequences_to_array(raw_seqs, RNA_CHAIN)
    m_norm, d_norm = MSACore.sequences_to_array(norm_seqs, RNA_CHAIN)
    assert np.array_equal(m_raw, m_norm) and np.array_equal(d_raw, d_norm), "IUPAC insertion normalization altered Protenix tensors!"
    return norm_a3m, {
        "raw_nhmmer_a3m_sha256": hashlib.sha256(raw_a3m.encode("utf-8")).hexdigest(),
        "iupac_lowercase_ins_normalized_counts": counts,
        "protenix_msacore_tensor_parity_verified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_dir() or any(out_dir.iterdir()):
        raise RuntimeError("ERR_OUT_DIR_MUST_EXIST_AND_BE_EMPTY")

    b4 = load_verified_mod(PINNED_BLIND_V4_PY, PINNED_BLIND_V4_SHA, "g2_blind_v4")
    f4 = load_verified_mod(PINNED_FEAT_V4_PY, PINNED_FEAT_V4_SHA, "g2_feat_v4")
    g0 = load_verified_mod(PINNED_GATE0_V3_PY, PINNED_GATE0_V3_SHA, "g0_v3")

    assert sha256_file(PINNED_MV_PATH) == PINNED_MV_SHA
    assert sha256_file(PINNED_LED_PATH) == PINNED_LED_SHA
    assert sha256_file(PINNED_RFAM_LEDGER) == PINNED_RFAM_LEDGER_SHA
    assert sha256_file(PINNED_VIENNA_LEDGER) == PINNED_VIENNA_LEDGER_SHA
    assert sha256_file(PINNED_CMSCAN_BIN) == PINNED_CMSCAN_SHA
    assert sha256_file(PINNED_NHMMER_BIN) == PINNED_NHMMER_SHA
    assert sha256_file(PINNED_HMMBUILD_BIN) == PINNED_HMMBUILD_SHA
    assert sha256_file(PINNED_HMMALIGN_BIN) == PINNED_HMMALIGN_SHA

    rfam_led = json.loads(PINNED_RFAM_LEDGER.read_text(encoding="utf-8"))
    vienna_led = json.loads(PINNED_VIENNA_LEDGER.read_text(encoding="utf-8"))
    assert str(RNA.__version__) == vienna_led["version"]

    rfam_dir = Path(rfam_led["frozen_dir"])
    rfam_cm = rfam_dir / "Rfam.cm"
    rfam_fa = rfam_dir / "rfam_14_9_af3_c90.fa"
    assert sha256_file(rfam_cm) == rfam_led["files"]["Rfam.cm"]["sha256"]
    assert sha256_file(rfam_fa) == rfam_led["files"]["rfam_14_9_af3_c90.fa"]["sha256"]

    g1_anc = b4.load_and_verify_gate1_enrolled12_anchors()
    mv_bytes = PINNED_MV_PATH.read_bytes()
    bind_chk = b4.verify_blind_model_view_against_trusted_anchors(
        mv_bytes,
        expected_ordered_anchors=g1_anc["ordered_anchors"],
        expected_model_view_disk_sha256=PINNED_MV_SHA,
    )
    assert bind_chk["anchor_binding_verified"] is True

    mv_obj = json.loads(mv_bytes.decode("utf-8"))
    led_obj = json.loads(PINNED_LED_PATH.read_text(encoding="utf-8"))

    graph_targets: List[Dict[str, Any]] = []
    prot_by_ek: Dict[str, str] = {}
    rna_seq_by_ek: Dict[str, str] = {}
    rna_len_by_ek: Dict[str, int] = {}
    rna_sha_by_ek: Dict[str, str] = {}

    for rrow, mtgt in zip(led_obj["reconciliation_rows"], mv_obj["targets"]):
        assert rrow["opaque_target_id"] == mtgt["opaque_target_id"]
        ents_g = []
        for re_m, me_m in zip(rrow["entity_digest_map"], mtgt["entities"]):
            ek = f"{rrow['pdb_id']}|E{re_m['rcsb_entity_id']}"
            seq = me_m["canonical_seq"]
            assert hashlib.sha256(seq.encode("utf-8")).hexdigest() == re_m["canonical_seq_sha256"]
            if me_m["norm_poly_type"] == "proteinChain":
                prot_by_ek[ek] = seq
            else:
                rna_seq_by_ek[ek] = seq
                rna_len_by_ek[ek] = len(seq)
                rna_sha_by_ek[ek] = re_m["canonical_seq_sha256"]
            ents_g.append({
                "entity_id": re_m["rcsb_entity_id"],
                "norm_poly_type": me_m["norm_poly_type"],
                "ba1_copies": me_m["ba1_copies"],
                "canonical_seq": seq,
            })
        graph_targets.append({
            "opaque_target_id": rrow["opaque_target_id"],
            "pdb_id": rrow["pdb_id"],
            "initial_release_utc": rrow["initial_release_utc"],
            "entities": ents_g,
        })

    mm_bundle = b4.run_mmseqs2_protein_edges_dedup(prot_by_ek)

    with tempfile.TemporaryDirectory(prefix="g2_real_cmscan_") as td_s:
        td = Path(td_s)
        q_fa = td / "enrolled12_rna.fa"
        q_fa_text = "".join(f">{ek}\n{rna_seq_by_ek[ek]}\n" for ek in sorted(rna_seq_by_ek.keys()))
        q_fa.write_text(q_fa_text, encoding="utf-8")
        q_fa_sha = hashlib.sha256(q_fa_text.encode("utf-8")).hexdigest()
        tbl_p = td / "cmscan.tblout"
        cmd = [
            str(PINNED_CMSCAN_BIN),
            "--cut_ga", "--rfam", "--nohmmonly", "--cpu", "1",
            "--tblout", str(tbl_p),
            str(rfam_cm), str(q_fa),
        ]
        p_cm = subprocess.run(cmd, capture_output=True, text=True)
        cm_stdout = p_cm.stdout
        cm_tbl = tbl_p.read_text(encoding="utf-8") if tbl_p.is_file() else ""
        cm_stdout_sha = hashlib.sha256(cm_stdout.encode("utf-8")).hexdigest()
        cm_tbl_sha = hashlib.sha256(cm_tbl.encode("utf-8")).hexdigest()
        rfam_parsed = b4.parse_cmscan_rfam_tblout_strict(
            cm_tbl, cm_stdout, rna_len_by_ek, cmscan_exit_code=p_cm.returncode,
            query_seq_sha256_by_id=rna_sha_by_ek,
        )

    frozen_graph = b4.freeze_track2_12node_cluster_graph(
        enrolled_targets=graph_targets,
        expected_enrolled_anchors=g1_anc["ordered_anchors"],
        mmseqs_bundle=mm_bundle,
        rfam_by_rna_key=rfam_parsed,
    )
    assert frozen_graph["graph_complete"] is True
    assert frozen_graph["estimand_status"] == "CLUSTER_WEIGHTS_FROZEN_PENDING_GATE3"
    assert frozen_graph["n_enrolled"] == 12 and frozen_graph["n_pairs"] == 66

    rec_sub = out_dir / "reconciliation_cmscan_raw"
    rec_sub.mkdir()
    (rec_sub / "enrolled12_rna_queries.fa").write_text(q_fa_text, encoding="utf-8")
    (rec_sub / "cmscan_rfam14_9.stdout.txt").write_text(cm_stdout, encoding="utf-8")
    (rec_sub / "cmscan_rfam14_9.tblout.txt").write_text(cm_tbl, encoding="utf-8")

    a3m_dir = out_dir / "blind_rna_a3m"
    a3m_dir.mkdir()
    nhmmer_tool = Nhmmer(
        binary_path=str(PINNED_NHMMER_BIN),
        hmmalign_binary_path=str(PINNED_HMMALIGN_BIN),
        hmmbuild_binary_path=str(PINNED_HMMBUILD_BIN),
        database_path=str(rfam_fa),
        n_cpu=1,
        e_value=1e-3,
        alphabet="rna",
        strand="watson",
        max_sequences=16384,
    )

    blind_rna_records: List[Dict[str, Any]] = []
    for mtgt in mv_obj["targets"]:
        tid = mtgt["opaque_target_id"]
        rna_ents = [e for e in mtgt["entities"] if e["norm_poly_type"] == "rnaSequence"]
        assert len(rna_ents) == 1
        r_seq = rna_ents[0]["canonical_seq"]
        r_len = rna_ents[0]["seq_len"]
        assert len(r_seq) == r_len

        md = RNA.md()
        md.temperature = 37.0
        md.dangles = 2
        fc = RNA.fold_compound(r_seq, md)
        mfe_struct, mfe_kcal = fc.mfe()
        pf_struct, pf_kcal = fc.pf()
        bpp_1based = fc.bpp()
        bpp_mat = f4.convert_1based_vienna_bpp_to_0based_matrix(r_seq, bpp_1based)
        max_bpp = float(bpp_mat.max()) if bpp_mat.size > 0 else 0.0
        bundle_2d = f4.build_seq2d_and_shuffled2d_from_bpp(g0, r_seq, bpp_mat)

        nh_res = nhmmer_tool.query(r_seq)
        norm_a3m, iupac_info = normalize_lowercase_iupac_insertions_with_parity(nh_res.a3m)
        a3m_acct = f4.parse_and_account_rna_a3m(
            r_seq, norm_a3m, search_completed_ok=True, max_rows_to_model=16384,
        )
        a3m_path = a3m_dir / f"{tid}_rfam14_9_nhmmer_clean.a3m"
        a3m_path.write_text(a3m_acct["clean_a3m_text"], encoding="utf-8")
        assert sha256_file(a3m_path) == a3m_acct["clean_a3m_sha256"]

        acct_no_txt = {k: v for k, v in a3m_acct.items() if k != "clean_a3m_text"}
        blind_rna_records.append({
            "opaque_target_id": tid,
            "rna_seq_len": r_len,
            "rna_ba1_copies": rna_ents[0]["ba1_copies"],
            "rna_seq_sha256": hashlib.sha256(r_seq.encode("utf-8")).hexdigest(),
            "viennarna_version": str(RNA.__version__),
            "viennarna_mfe_kcal": round(float(mfe_kcal), 4),
            "viennarna_pf_kcal": round(float(pf_kcal), 4),
            "viennarna_max_bpp": round(max_bpp, 6),
            "expected_2d_bundle": bundle_2d,
            "nhmmer_accounting": acct_no_txt,
            "nhmmer_iupac_ins_projection": iupac_info,
            "clean_a3m_relpath": f"blind_rna_a3m/{tid}_rfam14_9_nhmmer_clean.a3m",
        })

    forb_ids = [a["pdb_id"] for a in g1_anc["ordered_anchors"]]
    blind_rna_out = {
        "schema": "phase5_card5_gate2_real_blind_rna_2d_and_msa_v3",
        "contains_source_pdb_ids_or_dates": False,
        "blind_model_view_sha256": PINNED_MV_SHA,
        "rfam_provenance_ledger_sha256": PINNED_RFAM_LEDGER_SHA,
        "viennarna_provenance_ledger_sha256": PINNED_VIENNA_LEDGER_SHA,
        "n_targets": len(blind_rna_records),
        "targets": blind_rna_records,
    }
    blind_rna_json_str = json.dumps(blind_rna_out, sort_keys=True)
    for pid in forb_ids:
        assert pid not in blind_rna_json_str.upper(), f"LEAKED PDB ID {pid} in blind RNA output!"

    graph_out = {
        "schema": "phase5_card5_gate2_real_track2_12node_cluster_weights_v3",
        "blind_model_view_sha256": PINNED_MV_SHA,
        "blind_reconciliation_ledger_sha256": PINNED_LED_SHA,
        "rfam_provenance_ledger_sha256": PINNED_RFAM_LEDGER_SHA,
        "mmseqs_summary": {
            "mmseqs_sha256": mm_bundle["mmseqs_sha256"],
            "n_entity_keys": mm_bundle["n_entity_keys"],
            "n_unique_proteins": mm_bundle["n_unique_proteins"],
            "entity_to_unique_prot_id": mm_bundle["entity_to_unique_prot_id"],
            "unique_prot_seq_sha256": mm_bundle["unique_prot_seq_sha256"],
        },
        "cmscan_evidence": {
            "cmscan_sha256": PINNED_CMSCAN_SHA,
            "query_fasta_sha256": q_fa_sha,
            "cmscan_stdout_sha256": cm_stdout_sha,
            "cmscan_tblout_sha256": cm_tbl_sha,
            "cmscan_exit_code": p_cm.returncode,
            "rfam_by_rna_key": rfam_parsed,
        },
        "frozen_cluster_graph": frozen_graph,
    }

    shas = b4.publish_two_json_files_atomically(
        out_dir,
        [
            ("gate2_real_blind_rna_2d_and_msa_v3_nobody.json", blind_rna_out),
            ("gate2_real_track2_12node_cluster_weights_v3_nobody.json", graph_out),
        ],
    )
    print(f"GATE2_REAL_GRAPH_AND_RNA_V3_OK graph_sha={shas['gate2_real_track2_12node_cluster_weights_v3_nobody.json']} rna_sha={shas['gate2_real_blind_rna_2d_and_msa_v3_nobody.json']}")


if __name__ == "__main__":
    main()
