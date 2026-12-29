"""Task B (§17): Wave-2 Four-Arm `f0_dev_screen (99)` Contracts, Slice Metadata & Hard-Gate Auditor."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

HUB_ROOT = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
LEGACY_ROOT = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
PROTENIX_V3_PREFIX = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")

F0_MANIFEST = LEGACY_ROOT / "work_node4090_rnapro_v2/inner_val_v3/f0_dev_screen.jsonl"
NODEA_RNET2_CHAINS = HUB_ROOT / "nodeA/rnet2_cache_w0_46/chains"
NODEA_MC_ASM_JSON = HUB_ROOT / "shared_code/rfm_v3_mc_nomsa/verified_asm_v3_nomsa.json"
OOF_MANIFEST_JSON = LEGACY_ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_train_run/oof_v3_nomsa_export/oof_v3_chain_sha256_manifest.json"

BAN_BASE_JSON = LEGACY_ROOT / "work_protenix_v1_0630_20261226/manifests/banned_template_pdbs_250630.json"
BAN_HELDOUT_JSON = LEGACY_ROOT / "work_node4090_rnapro_v2/inner_val_v3/ban_pdbs_all_heldout.json"

EXPECTED_F0_MANIFEST_SHA = "a0e562ffba6e2a7c49c915780ad199ab30594ce0c1700180595920b48d87f37c"
EXPECTED_BAN1692_SHA = "5c735cfeba49211b547d13dd47ccfe786fe4df2b02f6ce0ac0f7363d3d7c0f81"
EXPECTED_F0_N = 99
EXPECTED_F0_COMPS = 39
CUTOFF_DATE = "2025-06-30"
CLASH_THRESHOLD = 0.005
INFORMATIVE_ABS_MIN = 0.005

FORBIDDEN_RE = re.compile(
    r"(?:^|[/_\-.])(f1_locked_confirm|f1|2025h2|dev_2025h2|e2026|2026_test|sealed71|lockbox|mc_blindtest|mc-blindtest)(?:$|[/_\-.])",
    re.IGNORECASE,
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False) as tf:
        tmp = Path(tf.name)
        tf.write(text)
        tf.flush()
        os.fsync(tf.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> str:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")
    return sha256_file(path)


def write_sha256sums(root_dir: Path, rel_paths: Iterable[str]) -> Tuple[Path, str]:
    root_dir = Path(root_dir)
    lines = [f"{sha256_file(root_dir / rp)}  {rp}" for rp in sorted(set(rel_paths))]
    out_p = root_dir / "SHA256SUMS"
    atomic_write_text(out_p, "\n".join(lines) + "\n")
    return out_p, sha256_file(out_p)


def assert_not_forbidden(val: Any, context: str = "path") -> None:
    if FORBIDDEN_RE.search(str(val)):
        raise ValueError(f"HARD BLOCK [{context}]: Forbidden split/benchmark reference `{val}`!")


def load_ban_1692() -> Tuple[Set[str], str]:
    b1 = {str(x).strip().lower() for x in json.loads(BAN_BASE_JSON.read_text(encoding="utf-8"))}
    b2_obj = json.loads(BAN_HELDOUT_JSON.read_text(encoding="utf-8"))
    b2 = {str(x).strip().lower() for x in b2_obj["banned_all_historical_pdbs"]}
    union = sorted(b1 | b2)
    digest = hashlib.sha256(("\n".join(union) + "\n").encode("utf-8")).hexdigest()
    assert len(union) == 1692 and digest == EXPECTED_BAN1692_SHA, (
        f"1692 ban list mismatch: len={len(union)}, sha={digest}"
    )
    return set(union), digest


def load_f0_panel_with_slices(panel_path: Path = F0_MANIFEST) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    assert_not_forbidden(panel_path, "f0_manifest")
    sha = sha256_file(panel_path)
    assert sha == EXPECTED_F0_MANIFEST_SHA, f"f0_dev_screen SHA mismatch: {sha} != {EXPECTED_F0_MANIFEST_SHA}"

    mc_asm = json.loads(NODEA_MC_ASM_JSON.read_text(encoding="utf-8")) if NODEA_MC_ASM_JSON.is_file() else {}
    oof_man = json.loads(OOF_MANIFEST_JSON.read_text(encoding="utf-8")) if OOF_MANIFEST_JSON.is_file() else {"chains": {}}
    full_chain_shas = {
        str(ent["seq_sha256"])
        for ent in oof_man.get("chains", {}).values()
        if str(ent.get("teacher")) == "v3_train_full"
    }

    rows: List[Dict[str, Any]] = []
    comps = set()
    for ln in panel_path.open("r", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        pdb = str(r["pdb_id"]).lower()
        rd = str(r.get("release_date", ""))
        assert rd <= CUTOFF_DATE, f"Post-cutoff date {rd} on {pdb}!"
        cid = str(r["inner_val_v3_comp_id"]).strip()
        assert cid, f"Missing comp_id on {pdb}"
        comps.add(cid)

        L = int(r["n_tokens"])
        dom = str(r["domain"]).upper()
        meth = str(r.get("method", "")).upper()
        chs = r.get("rna_chains", [])

        # Length slice
        if L <= 384:
            len_slice = "L_le_384"
        elif L <= 1024:
            len_slice = "L_385_1024"
        else:
            len_slice = "L_gt_1024"

        # RNet2 cache hit slice (all RNA chains <=1024 & present in nodeA/rnet2_cache_w0_46/chains)
        rnet_hits = [
            (int(c["len"]) <= 1024 and (NODEA_RNET2_CHAINS / f"{c['seq_sha256']}.npz").is_file())
            for c in chs
        ]
        rnet2_slice = "rnet2_hit" if (len(rnet_hits) > 0 and any(rnet_hits)) else "rnet2_miss"

        # RFM-v3 mode slice
        if pdb in mc_asm:
            rfm_slice = "rfm_mc"
        elif len(chs) == 1 and str(chs[0]["seq_sha256"]) in full_chain_shas:
            rfm_slice = "rfm_sc"
        else:
            rfm_slice = "rfm_off"

        # Short NMR RNA vs regular RNA slice
        if dom == "RNA":
            is_nmr = "NMR" in meth
            nmr_slice = "short_nmr_rna" if (is_nmr and L <= 128) else "regular_rna"
        else:
            nmr_slice = "non_rna_domain"

        r_aug = dict(r)
        r_aug["pdb_id"] = pdb
        r_aug["domain"] = dom
        r_aug["slices"] = {
            "domain": dom,
            "length": len_slice,
            "rnet2": rnet2_slice,
            "rfm_mode": rfm_slice,
            "nmr_rna": nmr_slice,
        }
        rows.append(r_aug)

    assert len(rows) == EXPECTED_F0_N and len(comps) == EXPECTED_F0_COMPS
    meta = {
        "manifest_path": str(panel_path),
        "manifest_sha256": sha,
        "n_targets": len(rows),
        "n_components": len(comps),
    }
    return rows, meta


def audit_arm_hard_gates(
    arm_name: str,
    arm_records: Dict[str, Dict[str, Any]],
    panel_rows: List[Dict[str, Any]],
    ban_set: Set[str],
    ban_sha: str,
) -> Dict[str, Any]:
    """Run hard integrity & zero-leakage gate checks on one evaluated Wave-2 arm."""
    expected_pdbs = {r["pdb_id"] for r in panel_rows}
    got_pdbs = set(arm_records.keys())
    missing = sorted(expected_pdbs - got_pdbs)
    extra = sorted(got_pdbs - expected_pdbs)

    nan_inf_hits: List[str] = []
    tpl_violations: List[str] = []
    path_violations: List[str] = []
    date_violations: List[str] = []
    forbidden_hits: List[str] = []

    for pdb in sorted(got_pdbs):
        rec = arm_records[pdb]
        if FORBIDDEN_RE.search(str(rec.get("split", ""))):
            forbidden_hits.append(f"{pdb}:split={rec.get('split')}")
        # Protenix_v3 path lock (when present in sidecar / source_meta)
        pf = rec.get("protenix_file")
        if pf and not str(pf).startswith(PROTENIX_V3_PREFIX):
            path_violations.append(f"{pdb}:{pf}")
        # Template ban & cutoff check
        for tpl in rec.get("selected_templates", []):
            tp = str(tpl.get("pdb", "")).lower()
            td = str(tpl.get("release_date", ""))
            if not tp or tp == pdb or tp in ban_set:
                tpl_violations.append(f"{pdb}:banned_or_self_tpl={tp}")
            if td and td > CUTOFF_DATE:
                date_violations.append(f"{pdb}:post_cutoff_tpl={tp}@{td}")
        # Finite metrics check across all draws
        for s_i, dm in enumerate(rec.get("draws", [])):
            for mk in ("ranking_score", "rna_lddt", "c1_lddt", "complex_lddt", "iface_lddt", "rna_tm_score", "clash_lt2_per_atom", "o3p_covalent_bad_frac", "rg_ratio"):
                v = dm.get(mk)
                if v is not None and not (isinstance(v, (int, float)) and (v == v) and abs(float(v)) < 1e12):
                    nan_inf_hits.append(f"{pdb}[{s_i}].{mk}={v}")

    passed = (
        len(missing) == 0
        and len(extra) == 0
        and len(nan_inf_hits) == 0
        and len(tpl_violations) == 0
        and len(path_violations) == 0
        and len(date_violations) == 0
        and len(forbidden_hits) == 0
    )
    return {
        "arm": arm_name,
        "gate_pass": passed,
        "f0_manifest_sha256": EXPECTED_F0_MANIFEST_SHA,
        "ban_1692_sha256": ban_sha,
        "denominator_expected": EXPECTED_F0_N,
        "denominator_found": len(got_pdbs & expected_pdbs),
        "missing_pdbs": missing[:10],
        "extra_pdbs": extra[:10],
        "n_nan_inf_hits": len(nan_inf_hits),
        "n_template_violations": len(tpl_violations),
        "n_protenix_path_violations": len(path_violations),
        "n_date_violations": len(date_violations),
        "n_forbidden_split_hits": len(forbidden_hits),
        "sample_violations": (tpl_violations + path_violations + date_violations + forbidden_hits + nan_inf_hits)[:10],
    }
