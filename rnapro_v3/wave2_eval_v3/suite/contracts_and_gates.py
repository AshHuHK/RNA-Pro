"""Hardened Wave-2 Four-Arm `f0_dev_screen (99 / 39 / 495)` Contracts, Slice Metadata & §309/§315/§317 Hard-Gate Auditor."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

SUITE_DIR = Path(__file__).resolve().parent
PKG_DIR = SUITE_DIR.parent
if str(PKG_DIR) not in sys.path:
    sys.path.insert(0, str(PKG_DIR))

import guard315_v3 as g315  # noqa: E402

HUB_ROOT = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
LEGACY_ROOT = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
PROTENIX_V3_PREFIX = os.environ.get("PROTENIX_V3_DIR", "./third_party/Protenix_v3")

F0_MANIFEST = LEGACY_ROOT / "work_node4090_rnapro_v2/inner_val_v3/f0_dev_screen.jsonl"
F2_MANIFEST = LEGACY_ROOT / "work_node4090_rnapro_v2/inner_val_v3/f2_rank_fit.jsonl"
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
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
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
    seen_pdbs: Set[str] = set()
    comps = set()
    for ln in panel_path.open("r", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        pdb = str(r["pdb_id"]).lower()
        assert pdb not in seen_pdbs, f"Duplicate pdb_id in f0 manifest: {pdb}"
        seen_pdbs.add(pdb)
        rd = str(r.get("release_date", ""))
        assert rd <= CUTOFF_DATE, f"Post-cutoff date {rd} on {pdb}!"
        cid = str(r["inner_val_v3_comp_id"]).strip()
        assert cid, f"Missing comp_id on {pdb}"
        comps.add(cid)

        L = int(r["n_tokens"])
        dom = str(r["domain"]).upper()
        meth = str(r.get("method", "")).upper()
        chs = r.get("rna_chains", [])

        if L <= 384:
            len_slice = "L_le_384"
        elif L <= 1024:
            len_slice = "L_385_1024"
        else:
            len_slice = "L_gt_1024"

        rnet_hits = [
            (int(c["len"]) <= 1024 and (NODEA_RNET2_CHAINS / f"{c['seq_sha256']}.npz").is_file())
            for c in chs
        ]
        rnet2_slice = "rnet2_hit" if (len(rnet_hits) > 0 and any(rnet_hits)) else "rnet2_miss"

        if pdb in mc_asm:
            rfm_slice = "rfm_mc"
        elif len(chs) == 1 and str(chs[0]["seq_sha256"]) in full_chain_shas:
            rfm_slice = "rfm_sc"
        else:
            rfm_slice = "rfm_off"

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
    *,
    expected_draws_per_target: int = 5,
    require_coord_metrics: bool = False,
    expected_run_config_sha: Optional[str] = None,
    expected_ckpt_step: Optional[int] = None,
    expected_bank_root: Optional[Path] = None,
    allow_diag_step: bool = False,
    verify_banks: bool = True,
) -> Dict[str, Any]:
    """Hardened §309 + §315 + §317 integrity, attribution & zero-leakage gate auditor on one Wave-2 arm."""
    panel_by_pdb = {r["pdb_id"]: r for r in panel_rows}
    expected_pdbs = set(panel_by_pdb.keys())
    expected_comps = {str(r["inner_val_v3_comp_id"]) for r in panel_rows}
    got_pdbs = set(arm_records.keys())
    missing = sorted(expected_pdbs - got_pdbs)
    extra = sorted(got_pdbs - expected_pdbs)
    found_comps = {str(panel_by_pdb[p]["inner_val_v3_comp_id"]) for p in (got_pdbs & expected_pdbs)}

    nan_inf_hits: List[str] = []
    draw_count_hits: List[str] = []
    tpl_violations: List[str] = []
    path_violations: List[str] = []
    date_violations: List[str] = []
    forbidden_hits: List[str] = []
    winner_violations: List[str] = []
    attribution_violations: List[str] = []
    bank_violations: List[str] = []
    total_valid_draws = 0

    allowed_steps: Sequence[int] = (0, 250, 500, 750, 1050) if allow_diag_step else g315.FORMAL_CKPT_STEPS
    seen_run_cfgs: Set[str] = set()
    seen_steps: Set[int] = set()
    seen_roots: Set[str] = set()

    for pdb in sorted(got_pdbs):
        rec = arm_records[pdb]
        pr = panel_by_pdb.get(pdb)
        if FORBIDDEN_RE.search(str(rec.get("split", ""))):
            forbidden_hits.append(f"{pdb}:split={rec.get('split')}")
        pf = rec.get("protenix_file")
        if pf and not str(pf).startswith(PROTENIX_V3_PREFIX):
            path_violations.append(f"{pdb}:{pf}")

        # Attribution checks: uniform run_config_sha256, ckpt_step, and bank root!
        rc_sha = rec.get("run_config_sha256")
        if rc_sha is not None:
            seen_run_cfgs.add(str(rc_sha))
            if expected_run_config_sha is not None and str(rc_sha) != str(expected_run_config_sha):
                attribution_violations.append(f"{pdb}:run_config_sha={rc_sha}!={expected_run_config_sha}")

        cstep = rec.get("ckpt_step")
        if cstep is not None:
            if type(cstep) is not int or cstep not in allowed_steps:
                attribution_violations.append(f"{pdb}:disallowed_ckpt_step={cstep!r}")
            else:
                seen_steps.add(int(cstep))
            if expected_ckpt_step is not None and cstep != int(expected_ckpt_step):
                attribution_violations.append(f"{pdb}:ckpt_step={cstep}!={expected_ckpt_step}")

        pnpz = rec.get("pred_npz")
        if pnpz:
            pnpz_p = Path(str(pnpz)).resolve()
            seen_roots.add(str(pnpz_p.parent))
            if expected_bank_root is not None and pnpz_p != (Path(expected_bank_root).resolve() / f"{pdb}.npz"):
                attribution_violations.append(f"{pdb}:pred_npz_outside_root={pnpz_p}")

        # Strict template list + secondary count equality + Q-60 + ban_1692 + self-template check
        sel_tpls = rec.get("selected_templates")
        if sel_tpls is None:
            sel_tpls = rec.get("tpl_selected")
        tpl_cnt = rec.get("tpl_count")
        if tpl_cnt is None and "n_tpl_selected" in rec:
            tpl_cnt = rec.get("n_tpl_selected")
        if type(sel_tpls) is not list:
            tpl_violations.append(f"{pdb}:selected_templates_not_list({type(sel_tpls).__name__}={sel_tpls!r})")
        else:
            if "tpl_selected" in rec and rec["tpl_selected"] is not None and rec["tpl_selected"] != sel_tpls:
                tpl_violations.append(f"{pdb}:tpl_selected!=selected_templates")
            if "n_tpl_selected" in rec and rec["n_tpl_selected"] is not None and rec["n_tpl_selected"] != len(sel_tpls):
                tpl_violations.append(f"{pdb}:n_tpl_selected({rec['n_tpl_selected']!r})!=len({len(sel_tpls)})")
            if tpl_cnt is not None and (type(tpl_cnt) is not int or len(sel_tpls) != tpl_cnt):
                tpl_violations.append(f"{pdb}:tpl_count_mismatch(len={len(sel_tpls)},cnt={tpl_cnt!r})")
            q_rel = str(pr["release_date"]) if pr is not None else CUTOFF_DATE
            q_cutoff = min(dt.date.fromisoformat(CUTOFF_DATE), dt.date.fromisoformat(q_rel) - dt.timedelta(days=60))
            for t_i, tpl in enumerate(sel_tpls):
                if not isinstance(tpl, dict):
                    tpl_violations.append(f"{pdb}:tpl[{t_i}]_not_dict")
                    continue
                tp = str(tpl.get("pdb", "")).strip().lower()
                td = str(tpl.get("release_date", "")).strip()
                if not tp or tp == pdb or tp in ban_set:
                    tpl_violations.append(f"{pdb}:banned_or_self_tpl={tp}")
                if not td:
                    date_violations.append(f"{pdb}:missing_tpl_date={tp}")
                else:
                    try:
                        d_tpl = dt.date.fromisoformat(td)
                        c_ent = dt.date.fromisoformat(str(tpl["cutoff"])) if tpl.get("cutoff") else q_cutoff
                        if d_tpl > min(q_cutoff, c_ent):
                            date_violations.append(f"{pdb}:post_cutoff_or_Q60_tpl={tp}@{td}>{min(q_cutoff, c_ent)}")
                    except Exception:
                        date_violations.append(f"{pdb}:invalid_tpl_date={tp}@{td}")

        # Optional full `bank317` verification on disk when full bank metadata & pred_npz exist
        if verify_banks and pnpz and Path(str(pnpz)).is_file() and rc_sha is not None and rec.get("host_sha256"):
            bank_root_eff = Path(expected_bank_root) if expected_bank_root is not None else (
                Path(rec["summary_pred_dir"]) if rec.get("summary_pred_dir") else Path(str(pnpz)).parent
            )
            exp_id = {
                "eval_version": rec.get("eval_version"),
                "split": rec.get("split"),
                "manifest_sha256": rec.get("manifest_sha256") or EXPECTED_F0_MANIFEST_SHA,
                "ban_1692_sha256": ban_sha,
                "pdb_id": pdb,
                "host_sha256": rec.get("host_sha256"),
                "run_config_sha256": expected_run_config_sha or rc_sha,
                "msa_tape_sha256": rec.get("msa_tape_sha256"),
                "diff_tape_sha256": rec.get("diff_tape_sha256"),
                "input_sha256": rec.get("input_sha256"),
                "ckpt_step": expected_ckpt_step if expected_ckpt_step is not None else rec.get("ckpt_step"),
                "n_sample": int(expected_draws_per_target),
            }
            try:
                g315.verify_bank_strict(
                    rec,
                    bank_root_eff,
                    exp_id,
                    int(rec["n_atoms"]),
                    ban_set,
                    str(pr["release_date"]) if pr is not None else CUTOFF_DATE,
                    allowed_ckpt_steps=allowed_steps,
                )
            except Exception as exc:
                bank_violations.append(f"{pdb}:{exc}")

        # Strict draw count, draw_id sequence, applicability-locked finiteness, and top1_idx winner check!
        draws = rec.get("draws")
        if type(draws) is not list or len(draws) != int(expected_draws_per_target):
            draw_count_hits.append(
                f"{pdb}:n_draws={len(draws) if isinstance(draws, list) else type(draws).__name__}!={expected_draws_per_target}"
            )
            continue

        dom = str(pr["domain"]).upper() if pr is not None else str(rec.get("domain", "RNA")).upper()
        has_resolved_prot = (
            int(pr.get("n_prot_resolved", 0)) > 0
            if (pr is not None and "n_prot_resolved" in pr)
            else bool(rec.get("has_resolved_prot", dom == "RNP"))
        )
        req_keys = ["ranking_score", "native_ranking_score", "rna_lddt", "complex_lddt", "clash_lt2_per_atom"]
        if has_resolved_prot:
            req_keys.append("prot_lddt")
        if require_coord_metrics:
            req_keys.extend(["c1_lddt", "rna_tm_score", "rg_ratio"])

        try:
            g315.check_draws(draws, int(expected_draws_per_target), req_keys)
            rks = [d["ranking_score"] for d in draws]
            _, win = g315.scores(rks, int(expected_draws_per_target))
            if rec.get("top1_idx") is not None and not rec.get("has_ranker_override", False):
                if type(rec["top1_idx"]) is not int or rec["top1_idx"] != win:
                    winner_violations.append(f"{pdb}:top1_idx={rec['top1_idx']}!=argmax({win})")
            total_valid_draws += len(draws)
        except Exception as exc:
            msg = str(exc)
            if "draw" in msg:
                draw_count_hits.append(f"{pdb}:{msg}")
            else:
                nan_inf_hits.append(f"{pdb}:{msg}")

    if len(seen_run_cfgs) > 1:
        attribution_violations.append(f"mixed_run_config_sha256_within_arm:{sorted(seen_run_cfgs)}")
    if len(seen_steps) > 1:
        attribution_violations.append(f"mixed_ckpt_step_within_arm:{sorted(seen_steps)}")
    if len(seen_roots) > 1:
        attribution_violations.append(f"mixed_bank_roots_within_arm:{sorted(seen_roots)}")

    expected_total_draws = len(panel_rows) * int(expected_draws_per_target)
    passed = (
        len(missing) == 0
        and len(extra) == 0
        and len(found_comps) == len(expected_comps)
        and total_valid_draws == expected_total_draws
        and len(draw_count_hits) == 0
        and len(nan_inf_hits) == 0
        and len(tpl_violations) == 0
        and len(path_violations) == 0
        and len(date_violations) == 0
        and len(forbidden_hits) == 0
        and len(winner_violations) == 0
        and len(attribution_violations) == 0
        and len(bank_violations) == 0
    )
    all_samples = (
        draw_count_hits + attribution_violations + bank_violations + tpl_violations
        + date_violations + path_violations + forbidden_hits + winner_violations + nan_inf_hits
    )
    return {
        "arm": arm_name,
        "gate_pass": passed,
        "f0_manifest_sha256": EXPECTED_F0_MANIFEST_SHA,
        "ban_1692_sha256": ban_sha,
        "denominator_expected": len(panel_rows),
        "denominator_found": len(got_pdbs & expected_pdbs),
        "components_expected": len(expected_comps),
        "components_found": len(found_comps),
        "draws_expected": expected_total_draws,
        "draws_valid": total_valid_draws,
        "run_config_shas_found": sorted(seen_run_cfgs),
        "ckpt_steps_found": sorted(seen_steps),
        "missing_pdbs": missing[:10],
        "extra_pdbs": extra[:10],
        "n_draw_count_violations": len(draw_count_hits),
        "n_nan_inf_hits": len(nan_inf_hits),
        "n_template_violations": len(tpl_violations),
        "n_protenix_path_violations": len(path_violations),
        "n_date_violations": len(date_violations),
        "n_forbidden_split_hits": len(forbidden_hits),
        "n_winner_violations": len(winner_violations),
        "n_attribution_violations": len(attribution_violations),
        "n_bank_violations": len(bank_violations),
        "sample_violations": all_samples[:12],
    }


def audit_cross_arm_consistency(
    arms_records: Dict[str, Dict[str, Dict[str, Any]]],
    panel_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Cross-arm paired input/tape/template lock + distinct run-config check (Codex #1 §309 + Codex #2 §317)."""
    arm_names = list(arms_records.keys())
    violations: List[str] = []

    # Distinct arms MUST NOT share identical run_config_sha256 (prevents accidental duplicate arm comparison!)
    arm_cfg_map: Dict[str, str] = {}
    for arm in arm_names:
        cfgs = {str(r["run_config_sha256"]) for r in arms_records[arm].values() if r.get("run_config_sha256")}
        if len(cfgs) == 1:
            sha_val = next(iter(cfgs))
            if sha_val in arm_cfg_map:
                violations.append(f"duplicate_run_config_sha_across_arms:{arm_cfg_map[sha_val]}=={arm}({sha_val[:12]})")
            else:
                arm_cfg_map[sha_val] = arm

    # Paired target inputs, tapes, atoms, and templates MUST match across all arms!
    shared_keys = ("input_sha256", "msa_tape_sha256", "diff_tape_sha256", "n_atoms", "selected_templates")
    for pr in panel_rows:
        pdb = str(pr["pdb_id"]).lower()
        for k in shared_keys:
            vals = []
            for arm in arm_names:
                rec = arms_records[arm].get(pdb)
                if rec is not None and rec.get(k) is not None:
                    vals.append((arm, rec[k]))
            if len(vals) >= 2:
                ref_arm, ref_val = vals[0]
                for other_arm, other_val in vals[1:]:
                    if other_val != ref_val:
                        violations.append(f"{pdb}:{k}_mismatch({ref_arm}!={other_arm})")
                        break

    return {
        "cross_arm_pass": len(violations) == 0,
        "n_arms": len(arm_names),
        "n_violations": len(violations),
        "sample_violations": violations[:12],
    }
