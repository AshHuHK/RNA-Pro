#!/usr/bin/env python3
"""Zero-Variance Same-Coordinate Stage-2 ConfidenceHead Evaluator (`frozen_v1` vs `nat125`) on D=2025H2 (23/23).

Guarantees 0-bit coordinate variance:
  1. Loads the EXACT FROZEN Stage-1 `Flagship@2500` `pred_coords [5, N_atom, 3]` from `eval_stage1_d2025h2/predictions/...`,
     verifying SHA-256 of EVERY `.npz` file against Stage-1 `infer_manifest.json`!
  2. Recomputes deterministic FP32 trunk (`s_in, s_star, z_diff, contact`) with ZERO GT access (`include_gt_labels=False`)
     and identical `MSADrawTape` (`D2025H2|{pdb}|RNA_MSA_ON`).
  3. Scores the EXACT SAME frozen `pred_coords` with BOTH `frozen_v1` AND `nat125`:
       - ASSERTS `max_abs_diff(rscores_frozen_v1, stage1_rscores) < 1e-5` (cryptographic parity with Stage-1!).
  4. Saves an `eval_t001.py`-compatible `flagship_beta_s2500_nat125_d2025h2_msa_on_eval.json` (plus frozen `.npz` copies
     verified bit-exact on `pred_coords`), runs the full 20-gate + pairwise concordance + Top-1 comparison, and emits
     the single pre-registered decision (`ADOPT nat125` vs `RETAIN frozen_v1`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics as stat
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("LAYERNORM_TYPE", "torch")

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
V1 = ROOT / "work_protenix_v1_0630_20261226"
V2 = V1 / "v2_clean"
P2 = ROOT / "work_phase2_20261225"
WORK_V2 = ROOT / "work_protenix_v2_rna_20261224"
OMNI_WORK = WORK_V2 / "omniv21_work"
T001_ROOT = ROOT / "work_nodeB/T001_highcap_msa_rfm"
D_MSA_DIR = V2 / "dev_post_waveB/d2025h2_rna_msa"
FLAGSHIP_DIR = Path(__file__).resolve().parent

for _p in (
    str(FLAGSHIP_DIR),
    str(T001_ROOT / "code"),
    str(V1 / "v1_core"),
    str(V1 / "v1_eval"),
    str(P2 / "p2_core"),
    str(P2 / "p2_data"),
    str(WORK_V2),
    str(OMNI_WORK),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protenix.model import sample_confidence as conf  # noqa: E402
from protenix.model.protenix import update_input_feature_dict  # noqa: E402

from audit_stage1_3arm import eval_20_gates, load_and_verify_arm, verify_same_tape  # noqa: E402
from eval_t001 import _summarize  # noqa: E402
from m0_rna_msa_eval import MSADrawTape  # noqa: E402
from omniv21_modules import extract_rna_token_mask  # noqa: E402
from t001_dataset import T001BioassemblyFeaturizer, T001RFMPriorProvider  # noqa: E402
from t001_model import T001Model  # noqa: E402
from v1_host_loader import enforce_fp32_no_tf32, load_frozen_protenix_host  # noqa: E402


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _move_to_dev(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_to_dev(v, dev) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_dev(v, dev) for v in obj]
    return obj


def _pairwise_concordance(rscores: List[float], vals: List[float], min_gap: float = 0.005) -> Tuple[int, int]:
    ok = tot = 0
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            if abs(vals[i] - vals[j]) >= min_gap:
                tot += 1
                if (vals[i] > vals[j] and rscores[i] > rscores[j]) or (vals[j] > vals[i] and rscores[j] > rscores[i]):
                    ok += 1
    return ok, tot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base_ckpt", type=Path, required=True)
    ap.add_argument("--conf_ckpt", type=Path, required=True)
    ap.add_argument("--stage1_eval_json", type=Path, required=True)
    ap.add_argument("--m_eval_json", type=Path, required=True)
    ap.add_argument("--c_eval_json", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="flagship_beta_s2500_nat125_d2025h2_msa_on")
    ap.add_argument("--panel", type=Path, default=V1 / "manifests/dev_2025h2_panel.jsonl")
    ap.add_argument("--banned_pdbs", type=Path, default=V1 / "manifests/banned_template_pdbs_250630.json")
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True)
    enforce_fp32_no_tf32()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

    device = torch.device("cuda:0")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = args.out_dir / "predictions" / args.tag
    pred_dir.mkdir(parents=True, exist_ok=True)

    panel = [json.loads(l) for l in args.panel.open() if l.strip()]
    panel_sha = _sha256(args.panel)
    for r in panel:
        assert str(r.get("release_date", "")) < "2026-01-01", f"CRITICAL E=2026 VIOLATION: {r['pdb_id']}"
    panel_by_pdb = {r["pdb_id"].lower(): r for r in panel}

    s1_eval = json.loads(args.stage1_eval_json.read_text())
    assert s1_eval["panel_sha256"] == panel_sha
    assert (s1_eval["n_cycle"], s1_eval["n_sample"], s1_eval["n_step"]) == (10, 5, 200)
    s1_recs = s1_eval["records"]
    assert len(s1_recs) == 23

    banned = json.loads(args.banned_pdbs.read_text())
    rfm_provider = T001RFMPriorProvider(mode="dev_eval")
    featurizer = T001BioassemblyFeaturizer(
        rfm_provider=rfm_provider,
        banned_template_pdbs=banned,
        rna_msa_index_json=D_MSA_DIR / "rna_sequence_to_pdb_chains.json",
        rna_msa_raw_dir=D_MSA_DIR / "msas",
        enable_prot_msa=True,
        enable_prot_template=True,
        enable_rna_msa=True,
        rna_msa_drop_prob=0.0,
        rfm_drop_prob=0.0,
        rfm_corrupt_prob=0.0,
        stage="eval",
        ref_pos_augment=False,
    )

    host, cfg, host_sha = load_frozen_protenix_host(
        "protenix_base_20250630_v1.0.0", device, n_cycle=10, n_sample=5, n_step=200
    )
    cfg.use_msa = True
    cfg.use_rna_msa = True
    cfg.use_template = True
    base_ck = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    model = T001Model(host, use_rfm_branch=bool(base_ck.get("use_rfm_branch", True)), prediff_blocks=int(base_ck.get("prediff_blocks", 2)))
    assert base_ck["frozen_sha256"] == model.frozen_sha256
    model.load_trainable_state_dict(base_ck["ema"])
    model.set_eval_mode()

    frozen_head_sd = {k: v.detach().cpu().clone() for k, v in host.confidence_head.named_parameters()}
    conf_ck = torch.load(args.conf_ckpt, map_location="cpu", weights_only=False)
    nat125_head_sd = conf_ck["ema"]
    assert set(nat125_head_sd.keys()) == set(frozen_head_sd.keys()), "ConfidenceHead state_dict key mismatch!"

    def _load_head(sd: Dict[str, torch.Tensor]) -> None:
        pmap = dict(host.confidence_head.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                pmap[k].copy_(v.to(device=pmap[k].device, dtype=pmap[k].dtype))

    new_scored_recs: List[Dict[str, Any]] = []
    manifest_recs: List[Dict[str, Any]] = []
    max_frozen_rk_diff = 0.0
    switches: List[Dict[str, Any]] = []

    with torch.no_grad():
        for idx, s1_r in enumerate(s1_recs, 1):
            pdb = s1_r["pdb_id"].lower()
            pr = panel_by_pdb[pdb]
            t0 = time.perf_counter()

            # Load EXACT frozen Stage-1 predicted coordinates & verify SHA-256!
            s1_npz = Path(s1_r["pred_npz"])
            assert _sha256(s1_npz) == s1_r["pred_npz_sha256"], f"Stage-1 npz SHA drift on {pdb}!"
            with np.load(s1_npz, allow_pickle=False) as z:
                xyz_np = z["pred_coords"].astype(np.float32)
                s1_rscores = z["ranking_scores"].astype(np.float64).tolist()
            xyz = torch.from_numpy(xyz_np).to(device)

            bio = featurizer.load_bioassembly(Path(pr["bioassembly_pkl"]))
            samp = featurizer.build_sample(
                bio, domain=pr["domain"], slot_seed_tag=f"eval|{pdb}",
                crop_size=10000, full_max_tokens=10000, training=False,
                rnp_interface_safe_crop=False, force_rna_msa=True, include_gt_labels=False,
            )
            assert samp["input_sha256"] == s1_r["input_sha256"], f"Input SHA drift on {pdb}!"
            ifd = update_input_feature_dict(host.relative_position_encoding.generate_relp(_move_to_dev(samp["input_feature_dict"], device)))
            L = len(ifd["token_index"])
            rna_tok = extract_rna_token_mask(ifd, L)
            chain = ifd["asym_id"]
            msa_key = f"D2025H2|{pdb}|RNA_MSA_ON"
            assert msa_key == s1_r["msa_tape_key"]
            mc = host.msa_module.msa_configs
            msa_tape = MSADrawTape(len(ifd["msa"]), 10, msa_key, mc.get("test_cutoff", 16384), mc.get("test_lowerb", 1))
            chunk_sz = 128 if L > 640 else None
            cond = {
                "rfm_pair": samp["cond_2d"]["rfm_pair"].to(device) if samp["cond_2d"]["rfm_pair"] is not None else None,
                "rfm_valid": samp["cond_2d"]["rfm_valid"].to(device) if samp["cond_2d"]["rfm_valid"] is not None else None,
                "rna_2d_available": bool(samp["cond_2d"]["rna_2d_available"]),
            }

            with torch.autocast(device_type="cuda", enabled=False):
                ctx = model.encode_2d(rna_tok, chain, has_protein_context=samp["orig_has_protein"], cond=cond)
                s_in, s_star, z_st = model.forward_trunk(
                    ifd, ctx, n_cycle=10, train_grad=False, use_bf16_trunk=False,
                    depth_feat=samp["depth_feat"], msa_tape=msa_tape, chunk_size=chunk_sz,
                )
                z_diff = model.refine_pair(z_st, rna_tok, ctx)
                contact = conf.compute_contact_prob(
                    distogram_logits=host.distogram_head(z_diff),
                    **conf.get_bin_params(cfg.loss.distogram),
                )

                def _score_current_head() -> List[float]:
                    pl, pa, pd, _ = host.run_confidence_head(
                        input_feature_dict=ifd, s_inputs=s_in.float(), s_trunk=s_star, z_trunk=z_diff,
                        pair_mask=None, x_pred_coords=xyz, triangle_multiplicative="torch",
                        triangle_attention="torch", inplace_safe=False, chunk_size=chunk_sz,
                    )
                    sums, _ = conf.compute_full_data_and_summary(
                        configs=cfg, pae_logits=pa, plddt_logits=pl, pde_logits=pd, contact_probs=contact,
                        token_asym_id=chain, token_has_frame=ifd["has_frame"], atom_coordinate=xyz,
                        atom_to_token_idx=ifd["atom_to_token_idx"], atom_is_polymer=1 - ifd["is_ligand"],
                        N_recycle=10, interested_atom_mask=None, return_full_data=False,
                        mol_id=None, elements_one_hot=None,
                    )
                    return [float(sums[i]["ranking_score"]) for i in range(5)]

                # 1. Verify exact reproduction of Stage-1 frozen_v1 ranking scores!
                _load_head(frozen_head_sd)
                rk_frozen = _score_current_head()
                rk_diff = max(abs(a - b) for a, b in zip(rk_frozen, s1_rscores))
                max_frozen_rk_diff = max(max_frozen_rk_diff, rk_diff)
                assert rk_diff < 1e-5, f"Stage-1 frozen_v1 reproduction mismatch on {pdb}: {rk_diff} ({rk_frozen} vs {s1_rscores})"

                # 2. Score EXACT SAME coordinates with nat125!
                _load_head(nat125_head_sd)
                rk_nat = _score_current_head()
                assert all(np.isfinite(rk_nat))

            new_top1 = int(np.argmax(rk_nat))
            npz_out = pred_dir / f"{pdb}.npz"
            np.savez_compressed(npz_out, pred_coords=xyz_np, ranking_scores=np.asarray(rk_nat, dtype=np.float64))
            npz_out_sha = _sha256(npz_out)

            # Reuse EXACT Stage-1 sample geometry metrics (0-bit coordinate variance!) with updated ranking_score & top1!
            new_samps = []
            for s_i, sm in enumerate(s1_r["samples"]):
                sm_copy = dict(sm)
                sm_copy["ranking_score"] = float(rk_nat[s_i])
                new_samps.append(sm_copy)

            new_rec = {k: v for k, v in s1_r.items() if k not in ("ranking_scores", "top1_idx", "top1", "samples", "pred_npz", "pred_npz_sha256", "seconds")}
            new_rec.update({
                "ranking_scores": rk_nat,
                "top1_idx": new_top1,
                "top1": new_samps[new_top1],
                "samples": new_samps,
                "pred_npz": str(npz_out),
                "pred_npz_sha256": npz_out_sha,
                "stage1_pred_npz_sha256": s1_r["pred_npz_sha256"],
                "frozen_v1_rk_max_diff": rk_diff,
                "seconds": round(time.perf_counter() - t0, 1),
            })
            new_scored_recs.append(new_rec)
            manifest_recs.append({k: v for k, v in new_rec.items() if k not in ("top1", "mean5", "samples")})

            if new_top1 != s1_r["top1_idx"]:
                switches.append({
                    "pdb": pdb, "domain": pr["domain"], "novel": bool(pr["novel_vs_abc_block"]),
                    "old_idx": s1_r["top1_idx"], "new_idx": new_top1,
                    "d_rna": round(new_rec["top1"]["rna_lddt"] - s1_r["top1"]["rna_lddt"], 5),
                    "d_if": round(new_rec["top1"]["iface_lddt"] - s1_r["top1"]["iface_lddt"], 5) if pr["domain"] == "RNP" else None,
                    "d_prot": round(new_rec["top1"]["prot_lddt"] - s1_r["top1"]["prot_lddt"], 5) if pr["domain"] == "RNP" else None,
                    "d_cplx": round(new_rec["top1"]["complex_lddt"] - s1_r["top1"]["complex_lddt"], 5),
                })

            print(
                f"[STAGE2-EVAL] ({idx:2d}/23) {pdb} [{pr['domain']:3s} L={L:4d}] "
                f"froz_diff={rk_diff:.1e} top1: #{s1_r['top1_idx']}->#{new_top1} "
                f"RNA={s1_r['top1']['rna_lddt']:.4f}->{new_rec['top1']['rna_lddt']:.4f}"
                + (f" IF={s1_r['top1']['iface_lddt']:.4f}->{new_rec['top1']['iface_lddt']:.4f}" if pr["domain"] == "RNP" else "")
                + f" ({new_rec['seconds']:.1f}s)",
                flush=True,
            )
            torch.cuda.empty_cache()

    man_p = pred_dir / "infer_manifest.json"
    man_payload = {
        "version": "flagship_stage2_samecoord_infer_v1",
        "tag": args.tag,
        "panel_kind": "d2025h2",
        "panel_path": str(args.panel),
        "panel_sha256": panel_sha,
        "host_sha": host_sha,
        "ckpt": str(args.base_ckpt),
        "ckpt_sha256": _sha256(args.base_ckpt),
        "ckpt_step": int(base_ck["step"]),
        "conf_ckpt": str(args.conf_ckpt),
        "conf_ckpt_sha256": _sha256(args.conf_ckpt),
        "use_rfm_branch": bool(base_ck.get("use_rfm_branch", True)),
        "rna_msa_mode": "on",
        "n_cycle": 10,
        "n_sample": 5,
        "n_step": 200,
        "gt_touched": False,
        "max_frozen_rk_diff": max_frozen_rk_diff,
        "records": manifest_recs,
    }
    man_p.write_text(json.dumps(man_payload, indent=2) + "\n")

    summary = _summarize(new_scored_recs)
    eval_out_p = args.out_dir / f"{args.tag}_eval.json"
    eval_payload = {
        "version": "t001_eval_scored_v1",
        "infer_manifest_sha256": _sha256(man_p),
        **{k: v for k, v in man_payload.items() if k != "records"},
        "summary": summary,
        "records": new_scored_recs,
    }
    eval_out_p.write_text(json.dumps(eval_payload, indent=2) + "\n")

    # Run full 20-gate audit + same-coordinate comparison!
    groups = {
        f"{dom}_{g}": [r["pdb_id"].lower() for r in panel if r["domain"] == dom and (g == "all" or bool(r["novel_vs_abc_block"]) == (g == "novel"))]
        for dom in ("RNA", "RNP")
        for g in ("all", "old", "novel")
    }
    arm_m = load_and_verify_arm("M=Raw+MSA", args.m_eval_json, panel, panel_sha)
    arm_c = load_and_verify_arm("C=T001@2000", args.c_eval_json, panel, panel_sha)
    arm_f1 = load_and_verify_arm("F1=Flagship@2500(frozen_v1)", args.stage1_eval_json, panel, panel_sha)
    arm_f2 = load_and_verify_arm("F2=Flagship@2500(nat125)", eval_out_p, panel, panel_sha)
    verify_same_tape("F2", arm_f2, "F1", arm_f1)
    verify_same_tape("F2", arm_f2, "M", arm_m)

    g_f1_m = eval_20_gates("F1-M", arm_f1, arm_m, groups)
    g_f2_m = eval_20_gates("F2-M", arm_f2, arm_m, groups)
    g_f2_c = eval_20_gates("F2-C", arm_f2, arm_c, groups)

    # Pairwise concordance & Top-1 deltas (F2 - F1 on exact same coords!)
    conc = {}
    for label, pdbs, metric in (
        ("PureRNA", groups["RNA_all"], "rna_lddt"),
        ("RNP_RNA", groups["RNP_all"], "rna_lddt"),
        ("RNP_IF", groups["RNP_all"], "iface_lddt"),
        ("RNP_Prot", groups["RNP_all"], "prot_lddt"),
        ("RNP_Cplx", groups["RNP_all"], "complex_lddt"),
    ):
        ok1 = tot1 = ok2 = tot2 = 0
        for p in pdbs:
            v = [s[metric] for s in arm_f1["by_pdb"][p]["samples"]]
            a, b = _pairwise_concordance(arm_f1["by_pdb"][p]["ranking_scores"], v)
            ok1 += a; tot1 += b
            a, b = _pairwise_concordance(arm_f2["by_pdb"][p]["ranking_scores"], v)
            ok2 += a; tot2 += b
        d_t1 = stat.mean(arm_f2["by_pdb"][p]["top1"][metric] - arm_f1["by_pdb"][p]["top1"][metric] for p in pdbs)
        conc[label] = {
            "frozen_v1_top1": round(stat.mean(arm_f1["by_pdb"][p]["top1"][metric] for p in pdbs), 5),
            "nat125_top1": round(stat.mean(arm_f2["by_pdb"][p]["top1"][metric] for p in pdbs), 5),
            "delta_top1": round(d_t1, 5),
            "frozen_v1_pairAcc": round(ok1 / max(1, tot1), 4),
            "nat125_pairAcc": round(ok2 / max(1, tot2), 4),
            "n_pairs": tot1,
        }

    # Pre-registered adoption rule:
    # Adopt nat125 ONLY IF (a) it does NOT reduce 20-gate passes vs M, AND (b) net positive across primary Top-1 metrics
    # without harming Prot/Cplx beyond -0.002 or PureRNA beyond -0.002!
    f1_pass = int(g_f1_m["total_passed"].split("/")[0])
    f2_pass = int(g_f2_m["total_passed"].split("/")[0])
    primary_gain = conc["PureRNA"]["delta_top1"] + conc["RNP_RNA"]["delta_top1"] + conc["RNP_IF"]["delta_top1"]
    no_prot_harm = conc["RNP_Prot"]["delta_top1"] >= -0.002 and conc["RNP_Cplx"]["delta_top1"] >= -0.002
    no_rna_harm = conc["PureRNA"]["delta_top1"] >= -0.002
    adopt = (f2_pass >= f1_pass) and ((f2_pass > f1_pass) or (primary_gain > 0.001)) and no_prot_harm and no_rna_harm
    verdict = "ADOPT_NAT125" if adopt else "RETAIN_FROZEN_V1"

    comp_out = {
        "version": "flagship_stage2_samecoord_comparison_v1",
        "max_frozen_rk_diff": max_frozen_rk_diff,
        "n_top1_switches": len(switches),
        "switches": switches,
        "concordance_and_top1": conc,
        "gates_F1_vs_M": g_f1_m["total_passed"],
        "gates_F2_vs_M": g_f2_m["total_passed"],
        "gates_F2_vs_C": g_f2_c["total_passed"],
        "verdict": verdict,
        "comparisons": {"F1-M": g_f1_m, "F2-M": g_f2_m, "F2-C": g_f2_c},
    }
    comp_p = args.out_dir / "stage2_samecoord_comparison.json"
    comp_p.write_text(json.dumps(comp_out, indent=2) + "\n")
    print(f"\n=== STAGE-2 SAME-COORDINATE VERDICT: {verdict} ===")
    print(f"  max_frozen_rk_diff={max_frozen_rk_diff:.2e} | switches={len(switches)}/23")
    print(f"  gates vs M: frozen_v1={g_f1_m['total_passed']} -> nat125={g_f2_m['total_passed']} | F2 vs C={g_f2_c['total_passed']}")
    for k, v in conc.items():
        print(f"  {k:10s}: {v['frozen_v1_top1']:.5f} -> {v['nat125_top1']:.5f} ({v['delta_top1']:+.5f}) | pairAcc {v['frozen_v1_pairAcc']:.3f} -> {v['nat125_pairAcc']:.3f} (n={v['n_pairs']})")
    if switches:
        print("  Switches:")
        for sw in switches:
            print(f"    {sw}")
    print(f"  SAVED -> {eval_out_p} & {comp_p}", flush=True)


if __name__ == "__main__":
    main()
