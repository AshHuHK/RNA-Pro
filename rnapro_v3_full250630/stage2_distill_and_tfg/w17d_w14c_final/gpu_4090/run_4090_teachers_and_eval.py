#!/usr/bin/env python3
"""W17d Dual RTX 4090 (24 GB) GPU Verification Runner:
  Phase 1 (parallel GPU 0 + GPU 1):
    - GPU 0: generate_stage2_rfam_teacher_v3.py on RF00167 (smoke_ckpt_step_0002, ratio=0.25 from W17d authority)
    - GPU 1: generate_stage2_tfg_teacher_v3.py on W15 ROSTER['tfg'] (RNAPZ11, ADD71, TRNAPH, NEIL1; ratio=0.25)
  Phase 2 (CPU):
    - build_stage2_mixed_schedule_v3.py -> genuine W17d 3-step / 26-slot signed schedule (NON_PRODUCTION_DEBUG_w17d_plan)
  Phase 3 (parallel GPU 0 + GPU 1):
    - GPU 0 & GPU 1 independent deterministic FP32 eval_flagship_v3_j2_v1_4.py on 6u79 (10 cycles, 5 samples, 200 steps)
    - Strict 11/11 array byte-for-byte parity check (max_abs == 0.0 A) + transparent cross-hardware comparison vs H800 eval_03!

ZERO `assert` statements (`python -O` resilient).
Honest VRAM & parent disclosure (NEXT391 #3/#4):
  - Historical C-W1-6 2x H800 3-step student dry-run (`384/384`) recorded peak_alloc_gib_by_rank:
    step1=[8.03, 21.85], step2=[25.03, 27.10], step3=[28.50, 27.10] (> RTX 4090 24 GB).
  - 512/512 2x H800 student peak VRAM and step time are currently UNMEASURED (reserved for authorized 2x H800 window).
  - Debug parent remains smoke_ckpt_step_0002 (rnet2_max_rms_ratio=0.25); Step 2,500 is ONLY a scheduled machine window,
    never automatically treated as a debug parent.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HUB = Path("/inspire/ssd/project/sais-bio/public/protein_team/xiangwenkai/zh/rnapro_v3_6xh800_20261229")
W17B = HUB / "node4090/w17d_w14c_512_student_entry_closure"
CW16 = HUB / "nodeC_wave1/c_w1_6_w14c_stage2_closure"
SRC = W17B / "src"
OUT_ROOT = W17B / "gpu_4090"
PY = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix/bin/python")
PT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai/Protenix_v3")
RT = Path("/inspire/ssd/project/sais-bio/public/Protein/data/AI_Models/protenix_v1_dataset")
PRE = "NON_PRODUCTION_DEBUG_"

if str(PT) not in sys.path:
    sys.path.insert(0, str(PT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import stage2_s2fix369_core as core
import w14c_authority as wa


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"W17B_GPU4090_FAIL: {msg}")


def base_env(cuda_dev: str) -> Dict[str, str]:
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": cuda_dev,
        "PROTENIX_ROOT_DIR": str(RT),
        "PYTHONPATH": f"{PT}:{SRC}",
        "PYTHONHASHSEED": "0",
        "NVIDIA_TF32_OVERRIDE": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "LAYERNORM_TYPE": "torch",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "NUMPY_MADVISE_HUGEPAGE": "0",
        "HOME": str(W17B / "ops/home"),
        "TMPDIR": str(W17B / "ops/tmp"),
        "TEMP": str(W17B / "ops/tmp"),
        "TMP": str(W17B / "ops/tmp"),
    })
    env.pop("PYTHONOPTIMIZE", None)
    return env


def run_cmd(label: str, cmd: List[str], env: Dict[str, str], log_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"[{label}] START: {' '.join(cmd[:6])} ...", flush=True)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    elapsed = time.perf_counter() - t0
    log_path.write_text(f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nELAPSED_S: {elapsed:.2f}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n", encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] failed rc={proc.returncode} (see {log_path}):\n{proc.stderr[-1500:]}")
    print(f"[{label}] PASS in {elapsed:.1f}s", flush=True)
    return {"label": label, "rc": 0, "elapsed_s": round(elapsed, 2), "log_path": str(log_path), "log_sha256": core.sha256_file(log_path)}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse_existing_teachers", action="store_true")
    cli_args = ap.parse_args()

    auth = wa.step2()
    auth_sha = auth["authority_sha256"]
    ratio = wa.require_rnet2_max_rms_ratio(auth)
    print(f"[W17d GPU4090] Verified W17d authority={auth_sha[:16]} ratio={ratio}", flush=True)

    # Fresh clean output directories
    rfam_dir = OUT_ROOT / (PRE + "rfam_teacher")
    tfg_dir = OUT_ROOT / (PRE + "tfg_teacher")
    plan_dir = OUT_ROOT / (PRE + "w17d_plan")
    ev0_dir = OUT_ROOT / (PRE + "eval_6u79_gpu0")
    ev1_dir = OUT_ROOT / (PRE + "eval_6u79_gpu1")
    dirs_to_check = (plan_dir, ev0_dir, ev1_dir) if cli_args.reuse_existing_teachers else (rfam_dir, tfg_dir, plan_dir, ev0_dir, ev1_dir)
    for d in dirs_to_check:
        check(not d.exists(), f"Output dir already exists (clean run required): {d}")

    common_auth = [
        "--authority_json", str(wa.A),
        "--expected_authority_sha256", auth_sha,
        "--unsafe_debug_only", "1",
        "--allow_step0_debug", "0",
        "--enable_tbm", "0",
        "--expected_confidence_head_sha256", wa.HEAD,
    ]
    parent_args = [
        "--ckpt_path", str(wa.PAR / "ema_eval.pt"),
        "--expected_parent_ema_sha256", wa.EMA,
        "--expected_parent_step", "2",
        "--expected_parent_arm", wa.ARM,
        "--rnet2_max_rms_ratio", str(ratio),
    ]

    # Phase 1: Parallel Rfam (GPU 0) & TFG (GPU 1) teacher generation
    rfam_cmd = [
        str(PY), "-B", str(SRC / "generate_stage2_rfam_teacher_v3.py"),
        *common_auth, *parent_args,
        "--n_cycle", "4", "--n_step", "200", "--n_sample", "4",
        "--rfam_acs", ",".join(auth["roster"]["rfam"]),
        "--seed_prefix", auth["seed_prefix"]["rfam"],
        "--out_dir", str(rfam_dir),
    ]
    tfg_cmd = [
        str(PY), "-B", str(SRC / "generate_stage2_tfg_teacher_v3.py"),
        *common_auth, *parent_args,
        "--n_cycle", "4", "--n_step", "200", "--dance_replicas", "4",
        "--hint_ids", ",".join(auth["roster"]["tfg"]),
        "--seed_prefix", auth["seed_prefix"]["tfg"],
        "--tfg_msa_manifest", str(wa.W15),
        "--expected_tfg_msa_manifest_sha256", wa.ON,
        "--out_dir", str(tfg_dir),
    ]

    rfam_man = rfam_dir / (PRE + "rfam_teacher_manifest_shard0.jsonl")
    rfam_sum = rfam_dir / (PRE + "rfam_teacher_summary_shard0.json")
    tfg_man = tfg_dir / (PRE + "tfg_teacher_manifest_shard0.jsonl")
    tfg_sum = tfg_dir / (PRE + "tfg_teacher_summary_shard0.json")

    if cli_args.reuse_existing_teachers and rfam_man.is_file() and rfam_sum.is_file() and tfg_man.is_file() and tfg_sum.is_file():
        rfam_log = OUT_ROOT / (PRE + "rfam_gpu0.log")
        tfg_log = OUT_ROOT / (PRE + "tfg_gpu1.log")
        def _parse_elapsed(lp: Path) -> float:
            for ln in lp.read_text(encoding="utf-8").splitlines()[:10]:
                if ln.startswith("ELAPSED_S:"):
                    return float(ln.split(":", 1)[1].strip())
            raise RuntimeError(f"ELAPSED_S missing in {lp}")
        r_rfam = {"label": "rfam_gpu0", "rc": 0, "elapsed_s": _parse_elapsed(rfam_log), "log_path": str(rfam_log), "log_sha256": core.sha256_file(rfam_log), "reused_from_same_w17d_run": True}
        r_tfg = {"label": "tfg_gpu1", "rc": 0, "elapsed_s": _parse_elapsed(tfg_log), "log_path": str(tfg_log), "log_sha256": core.sha256_file(tfg_log), "reused_from_same_w17d_run": True}
        print(f"[Phase1] Reusing freshly generated W17d 4090 teachers (rfam_gpu0 {r_rfam['elapsed_s']}s + tfg_gpu1 {r_tfg['elapsed_s']}s)", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_rfam = ex.submit(run_cmd, "rfam_gpu0", rfam_cmd, base_env("0"), OUT_ROOT / (PRE + "rfam_gpu0.log"))
            f_tfg = ex.submit(run_cmd, "tfg_gpu1", tfg_cmd, base_env("1"), OUT_ROOT / (PRE + "tfg_gpu1.log"))
            r_rfam = f_rfam.result()
            r_tfg = f_tfg.result()

    # Verify teacher summaries & manifests
    rfam_sum_obj = core.strict_json_loads(rfam_sum.read_bytes())
    tfg_sum_obj = core.strict_json_loads(tfg_sum.read_bytes())
    wa.check_signature(auth, "rfam", rfam_sum_obj["teacher_signature"])
    wa.check_signature(auth, "tfg", tfg_sum_obj["teacher_signature"])
    check(rfam_sum_obj["conservation_ok"] is True and rfam_sum_obj["batch_sealed"] is True, "rfam summary not sealed")
    check(tfg_sum_obj["conservation_ok"] is True and tfg_sum_obj["batch_sealed"] is True, "tfg summary not sealed")
    check(rfam_sum_obj["authority_sha256"] == auth_sha and tfg_sum_obj["authority_sha256"] == auth_sha, "teacher summary authority_sha256 mismatch")
    check(rfam_sum_obj["package_edition"] == core.PACKAGE_EDITION == tfg_sum_obj["package_edition"], "teacher summary package_edition mismatch")

    rfam_rows = [core.strict_json_loads(ln) for ln in rfam_man.read_text().splitlines() if ln.strip()]
    tfg_rows = [core.strict_json_loads(ln) for ln in tfg_man.read_text().splitlines() if ln.strip()]
    rfam_accept = [r["pdb_id"] for r in rfam_rows if r.get("outcome") == "ACCEPT"]
    tfg_accept = [r["pdb_id"] for r in tfg_rows if r.get("outcome") == "ACCEPT"]
    print(f"[Teachers] rfam_accept={rfam_accept}, tfg_accept={tfg_accept}", flush=True)

    # Phase 2: Build genuine W17c 3-step / 26-slot signed schedule on CPU (only if both sources have >=1 ACCEPT)
    plan_rec: Dict[str, Any] = {"built": False}
    if rfam_accept and tfg_accept:
        plan_dir.mkdir(parents=True, exist_ok=True)
        sched_sub = plan_dir / (PRE + "schedule")
        sha_files = {}
        for tag, mp, sp in [("rfam", rfam_man, rfam_sum), ("tfg", tfg_man, tfg_sum)]:
            m_sha_p = plan_dir / f"{PRE}{tag}_manifest_sha.json"
            s_sha_p = plan_dir / f"{PRE}{tag}_summary_sha.json"
            core.atomic_write_json(m_sha_p, {str(mp): core.sha256_file(mp)})
            core.atomic_write_json(s_sha_p, {str(sp): core.sha256_file(sp)})
            sha_files[tag] = (m_sha_p, s_sha_p)
        sched_cmd = [
            str(PY), "-B", str(SRC / "build_stage2_mixed_schedule_v3.py"),
            *common_auth,
            "--stage_tag", "STAGE2_DEBUG_SMOKE",
            "--total_steps", "3", "--world_size", "2", "--main_per_rank", "4",
            "--verify_real_pkl_bytes", "1", "--force_onehop_on_last_step", "1",
            "--n_cycle_choices", "2,3,4",
            "--rfam_require_geom_gate", "1", "--rfam_allow_repaired_geom_gate", "0", "--smoke_relax_rfam_gate", "0",
            "--seed", "20261231",
            "--rfam_manifests", str(rfam_man), "--expected_rfam_manifest_shas", str(sha_files["rfam"][0]),
            "--rfam_summaries", str(rfam_sum), "--expected_rfam_summary_shas", str(sha_files["rfam"][1]),
            "--tfg_manifests", str(tfg_man), "--expected_tfg_manifest_shas", str(sha_files["tfg"][0]),
            "--tfg_summaries", str(tfg_sum), "--expected_tfg_summary_shas", str(sha_files["tfg"][1]),
            "--out_dir", str(sched_sub),
        ]
        r_sched = run_cmd("schedule_cpu", sched_cmd, base_env(""), plan_dir / (PRE + "schedule.log"))
        s_shas = {
            "schedule": core.sha256_file(sched_sub / (PRE + "stage2_schedule.json")),
            "steps": core.sha256_file(sched_sub / (PRE + "stage2_steps.jsonl")),
            "source": core.sha256_file(sched_sub / (PRE + "source.json")),
        }
        plan_rec = {
            "built": True,
            "schedule_dir": str(sched_sub),
            "shas": s_shas,
            "run": r_sched,
        }
        core.atomic_write_json(plan_dir / (PRE + "schedule_receipt.json"), {
            "NON_PRODUCTION_DEBUG": True,
            "production_authorized": False,
            "authority_sha256": auth_sha,
            **plan_rec,
        })

    # Phase 3: Parallel independent dual-4090 deterministic FP32 eval on 6u79!
    ev0_dir.mkdir(parents=True, exist_ok=True)
    ev1_dir.mkdir(parents=True, exist_ok=True)
    ev0_cmd = [str(PY), "-B", str(SRC / "eval_flagship_v3_j2_v1_4.py"), *wa.eval_cli(ev0_dir, device="cuda:0")]
    ev1_cmd = [str(PY), "-B", str(SRC / "eval_flagship_v3_j2_v1_4.py"), *wa.eval_cli(ev1_dir, device="cuda:0")]

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_ev0 = ex.submit(run_cmd, "eval6u79_gpu0", ev0_cmd, base_env("0"), OUT_ROOT / (PRE + "eval6u79_gpu0.log"))
        f_ev1 = ex.submit(run_cmd, "eval6u79_gpu1", ev1_cmd, base_env("1"), OUT_ROOT / (PRE + "eval6u79_gpu1.log"))
        r_ev0 = f_ev0.result()
        r_ev1 = f_ev1.result()

    # Verify 11/11 arrays byte-identical between RTX 4090 GPU 0 and GPU 1!
    sum0 = core.strict_json_loads((ev0_dir / (PRE + "w14c_6u79_summary.json")).read_bytes())
    sum1 = core.strict_json_loads((ev1_dir / (PRE + "w14c_6u79_summary.json")).read_bytes())
    rec0, = sum0["records"]
    rec1, = sum1["records"]
    check(sum0["model_meta"]["rnet2_max_rms_ratio_hex"] == ratio.hex() == sum1["model_meta"]["rnet2_max_rms_ratio_hex"], "eval ratio mismatch")
    check(sum0["model_meta"]["confidence_head_sha256"] == wa.HEAD == sum1["model_meta"]["confidence_head_sha256"], "eval head mismatch")

    npz0_p = Path(rec0["pred_npz"])
    npz1_p = Path(rec1["pred_npz"])
    npz0_sha = core.sha256_file(npz0_p)
    npz1_sha = core.sha256_file(npz1_p)
    check(npz0_sha == rec0["pred_npz_sha256"] and npz1_sha == rec1["pred_npz_sha256"], "pred_npz sha mismatch")

    arr_parity = {}
    with np.load(npz0_p, allow_pickle=False) as z0, np.load(npz1_p, allow_pickle=False) as z1:
        keys0 = sorted(z0.files)
        keys1 = sorted(z1.files)
        check(keys0 == keys1 and len(keys0) == 11, f"Expected 11 arrays, got {len(keys0)} vs {len(keys1)}")
        for k in keys0:
            a0, a1 = z0[k], z1[k]
            eq = (a0.dtype == a1.dtype and a0.shape == a1.shape and a0.tobytes() == a1.tobytes())
            max_abs = float(np.max(np.abs(a0.astype(np.float64) - a1.astype(np.float64)))) if np.issubdtype(a0.dtype, np.number) else 0.0
            check(eq and max_abs == 0.0, f"4090 GPU0 vs GPU1 mismatch on array {k}: eq={eq} max_abs={max_abs}")
            arr_parity[k] = {"dtype": str(a0.dtype), "shape": list(a0.shape), "byte_identical": True, "max_abs": max_abs}
        coords_4090 = z0["pred_coords"].copy()

    # Transparent cross-hardware comparison vs Node C H800 eval_03 (read-only)
    h800_npz = CW16 / "parent/NON_PRODUCTION_DEBUG_eval_03_gpu0/predictions/NON_PRODUCTION_DEBUG_w14c_6u79/NON_PRODUCTION_DEBUG_6u79.npz"
    cross_hw: Dict[str, Any] = {"h800_ref_present": h800_npz.is_file()}
    if h800_npz.is_file():
        with np.load(h800_npz, allow_pickle=False) as zh:
            coords_h800 = zh["pred_coords"]
            cross_hw["h800_pred_npz_sha256"] = core.sha256_file(h800_npz)
            cross_hw["coord_max_abs_diff_4090_vs_h800_angstrom"] = float(np.max(np.abs(coords_4090.astype(np.float64) - coords_h800.astype(np.float64))))
            cross_hw["coord_mean_abs_diff_4090_vs_h800_angstrom"] = float(np.mean(np.abs(coords_4090.astype(np.float64) - coords_h800.astype(np.float64))))

    summary_out = {
        "schema_version": "w17d_gpu4090_verification_v1",
        "NON_PRODUCTION_DEBUG": True,
        "production_authorized": False,
        "generated_utc": dt.datetime.now(tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "authority_sha256": auth_sha,
        "authorized_rnet2_max_rms_ratio": ratio,
        "authorized_rnet2_max_rms_ratio_hex": ratio.hex(),
        "authorized_student_debug_sizes": [list(p) for p in wa.require_allowed_student_debug_sizes(auth)],
        "debug_parent": {"directory": str(wa.PAR), "step": 2, "rnet2_max_rms_ratio": ratio},
        "gpu_hardware": "2x NVIDIA GeForce RTX 4090 24GB",
        "historical_h800_student_vram_attribution": {
            "source_dir": "nodeC_wave1/c_w1_6_w14c_stage2_closure/gpu/NON_PRODUCTION_DEBUG_h800_02_student/NON_PRODUCTION_DEBUG_ddp",
            "historical_student_size": {"crop_size": 384, "full_max_tokens": 384},
            "peak_alloc_gib_by_step_and_rank": [[8.03, 21.85], [25.03, 27.10], [28.50, 27.10]],
            "historical_max_peak_gib": 28.50,
            "exceeds_rtx_4090_24gb": True,
        },
        "student_512_h800_vram_status": "UNMEASURED",
        "h800_student_dryrun_disclosure": (
            "Historical C-W1-6 2x H800 3-step student dry-run was 384/384 with peak_alloc_gib_by_rank "
            "[8.03, 21.85] (step 1), [25.03, 27.10] (step 2), [28.50, 27.10] (step 3) (> RTX 4090 24 GB). "
            "512/512 2x H800 peak VRAM and step latency are UNMEASURED and reserved for an authorized 2x H800 window. "
            "Debug parent remains smoke_ckpt_step_0002 / 0.25; Stage 1 Step 2,500 is ONLY a scheduled machine window, "
            "never automatically treated as a debug parent."
        ),
        "phase1_teachers": {
            "rfam_gpu0": {
                **r_rfam,
                "accept_ids": rfam_accept,
                "outcomes": {r.get("rfam_ac", r.get("pdb_id")): r["outcome"] for r in rfam_rows},
                "manifest_sha256": core.sha256_file(rfam_man),
                "summary_sha256": core.sha256_file(rfam_sum),
            },
            "tfg_gpu1": {
                **r_tfg,
                "accept_ids": tfg_accept,
                "outcomes": {r.get("hint_id", r.get("pdb_id")): r["outcome"] for r in tfg_rows},
                "manifest_sha256": core.sha256_file(tfg_man),
                "summary_sha256": core.sha256_file(tfg_sum),
            },
        },
        "phase2_w17d_schedule": plan_rec,
        "phase3_dual_4090_6u79_eval": {
            "gpu0": {**r_ev0, "pred_npz_sha256": npz0_sha, "n_cycles": len(rec0["trunk_diag"]["rnet2_cycle_audit"]), "rnet2_valid_tokens": rec0["rnet2_stats"]["n_valid_tokens"], "rna_nonq_depth": rec0["rna_nonq_depth"]},
            "gpu1": {**r_ev1, "pred_npz_sha256": npz1_sha, "n_cycles": len(rec1["trunk_diag"]["rnet2_cycle_audit"]), "rnet2_valid_tokens": rec1["rnet2_stats"]["n_valid_tokens"], "rna_nonq_depth": rec1["rna_nonq_depth"]},
            "n_arrays_compared": len(arr_parity),
            "all_11_arrays_byte_identical_gpu0_vs_gpu1": True,
            "pred_coords_max_abs_angstrom_gpu0_vs_gpu1": 0.0,
            "arrays": arr_parity,
            "cross_hardware_vs_h800_eval03": cross_hw,
        },
        "all_passed": True,
    }
    sha = core.atomic_write_json(OUT_ROOT / (PRE + "gpu4090_summary.json"), summary_out)
    print(f"[W17d GPU4090 ALL PASS] summary_sha={sha[:16]} rfam_acc={len(rfam_accept)} tfg_acc={len(tfg_accept)} 6u79_11of11_0.0A=True", flush=True)


if __name__ == "__main__":
    main()
