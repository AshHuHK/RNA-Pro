#!/usr/bin/env python3
"""Phase 5 Card #2B Stage-1b — Exploratory Single-Variable Amplitude Diagnostic Runner (`VJP_RMS_FLOOR = 0.003`).

Hardened per Codex #1 §73/§75 & Codex #2 §71/§73:
  - Already-exposed dev targets ONLY: `9N9C`, `8CBO` (selected post-unblinding from the 3 exposed Stage-1 targets).
  - Runs strictly as OS user `nobody` (UID 65534) with all 3 sealed ref dirs blocked (`0700`); rejects `-O`.
  - Refuses to overwrite any existing output lock or coordinate file.
  - Single variable changed from locked Stage-1 runner `334a8266`: `VJP_RMS_FLOOR = 0.003` (vs `0.01`);
    frozen `sparse_dist_ops.py` (`65d28aad...`) is untouched!
  - Reuses EXACT Stage-1 trunk key `c2b_s1_{pdb}_off` + `msa_seed_tag="s=20261228"` (logging `ctx.msa_tape_sha`)
    so `MSADrawTape` matches Stage-1 bit-for-bit!
  - Verifies on-disk SHAs of Stage-1 `runner`, `ops`, `local_em_ops`, `base_ckpt`, `public_summary`,
    `prelock_v2`, `stage1_blind_lock`, `stage1_eval_report`, and per-set Stage-1 `coords.pt` BEFORE loading;
    asserts exact `tape5_sha256` equality AND exact bit-for-bit `torch.equal(Base_U_raw_repro, Stage1_Base_U_raw)`
    (diff == `0.0`), plus 200-step `TFG_Zero` parity `<= 1e-5` under `floor = 0.003`.
  - Logs BOTH grad-path `L(y)` AND no-grad-path `L(b) -> L(bp)`, `max|y - b|`, per-sample `updated_mask` /
    `fallback_mask`, `pre_nan_to_num_nonfinite_grad_count`, true per-atom cap `atom_cap_A = 2.5 * t_hat` and
    `atom_cap_ratio = applied_dx_peak / (2.5 * t_hat)`, step-199 raw losses vs post-`LocalRel v2` losses,
    and separated `wall_s`, `post_s`, `rerank_s`, `marginal_s = wall_s + post_s + rerank_s` (0 extra network
    forward calls vs Stage-1 `W_early`; 32 extra forward calls vs `Base_U`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh")
P3D = ROOT / "RFM_rnp_exec" / "phase3_rnp_wetlab"
P4D = ROOT / "RFM_rnp_exec" / "phase4_pan_rnp_audit"
P5D = ROOT / "RFM_rnp_exec" / "phase5_rnamsa_and_local"
C2A = ROOT / "RFM_rnp_exec" / "phase5_card2a_local_em"
C2B = ROOT / "RFM_rnp_exec" / "phase5_card2b_sparse_tfg"
for p in (str(P3D), str(P4D), str(P5D), str(C2A), str(C2B)):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_phase5_card2b_stage1 import (
    HUBER_DELTA_A,
    SEALED_DIRS_MUST_BLOCK,
    TARGET_SEED_ID,
    VJP_ATOM_CAP_MULT,
    VJP_BUDGET,
    W_EARLY,
    _stock_step,
    build_chunk5_noise_tape,
    build_protenix_noise_schedule,
    resolve_opaque_packet_to_potential,
    select_huber_rerank_idx,
    sha256_file,
    sha256_tensor_dict,
)
from sparse_dist_ops import (
    CopySymmetricDistancePotential,
    batch_atom_rms,
    smooth_trust_region_step,
)

STAGE1B_TARGETS: Tuple[str, ...] = ("9N9C", "8CBO")
STAGE1B_RMS_FLOOR: float = 0.003

EXPECTED_SHAS = {
    "stage1_runner_sha256": "334a8266d1cdb0727021f814c9f36cffd7b29fefceae5d86684455308dc61952",
    "ops_sha256": "65d28aadf487d4efafec772ca57a575041d00c00c2b551c15148c88690b996ba",
    "local_em_ops_sha256": "9d17573b7aaacaf8dd4c5d605ee99b8d81904db2959787e597dfc95af37b92b0",
    "base_ckpt_sha256": "8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599",
    "public_summary_sha256": "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3",
    "stage1_blind_lock_sha256": "f7ebe4d6b42d6ae3b9ed9dd39a11ac06b59e3dc787c413e34759d1c8d87bd867",
    "stage1_eval_report_sha256": "0d80ced6a19f85e0d896c4cbb7d5fa7a906765d5c87b190bba4003a11f968aeb",
    "prelock_v2_sha256": "9863b7dae82dfc45ffa7edd89af2f9043b0fb61a06a4e752671d70e5c0527bdf",
}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


@torch.no_grad()
def run_intact_0_to_199_sparse_vjp_diag(
    predict_fn,
    tape: Dict[str, torch.Tensor],
    potential: Optional[CopySymmetricDistancePotential],
    *,
    mode: str,  # "base", "tfg_zero", "tfg"
    guide_steps: Sequence[int] = W_EARLY,
    vjp_budget: float = VJP_BUDGET,
    rms_floor: float = STAGE1B_RMS_FLOOR,
    atom_cap_mult: float = VJP_ATOM_CAP_MULT,
    n_steps: int = 200,
    record_step_trace: bool = False,
    compare_trace: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Exact intact 0..199 diffusion with grad-path & no-grad-path immediate loss logging (0 extra forwards vs Stage-1)."""
    _require(mode in ("base", "tfg_zero", "tfg"), f"Invalid mode: {mode}")
    noise = tape["schedule"]
    x = (tape["eps0"] * noise[0]).clone().to(torch.float32)
    batch, _, _ = x.shape
    device = x.device
    v = noise.tolist()
    guide_set = set(int(s) for s in guide_steps)
    vjp_logs: List[Dict[str, Any]] = []
    extra_forward_calls = 0
    step_trace: List[torch.Tensor] = []
    max_step_parity_diff = 0.0
    max_step_parity_at = -1
    n_restraints = len(potential.restraints) if potential is not None else 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i in range(n_steps):
        R_mat = tape["rotation"][i]
        t_vec = tape["translation"][i]
        c_vec = x.mean(dim=-2, keepdim=True)
        x = torch.einsum("bij,bnj->bni", R_mat, x - c_vec) + t_vec

        prev, nxt = noise[i], noise[i + 1]
        th = prev * (1.8 if v[i + 1] > 1.0 else 1.0)
        x = x + 1.003 * (th.square() - prev.square()).clamp_min(0.0).sqrt() * tape["eps"][i]
        level = th.expand(batch)

        b = predict_fn(x, level)
        u = _stock_step(x, b, th, nxt)

        if mode in ("tfg_zero", "tfg") and (i in guide_set):
            _require(potential is not None, "Potential required in tfg/tfg_zero mode")
            ts = time.perf_counter()
            fork_devs = [device.index or 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devs), torch.enable_grad():
                z = x.detach().clone().requires_grad_(True)
                y = predict_fn(z, level)
                extra_forward_calls += 1
                ev_pre_grad = potential.evaluate(y)
                loss_sum = ev_pre_grad["loss_per_sample"].sum()
                (g_z_raw,) = torch.autograd.grad(loss_sum, z)
                pre_nonfin_grad_count = int((~torch.isfinite(g_z_raw)).sum().item())
                g_z = torch.nan_to_num(g_z_raw.detach(), nan=0.0, posinf=0.0, neginf=0.0)

            ev_pre_nograd = potential.evaluate(b.detach())
            max_abs_y_minus_b = float((y.detach() - b.detach()).abs().max().item())

            dx_prop, prop_meta = smooth_trust_region_step(
                g_z, th=float(th), vjp_budget=vjp_budget, rms_floor=rms_floor, atom_cap_mult=atom_cap_mult
            )
            dx = torch.zeros_like(dx_prop) if mode == "tfg_zero" else dx_prop

            ok = torch.isfinite(dx).flatten(1).all(1)
            use = ok & dx.ne(0).flatten(1).any(1)
            n_nonfinite_cand = n_fb = 0
            if use.any():
                xp = torch.where(use[:, None, None], x + dx, x)
                bp = predict_fn(xp, level)
                extra_forward_calls += 1
                cand = _stock_step(xp, bp, th, nxt)
                good = torch.isfinite(cand).flatten(1).all(1)
                upd_mask = use & good
                fb_mask = use & (~good)
                n_nonfinite_cand = n_fb = int(fb_mask.sum().item())
                x_next = torch.where(upd_mask[:, None, None], cand, u)
                dx_applied = torch.where(upd_mask[:, None, None], dx, torch.zeros_like(dx))
                y_post = torch.where(upd_mask[:, None, None], bp, b)
                ev_post_nograd = potential.evaluate(y_post.detach())
            else:
                upd_mask = torch.zeros((batch,), dtype=torch.bool, device=device)
                fb_mask = torch.zeros((batch,), dtype=torch.bool, device=device)
                x_next = u
                dx_applied = torch.zeros_like(dx)
                ev_post_nograd = ev_pre_nograd

            vjp_s = time.perf_counter() - ts
            applied_rms = batch_atom_rms(dx_applied).detach().cpu().tolist()
            applied_peak = dx_applied.norm(dim=-1).amax(dim=-1).detach().cpu().tolist()
            # EXACT per-atom cap from frozen sparse_dist_ops.py:216 (`atom_cap_mult * t_hat`, NOT `* vjp_budget`)!
            atom_cap = float(atom_cap_mult * float(th))
            cap_ratios = [float(pk) / atom_cap if atom_cap > 0 else 0.0 for pk in applied_peak]
            sd_rms = batch_atom_rms(x_next - u).detach().cpu().tolist()

            pre_g_act = [int(q) for q in ev_pre_grad["n_active"].detach().cpu().tolist()]
            pre_ng_act = [int(q) for q in ev_pre_nograd["n_active"].detach().cpu().tolist()]
            post_ng_act = [int(q) for q in ev_post_nograd["n_active"].detach().cpu().tolist()]

            vjp_logs.append(
                {
                    "step": int(i),
                    "sigma": float(prev),
                    "t_hat": float(th),
                    "pre_grad_loss_per_sample": [float(q) for q in ev_pre_grad["loss_per_sample"].detach().cpu().tolist()],
                    "pre_nograd_loss_per_sample": [float(q) for q in ev_pre_nograd["loss_per_sample"].detach().cpu().tolist()],
                    "post_nograd_loss_per_sample": [float(q) for q in ev_post_nograd["loss_per_sample"].detach().cpu().tolist()],
                    "max_abs_y_minus_b": max_abs_y_minus_b,
                    "pre_grad_n_active": pre_g_act,
                    "pre_nograd_n_active": pre_ng_act,
                    "post_nograd_n_active": post_ng_act,
                    "pre_nograd_sat_count": [n_restraints - a for a in pre_ng_act],
                    "post_nograd_sat_count": [n_restraints - a for a in post_ng_act],
                    "pre_nograd_per_restraint_loss": [[float(c) for c in row] for row in ev_pre_nograd["per_restraint_loss"].detach().cpu().tolist()],
                    "post_nograd_per_restraint_loss": [[float(c) for c in row] for row in ev_post_nograd["per_restraint_loss"].detach().cpu().tolist()],
                    "updated_mask": [bool(m) for m in upd_mask.detach().cpu().tolist()],
                    "fallback_mask": [bool(m) for m in fb_mask.detach().cpu().tolist()],
                    "pre_nan_to_num_nonfinite_grad_count": pre_nonfin_grad_count,
                    "g_rms": prop_meta["g_rms"],
                    "proposed_dx_rms": prop_meta["dx_rms"],
                    "applied_dx_rms": [float(q) for q in applied_rms],
                    "applied_dx_peak": [float(q) for q in applied_peak],
                    "atom_cap_A": atom_cap,
                    "atom_cap_ratio": cap_ratios,
                    "step_delta_rms": [float(q) for q in sd_rms],
                    "saturated_frac": prop_meta["saturated_frac"],
                    "n_fallback": n_fb,
                    "n_nonfinite_cand": n_nonfinite_cand,
                    "n_nonfinite_after_fallback": int((~torch.isfinite(x_next).flatten(1).all(1)).sum().item()),
                    "vjp_s": round(vjp_s, 3),
                }
            )
            x = x_next
        else:
            x = u

        if record_step_trace:
            step_trace.append(x.detach().cpu().clone())
        if compare_trace is not None:
            d_i = float((x.detach().cpu() - compare_trace[i]).abs().max().item())
            if not math.isfinite(d_i):
                raise FloatingPointError(f"Nonfinite parity at step {i}")
            if d_i > max_step_parity_diff:
                max_step_parity_diff = d_i
                max_step_parity_at = i

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    finite_flags = [bool(f) for f in torch.isfinite(x).flatten(1).all(1).detach().cpu().tolist()]
    out = {
        "x_final": x.detach().cpu().clone(),
        "finite_per_sample": finite_flags,
        "n_nonfinite": sum(not f for f in finite_flags),
        "vjp_logs": vjp_logs,
        "extra_forward_calls": int(extra_forward_calls),
        "wall_s": float(wall_s),
    }
    if record_step_trace:
        out["step_trace"] = step_trace
    if compare_trace is not None:
        out["max_step_parity_diff_all_200"] = max_step_parity_diff
        out["max_step_parity_at_step"] = max_step_parity_at
    return out


def extract_stage1b_oids_from_stage1_report(stage1_report_path: Path) -> Dict[str, List[str]]:
    """Read the 4 opaque_ids (P1/P2 × Clean/PermNull) per target from the already-unblinded Stage-1
    report (`0d80ced6...`, chmod 0444); verify u & v match and return sorted opaque_id order."""
    _require(sha256_file(stage1_report_path) == EXPECTED_SHAS["stage1_eval_report_sha256"], "Stage-1 eval report SHA mismatch!")
    rep = json.loads(stage1_report_path.read_text())
    out: Dict[str, List[str]] = {}
    for pdb in STAGE1B_TARGETS:
        oids_u = sorted({
            rep["targets"][pdb]["sets"]["u"]["packets"][pid][arm]["opaque_id"]
            for pid in ("P1", "P2") for arm in ("Clean", "PermNull")
        })
        oids_v = sorted({
            rep["targets"][pdb]["sets"]["v"]["packets"][pid][arm]["opaque_id"]
            for pid in ("P1", "P2") for arm in ("Clean", "PermNull")
        })
        _require(len(oids_u) == 4 and oids_u == oids_v, f"{pdb}: expected 4 matching u/v opaque_ids, got u={oids_u} v={oids_v}")
        out[pdb] = oids_u
    return out


def run_cpu_smoke_test() -> Dict[str, Any]:
    """Zero-GPU synthetic regression test as `nobody` (UID 65534), including Codex #1 §75 single-atom cap check."""
    if not __debug__:
        raise RuntimeError("Python -O forbidden.")
    device = torch.device("cpu")
    torch.manual_seed(20261229)

    acl_blocked = None
    if os.getuid() == 65534:
        acl_blocked = {
            p.name: (not os.access(str(p), os.R_OK)) and (not os.access(str(p), os.X_OK))
            for p in SEALED_DIRS_MUST_BLOCK
        }
        _require(all(acl_blocked.values()), f"ACL leak: {acl_blocked}")

    # Verify dependency SHAs on disk!
    _require(sha256_file(C2B / "run_phase5_card2b_stage1.py") == EXPECTED_SHAS["stage1_runner_sha256"], "Stage-1 runner SHA mismatch!")
    _require(sha256_file(C2B / "sparse_dist_ops.py") == EXPECTED_SHAS["ops_sha256"], "ops SHA mismatch!")
    _require(sha256_file(C2A / "local_em_ops.py") == EXPECTED_SHAS["local_em_ops_sha256"], "local_em_ops SHA mismatch!")
    _require(sha256_file(C2B / "stage1_public_packet_summary.json") == EXPECTED_SHAS["public_summary_sha256"], "public_summary SHA mismatch!")
    _require(sha256_file(C2B / "PHASE5_CARD2B_STAGE1B_DIAG_PRELOCK_v2.md") == EXPECTED_SHAS["prelock_v2_sha256"], "prelock_v2 SHA mismatch!")

    # Single-atom cap stress check (Codex #1 §75 Item 2): t_hat=10.0, atom_cap_mult=2.5 -> true cap=25.0, ratio=1.0!
    g_spike = torch.zeros((1, 1000, 3), dtype=torch.float32)
    g_spike[0, 0, 0] = 100.0
    dx_sp, _ = smooth_trust_region_step(g_spike, th=10.0, vjp_budget=VJP_BUDGET, rms_floor=STAGE1B_RMS_FLOOR, atom_cap_mult=VJP_ATOM_CAP_MULT)
    sp_peak = float(dx_sp.norm(dim=-1).amax().item())
    sp_cap = float(VJP_ATOM_CAP_MULT * 10.0)
    sp_ratio = sp_peak / sp_cap
    _require(math.isclose(sp_cap, 25.0, abs_tol=1e-6) and math.isclose(sp_peak, 25.0, abs_tol=1e-4) and math.isclose(sp_ratio, 1.0, abs_tol=1e-4),
             f"Atom cap mismatch: peak={sp_peak} cap={sp_cap} ratio={sp_ratio}")

    sched = build_protenix_noise_schedule(200, device=device)
    t5 = build_chunk5_noise_tape(sched, 5, 24, 99901, device, use_stock_tape=True)

    ent_tok = np.array([0] * 16 + [1] * 8)
    res_tok = np.array(list(range(1, 9)) * 2 + list(range(1, 9)))
    a2t = np.arange(24)
    atom_names = ["CA"] * 16 + ["C1'"] * 8
    fake_pkt = {
        "opaque_id": "pkt_smoke_1b", "denom_k": 5.0,
        "restraints": [
            {"entity_a": 0, "res_a": 2, "atom_a": "CA", "entity_b": 1, "res_b": 3, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
            {"entity_a": 0, "res_a": 5, "atom_a": "CA", "entity_b": 1, "res_b": 6, "atom_b": "C1'", "upper_A": 18.0, "weight": 1.0},
        ],
    }
    pot = resolve_opaque_packet_to_potential(fake_pkt, ent_tok, res_tok, a2t, atom_names, {0: 2, 1: 1})
    target_far = torch.zeros((1, 24, 3), dtype=torch.float32)
    target_far[0, :8, 0] = -25.0; target_far[0, 8:16, 0] = 25.0; target_far[0, 16:, 1] = 35.0
    target_far += torch.linspace(-2.0, 2.0, 24).view(1, 24, 1)

    def synth_predict(x_in: torch.Tensor, lvl: torch.Tensor) -> torch.Tensor:
        w = (lvl / (lvl + 16.0)).view(-1, 1, 1)
        return (1.0 - 0.15 * w) * x_in + (0.15 * w) * target_far

    r_base = run_intact_0_to_199_sparse_vjp_diag(synth_predict, t5, None, mode="base", n_steps=200, record_step_trace=True)
    r_zero = run_intact_0_to_199_sparse_vjp_diag(synth_predict, t5, pot, mode="tfg_zero", rms_floor=STAGE1B_RMS_FLOOR, n_steps=200, compare_trace=r_base["step_trace"])
    r_f010 = run_intact_0_to_199_sparse_vjp_diag(synth_predict, t5, pot, mode="tfg", rms_floor=0.01, n_steps=200)
    r_f003 = run_intact_0_to_199_sparse_vjp_diag(synth_predict, t5, pot, mode="tfg", rms_floor=STAGE1B_RMS_FLOOR, n_steps=200)

    _require(r_zero["max_step_parity_diff_all_200"] == 0.0, "TFG_Zero parity non-zero!")
    _require(r_f003["extra_forward_calls"] == 32, f"Expected 32 extra forward calls vs Base, got {r_f003['extra_forward_calls']}")
    log0 = r_f003["vjp_logs"][0]
    _require(math.isclose(log0["atom_cap_A"], VJP_ATOM_CAP_MULT * log0["t_hat"], rel_tol=1e-6), "log0 atom_cap_A wrong!")
    _require(all(log0["updated_mask"]) and not any(log0["fallback_mask"]), "updated/fallback mask wrong!")
    _require(log0["max_abs_y_minus_b"] == 0.0, f"Unexpected y-b diff: {log0['max_abs_y_minus_b']}")
    _require(float(np.mean(log0["post_nograd_loss_per_sample"])) < float(np.mean(log0["pre_nograd_loss_per_sample"])),
             "Post no-grad loss did not decrease on synthetic convex step!")
    _require(log0["pre_nan_to_num_nonfinite_grad_count"] == 0, "Unexpected nonfinite grad in smoke test!")
    l_base = float(pot.evaluate(r_base["x_final"])["loss_per_sample"].mean().item())
    l_010 = float(pot.evaluate(r_f010["x_final"])["loss_per_sample"].mean().item())
    l_003 = float(pot.evaluate(r_f003["x_final"])["loss_per_sample"].mean().item())
    _require(l_003 < l_010 < l_base, f"Expected l_003 < l_010 < l_base, got {l_003}, {l_010}, {l_base}")

    oids_map = extract_stage1b_oids_from_stage1_report(C2B / "stage1_run_locked" / "stage1_eval_report.json")
    return {
        "uid": os.getuid(),
        "acl_all_3_sealed_dirs_blocked": acl_blocked,
        "dep_shas_verified": True,
        "single_atom_cap_stress_test": {"t_hat": 10.0, "atom_cap_A": sp_cap, "peak_A": round(sp_peak, 6), "ratio": round(sp_ratio, 6)},
        "tfg_zero_max_step_parity_all_200": r_zero["max_step_parity_diff_all_200"],
        "extra_forward_calls_vs_base": r_f003["extra_forward_calls"],
        "step0_nograd_pre_vs_post_mean_loss": [round(float(np.mean(log0["pre_nograd_loss_per_sample"])), 4), round(float(np.mean(log0["post_nograd_loss_per_sample"])), 4)],
        "step0_max_abs_y_minus_b": log0["max_abs_y_minus_b"],
        "final_mean_loss_base_010_003": [round(l_base, 4), round(l_010, 4), round(l_003, 4)],
        "selected_4_opaque_ids_per_target": oids_map,
        "ALL_PASS": True,
    }


def main() -> None:
    if not __debug__:
        raise RuntimeError("Python -O forbidden.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu_smoke_test", action="store_true")
    ap.add_argument("--out_dir", default=str(C2B / "stage1b_diag_f003_locked"))
    args = ap.parse_args()

    if args.cpu_smoke_test:
        print(json.dumps(run_cpu_smoke_test(), indent=2))
        return

    _require(os.getuid() == 65534, f"Must run as nobody (UID 65534), got uid={os.getuid()}")
    for sd in SEALED_DIRS_MUST_BLOCK:
        _require((not os.access(str(sd), os.R_OK)) and (not os.access(str(sd), os.X_OK)), f"ACL violation: {sd}")

    # Refuse to overwrite existing lock/output!
    out_dir = Path(args.out_dir)
    fl_p = out_dir / "stage1b_diag_blind_lock.json"
    _require(not fl_p.exists() and not fl_p.is_symlink(), f"Refusing to overwrite existing lock: {fl_p}")

    # Verify all locked dependency SHAs before touching GPU!
    _require(sha256_file(C2B / "run_phase5_card2b_stage1.py") == EXPECTED_SHAS["stage1_runner_sha256"], "Stage-1 runner SHA mismatch!")
    _require(sha256_file(C2B / "sparse_dist_ops.py") == EXPECTED_SHAS["ops_sha256"], "ops SHA mismatch!")
    _require(sha256_file(C2A / "local_em_ops.py") == EXPECTED_SHAS["local_em_ops_sha256"], "local_em_ops SHA mismatch!")
    _require(sha256_file(C2B / "PHASE5_CARD2B_STAGE1B_DIAG_PRELOCK_v2.md") == EXPECTED_SHAS["prelock_v2_sha256"], "prelock_v2 SHA mismatch!")

    from local_em_ops import blind_local_clash_relief_v2
    from phase4_regression_tests import select_blind_top1_strict
    from protenix_card2_engine import build_raw_protenix_host, check_vram_guard, lock_fp32_deterministic, run_shared_trunk
    from run_phase5_card1_multifam import featurize_phase5_target

    s1_lock_p = C2B / "stage1_run_locked" / "stage1_blind_lock.json"
    s1_eval_p = C2B / "stage1_run_locked" / "stage1_eval_report.json"
    pub_p = C2B / "stage1_public_packet_summary.json"
    _require(sha256_file(s1_lock_p) == EXPECTED_SHAS["stage1_blind_lock_sha256"], "Stage-1 blind lock SHA mismatch!")
    _require(sha256_file(pub_p) == EXPECTED_SHAS["public_summary_sha256"], "Public summary SHA mismatch!")
    s1_lock = json.loads(s1_lock_p.read_text())
    pub = json.loads(pub_p.read_text())["targets"]
    oids_by_pdb = extract_stage1b_oids_from_stage1_report(s1_eval_p)

    lock_fp32_deterministic()
    device = torch.device("cuda:0")
    host = build_raw_protenix_host(device=device)
    _require(host.base_sha == EXPECTED_SHAS["base_ckpt_sha256"], f"Base ckpt SHA mismatch: {host.base_sha}")

    m_d0 = json.loads((ROOT / "RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json").read_text())["targets"]
    m_p5 = json.loads((P5D / "blind_workspace/phase5_blind_manifest.json").read_text())["targets"]
    all_recs = {**m_d0, **m_p5}

    out_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "schema": "phase5_card2b_stage1b_diag_lock_v2",
        "evidentiary_label": "Exploratory Single-Variable Amplitude Diagnostic (f=0.003 vs 0.01) on Exposed Dev Targets (9N9C, 8CBO)",
        "runner_sha256": sha256_file(Path(__file__)),
        **EXPECTED_SHAS,
        "W_EARLY": list(W_EARLY),
        "vjp_budget": VJP_BUDGET,
        "vjp_rms_floor": STAGE1B_RMS_FLOOR,
        "vjp_atom_cap_mult": VJP_ATOM_CAP_MULT,
        "huber_delta_A": HUBER_DELTA_A,
    }

    target_locks: Dict[str, Any] = {}
    for pdb in STAGE1B_TARGETS:
        t_dir = out_dir / pdb
        tl_p = t_dir / f"{pdb}_stage1b_lock.json"
        _require(not tl_p.exists() and not tl_p.is_symlink(), f"Refusing to overwrite existing target lock: {tl_p}")
        t0_pdb = time.perf_counter()
        t_sid = TARGET_SEED_ID[pdb]
        rec = all_recs[pdb]
        bp_p = C2B / "blind_packets" / f"{pdb}_blind_packets.json"
        _require(sha256_file(bp_p) == pub[pdb]["blind_packets_sha256"], f"{pdb}: blind packet SHA mismatch!")
        blind_pkts = json.loads(bp_p.read_text())["packets"]
        sel_oids = oids_by_pdb[pdb]

        feat, atom_array, feat_info = featurize_phase5_target(rec, rna_msa_mode=None)
        _require(feat_info["unified_feature_sha256"] == s1_lock["targets"][pdb]["unified_feature_sha256"], f"{pdb}: feature SHA diverged from Stage-1!")
        torch.cuda.reset_peak_memory_stats(device)
        # CRITICAL (Codex #1 §75): reuse EXACT Stage-1 target_key & msa_seed_tag so MSADrawTape matches bit-for-bit!
        trunk_key = f"c2b_s1_{pdb}_off"
        msa_seed_tag = "s=20261228"
        ctx = run_shared_trunk(host, feat, trunk_key, msa_seed_tag=msa_seed_tag)
        vram_trunk = check_vram_guard()
        n_atoms = int(ctx.n_atoms)
        ent_tok = feat["entity_id"].cpu().numpy()
        res_tok = feat["residue_index"].cpu().numpy()
        asym_tok = feat["asym_id"].cpu().numpy()
        a2t = feat["atom_to_token_idx"].cpu().numpy()
        asym_a_np = asym_tok[a2t]
        res_a_np = res_tok[a2t]
        atom_names = [str(x) for x in atom_array.atom_name.tolist()]
        copy_counts = {i: int(s["count"]) for i, s in enumerate(rec["sequences"])}
        is_p_np = atom_array.is_protein.astype(bool)
        is_r_np = atom_array.is_rna.astype(bool)

        t_dir.mkdir(parents=True, exist_ok=True)
        topo_p = t_dir / f"{pdb}_topology.pt"
        _require(not topo_p.exists(), f"Refusing to overwrite {topo_p}")
        torch.save(
            {
                "atom_to_token_idx": feat["atom_to_token_idx"].cpu(),
                "asym_id": feat["asym_id"].cpu(),
                "entity_id": feat["entity_id"].cpu(),
                "residue_index": feat["residue_index"].cpu(),
                "restype": feat["restype"].cpu(),
                "elec_weights": ctx.elec_weights.detach().cpu(),
                "is_prot_atom": torch.tensor(is_p_np, dtype=torch.bool),
                "is_rna_atom": torch.tensor(is_r_np, dtype=torch.bool),
                "atom_names": atom_names,
                "res_names": [str(x) for x in atom_array.res_name.tolist()],
                "chain_ids": [str(x) for x in atom_array.chain_id.tolist()],
                "elements": [str(x) for x in atom_array.element.tolist()],
            },
            topo_p,
        )

        def _score_and_relax(x_raw_cpu: torch.Tensor):
            ts = time.perf_counter()
            n_b = x_raw_cpu.shape[0]
            fin_in = [bool(torch.isfinite(x_raw_cpu[bi]).all().item()) for bi in range(n_b)]
            r_scores: List[Optional[float]] = [None] * n_b
            valid_idx = [bi for bi, f in enumerate(fin_in) if f]
            if valid_idx:
                conf_sub = ctx.native_rank(x_raw_cpu[valid_idx])
                for loc_i, orig_i in enumerate(valid_idx):
                    sv = float(conf_sub[loc_i]["ranking_score"])
                    r_scores[orig_i] = sv if math.isfinite(sv) else None
            cands = [{"s": (r_scores[bi] if r_scores[bi] is not None else -float("inf")), "feasible": (fin_in[bi] and r_scores[bi] is not None)} for bi in range(n_b)]
            t1_nat = int(select_blind_top1_strict(cands, key="s")[0]) if any(c["feasible"] for c in cands) else None
            rel_list, fin_out = [], []
            for bi in range(n_b):
                if not fin_in[bi]:
                    rel_list.append(x_raw_cpu[bi].clone())
                    fin_out.append(False)
                    continue
                xr_np, _ = blind_local_clash_relief_v2(x_raw_cpu[bi].numpy(), is_p_np, is_r_np, asym_a_np, res_a_np, device, atom_names=atom_names)
                xr_t = torch.from_numpy(xr_np).float()
                rel_list.append(xr_t)
                fin_out.append(bool(torch.isfinite(xr_t).all().item()))
            torch.cuda.synchronize()
            return torch.stack(rel_list, dim=0), r_scores, t1_nat, fin_out, time.perf_counter() - ts

        t_rec: Dict[str, Any] = {
            "pdb": pdb, "target_seed_id": t_sid, "selected_opaque_ids": sel_oids,
            "trunk_target_key": trunk_key, "msa_seed_tag": msa_seed_tag,
            "msa_tape_sha": getattr(ctx, "msa_tape_sha", None),
            "blind_packets_sha256": sha256_file(bp_p), "topology_sha256": sha256_file(topo_p),
            "unified_feature_sha256": feat_info["unified_feature_sha256"],
            "n_tokens": int(feat_info["n_tokens"]), "n_atoms": n_atoms,
            "trunk_s": float(ctx.trunk_s), "vram_trunk": vram_trunk, "sets": {},
        }

        for s_tag, s_off in (("u", 1), ("v", 2)):
            pt_p = t_dir / f"{pdb}_{s_tag}_f003_coords.pt"
            _require(not pt_p.exists() and not pt_p.is_symlink(), f"Refusing to overwrite {pt_p}")

            # Verify Stage-1 coords.pt SHA, shape, dtype, finiteness BEFORE loading & comparing!
            s1_set_lock = s1_lock["targets"][pdb]["sets"][s_tag]
            s1_pt_p = C2B / "stage1_run_locked" / pdb / f"{pdb}_{s_tag}_coords.pt"
            _require(sha256_file(s1_pt_p) == s1_set_lock["coords_pt_sha256"], f"{pdb} {s_tag}: Stage-1 coords.pt SHA mismatch!")
            s1_pt = torch.load(s1_pt_p, map_location="cpu", weights_only=True)
            s1_base_raw = s1_pt["Base_U_raw"]
            _require(tuple(s1_base_raw.shape) == (5, n_atoms, 3) and s1_base_raw.dtype == torch.float32 and bool(torch.isfinite(s1_base_raw).all().item()),
                     f"{pdb} {s_tag}: invalid Stage-1 Base_U_raw tensor!")

            base_seed = 202628000 + t_sid * 1000 + s_off * 100
            tape5 = build_chunk5_noise_tape(ctx.noise_sched, 5, n_atoms, base_seed, device, use_stock_tape=True)
            tape5_sha = sha256_tensor_dict({"eps0": tape5["eps0"], "rotation": tape5["rotation"], "translation": tape5["translation"], "eps": tape5["eps"]})
            _require(tape5_sha == s1_set_lock["tape5_sha256"], f"{pdb} {s_tag}: tape5 SHA diverged from Stage-1!")

            # Reproduce Base_U & assert EXACT bit-for-bit equality (diff == 0.0) against Stage-1 Base_U_raw!
            r_base = run_intact_0_to_199_sparse_vjp_diag(ctx.predict, tape5, None, mode="base", record_step_trace=True)
            base_repro_max_diff = float((r_base["x_final"] - s1_base_raw).abs().max().item())
            _require(torch.equal(r_base["x_final"], s1_base_raw),
                     f"{pdb} {s_tag}: Base_U_raw reproduction NOT bit-exact vs Stage-1 (max_diff={base_repro_max_diff})!")

            first_pot = resolve_opaque_packet_to_potential(blind_pkts[sel_oids[0]], ent_tok, res_tok, a2t, atom_names, copy_counts)
            r_zero = run_intact_0_to_199_sparse_vjp_diag(
                ctx.predict, tape5, first_pot, mode="tfg_zero", guide_steps=W_EARLY, rms_floor=STAGE1B_RMS_FLOOR, compare_trace=r_base["step_trace"]
            )
            del r_base["step_trace"]
            zp = float(r_zero["max_step_parity_diff_all_200"])
            _require(math.isfinite(zp) and 0.0 <= zp <= 1e-5, f"{pdb} {s_tag}: TFG_Zero parity failed: {zp}!")

            saved_coords: Dict[str, torch.Tensor] = {"Base_U_raw_repro": r_base["x_final"]}
            pkt_meta: Dict[str, Any] = {}
            for oid in sel_oids:
                pot = resolve_opaque_packet_to_potential(blind_pkts[oid], ent_tok, res_tok, a2t, atom_names, copy_counts)
                n_rest = len(pot.restraints)
                r_e = run_intact_0_to_199_sparse_vjp_diag(ctx.predict, tape5, pot, mode="tfg", guide_steps=W_EARLY, rms_floor=STAGE1B_RMS_FLOOR)
                x_e_rel, rsc_e, top1_e, fin_e_rel, post_e_s = _score_and_relax(r_e["x_final"])

                # Record step-199 raw losses & sat counts SEPARATELY from post-LocalRel v2 losses & sat counts!
                t0_rr = time.perf_counter()
                raw_fin_losses: List[Optional[float]] = []
                raw_fin_sats: List[Optional[int]] = []
                rel_raw_losses: List[float] = []
                rel_fin_sats: List[Optional[int]] = []
                with torch.no_grad():
                    for bi in range(5):
                        if not r_e["finite_per_sample"][bi]:
                            raw_fin_losses.append(None); raw_fin_sats.append(None)
                        else:
                            ev_r = pot.evaluate(r_e["x_final"][bi].to(torch.float32))
                            raw_fin_losses.append(float(ev_r["loss_per_sample"].item()))
                            raw_fin_sats.append(n_rest - int(ev_r["n_active"].item()))
                        if not fin_e_rel[bi]:
                            rel_raw_losses.append(float("nan")); rel_fin_sats.append(None)
                        else:
                            ev_l = pot.evaluate(x_e_rel[bi].to(torch.float32))
                            rel_raw_losses.append(float(ev_l["loss_per_sample"].item()))
                            rel_fin_sats.append(n_rest - int(ev_l["n_active"].item()))
                tie_sc = [(-float("inf") if s is None else float(s)) for s in rsc_e]
                rr_idx, rr_losses, rr_inv = select_huber_rerank_idx(rel_raw_losses, tie_sc, finite_mask=fin_e_rel)
                rerank_e_s = time.perf_counter() - t0_rr

                saved_coords[f"{oid}__W_early_f003_raw"] = r_e["x_final"]
                saved_coords[f"{oid}__W_early_f003_RelV2"] = x_e_rel
                pkt_meta[oid] = {
                    "W_early_f003": {
                        "wall_s": r_e["wall_s"], "post_s": post_e_s, "rerank_s": rerank_e_s,
                        "marginal_s": float(r_e["wall_s"] + post_e_s + rerank_e_s),
                        "extra_forward_calls": r_e["extra_forward_calls"],
                        "finite_raw": r_e["finite_per_sample"], "finite_rel": fin_e_rel, "n_nonfinite_raw": r_e["n_nonfinite"],
                        "native_top1_idx": top1_e, "huber_rerank_idx": rr_idx, "huber_invalid": rr_inv,
                        "raw_final_huber_losses": raw_fin_losses, "raw_final_sat_counts": raw_fin_sats,
                        "huber_losses_rel": rr_losses, "rel_final_sat_counts": rel_fin_sats,
                        "ranking_scores": rsc_e, "vjp_logs": r_e["vjp_logs"],
                    }
                }

            torch.save(saved_coords, pt_p)
            t_rec["sets"][s_tag] = {
                "base_seed": base_seed, "tape5_sha256": tape5_sha,
                "stage1_coords_pt_sha256": s1_set_lock["coords_pt_sha256"],
                "stage1_base_u_raw_repro_exact_equal": True,
                "stage1_base_u_raw_repro_max_diff": base_repro_max_diff,
                "stage1_fixed_top1_idx": s1_set_lock["base5_native_top1_idx"],
                "tfg_zero_max_step_parity_all_200": zp,
                "base_wall_s": r_base["wall_s"], "zero_wall_s": r_zero["wall_s"],
                "packets": pkt_meta, "coords_pt": str(pt_p), "coords_pt_sha256": sha256_file(pt_p),
                "vram": check_vram_guard(),
            }

        t_rec["target_wall_s"] = round(time.perf_counter() - t0_pdb, 2)
        tl_tmp = t_dir / f"{pdb}_stage1b_lock.json.tmp"
        tl_tmp.write_text(json.dumps(t_rec, indent=2))
        os.replace(tl_tmp, tl_p)
        target_locks[pdb] = t_rec
        print(f"[STAGE 1B DIAG TARGET DONE] {pdb} wall={t_rec['target_wall_s']}s lock={tl_p}", flush=True)
        del ctx, feat
        gc.collect()
        torch.cuda.empty_cache()

    full_lock = {**run_meta, "targets_order": list(STAGE1B_TARGETS), "targets": target_locks}
    fl_tmp = out_dir / "stage1b_diag_blind_lock.json.tmp"
    fl_tmp.write_text(json.dumps(full_lock, indent=2))
    os.replace(fl_tmp, fl_p)
    print(f"[STAGE 1B FULL LOCK WRITTEN] {fl_p} sha={sha256_file(fl_p)}", flush=True)


if __name__ == "__main__":
    main()
