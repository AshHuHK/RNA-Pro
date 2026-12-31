#!/usr/bin/env python3
"""Phase 5 Card #2B Stage-1 Runner — Intact SE(3)-Invariant Sparse Distance-Restraint TFG.

Hardened per Codex #1 §63:
  - Locked targets: `9N9C, 8ZQ9, 8CBO` (immutable TARGET_SEED_ID, never order-dependent!).
  - Strict nobody (UID 65534) ACL checks against ALL three sealed reference dirs:
      * `phase5_card2b_sparse_tfg/eval_sealed_2b`
      * `phase5_rnamsa_and_local/eval_sealed_refs`
      * `day0_gate_20261227/track_0a_msa/refs_asm1`
  - Non-finite (`NaN`/`Inf`) safe reranking (`select_huber_rerank_idx` rejects NaN/Inf, returns None
    if all invalid — NEVER ranks NaN first or passes non-finite tensors to KDTree / LocalRel v2!).
  - Exact step-by-step `0..199` `TFG_Zero` parity tracking (`max_abs_diff_all_200_steps`), logging
    actual applied `dx_rms` (`0.0` in `tfg_zero`), per-restraint losses, and non-finite counts.
  - Per-packet non-overspending equal-cost prefix (`k_eq` = longest measured chunk-5 prefix with
    `cum_marginal_s[k_eq] <= guided_marginal_s`, allowing `k_eq = 1` = S5 alone! Next chunk stored
    strictly as overspend sensitivity). Full-precision confidence scores, losses, and timings saved.
  - Shared `Terminal_Opt` restart seeds per `(pdb, set_tag, sample_idx)` independent of `opaque_id`.
  - Complete `topology.pt` including `restype` & `elec_weights` (100% compatible with
    `write_pred_cif_from_ucache`). Atomic per-target lock JSON; top-level `stage1_blind_lock.json`
    written ONLY when all 3 locked targets are complete and verified.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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

from sparse_dist_ops import (
    CopySymmetricDistancePotential,
    CopySymmetricRestraint,
    batch_atom_rms,
    smooth_trust_region_step,
    terminal_distance_opt,
)

LOCKED_STAGE1_TARGETS: Tuple[str, ...] = ("9N9C", "8ZQ9", "8CBO")
TARGET_SEED_ID: Dict[str, int] = {"9N9C": 0, "8ZQ9": 1, "8CBO": 2}

W_EARLY: Tuple[int, ...] = tuple(range(90, 122, 2))   # 16 even steps: 90..120
W_MID: Tuple[int, ...] = tuple(range(122, 154, 2))    # 16 even steps: 122..152
assert len(W_EARLY) == 16 and len(W_MID) == 16

VJP_BUDGET: float = 0.08
VJP_RMS_FLOOR: float = 1e-2
VJP_ATOM_CAP_MULT: float = 2.5
HUBER_DELTA_A: float = 4.0

SEALED_DIRS_MUST_BLOCK = (
    C2B / "eval_sealed_2b",
    P5D / "eval_sealed_refs",
    ROOT / "RFM_rnp_exec" / "day0_gate_20261227" / "track_0a_msa" / "refs_asm1",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_tensor_dict(d: Dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(d.keys()):
        t = d[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def build_protenix_noise_schedule(n_step: int = 200, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    s_max, s_min, rho, sigma_data = 160.0, 4e-4, 7.0, 16.0
    t = torch.arange(n_step + 1, device=device, dtype=torch.float32) / float(n_step)
    c_tau = sigma_data * (s_max ** (1.0 / rho) + t * (s_min ** (1.0 / rho) - s_max ** (1.0 / rho))) ** rho
    c_tau[-1] = 0.0
    return c_tau


def build_chunk5_noise_tape(
    noise_sched: torch.Tensor,
    n_samples: int,
    n_atoms: int,
    base_seed: int,
    device: torch.device,
    *,
    chunk_size: int = 5,
    use_stock_tape: bool = True,
) -> Dict[str, torch.Tensor]:
    """Prefix-invariant chunk-5 noise tape: chunk 0 (`[:5]`) is BIT-FOR-BIT identical regardless of `n_samples`."""
    assert n_samples >= 1 and n_samples % chunk_size == 0
    n_chunks = n_samples // chunk_size
    n_steps = int(noise_sched.shape[0]) - 1
    schedule = noise_sched.to(device=device, dtype=torch.float32)

    _stock_build_tape = None
    if use_stock_tape:
        try:
            from protenix_card2_engine import build_noise_tape as _stock_build_tape
        except Exception:
            _stock_build_tape = None

    eps0s, rots, trans, epss = [], [], [], []
    for c in range(n_chunks):
        c_seed = int(base_seed) + c * 10007
        if _stock_build_tape is not None:
            tp = _stock_build_tape(schedule, n_atoms, chunk_size, c_seed, device)
            eps0s.append(tp["eps0"])
            rots.append(tp["rotation"])
            trans.append(tp["translation"])
            epss.append(tp["eps"])
        else:
            gen = torch.Generator(device="cpu").manual_seed(c_seed)
            e0 = torch.randn((chunk_size, n_atoms, 3), generator=gen, dtype=torch.float32)
            M = torch.randn((n_steps, chunk_size, 3, 3), generator=gen, dtype=torch.float32)
            Q, R = torch.linalg.qr(M)
            ds = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
            ds = torch.where(ds == 0, torch.ones_like(ds), ds)
            Q = Q * ds.unsqueeze(-2)
            det = torch.linalg.det(Q)
            Q[..., :, 0] *= torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det)).unsqueeze(-1)
            tr = torch.randn((n_steps, chunk_size, 1, 3), generator=gen, dtype=torch.float32)
            ep = torch.randn((n_steps, chunk_size, n_atoms, 3), generator=gen, dtype=torch.float32)
            eps0s.append(e0.to(device))
            rots.append(Q.to(device))
            trans.append(tr.to(device))
            epss.append(ep.to(device))

    return {
        "schedule": schedule,
        "eps0": torch.cat(eps0s, dim=0),
        "rotation": torch.cat(rots, dim=1),
        "translation": torch.cat(trans, dim=1),
        "eps": torch.cat(epss, dim=1),
    }


def resolve_opaque_packet_to_potential(
    packet: Dict[str, Any],
    ent_tok: np.ndarray,
    res_tok: np.ndarray,
    a2t: np.ndarray,
    atom_names: Sequence[str],
    expected_copy_counts: Dict[int, int],
    *,
    kind: str = "huber",
    huber_delta_A: float = HUBER_DELTA_A,
) -> CopySymmetricDistancePotential:
    lookup: Dict[Tuple[int, int, str], List[int]] = {}
    for ai, aname in enumerate(atom_names):
        ti = int(a2t[ai])
        lookup.setdefault((int(ent_tok[ti]), int(res_tok[ti]), str(aname)), []).append(ai)

    restraints: List[CopySymmetricRestraint] = []
    for ri, r in enumerate(packet["restraints"]):
        ea, ra, aa = int(r["entity_a"]), int(r["res_a"]), str(r["atom_a"])
        eb, rb, ab = int(r["entity_b"]), int(r["res_b"]), str(r["atom_b"])
        idx_a = tuple(sorted(lookup.get((ea, ra, aa), [])))
        idx_b = tuple(sorted(lookup.get((eb, rb, ab), [])))
        assert len(idx_a) == expected_copy_counts[ea], f"{packet['opaque_id']} r{ri} A count {len(idx_a)} != {expected_copy_counts[ea]}"
        assert len(idx_b) == expected_copy_counts[eb], f"{packet['opaque_id']} r{ri} B count {len(idx_b)} != {expected_copy_counts[eb]}"
        restraints.append(
            CopySymmetricRestraint(atoms_a=idx_a, atoms_b=idx_b, upper_A=float(r["upper_A"]), weight=float(r["weight"]), label=f"r{ri}")
        )
    return CopySymmetricDistancePotential(restraints, kind=kind, huber_delta_A=huber_delta_A, denom_k=float(packet["denom_k"]))


def _stock_step(x: torch.Tensor, x0_hat: torch.Tensor, t_hat: torch.Tensor, t_next: torch.Tensor, eta: float = 1.5) -> torch.Tensor:
    return x + eta * (t_next - t_hat) * ((x - x0_hat) / t_hat)


@torch.no_grad()
def run_intact_0_to_199_sparse_vjp(
    predict_fn,
    tape: Dict[str, torch.Tensor],
    potential: Optional[CopySymmetricDistancePotential],
    *,
    mode: str,  # "base", "tfg_zero", "tfg"
    guide_steps: Sequence[int] = W_EARLY,
    vjp_budget: float = VJP_BUDGET,
    rms_floor: float = VJP_RMS_FLOOR,
    atom_cap_mult: float = VJP_ATOM_CAP_MULT,
    n_steps: int = 200,
    record_step_trace: bool = False,
    compare_trace: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Run exact intact `0..n_steps-1` diffusion; supports full 200-step trace parity against `compare_trace`."""
    assert mode in ("base", "tfg_zero", "tfg")
    noise = tape["schedule"]
    x = (tape["eps0"] * noise[0]).clone().to(torch.float32)
    batch, n, _ = x.shape
    device = x.device
    v = noise.tolist()
    guide_set = set(int(s) for s in guide_steps)
    vjp_logs: List[Dict[str, Any]] = []
    extra_forward_calls = 0
    step_trace: List[torch.Tensor] = []
    max_step_parity_diff = 0.0
    max_step_parity_at = -1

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
            assert potential is not None
            ts = time.perf_counter()
            fork_devs = [device.index or 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devs), torch.enable_grad():
                z = x.detach().clone().requires_grad_(True)
                y = predict_fn(z, level)
                extra_forward_calls += 1
                ev = potential.evaluate(y)
                loss_sum = ev["loss_per_sample"].sum()
                (g_z,) = torch.autograd.grad(loss_sum, z)
                g_z = torch.nan_to_num(g_z.detach(), nan=0.0, posinf=0.0, neginf=0.0)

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
                n_nonfinite_cand = n_fb = int((use & (~good)).sum().item())
                x_next = torch.where((use & good)[:, None, None], cand, u)
                dx_applied = torch.where((use & good)[:, None, None], dx, torch.zeros_like(dx))
            else:
                x_next = u
                dx_applied = torch.zeros_like(dx)

            vjp_s = time.perf_counter() - ts
            applied_rms = batch_atom_rms(dx_applied).detach().cpu().tolist()
            applied_peak = dx_applied.norm(dim=-1).amax(dim=-1).detach().cpu().tolist()
            sd_rms = batch_atom_rms(x_next - u).detach().cpu().tolist()
            vjp_logs.append(
                {
                    "step": int(i),
                    "sigma": float(prev),
                    "t_hat": float(th),
                    "loss_per_sample": [float(q) for q in ev["loss_per_sample"].detach().cpu().tolist()],
                    "mean_per_present": [float(q) for q in ev["mean_per_present"].detach().cpu().tolist()],
                    "per_restraint_loss": [[float(c) for c in row] for row in ev["per_restraint_loss"].detach().cpu().tolist()],
                    "n_active": [int(q) for q in ev["n_active"].detach().cpu().tolist()],
                    "g_rms": prop_meta["g_rms"],
                    "proposed_dx_rms": prop_meta["dx_rms"],
                    "applied_dx_rms": [float(q) for q in applied_rms],
                    "applied_dx_peak": [float(q) for q in applied_peak],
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


def select_huber_rerank_idx(
    losses: Sequence[float],
    fallback_tie_scores: Sequence[float],
    finite_mask: Optional[Sequence[bool]] = None,
) -> Tuple[Optional[int], List[Optional[float]], int]:
    """NaN/Inf-safe deterministic Huber reranker (Codex #1 §63).

    - Rejects any sample with non-finite loss or `finite_mask[i] == False`.
    - Returns `(None, clean_losses, n_invalid)` if NO valid candidate exists (NEVER ranks NaN first!).
    - Preserves full floating-point precision (no premature rounding!).
    """
    n = len(losses)
    assert len(fallback_tie_scores) == n
    valid: List[int] = []
    clean_losses: List[Optional[float]] = []
    for i in range(n):
        lv = float(losses[i])
        ok = math.isfinite(lv) and (True if finite_mask is None else bool(finite_mask[i]))
        if ok:
            valid.append(i)
            clean_losses.append(lv)
        else:
            clean_losses.append(None)
    n_invalid = n - len(valid)
    if not valid:
        return None, clean_losses, n_invalid

    def _tie_score(i: int) -> float:
        tv = float(fallback_tie_scores[i])
        return tv if math.isfinite(tv) else -float("inf")

    best_i = min(valid, key=lambda i: (clean_losses[i], -_tie_score(i), i))
    return int(best_i), clean_losses, n_invalid


def select_non_overspending_eqcost_k(
    cum_chunk_marginal_s: Sequence[float],
    guided_marginal_s: float,
) -> Dict[str, Any]:
    """Longest measured chunk-5 prefix NOT exceeding `guided_marginal_s` (allowing k_eq=1 = S5 alone!)."""
    costs = [float(t) for t in cum_chunk_marginal_s]
    budget = float(guided_marginal_s)
    if not costs or not all(math.isfinite(t) and t > 0 for t in costs + [budget]):
        raise ValueError("Missing or invalid timing")
    if any(b < a for a, b in zip(costs, costs[1:])):
        raise ValueError("Nonmonotone prefix times")
    k = sum(t <= budget for t in costs)
    over = k + 1 if k < len(costs) else None
    return {
        "k_eq_chunks": k or None,
        "n_eq_samples": 5 * k if k else None,
        "eq_marginal_s": costs[k-1] if k else None,
        "guided_marginal_s": budget,
        "k_overspend_sens_chunks": over,
        "n_overspend_sens_samples": 5 * over if over else None,
        "overspend_sens_marginal_s": costs[k] if over else None,
        "first_chunk_over_budget": k == 0,
        "cap_below_budget": costs[-1] < budget,
    }


def run_cpu_smoke_test() -> Dict[str, Any]:
    """Zero-GPU synthetic regression test covering EVERY Codex #1 §63 requirement."""
    device = torch.device("cpu")
    torch.manual_seed(20261228)

    # 1. Verify ACL blocks ALL THREE sealed reference dirs when running as nobody
    acl_blocked = None
    if os.getuid() == 65534:
        acl_blocked = {
            p.name: (not os.access(str(p), os.R_OK)) and (not os.access(str(p), os.X_OK))
            for p in SEALED_DIRS_MUST_BLOCK
        }
        assert all(acl_blocked.values()), f"ACL leak detected: {acl_blocked}"

    # 2. Verify chunk-5 prefix tape exact bit-identity between S=5 and S=15 via real build_noise_tape
    sched = build_protenix_noise_schedule(200, device=device)
    t5 = build_chunk5_noise_tape(sched, 5, 24, 99901, device, use_stock_tape=True)
    t15 = build_chunk5_noise_tape(sched, 15, 24, 99901, device, use_stock_tape=True)
    prefix_diffs = {k: float((t5[k] - (t15[k][:5] if k == "eps0" else t15[k][:, :5])).abs().max().item()) for k in ("eps0", "rotation", "translation", "eps")}
    assert max(prefix_diffs.values()) == 0.0

    # 3. Verify NaN/Inf rerank rejection ([NaN, 0.0] -> picks 1; [NaN, Inf] -> returns None!)
    p_nan0, _, inv1 = select_huber_rerank_idx([float("nan"), 0.0], [0.9, 0.1])
    p_allnan, _, inv2 = select_huber_rerank_idx([float("nan"), float("inf")], [0.9, 0.1])
    assert p_nan0 == 1 and inv1 == 1 and p_allnan is None and inv2 == 2

    # 4. Verify non-overspending equal-cost prefix rule (S5=100, guided=110 -> k_eq=1 NOT 2!)
    eq_110 = select_non_overspending_eqcost_k([100.0, 200.0, 300.0], 110.0)
    eq_220 = select_non_overspending_eqcost_k([100.0, 200.0, 300.0], 220.0)
    assert eq_110["k_eq_chunks"] == 1 and eq_110["k_overspend_sens_chunks"] == 2
    assert eq_220["k_eq_chunks"] == 2 and eq_220["k_overspend_sens_chunks"] == 3

    # 5. Verify full step-by-step 0..199 TFG_Zero parity == 0.0 AND applied_dx_rms == 0.0
    ent_tok = np.array([0] * 16 + [1] * 8)
    res_tok = np.array(list(range(1, 9)) * 2 + list(range(1, 9)))
    a2t = np.arange(24)
    atom_names = ["CA"] * 16 + ["C1'"] * 8
    fake_pkt = {
        "opaque_id": "pkt_smoke", "denom_k": 5.0,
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

    r_base = run_intact_0_to_199_sparse_vjp(synth_predict, t5, None, mode="base", n_steps=200, record_step_trace=True)
    r_zero = run_intact_0_to_199_sparse_vjp(synth_predict, t5, pot, mode="tfg_zero", guide_steps=W_EARLY, n_steps=200, compare_trace=r_base["step_trace"])
    r_early = run_intact_0_to_199_sparse_vjp(synth_predict, t5, pot, mode="tfg", guide_steps=W_EARLY, n_steps=200)
    r_mid = run_intact_0_to_199_sparse_vjp(synth_predict, t5, pot, mode="tfg", guide_steps=W_MID, n_steps=200)

    assert r_zero["max_step_parity_diff_all_200"] == 0.0
    max_zero_applied_dx = max(max(l["applied_dx_rms"]) for l in r_zero["vjp_logs"])
    assert max_zero_applied_dx == 0.0
    l_base = float(pot.evaluate(r_base["x_final"])["loss_per_sample"].mean().item())
    l_early = float(pot.evaluate(r_early["x_final"])["loss_per_sample"].mean().item())
    l_mid = float(pot.evaluate(r_mid["x_final"])["loss_per_sample"].mean().item())
    assert l_early < l_base and l_mid < l_base

    # 6. Verify all 3 locked Stage-1 blind packets load cleanly (9N9C, 8ZQ9, 8CBO)
    pkt_counts = {
        pdb: json.loads((C2B / "blind_packets" / f"{pdb}_blind_packets.json").read_text())["n_opaque_packets"]
        for pdb in LOCKED_STAGE1_TARGETS
    }

    return {
        "uid": os.getuid(),
        "acl_all_3_sealed_dirs_blocked": acl_blocked,
        "prefix_tape_max_diffs": prefix_diffs,
        "nan_rerank_test": {"nan_vs_0_pick": p_nan0, "all_nan_pick": p_allnan},
        "eqcost_non_overspend_test": {"110_vs_100": eq_110["k_eq_chunks"], "220_vs_100": eq_220["k_eq_chunks"]},
        "tfg_zero_max_step_parity_all_200": r_zero["max_step_parity_diff_all_200"],
        "tfg_zero_max_applied_dx_rms": max_zero_applied_dx,
        "synth_loss_base_early_mid": [round(l_base, 4), round(l_early, 4), round(l_mid, 4)],
        "synth_extra_fwd_early_mid": [r_early["extra_forward_calls"], r_mid["extra_forward_calls"]],
        "locked_blind_packet_counts": pkt_counts,
        "ALL_PASS": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu_smoke_test", action="store_true")
    ap.add_argument("--targets", default="9N9C,8ZQ9,8CBO")
    ap.add_argument("--out_dir", default=str(C2B / "stage1_run_locked"))
    ap.add_argument("--run_mid_window", action="store_true")
    ap.add_argument("--max_eqcost_chunks", type=int, default=4, help="Max chunk-5 batches pre-generated for Base_U_EqCost (cap=20 samples)")
    args = ap.parse_args()

    if args.cpu_smoke_test:
        print(json.dumps(run_cpu_smoke_test(), indent=2))
        return

    # === REAL GPU MODE (ONLY AFTER CODEX #1 SIGN-OFF!) ===
    assert os.getuid() == 65534, f"Must run as nobody (UID 65534), got uid={os.getuid()}"
    for sd in SEALED_DIRS_MUST_BLOCK:
        assert (not os.access(str(sd), os.R_OK)) and (not os.access(str(sd), os.X_OK)), f"ACL violation: {sd}"

    from local_em_ops import blind_local_clash_relief_v2
    from phase4_regression_tests import select_blind_top1_strict
    from protenix_card2_engine import (
        build_raw_protenix_host,
        check_vram_guard,
        lock_fp32_deterministic,
        run_shared_trunk,
    )
    from run_phase5_card1_multifam import featurize_phase5_target

    lock_fp32_deterministic()
    device = torch.device("cuda:0")
    host = build_raw_protenix_host(device=device)

    m_d0 = json.loads((ROOT / "RFM_rnp_exec/day0_gate_20261227/blind_workspace/blind_inputs_manifest_v2.json").read_text())["targets"]
    m_p5 = json.loads((P5D / "blind_workspace/phase5_blind_manifest.json").read_text())["targets"]
    all_recs = {**m_d0, **m_p5}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_list = [t.strip().upper() for t in args.targets.split(",") if t.strip()]
    if not args.run_mid_window or args.max_eqcost_chunks != 4:
        raise ValueError("Stage 1 requires both windows and four measured prefixes")
    pub_path = C2B / "stage1_public_packet_summary.json"
    if sha256_file(pub_path) != "28df4390f061327bb4112261431c040a0b4fb170cffc4c832dcc07098a3e3ff3":
        raise ValueError("Public summary changed")
    public = json.loads(pub_path.read_text())["targets"]
    run_keys = {
        "runner_sha256": sha256_file(Path(__file__)),
        "ops_sha256": sha256_file(C2B / "sparse_dist_ops.py"),
        "local_em_ops_sha256": sha256_file(C2A / "local_em_ops.py"),
        "base_ckpt_sha256": host.base_sha,
        "run_mid_window": True,
        "max_eqcost_chunks": 4,
        "public_summary_sha256": sha256_file(pub_path),
    }
    for t in target_list:
        assert t in TARGET_SEED_ID, f"Target {t} not in locked Stage-1 targets {LOCKED_STAGE1_TARGETS}"

    for pdb in target_list:
        t_pdb0 = time.perf_counter()
        t_sid = TARGET_SEED_ID[pdb]
        rec = all_recs[pdb]
        blind_pkt_p = C2B / "blind_packets" / f"{pdb}_blind_packets.json"
        pkt_bytes = blind_pkt_p.read_bytes()
        if hashlib.sha256(pkt_bytes).hexdigest() != public[pdb]["blind_packets_sha256"]:
            raise ValueError(f"Unexpected input digest for {pdb}")
        blind_pkts = json.loads(pkt_bytes)
        if len(blind_pkts["packets"]) != public[pdb]["n_opaque_packets"]:
            raise ValueError(f"Packet count mismatch for {pdb}")

        feat, atom_array, feat_info = featurize_phase5_target(rec, rna_msa_mode=None)
        torch.cuda.reset_peak_memory_stats(device)
        ctx = run_shared_trunk(host, feat, f"c2b_s1_{pdb}_off", msa_seed_tag="s=20261228")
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
        is_prot = torch.tensor(is_p_np, dtype=torch.bool)
        is_rna = torch.tensor(is_r_np, dtype=torch.bool)

        t_dir = out_dir / pdb
        t_dir.mkdir(parents=True, exist_ok=True)
        topo_p = t_dir / f"{pdb}_topology.pt"
        torch.save(
            {
                "atom_to_token_idx": feat["atom_to_token_idx"].cpu(),
                "asym_id": feat["asym_id"].cpu(),
                "entity_id": feat["entity_id"].cpu(),
                "residue_index": feat["residue_index"].cpu(),
                "restype": feat["restype"].cpu(),
                "elec_weights": ctx.elec_weights.detach().cpu(),
                "is_prot_atom": is_prot,
                "is_rna_atom": is_rna,
                "atom_names": atom_names,
                "res_names": [str(x) for x in atom_array.res_name.tolist()],
                "chain_ids": [str(x) for x in atom_array.chain_id.tolist()],
                "elements": [str(x) for x in atom_array.element.tolist()],
            },
            topo_p,
        )

        t_rec: Dict[str, Any] = {
            "pdb": pdb,
            "target_seed_id": t_sid,
            **run_keys,
            "blind_packets_sha256": sha256_file(blind_pkt_p),
            "topology_sha256": sha256_file(topo_p),
            "unified_feature_sha256": feat_info["unified_feature_sha256"],
            "n_tokens": int(feat_info["n_tokens"]),
            "n_atoms": n_atoms,
            "trunk_s": float(ctx.trunk_s),
            "vram_trunk": vram_trunk,
            "sets": {},
        }

        def _score_and_relax(x_raw_cpu: torch.Tensor) -> Tuple[torch.Tensor, List[Optional[float]], Optional[int], List[bool], List[Optional[Dict[str, Any]]], float]:
            ts = time.perf_counter()
            n_b = x_raw_cpu.shape[0]
            fin_in = [bool(torch.isfinite(x_raw_cpu[bi]).all().item()) for bi in range(n_b)]
            r_scores: List[Optional[float]] = [None] * n_b
            valid_idx = [bi for bi, f in enumerate(fin_in) if f]
            if valid_idx:
                x_sub = x_raw_cpu[valid_idx]
                conf_sub = ctx.native_rank(x_sub)
                for loc_i, orig_i in enumerate(valid_idx):
                    sv = float(conf_sub[loc_i]["ranking_score"])
                    r_scores[orig_i] = sv if math.isfinite(sv) else None

            cands = [{"s": (r_scores[bi] if r_scores[bi] is not None else -float("inf")), "feasible": (fin_in[bi] and r_scores[bi] is not None)} for bi in range(n_b)]
            if any(c["feasible"] for c in cands):
                t1_nat, _ = select_blind_top1_strict(cands, key="s")
                t1_nat = int(t1_nat) if t1_nat is not None else None
            else:
                t1_nat = None

            rel_list: List[torch.Tensor] = []
            rel_metas: List[Optional[Dict[str, Any]]] = []
            fin_out: List[bool] = []
            for bi in range(n_b):
                if not fin_in[bi]:
                    rel_list.append(x_raw_cpu[bi].clone())
                    rel_metas.append(None)
                    fin_out.append(False)
                    continue
                xr_np, rm = blind_local_clash_relief_v2(
                    x_raw_cpu[bi].numpy(), is_p_np, is_r_np, asym_a_np, res_a_np, device, atom_names=atom_names
                )
                xr_t = torch.from_numpy(xr_np).float()
                ok_r = bool(torch.isfinite(xr_t).all().item())
                rel_list.append(xr_t)
                rel_metas.append(rm)
                fin_out.append(ok_r)
            torch.cuda.synchronize()
            return torch.stack(rel_list, dim=0), r_scores, t1_nat, fin_out, rel_metas, time.perf_counter() - ts

        def _huber_eval_safe(coords_cpu: torch.Tensor, pot: CopySymmetricDistancePotential, fin_flags: Sequence[bool], r_scores: Sequence[Optional[float]]) -> Tuple[Optional[int], List[Optional[float]], int, float]:
            t0_rr = time.perf_counter()
            raw_losses = []
            for bi in range(coords_cpu.shape[0]):
                if not fin_flags[bi]:
                    raw_losses.append(float("nan"))
                else:
                    with torch.no_grad():
                        raw_losses.append(float(pot.evaluate(coords_cpu[bi].to(torch.float32))["loss_per_sample"].item()))
            tie_sc = [(-float("inf") if s is None else float(s)) for s in r_scores]
            pick, cl, n_inv = select_huber_rerank_idx(raw_losses, tie_sc, finite_mask=fin_flags)
            return pick, cl, n_inv, time.perf_counter() - t0_rr

        for s_tag, s_off in [("u", 1), ("v", 2)]:
            base_seed = 202628000 + t_sid * 1000 + s_off * 100
            tape5 = build_chunk5_noise_tape(ctx.noise_sched, 5, n_atoms, base_seed, device, use_stock_tape=True)
            tape5_sha = sha256_tensor_dict({"eps0": tape5["eps0"], "rotation": tape5["rotation"], "translation": tape5["translation"], "eps": tape5["eps"]})

            # 1. Base_U (S=5, recording full 200-step trace for TFG_Zero parity!)
            r_base = run_intact_0_to_199_sparse_vjp(ctx.predict, tape5, None, mode="base", record_step_trace=True)
            x_base_rel, rsc_base, top1_base, fin_base_rel, _, post_base_s = _score_and_relax(r_base["x_final"])
            # Keep the diagnostic trace outside the per-arm wall estimate.
            base5_trace_wall_s = r_base["wall_s"]

            # 2. Full 200-step TFG_Zero parity
            first_oid = sorted(blind_pkts["packets"].keys())[0]
            first_pot = resolve_opaque_packet_to_potential(blind_pkts["packets"][first_oid], ent_tok, res_tok, a2t, atom_names, copy_counts)
            r_zero = run_intact_0_to_199_sparse_vjp(
                ctx.predict, tape5, first_pot, mode="tfg_zero", guide_steps=W_EARLY, compare_trace=r_base["step_trace"]
            )
            del r_base["step_trace"]
            assert r_zero["max_step_parity_diff_all_200"] <= 1e-5, f"{pdb} [{s_tag}] 200-step TFG_Zero parity failed: {r_zero['max_step_parity_diff_all_200']}"

            replay = run_intact_0_to_199_sparse_vjp(ctx.predict, tape5, None, mode="base")
            if not torch.equal(replay["x_final"], r_base["x_final"]):
                raise ValueError("Untraced replay does not exactly match base")
            base5_marg_s = replay["wall_s"] + post_base_s

            # 3. Pre-generate chunk-5 Base_U_EqCost prefix chunks (`1..max_eqcost_chunks`) with per-chunk marginal wallclock
            max_ch = max(1, int(args.max_eqcost_chunks))
            tape_eq = build_chunk5_noise_tape(ctx.noise_sched, 5 * max_ch, n_atoms, base_seed, device, use_stock_tape=True)
            eq_raw_chunks = [r_base["x_final"]]
            eq_rel_chunks = [x_base_rel]
            eq_fin_flags = list(fin_base_rel)
            eq_rscores: List[Optional[float]] = list(rsc_base)
            chunk_marg_s: List[float] = [float(base5_marg_s)]
            cum_marg_s: List[float] = [float(base5_marg_s)]
            for ci in range(1, max_ch):
                sl = slice(ci * 5, (ci + 1) * 5)
                sub_t = {
                    "schedule": tape_eq["schedule"], "eps0": tape_eq["eps0"][sl],
                    "rotation": tape_eq["rotation"][:, sl], "translation": tape_eq["translation"][:, sl], "eps": tape_eq["eps"][:, sl],
                }
                rc = run_intact_0_to_199_sparse_vjp(ctx.predict, sub_t, None, mode="base")
                xc_rel, rsc_c, _, fin_c, _, post_c_s = _score_and_relax(rc["x_final"])
                eq_raw_chunks.append(rc["x_final"])
                eq_rel_chunks.append(xc_rel)
                eq_fin_flags.extend(fin_c)
                eq_rscores.extend(rsc_c)
                cm = float(rc["wall_s"] + post_c_s)
                chunk_marg_s.append(cm)
                cum_marg_s.append(cum_marg_s[-1] + cm)
            x_eq_rel = torch.cat(eq_rel_chunks, dim=0)

            saved_coords: Dict[str, torch.Tensor] = {
                "Base_U_raw": r_base["x_final"],
                "Base_U_RelV2": x_base_rel,
                "Base_U_EqCost_raw": torch.cat(eq_raw_chunks, dim=0),
                "Base_U_EqCost_RelV2": x_eq_rel,
            }
            pkt_meta: Dict[str, Any] = {}

            # 4. Uniform execution across ALL opaque packets
            for oid in sorted(blind_pkts["packets"].keys()):
                pkt = blind_pkts["packets"][oid]
                pot = resolve_opaque_packet_to_potential(pkt, ent_tok, res_tok, a2t, atom_names, copy_counts)

                # Fixed-pool S=5 Huber rerank (Estimand A)
                rr_b_idx, rr_b_losses, rr_b_inv, rr_b_s = _huber_eval_safe(x_base_rel, pot, fin_base_rel, rsc_base)

                # W_EARLY (primary)
                r_e = run_intact_0_to_199_sparse_vjp(ctx.predict, tape5, pot, mode="tfg", guide_steps=W_EARLY)
                x_e_rel, rsc_e, top1_e, fin_e_rel, _, post_e_s = _score_and_relax(r_e["x_final"])
                rr_e_idx, rr_e_losses, rr_e_inv, rr_e_s = _huber_eval_safe(x_e_rel, pot, fin_e_rel, rsc_e)
                e_marg_s = float(r_e["wall_s"] + post_e_s + rr_e_s)
                saved_coords[f"{oid}__W_early_raw"] = r_e["x_final"]
                saved_coords[f"{oid}__W_early_RelV2"] = x_e_rel

                # Per-packet non-overspending equal-cost prefix (Estimand B)
                # Include per-prefix rerank timing cleanly!
                cum_with_rr = []
                eq_prefix_picks = {}
                for c_k in range(1, max_ch + 1):
                    n_k = 5 * c_k
                    pk_i, pk_l, pk_inv, pk_rr_s = _huber_eval_safe(x_eq_rel[:n_k], pot, eq_fin_flags[:n_k], eq_rscores[:n_k])
                    cum_with_rr.append(cum_marg_s[c_k - 1] + pk_rr_s)
                    eq_prefix_picks[str(c_k)] = {
                        "n_samples": n_k, "huber_rerank_idx": pk_i, "n_invalid": pk_inv,
                        "cum_marginal_s": cum_with_rr[-1], "huber_losses": pk_l,
                    }
                eq_sel = select_non_overspending_eqcost_k(cum_with_rr, e_marg_s)

                pm: Dict[str, Any] = {
                    "fixedpool_base_huber": {
                        "huber_rerank_idx": rr_b_idx, "n_invalid": rr_b_inv, "rerank_s": rr_b_s, "huber_losses": rr_b_losses,
                    },
                    "eqcost_calibration": eq_sel,
                    "eqcost_prefix_picks": eq_prefix_picks,
                    "W_early": {
                        "wall_s": r_e["wall_s"], "post_s": post_e_s, "rerank_s": rr_e_s, "marginal_s": e_marg_s,
                        "extra_forward_calls": r_e["extra_forward_calls"],
                        "finite_raw": r_e["finite_per_sample"], "finite_rel": fin_e_rel, "n_nonfinite_raw": r_e["n_nonfinite"],
                        "native_top1_idx": top1_e, "huber_rerank_idx": rr_e_idx, "huber_invalid": rr_e_inv,
                        "huber_losses_rel": rr_e_losses, "ranking_scores": rsc_e, "vjp_logs": r_e["vjp_logs"],
                    },
                }

                if args.run_mid_window:
                    r_m = run_intact_0_to_199_sparse_vjp(ctx.predict, tape5, pot, mode="tfg", guide_steps=W_MID)
                    x_m_rel, rsc_m, top1_m, fin_m_rel, _, post_m_s = _score_and_relax(r_m["x_final"])
                    rr_m_idx, rr_m_losses, rr_m_inv, rr_m_s = _huber_eval_safe(x_m_rel, pot, fin_m_rel, rsc_m)
                    saved_coords[f"{oid}__W_mid_raw"] = r_m["x_final"]
                    saved_coords[f"{oid}__W_mid_RelV2"] = x_m_rel
                    pm["W_mid"] = {
                        "wall_s": r_m["wall_s"], "post_s": post_m_s, "rerank_s": rr_m_s, "marginal_s": float(r_m["wall_s"] + post_m_s + rr_m_s),
                        "extra_forward_calls": r_m["extra_forward_calls"],
                        "finite_raw": r_m["finite_per_sample"], "finite_rel": fin_m_rel, "n_nonfinite_raw": r_m["n_nonfinite"],
                        "native_top1_idx": top1_m, "huber_rerank_idx": rr_m_idx, "huber_invalid": rr_m_inv,
                        "huber_losses_rel": rr_m_losses, "ranking_scores": rsc_m, "vjp_logs": r_m["vjp_logs"],
                    }

                # Terminal_Opt using SHARED deterministic restart seeds per (pdb, set, sample) — independent of oid!
                ts_term = time.perf_counter()
                term_raw_list, term_metas = [], []
                for bi in range(5):
                    if not r_base["finite_per_sample"][bi]:
                        term_raw_list.append(r_base["x_final"][bi].clone())
                        term_metas.append(None)
                        continue
                    xt, tm = terminal_distance_opt(
                        r_base["x_final"][bi].to(device), pot, is_prot.to(device), is_rna.to(device),
                        seed=base_seed + bi * 31,
                    )
                    term_raw_list.append(xt.cpu())
                    term_metas.append(tm)
                x_term_raw = torch.stack(term_raw_list, dim=0)
                x_term_rel, rsc_t, top1_t, fin_t_rel, _, post_t_s = _score_and_relax(x_term_raw)
                rr_t_idx, rr_t_losses, rr_t_inv, rr_t_s = _huber_eval_safe(x_term_rel, pot, fin_t_rel, rsc_t)
                term_s = time.perf_counter() - ts_term
                saved_coords[f"{oid}__Terminal_Opt_RelV2"] = x_term_rel
                pm["Terminal_Opt"] = {
                    "wall_s": term_s, "post_s": post_t_s, "rerank_s": rr_t_s,
                    "finite_rel": fin_t_rel, "native_top1_idx": top1_t,
                    "huber_rerank_idx": rr_t_idx, "huber_invalid": rr_t_inv,
                    "huber_losses_rel": rr_t_losses, "ranking_scores": rsc_t, "sample_metas": term_metas,
                }
                pkt_meta[oid] = pm

            pt_path = t_dir / f"{pdb}_{s_tag}_coords.pt"
            torch.save(saved_coords, pt_path)

            t_rec["sets"][s_tag] = {
                "base_seed": base_seed,
                "tape5_sha256": tape5_sha,
                "tfg_zero_max_step_parity_all_200": r_zero["max_step_parity_diff_all_200"],
                "tfg_zero_max_step_parity_at": r_zero["max_step_parity_at_step"],
                "base5_trace_wall_s": base5_trace_wall_s,
                "zero_wall_s": r_zero["wall_s"],
                "base5_wall_s": replay["wall_s"],
                "tape_eq_sha256": sha256_tensor_dict(tape_eq),
                "base5_post_s": post_base_s,
                "base5_marginal_s": base5_marg_s,
                "base5_finite_rel": fin_base_rel,
                "base5_native_top1_idx": top1_base,
                "base5_ranking_scores": rsc_base,
                "eqcost_chunk_marginal_s": chunk_marg_s,
                "eqcost_cum_marginal_s": cum_marg_s,
                "eqcost_finite_rel": eq_fin_flags,
                "eqcost_ranking_scores": eq_rscores,
                "packets": pkt_meta,
                "coords_pt": str(pt_path),
                "coords_pt_sha256": sha256_file(pt_path),
                "vram": check_vram_guard(),
            }

        t_rec["target_wall_s"] = round(time.perf_counter() - t_pdb0, 2)
        t_lock_tmp = t_dir / f"{pdb}_blind_lock.json.tmp"
        t_lock_p = t_dir / f"{pdb}_blind_lock.json"
        t_lock_tmp.write_text(json.dumps(t_rec, indent=2))
        os.replace(t_lock_tmp, t_lock_p)
        print(f"[STAGE 1 TARGET DONE] {pdb} wall={t_rec['target_wall_s']}s lock={t_lock_p}", flush=True)
        del ctx, feat
        gc.collect()
        torch.cuda.empty_cache()

    # Assemble top-level lock ONLY when ALL 3 locked targets exist & pass SHA verification!
    present_locks = {}
    for pdb in LOCKED_STAGE1_TARGETS:
        lp = out_dir / pdb / f"{pdb}_blind_lock.json"
        if lp.exists():
            rec_lock = json.loads(lp.read_text())
            if (rec_lock["pdb"] != pdb or rec_lock["target_seed_id"] != TARGET_SEED_ID[pdb]
                    or any(rec_lock.get(k) != v for k, v in run_keys.items())
                    or rec_lock["blind_packets_sha256"] != public[pdb]["blind_packets_sha256"]
                    or rec_lock["topology_sha256"] != sha256_file(lp.parent / f"{pdb}_topology.pt")
                    or set(rec_lock["sets"]) != {"u", "v"}):
                raise ValueError(f"Inconsistent target lock for {pdb}")
            for st, ss in rec_lock["sets"].items():
                cp = lp.parent / f"{pdb}_{st}_coords.pt"
                if (Path(ss["coords_pt"]).resolve() != cp.resolve()
                        or sha256_file(cp) != ss["coords_pt_sha256"]
                        or not (0 <= ss["tfg_zero_max_step_parity_all_200"] <= 1e-5)
                        or len(ss["packets"]) != public[pdb]["n_opaque_packets"]
                        or any("W_mid" not in pm or len(pm["eqcost_prefix_picks"]) != 4
                               for pm in ss["packets"].values())):
                    raise ValueError(f"Incomplete or inconsistent set for {pdb} {st}")
            present_locks[pdb] = rec_lock
    if len(present_locks) == len(LOCKED_STAGE1_TARGETS):
        lock_summary = {
            "schema": "phase5_card2b_stage1_blind_lock_v2",
            "locked_targets_order": list(LOCKED_STAGE1_TARGETS),
            **run_keys,
            "W_EARLY": list(W_EARLY),
            "W_MID": list(W_MID),
            "vjp_budget": VJP_BUDGET,
            "vjp_rms_floor": VJP_RMS_FLOOR,
            "vjp_atom_cap_mult": VJP_ATOM_CAP_MULT,
            "huber_delta_A": HUBER_DELTA_A,
            "targets": {pdb: present_locks[pdb] for pdb in LOCKED_STAGE1_TARGETS},
        }
        lp_tmp = out_dir / "stage1_blind_lock.json.tmp"
        lp_fin = out_dir / "stage1_blind_lock.json"
        lp_tmp.write_text(json.dumps(lock_summary, indent=2))
        os.replace(lp_tmp, lp_fin)
        print(f"[STAGE 1 FULL BLIND LOCK WRITTEN] {lp_fin} sha={sha256_file(lp_fin)}")
    else:
        print(f"[STAGE 1 PARTIAL RUN] saved per-target locks for {sorted(present_locks.keys())}; top-level lock withheld until all 3 exist.")


if __name__ == "__main__":
    main()
