#!/usr/bin/env python3
"""Diagnostic: Evaluate exact FFT channel energies (shape, elec, pi, hb, deep_core hits)
at Ref2, Obs, and Top-1 FFT pose for all 7 SE(3)-rescuable post-cutoff RNPs!
Reveals immediately whether blind FFT misses Ref2 due to sterics, electrostatics weights,
NMS pooling, or rotational grid spacing!"""
from __future__ import annotations
import sys, numpy as np, torch
from pathlib import Path

SCI_DIR = Path("/inspire/ssd/project/sais-lifescience/public/linzq_hzh/RFM_rnp_exec/phase7_science_exploration")
sys.path.insert(0, str(SCI_DIR))
import exp1_gpu_exact as e1
import exp5_h800_fft_blind_se3 as e5

DEVICE = e5.DEVICE

@torch.no_grad()
def eval_pose_channels(r_xyz_in_pframe: np.ndarray, fields: dict, r_weights: dict, N: int, h: float) -> dict:
    rt = torch.tensor(r_xyz_in_pframe, device=DEVICE, dtype=torch.float32)
    u = torch.round(rt / h).to(torch.long) % N
    ix, iy, iz = u[:, 0], u[:, 1], u[:, 2]
    out = {}
    for ch in ("shape", "elec", "pi", "hb"):
        vals = fields[ch][ix, iy, iz]
        out[ch] = float((vals * r_weights[ch]).sum().item())
    out["deep_hits"] = int(fields["deep_core"][ix, iy, iz].sum().item())
    out["sbb_hits"] = int(fields["sbb_core"][ix, iy, iz].sum().item())
    out["tot"] = 1.0 * out["shape"] + 4.5 * out["elec"] + 1.2 * out["pi"] + 0.6 * out["hb"]
    return out

def main():
    targets = [("C6","T06"), ("C6","T07"), ("C6","T08"), ("C6","T04"), ("C5","T09"), ("C6","T02"), ("C6","T10")]
    for coh, tid in targets:
        B = e5.load_target_bundle(coh, tid)
        pred, nat, xyz_obs = B["pred"], B["nat"], B["xyz_obs"]
        p_idx = np.where(pred["is_prot"])[0]
        r_idx = np.where(pred["is_rna"])[0]
        p_com = xyz_obs[p_idx].mean(axis=0)
        p_xyz0 = torch.tensor(xyz_obs[p_idx] - p_com, device=DEVICE, dtype=torch.float32)
        r_obs_pf = xyz_obs[r_idx] - p_com

        # Reconstruct Ref2 in protein frame (exact same p_xyz0!)
        nat_p_ch = sorted({str(nat["chain"][i]) for i in np.where(nat["is_prot"])[0] if str(nat["chain"][i]) in B["nat_to_pred"]})
        nat_r_ch = sorted({str(nat["chain"][i]) for i in np.where(nat["is_rna"])[0] if str(nat["chain"][i]) in B["nat_to_pred"]})
        Pp, Qp = e1.match_bb_aligned(pred, nat, B["nat_to_pred"], B["res_maps"], nat_p_ch)
        Pr, Qr = e1.match_bb_aligned(pred, nat, B["nat_to_pred"], B["res_maps"], nat_r_ch)
        Rp, tp = e1.kabsch(Pp, Qp); Rr, tr = e1.kabsch(Pr, Qr)
        # Put Ref2 RNA back into obs protein frame: x_pframe = (x_natframe - tp) @ Rp
        r_ref2_nat = xyz_obs[r_idx] @ Rr.T + tr
        r_ref2_pf = (r_ref2_nat - tp) @ Rp - p_com

        p_span = float((p_xyz0.max(dim=0).values - p_xyz0.min(dim=0).values).max().item())
        r_span = float((torch.tensor(r_obs_pf).max(dim=0).values - torch.tensor(r_obs_pf).min(dim=0).values).max().item())
        N = 128
        h = max(1.2, min(2.2, (p_span + r_span + 14.0) / float(N)))

        # Rebuild real-space fields
        Fp_s, Fp_e, Fp_p, Fp_h = e5.build_protein_fft_fields(p_xyz0, pred, p_idx, N, h)
        f_shape = torch.fft.irfftn(torch.conj(Fp_s), s=(N,N,N))
        f_elec = torch.fft.irfftn(torch.conj(Fp_e), s=(N,N,N))
        f_pi = torch.fft.irfftn(torch.conj(Fp_p), s=(N,N,N))
        f_hb = torch.fft.irfftn(torch.conj(Fp_h), s=(N,N,N))
        fields = {
            "shape": f_shape, "elec": f_elec, "pi": f_pi, "hb": f_hb,
            "deep_core": f_shape < -10.0, "sbb_core": (f_shape < -0.5) & (f_shape >= -10.0),
        }
        r_an = pred["atom_name"][r_idx]; r_el = pred["element"][r_idx]
        rw = {
            "shape": torch.tensor([1.3 if str(a) in ("P","C4'","C1'","O4'","C3'","C5'") else 1.0 for a in r_an], device=DEVICE),
            "elec": torch.tensor([1.0 if str(a) in ("P","OP1","OP2") else (0.25 if str(a) in ("O5'","O3'","O2'") else 0.0) for a in r_an], device=DEVICE),
            "pi": torch.tensor([1.0 if str(a) in e1.RNA_BASE_ATOMS else 0.0 for a in r_an], device=DEVICE),
            "hb": torch.tensor([1.0 if str(el) in ("N","O") else 0.0 for el in r_el], device=DEVICE),
        }
        ev_o = eval_pose_channels(r_obs_pf, fields, rw, N, h)
        ev_r = eval_pose_channels(r_ref2_pf, fields, rw, N, h)
        print(f"{coh} {tid} {B['pdb']} (h={h:.2f}) | OBS: tot={ev_o['tot']:+7.1f} (sh={ev_o['shape']:+6.1f} el={ev_o['elec']:+5.1f} pi={ev_o['pi']:+5.1f} hb={ev_o['hb']:+5.1f} dp={ev_o['deep_hits']:3d}) | REF2: tot={ev_r['tot']:+7.1f} (sh={ev_r['shape']:+6.1f} el={ev_r['elec']:+5.1f} pi={ev_r['pi']:+5.1f} hb={ev_r['hb']:+5.1f} dp={ev_r['deep_hits']:3d})")

if __name__ == "__main__":
    main()
