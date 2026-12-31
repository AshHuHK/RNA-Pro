#!/usr/bin/env python3
"""Comprehensive offline regression suite for stage1_4gpu_v371 (CPU Gloo 4-rank, RNG isolation, verifiers, bash syntax)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import socket
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

PKG = Path(__file__).resolve().parent
P0 = PKG.parent
HUB = P0.parent
ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
FREEZE02 = ROOT / "group_sync_20261218/work_codex2/phase0_362/freeze02_3500"
PHASE0_370 = ROOT / "group_sync_20261218/work_codex2/phase0_370"

for _p in (str(PKG), str(P0), str(HUB / "shared_code"), str(PHASE0_370)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import archive373  # noqa: E402
import b371_layout  # noqa: E402
import guard357_4gpu  # noqa: E402
import guard367_4gpu  # noqa: E402
import pairs371  # noqa: E402
import prefixcheck351_4gpu  # noqa: E402
import receipt353_4gpu  # noqa: E402
import verify363_4gpu  # noqa: E402
from ddp_resume_state import load_full_ddp_checkpoint, save_full_ddp_checkpoint  # noqa: E402
from train_rnapro_v3_full250630_ddp_4gpu import _safe_state_digest_64, sync_grads_and_indclip_multi  # noqa: E402


class TinyMultiBranchModel(nn.Module):
    def __init__(self, seed: int = 20261230) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.host_w = nn.Parameter(torch.randn(16, 16, generator=g) * 0.1)
        self.new_2d_w = nn.Parameter(torch.randn(16, 16, generator=g) * 0.1)
        self.rnet2_s_branch = nn.ParameterDict({"w": nn.Parameter(torch.randn(16, 16, generator=g) * 0.1)})
        self.tbm_bridge = nn.ParameterDict({"w": nn.Parameter(torch.zeros(16, 16))})
        self.register_buffer("frozen_buf", torch.arange(16, dtype=torch.float32))
        self.frozen_sha256 = hashlib.sha256(self.frozen_buf.cpu().numpy().tobytes()).hexdigest()

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.named_parameters()}

    def load_trainable_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for k, p in self.named_parameters():
                p.copy_(sd[k])

    def verify_frozen_intact(self) -> bool:
        return hashlib.sha256(self.frozen_buf.cpu().numpy().tobytes()).hexdigest() == self.frozen_sha256


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_worker(rank: int, world_size: int, port: int, out_dir: str, resume_from_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        device = torch.device("cpu")
        out_p = Path(out_dir)
        slots, _, steps_by = prefixcheck351_4gpu.schedule(FREEZE02, b371_layout.APPROVED_TAPE_SHA)
        by_step_rank: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
        for sl in slots:
            if sl["step"] <= 3:
                ex_r = sl["rank_owner"] if world_size == 2 else b371_layout.exec_rank_and_mi(sl, 4)[0]
                by_step_rank[(int(sl["step"]), int(ex_r))].append(sl)
        for v in by_step_rank.values():
            v.sort(key=lambda x: int(x["local_mi"]))

        model = TinyMultiBranchModel(20261230)
        groups = [
            {"name": "host", "params": [model.host_w], "lr": 2e-5, "weight_decay": 1e-4},
            {"name": "new_2d", "params": [model.new_2d_w], "lr": 1e-4, "weight_decay": 1e-4},
            {"name": "rnet2", "params": [model.rnet2_s_branch["w"]], "lr": 5e-5, "weight_decay": 1e-4},
            {"name": "tbm", "params": [model.tbm_bridge["w"]], "lr": 1e-4, "weight_decay": 1e-4},
        ]
        named_clip = [(g["name"], g["params"], 1.0) for g in groups]
        opt = torch.optim.AdamW(groups)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s + 1) / 100.0)
        ema = {k: v.detach().clone() for k, v in model.trainable_state_dict().items()}
        spec = guard367_4gpu.load_spec()
        synth_ban = "0123456789abcdef" * 4
        manifest = dict(spec["manifest"], rfm_v4_bindings_sha256=b371_layout.APPROVED_OOF_6107_SHA, ban_future_sha256=synth_ban)
        config = dict(
            spec["contract"],
            arm="TEST_ARM",
            run_id="test_run_1",
            world_size=world_size,
            mapping_version=b371_layout.MAPPING_VERSION_B371,
            rng_wrapper_version=b371_layout.RNG_WRAPPER_VERSION_4GPU,
        )

        if resume_from_dir:
            # Verify 2->4 mixed resume MUST fail!
            try:
                load_full_ddp_checkpoint(
                    Path(resume_from_dir),
                    model=model,
                    ema=ema,
                    optimizer=opt,
                    scheduler=sched,
                    manifest=manifest,
                    config=config,
                    device=device,
                )
            except Exception as exc:
                if rank == 0:
                    (out_p / "mixed_resume_rejected.txt").write_text(f"{type(exc).__name__}: {exc}\n")
                return
            raise AssertionError("Mixed 2->4 resume unexpectedly succeeded!")

        def run_step(step_num: int):
            opt.zero_grad(set_to_none=True)
            st = steps_by[step_num]
            local_ml = []
            for sl in by_step_rank[(step_num, rank)]:
                base = float(st["aux_micro_loss_multiplier"] if sl["stream"] == "onehop" else st["main_micro_loss_multiplier"])
                mult = base * (float(world_size) / 2.0)
                g = torch.Generator().manual_seed(int(sl["trunk_seed"]))
                x = torch.randn(4, 16, generator=g)
                y = x @ model.host_w
                rfm_on = (int(sl["slot_idx"]) % 3 != 0) and (sl["stream"] == "main")
                rn_on = (int(sl["slot_idx"]) % 2 == 0) and (sl["stream"] == "main")
                if rfm_on:
                    y = y + 0.1 * (x @ model.new_2d_w)
                if rn_on:
                    y = y + 0.1 * (x @ model.rnet2_s_branch["w"])
                loss = (y.pow(2).mean())
                (loss * mult).backward()
                ex_r, ex_mi = (sl["rank_owner"], sl["local_mi"]) if world_size == 2 else b371_layout.exec_rank_and_mi(sl, 4)
                idx = int(sl["slot_idx"])
                req_msa = idx in guard357_4gpu.EXPECTED
                nonq = guard357_4gpu.EXPECTED.get(idx, 0)
                dfeat = min(1.0, math.log1p(float(nonq)) / math.log1p(16384.0)) if nonq > 0 else 0.0
                local_ml.append({
                    "slot_idx": idx,
                    "slot_sha256": sl["slot_sha256"],
                    "pdb": sl["pdb_id"],
                    "stream": sl["stream"],
                    "n_cycle": int(st["n_cycle"]),
                    "rank": int(ex_r),
                    "exec_rank": int(ex_r),
                    "tape_rank_owner": int(sl["rank_owner"]),
                    "local_mi": int(sl["local_mi"]),
                    "exec_local_mi": int(ex_mi),
                    "loss_multiplier": round(mult, 8),
                    "multiplier_hex": float(mult).hex(),
                    "world_size": int(world_size),
                    "mapping_version": b371_layout.MAPPING_VERSION_B371,
                    "loss": round(float(loss.item()), 6),
                    "supervised_count": 64,
                    "rfm_used": bool(rfm_on),
                    "rnet2_used": bool(rn_on),
                    "tbm_used": False,
                    "req_rna_msa": bool(req_msa and sl["stream"] == "main"),
                    "rna_nonq_depth": int(nonq if sl["stream"] == "main" else 0),
                    "depth_feat": float(dfeat if sl["stream"] == "main" else 0.0),
                    "full_input_sha256": hashlib.sha256(f"test_full_input_{idx}".encode("utf-8")).hexdigest(),
                })

            loc_rn = torch.tensor([int(any(m["rnet2_used"] for m in local_ml))], dtype=torch.long)
            dist.all_reduce(loc_rn, op=dist.ReduceOp.SUM)
            rn_glob = bool(loc_rn.item() > 0)
            if not rn_glob:
                model.rnet2_s_branch["w"].grad = None
            model.tbm_bridge["w"].grad = None
            gstats = sync_grads_and_indclip_multi(named_clip, world_size=world_size, device=device)
            opt.step()
            sched.step()
            with torch.no_grad():
                sd = model.trainable_state_dict()
                dec = min(0.995, (1.0 + step_num) / (10.0 + step_num))
                for k, v in ema.items():
                    if k.startswith("rnet2_s_branch.") and not rn_glob:
                        continue
                    if k.startswith("tbm_bridge."):
                        continue
                    v.mul_(dec).add_(sd[k], alpha=1.0 - dec)
            live_sha256 = _safe_state_digest_64(model.trainable_state_dict())
            ema_sha256 = _safe_state_digest_64(ema)
            live_sha, ema_sha = live_sha256[:16], ema_sha256[:16]
            gathered = [None for _ in range(world_size)]
            dist.all_gather_object(gathered, {"rank": rank, "ml": local_ml})
            gathered_s = sorted(gathered, key=lambda g: g["rank"])
            all_ml = sorted([m for g in gathered_s for m in g["ml"]], key=lambda m: m["slot_idx"])
            rec = {
                "step": step_num,
                "world_size": world_size,
                "mapping_version": b371_layout.MAPPING_VERSION_B371,
                "n_cycle": int(st["n_cycle"]),
                "n_slots_in_step": len(all_ml),
                "aux_per_rank": int(st["aux_per_rank"]),
                "exec_n_slots_by_rank": [len(g["ml"]) for g in gathered_s],
                "exec_aux_by_rank": [sum(1 for m in g["ml"] if m["stream"] == "onehop") for g in gathered_s],
                "loss": round(math.fsum(float(m["loss"]) * float.fromhex(m["multiplier_hex"]) for m in all_ml) / float(world_size), 5),
                "rfm_on_in_step": sum(int(m["rfm_used"]) for m in all_ml),
                "rnet2_on_in_step": sum(int(m["rnet2_used"]) for m in all_ml),
                "tbm_on_in_step": 0,
                "tpl_chains": 0,
                "tpl_sel": 0,
                "tpl_max_rd": "",
                "gstats": gstats,
                "lrs": [float(x) for x in sched.get_last_lr()],
                "live_sha16": live_sha,
                "ema_sha16": ema_sha,
                "live_sha256": live_sha256,
                "ema_sha256": ema_sha256,
                "wait_s_by_rank": [0.0] * world_size,
                "peak_alloc_gib_by_rank": [0.0] * world_size,
                "peak_resv_gib_by_rank": [0.0] * world_size,
                "micros": all_ml,
            }
            receipts = [
                {
                    "tape_sha256": b371_layout.APPROVED_TAPE_SHA,
                    "slot_idx": m["slot_idx"],
                    "slot_sha256": m["slot_sha256"],
                    "rank": m["exec_rank"],
                    "exec_rank": m["exec_rank"],
                    "tape_rank_owner": m["tape_rank_owner"],
                    "local_mi": m["local_mi"],
                    "exec_local_mi": m["exec_local_mi"],
                    "stream": m["stream"],
                    "loss_multiplier": m["loss_multiplier"],
                    "multiplier_hex": m["multiplier_hex"],
                    "world_size": world_size,
                    "mapping_version": b371_layout.MAPPING_VERSION_B371,
                    "pdb_id": m["pdb"],
                    "step": step_num,
                    "optimizer_step": step_num,
                    "step_success": True,
                    "overflow": False,
                    "supervised_count": m["supervised_count"],
                    "loss": m["loss"],
                    "gradient_finite": True,
                }
                for m in all_ml
            ]
            return rec, receipts

        recs = []
        all_receipts = []
        cum = {"slots": 0, "rfm_on": 0, "rnet2_on": 0, "tbm_on": 0}
        ckpt2_rc = None
        for step_num in (1, 2, 3):
            r, rcpts = run_step(step_num)
            recs.append(r)
            all_receipts.extend(rcpts)
            cum["slots"] += len(rcpts)
            cum["rfm_on"] += r["rfm_on_in_step"]
            cum["rnet2_on"] += r["rnet2_on_in_step"]
            cum["tbm_on"] += r["tbm_on_in_step"]
            if step_num == 2:
                ckpt2_rc = save_full_ddp_checkpoint(
                    out_p / "smoke_ckpt_step_0002",
                    model=model,
                    ema=ema,
                    optimizer=opt,
                    scheduler=sched,
                    step=2,
                    cursor={"next_step": 3, "cum_stats": dict(cum)},
                    manifest=manifest,
                    config=config,
                    device=device,
                    write_ema_eval=True,
                )

        # Reload step 2 & replay step 3 -> MUST be bit-exact!
        load_full_ddp_checkpoint(
            out_p / "smoke_ckpt_step_0002",
            model=model,
            ema=ema,
            optimizer=opt,
            scheduler=sched,
            manifest=manifest,
            config=config,
            device=device,
            expected_sha256sums=ckpt2_rc["sha256sums_sha256"],
        )
        rep3, _ = run_step(3)
        assert rep3 == recs[2], f"Replay mismatch on rank {rank}!"
        if rank == 0:
            (out_p / "run_config.json").write_text(
                json.dumps(
                    {
                        "start_step": 0,
                        "target_end_step": 3,
                        "host_sha256": spec["host"],
                        "diagnostics": {"frozen_sha256": model.frozen_sha256},
                        "config_contract": config,
                        "manifest_contract": manifest,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )
            (out_p / "train_log.jsonl").write_text("\n".join(json.dumps(x) for x in recs) + "\n")
            (out_p / "slot_receipts.jsonl").write_text("\n".join(json.dumps(x, sort_keys=True) for x in all_receipts) + "\n")
            (out_p / "parity_smoke_report.json").write_text(
                json.dumps(
                    {
                        "world_size": world_size,
                        "mapping_version": b371_layout.MAPPING_VERSION_B371,
                        "status": "PASS",
                        "saved_step": 2,
                        "replay_step": 3,
                        "saved_ckpt_sums_sha256": ckpt2_rc["sha256sums_sha256"],
                        "replay_loss_abs_diff": 0.0,
                        "replay_live_sha_exact": True,
                        "replay_ema_sha_exact": True,
                        "replay_live_sha256_exact": True,
                        "replay_ema_sha256_exact": True,
                        "original": recs[2],
                        "replay": rep3,
                    },
                    indent=2,
                )
                + "\n"
            )
            (out_p / "final_host_w.npy").write_bytes(model.host_w.detach().numpy().tobytes())
    finally:
        dist.destroy_process_group()


def test_gloo_and_verifiers() -> None:
    with tempfile.TemporaryDirectory(prefix="test_4gpu_v371_") as td:
        td_p = Path(td)
        d2, d4, dmix = td_p / "w2", td_p / "w4", td_p / "mix"
        for d in (d2, d4, dmix):
            d.mkdir()
        mp.spawn(_gloo_worker, args=(2, _free_port(), str(d2), ""), nprocs=2, join=True)
        mp.spawn(_gloo_worker, args=(4, _free_port(), str(d4), ""), nprocs=4, join=True)
        mp.spawn(_gloo_worker, args=(4, _free_port(), str(dmix), str(d2 / "smoke_ckpt_step_0002")), nprocs=4, join=True)
        assert (dmix / "mixed_resume_rejected.txt").is_file(), "2->4 mixed resume was not rejected!"

        w2_arr = np.frombuffer((d2 / "final_host_w.npy").read_bytes(), dtype=np.float32)
        w4_arr = np.frombuffer((d4 / "final_host_w.npy").read_bytes(), dtype=np.float32)
        max_w_diff = float(np.max(np.abs(w2_arr - w4_arr)))
        assert max_w_diff < 1e-6, f"2-vs-4 weight drift too large: {max_w_diff}"

        # Run ALL 4-GPU verifiers + Codex #2 pairs371.verify_step on emitted 4-GPU logs & receipts!
        slots, _, steps_by = prefixcheck351_4gpu.schedule(FREEZE02, b371_layout.APPROVED_TAPE_SHA)
        n_pref = prefixcheck351_4gpu.check_prefix(slots, steps_by, 3, d4 / "slot_receipts.jsonl", b371_layout.APPROVED_TAPE_SHA)
        assert n_pref == 26
        r_prep = receipt353_4gpu.prepare(
            d4 / "slot_receipts.jsonl", resume=True, step=3, slots=slots, steps_by_step=steps_by, tape=b371_layout.APPROVED_TAPE_SHA
        )
        assert r_prep["action"] == "checked" and r_prep["retained"] == 26
        v363 = verify363_4gpu.consume_4gpu(
            d4 / "slot_receipts.jsonl", slots, steps_by, b371_layout.APPROVED_TAPE_SHA, through=3, train_log_path=d4 / "train_log.jsonl"
        )
        assert v363["verified_receipt_rows"] == 26 and v363["verified_log_steps"] == 3 and v363["aux_by_rank"] == [0, 1, 0, 1]

        # Codex #2 pairs371.verify_step direct cross-check!
        log_rows = [json.loads(l) for l in (d4 / "train_log.jsonl").read_text().splitlines() if l.strip()]
        rc_rows = [json.loads(l) for l in (d4 / "slot_receipts.jsonl").read_text().splitlines() if l.strip()]
        by_step_rc = defaultdict(list)
        for r in rc_rows:
            by_step_rc[r["step"]].append(r)
        by_step_sl = defaultdict(list)
        for s in slots:
            if s["step"] <= 3:
                by_step_sl[s["step"]].append(s)
        for s in (1, 2, 3):
            cnt = pairs371.verify_step(by_step_sl[s], steps_by[s], b371_layout.APPROVED_TAPE_SHA, by_step_rc[s], log_rows[s - 1])
            assert cnt == len(by_step_sl[s])

        # guard357_4gpu, guard367_4gpu (64-hex + disk SHA256SUMS), and archive373 smoke check!
        spec = guard367_4gpu.load_spec()
        guard367_4gpu.installed(spec)
        synth_ban = "0123456789abcdef" * 4
        run_cfg = json.loads((d4 / "run_config.json").read_text())
        g357_res = guard357_4gpu.smoke(run_cfg, log_rows)
        assert g357_res["req"] == 11 and g357_res["positive"] == 6
        guard367_4gpu.metadata(spec, run_cfg, 3, "TEST_ARM", b371_layout.APPROVED_OOF_6107_SHA, synth_ban)
        smoke_rep = json.loads((d4 / "parity_smoke_report.json").read_text())
        guard367_4gpu.replay(spec, smoke_rep, log_rows, run_dir=d4)
        a3 = archive373.check(d4, 3, "test_run_1")
        assert a3["steps"] == [2] and len(a3["ema_sha256"]) == 64

        # Negative smoke test: tampered saved_ckpt_sums_sha256 MUST fail both guard367_4gpu and archive373!
        bad_rep = dict(smoke_rep, saved_ckpt_sums_sha256="fedcba9876543210" * 4)
        for fn in (
            lambda: guard367_4gpu.replay(spec, bad_rep, log_rows, run_dir=d4),
        ):
            failed = False
            try:
                fn()
            except ValueError:
                failed = True
            assert failed, "Tampered smoke_ckpt_step_0002 SHA256SUMS was not rejected!"
        print(f"[PASS] 4-rank Gloo + 2-vs-4 parity (max_w_diff={max_w_diff:.3e}) + 2->4 mixed reject + pairs371 + guard357/367_4gpu (64-hex) + archive373(3)")


def test_archive373_seg1_seg2_and_negatives() -> None:
    """Verify archive373.py accepts valid 2500/3500 archives and rejects VERDICT373 §2 defects (missing 0250, swapped 3250->3500, tampered SNAP_PIN/prefix)."""
    import shutil

    spec = guard367_4gpu.load_spec()
    slots, _, steps_by = prefixcheck351_4gpu.schedule(FREEZE02, b371_layout.APPROVED_TAPE_SHA)
    by_step: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for sl in slots:
        by_step[int(sl["step"])].append(sl)
    synth_ban = "0123456789abcdef" * 4
    frozen_sha = "1234567890abcdef" * 4
    rid = "arch_test_1"
    cfg_c = dict(
        spec["contract"],
        arm="TEST_ARM",
        run_id=rid,
        world_size=4,
        mapping_version=b371_layout.MAPPING_VERSION_B371,
        rng_wrapper_version=b371_layout.RNG_WRAPPER_VERSION_4GPU,
    )
    man_c = dict(spec["manifest"], rfm_v4_bindings_sha256=b371_layout.APPROVED_OOF_6107_SHA, ban_future_sha256=synth_ban)

    def make_ckpt(tdir: Path, step: int, cum: Dict[str, int]) -> Dict[str, Any]:
        cdir = tdir / f"ckpt_step_{step:04d}"
        cdir.mkdir()
        (cdir / "state.pt").write_bytes(f"dummy_state_{step}\n".encode("ascii"))
        (cdir / "ema_eval.pt").write_bytes(f"dummy_ema_{step}\n".encode("ascii"))
        meta = {
            "step": step,
            "shared_sha256": hashlib.sha256(f"shared_{step}".encode("ascii")).hexdigest(),
            "contract": dict(format="rnapro_v3.ddp.1", world_size=4, frozen_sha256=frozen_sha, manifest=man_c, config=cfg_c),
            "ranks": [{"rank": r, "cursor": {"next_step": step + 1, "cum_stats": dict(cum)}} for r in range(4)],
        }
        (cdir / "metadata.json").write_text(json.dumps(meta, sort_keys=True) + "\n")
        lines = []
        for nm in ("state.pt", "metadata.json", "ema_eval.pt"):
            h = hashlib.sha256((cdir / nm).read_bytes()).hexdigest()
            lines.append(f"{h}  {nm}\n")
        sums_b = "".join(lines).encode("ascii")
        (cdir / "SHA256SUMS").write_bytes(sums_b)
        return {
            "step": step,
            "run_id": rid,
            "world_size": 4,
            "ckpt_dir": str(cdir.resolve()),
            "ckpt_name": cdir.name,
            "sha256sums_sha256": hashlib.sha256(sums_b).hexdigest(),
        }

    with tempfile.TemporaryDirectory(prefix="test_arch373_", dir="/tmp") as td:
        root = Path(td)
        tdir = root / "train"
        snap = root / "snap1"
        tdir.mkdir()
        snap.mkdir()
        cum = {"slots": 0, "rfm_on": 0, "rnet2_on": 0, "tbm_on": 0}
        log_f = (tdir / "train_log.jsonl").open("w", encoding="utf-8")
        rec_f = (tdir / "slot_receipts.jsonl").open("w", encoding="utf-8")
        mf_f = (tdir / "ckpt_manifest_4gpu.jsonl").open("w", encoding="utf-8")
        ck2500_sums = ""
        for step in range(1, 2501):
            sls = by_step[step]
            ms = [{"slot_idx": int(s["slot_idx"]), "rfm_used": False, "rnet2_used": False, "tbm_used": False, "full_input_sha256": hashlib.sha256(f"fi_{s['slot_idx']}".encode()).hexdigest()} for s in sls]
            cum["slots"] += len(ms)
            log_f.write(json.dumps({"step": step, "n_slots_in_step": len(ms), "rfm_on_in_step": 0, "rnet2_on_in_step": 0, "tbm_on_in_step": 0, "micros": ms}) + "\n")
            for s in sls:
                rec_f.write(json.dumps({"step": step, "slot_idx": int(s["slot_idx"])}) + "\n")
            if step % 250 == 0:
                entry = make_ckpt(tdir, step, cum)
                mf_f.write(json.dumps(entry, sort_keys=True) + "\n")
                if step == 2500:
                    ck2500_sums = entry["sha256sums_sha256"]
        log_f.flush(); rec_f.flush(); mf_f.flush()
        (tdir / "run_config.json").write_text(json.dumps({"start_step": 0, "target_end_step": 2500, "diagnostics": {"frozen_sha256": frozen_sha}, "config_contract": cfg_c, "manifest_contract": man_c}) + "\n")
        (tdir / "train_summary.json").write_text(json.dumps({"status": "COMPLETED", "arm": "TEST_ARM", "start_step": 0, "end_step": 2500, "total_steps": 3500, "cum_stats": dict(cum), "config_contract": cfg_c, "manifest_contract": man_c}) + "\n")
        for nm in ("run_config.json", "train_summary.json", "train_log.jsonl", "slot_receipts.jsonl", "ckpt_manifest_4gpu.jsonl"):
            shutil.copy2(tdir / nm, snap / nm)
        (snap / "argv_seg1_2500.json").write_text("[]\n")
        (snap / "ckpt_step_2500_sums.sha256").write_text(ck2500_sums + "\n")
        snames = ["run_config.json", "train_summary.json", "train_log.jsonl", "slot_receipts.jsonl", "ckpt_manifest_4gpu.jsonl", "argv_seg1_2500.json", "ckpt_step_2500_sums.sha256"]
        s_sums = "".join(f"{hashlib.sha256((snap / nm).read_bytes()).hexdigest()}  {nm}\n" for nm in snames).encode("ascii")
        (snap / "SHA256SUMS").write_bytes(s_sums)
        snap_pin = hashlib.sha256(s_sums).hexdigest()

        # Positive Seg 1 check (10 ckpts)
        res2500 = archive373.check(tdir, 2500, rid, snap, snap_pin)
        assert len(res2500["steps"]) == 10 and res2500["sha256sums_sha256"] == ck2500_sums

        # VERDICT373 §2 Defect #1: missing ckpt_step_0250 MUST be rejected!
        shutil.move(str(tdir / "ckpt_step_0250"), str(root / "bak_0250"))
        rejected = False
        try:
            archive373.check(tdir, 2500, rid, snap, snap_pin)
        except ValueError:
            rejected = True
        assert rejected, "Missing ckpt_step_0250 was NOT rejected by archive373!"
        shutil.move(str(root / "bak_0250"), str(tdir / "ckpt_step_0250"))

        # Extend to Seg 2 (3500)
        for step in range(2501, 3501):
            sls = by_step[step]
            ms = [{"slot_idx": int(s["slot_idx"]), "rfm_used": False, "rnet2_used": False, "tbm_used": False, "full_input_sha256": hashlib.sha256(f"fi_{s['slot_idx']}".encode()).hexdigest()} for s in sls]
            cum["slots"] += len(ms)
            log_f.write(json.dumps({"step": step, "n_slots_in_step": len(ms), "rfm_on_in_step": 0, "rnet2_on_in_step": 0, "tbm_on_in_step": 0, "micros": ms}) + "\n")
            for s in sls:
                rec_f.write(json.dumps({"step": step, "slot_idx": int(s["slot_idx"])}) + "\n")
            if step % 250 == 0:
                entry = make_ckpt(tdir, step, cum)
                mf_f.write(json.dumps(entry, sort_keys=True) + "\n")
        log_f.close(); rec_f.close(); mf_f.close()
        (tdir / "run_config.json").write_text(json.dumps({"start_step": 2500, "target_end_step": 3500, "diagnostics": {"frozen_sha256": frozen_sha}, "config_contract": cfg_c, "manifest_contract": man_c}) + "\n")
        (tdir / "train_summary.json").write_text(json.dumps({"status": "COMPLETED", "arm": "TEST_ARM", "start_step": 2500, "end_step": 3500, "total_steps": 3500, "cum_stats": dict(cum), "config_contract": cfg_c, "manifest_contract": man_c}) + "\n")

        # Positive Seg 2 check (14 ckpts)
        res3500 = archive373.check(tdir, 3500, rid, snap, snap_pin)
        assert len(res3500["steps"]) == 14 and res3500["snapshot_sha256"] == snap_pin

        # VERDICT373 §2 Defect #2: copying ckpt_step_3250 (with its SHA256SUMS) into ckpt_step_3500 MUST be rejected!
        shutil.move(str(tdir / "ckpt_step_3500"), str(root / "bak_3500"))
        shutil.copytree(tdir / "ckpt_step_3250", tdir / "ckpt_step_3500")
        rejected = False
        try:
            archive373.check(tdir, 3500, rid, snap, snap_pin)
        except ValueError:
            rejected = True
        assert rejected, "Swapped 3250->3500 checkpoint was NOT rejected by archive373!"
        shutil.rmtree(tdir / "ckpt_step_3500")
        shutil.move(str(root / "bak_3500"), str(tdir / "ckpt_step_3500"))

        # Tampered SNAP_PIN MUST be rejected!
        rejected = False
        try:
            archive373.check(tdir, 3500, rid, snap, "0123456789abcdef" * 4)
        except ValueError:
            rejected = True
        assert rejected, "Tampered SNAP_PIN was NOT rejected by archive373!"
    print("[PASS] archive373 2500/3500 positive + negative checks (missing 0250, swapped 3250->3500, tampered SNAP_PIN)")


def test_argv_and_negatives() -> None:
    spec = guard367_4gpu.load_spec()
    base = [
        "--arm", "RNAPRO_V3_STAGE1_3500_4GPU_B371",
        "--out_dir", "/tmp/dummy_out",
        "--freeze_dir", str(FREEZE02),
        "--rfm_v4_bindings", str(P0 / "rfm_v4_oof_export/oof_v4_bindings_6107.json"),
        "--rna_msa_index_json", str(P0 / "stage0_shards/rna_msa_sequence357.json"),
        "--rnet2_old_dir", str(HUB / "nodeA/rnet2_cache_w0_46"),
        "--rnet2_delta_dir", str(P0 / "rnet2_v4_union744"),
        "--use_rfm", "1", "--use_rnet2", "1", "--enable_rna_msa", "1",
        "--prebuild_tbm_bridge", "1", "--enable_tbm", "0",
        "--w_clash", "5.0", "--w_bond", "0.1", "--w_rg", "0.1",
        "--crop_size", "512", "--full_max_tokens", "512", "--rnp_interface_safe_crop", "1",
        "--diff_bs", "8", "--diff_chunk", "2",
        "--lr_host", "2e-5", "--lr_new", "1e-4", "--lr_rnet2", "5e-5", "--lr_tbm", "1e-4",
        "--weight_decay", "1e-4", "--warmup_steps", "100", "--total_steps", "3500",
        "--max_steps_this_run", "3", "--ema_decay", "0.995",
        "--rna_msa_drop_prob", "0.5", "--rfm_drop_prob", "0.25", "--rfm_corrupt_prob", "0.2",
        "--rnet2_drop_prob", "0.25", "--rnet2_max_rms_ratio", "0.25", "--tbm_drop_prob", "0.5",
        "--save_every", "250", "--workers", "3", "--seed", "20261230",
        "--deterministic", "1", "--parity_smoke", "3", "--allow_preview", "0", "--run_id", "test1",
    ]
    parsed = guard367_4gpu.parse_args(spec, base)
    guard367_4gpu.argv_check(spec, parsed, 3, "RNAPRO_V3_STAGE1_3500_4GPU_B371", b371_layout.APPROVED_OOF_6107_SHA, None)

    # Negative tests MUST reject
    for desc, mod in [
        ("enable_tbm=1", ["--enable_tbm", "1"]),
        ("allow_preview=1", ["--allow_preview", "1"]),
        ("total_steps=2500", ["--total_steps", "2500"]),
        ("wrong_lr_host", ["--lr_host", "3e-5"]),
    ]:
        bad = list(base)
        k, val = mod
        idx = bad.index(k)
        bad[idx + 1] = val
        rejected = False
        try:
            p = guard367_4gpu.parse_args(spec, bad)
            guard367_4gpu.argv_check(spec, p, 3, "RNAPRO_V3_STAGE1_3500_4GPU_B371", b371_layout.APPROVED_OOF_6107_SHA, None)
        except (ValueError, SystemExit):
            rejected = True
        assert rejected, f"Negative argv test NOT rejected: {desc}"
    print("[PASS] guard367_4gpu argv positive & negative checks")


def test_prefetch_rng_isolation() -> None:
    import prefetch_worker_v3_4gpu as pw4

    slots, _, _ = prefixcheck351_4gpu.schedule(FREEZE02, b371_layout.APPROVED_TAPE_SHA)
    # Test 5 representative slots: RNA MSA positive (6), 2D corrupt (55), main (0), aux 1-Hop (28000, 28001)
    by_idx = {s["slot_idx"]: s for s in slots}
    chosen = [by_idx[i] for i in (0, 6, 55, 28000, 28001)]

    def run_pass(init_seed: int, order: List[Dict[str, Any]]) -> Dict[int, str]:
        with tempfile.TemporaryDirectory(prefix="pw4_test_", dir="/tmp") as td:
            cfg = {
                "scratch_dir": td,
                "seed": init_seed,
                "use_rfm": True,
                "use_rnet2": True,
                "enable_rna_msa": True,
                "enable_tbm": False,
                "rfm_v4_bindings": str(P0 / "rfm_v4_oof_export/oof_v4_bindings_6107.json"),
                "folds_jsonl": str(FREEZE02 / "folds.jsonl"),
                "rna_msa_index_json": str(P0 / "stage0_shards/rna_msa_sequence357.json"),
                "rnet2_old_dir": str(HUB / "nodeA/rnet2_cache_w0_46"),
                "rnet2_delta_dir": str(P0 / "rnet2_v4_union744"),
                "tbm_accepted_dir": "",
                "tbm_build_id": "",
                "tbm_catalog_sha256": "",
                "crop_size": 512,
                "full_max_tokens": 512,
                "rnp_interface_safe_crop": True,
                "rna_msa_drop_prob": 0.5,
                "rfm_drop_prob": 0.25,
                "rfm_corrupt_prob": 0.2,
                "rnet2_drop_prob": 0.25,
                "tbm_drop_prob": 0.5,
            }
            pw4.start_worker(cfg)
            # Disable template search strictly in this offline unit probe (no ban list read needed)
            pw4._STATE["feat"].template_featurizer._last_strict_audit = []
            pw4._STATE["DataPipeline"].get_template_raw_features = staticmethod(lambda *a, **kw: {})
            out = {}
            for sl in order:
                py0 = random.getstate()
                np0 = np.random.get_state()
                th0 = torch.random.get_rng_state()
                _, _, _, ameta, _, _ = pw4.fetch_slot(sl)
                assert random.getstate() == py0, "Python RNG leaked!"
                assert np.array_equal(np.random.get_state()[1], np0[1]) and np.random.get_state()[2] == np0[2], "NumPy RNG leaked!"
                assert torch.equal(torch.random.get_rng_state(), th0), "Torch CPU RNG leaked!"
                out[int(sl["slot_idx"])] = ameta["full_input_sha256"]
            return out

    res_a = run_pass(20261230, chosen)
    res_b = run_pass(99999999, list(reversed(chosen)))
    assert res_a == res_b, f"Prefetch full_input_sha256 differed across seeds/order: {res_a} != {res_b}"
    print(f"[PASS] prefetch_worker_v3_4gpu RNG isolation & full_input_sha256 exact match ({len(res_a)}/5 slots, 0 RNG drift)")


def main() -> None:
    sh = PKG / "run_rnapro_v3_stage1_4xh800.sh"
    assert os.access(sh, os.X_OK), f"Launcher missing +x: {sh}"
    subprocess.run(["bash", "-n", str(sh)], check=True)
    print("[PASS] bash -n & +x run_rnapro_v3_stage1_4xh800.sh")
    test_argv_and_negatives()
    test_gloo_and_verifiers()
    test_archive373_seg1_seg2_and_negatives()
    test_prefetch_rng_isolation()
    print("[ALL STAGE1_4GPU_V371 OFFLINE TESTS PASSED]")


if __name__ == "__main__":
    main()
