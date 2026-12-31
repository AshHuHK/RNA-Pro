#!/usr/bin/env python3
"""Strict single-node 4x H800 NCCL all-reduce + real GPU UUID + shared SSD write/read preflight probe."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
from pathlib import Path

import torch
import torch.distributed as dist

UUID_RE = re.compile(r"^(GPU-)?[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dir", type=Path, required=True)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "-1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if world_size != 4:
        raise RuntimeError(f"Expected world_size=4, got {world_size}")
    if not (0 <= rank < 4) or not (0 <= local_rank < 4):
        raise RuntimeError(f"Invalid rank/local_rank: {rank}/{local_rank}")
    dev_cnt = torch.cuda.device_count()
    if dev_cnt != 4:
        raise RuntimeError(f"Expected exactly 4 visible CUDA devices on 1x4 node, got {dev_cnt}")

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=5))
    try:
        t = torch.tensor([float(rank + 1), float((rank + 1) ** 2)], dtype=torch.float32, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        if t.tolist() != [10.0, 30.0]:
            raise RuntimeError(f"NCCL all_reduce mismatch on rank {rank}: {t.tolist()}")

        props = torch.cuda.get_device_properties(local_rank)
        raw_uuid = getattr(props, "uuid", None)
        if raw_uuid is None:
            raise RuntimeError(f"Missing real CUDA GPU UUID on rank {rank} local_rank {local_rank} (synthetic fallback forbidden)")
        uuid_str = str(raw_uuid).strip()
        if not UUID_RE.match(uuid_str):
            raise RuntimeError(f"Invalid GPU UUID format on rank {rank}: {uuid_str!r}")
        if "H800" not in str(props.name).upper():
            raise RuntimeError(f"Expected H800 GPU on rank {rank}, got {props.name!r}")
        mem_gib = props.total_memory / (1024**3)
        if mem_gib < 70.0:
            raise RuntimeError(f"GPU {local_rank} memory {mem_gib:.1f} GiB < 70 GiB")

        my_info = {
            "rank": rank,
            "local_rank": local_rank,
            "host": os.uname().nodename,
            "device_count": dev_cnt,
            "name": str(props.name),
            "uuid": uuid_str,
            "mem_gib": round(mem_gib, 2),
        }
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, my_info)

        if {g["rank"] for g in gathered} != {0, 1, 2, 3}:
            raise RuntimeError(f"Invalid global ranks: {[g['rank'] for g in gathered]}")
        if {g["local_rank"] for g in gathered} != {0, 1, 2, 3}:
            raise RuntimeError(f"Invalid local_ranks for 1x4 node: {[g['local_rank'] for g in gathered]}")
        if len({g["host"] for g in gathered}) != 1:
            raise RuntimeError(f"1x4 single-node probe observed multiple hosts: {[g['host'] for g in gathered]}")
        if len({g["uuid"] for g in gathered}) != 4:
            raise RuntimeError(f"Duplicate GPU UUIDs across ranks: {[g['uuid'] for g in gathered]}")

        if rank == 0:
            args.probe_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        p_rank = args.probe_dir / f"rank_{rank}.json"
        p_rank.write_text(json.dumps(my_info, sort_keys=True) + "\n", encoding="utf-8")
        dist.barrier()
        for r in range(4):
            got = json.loads((args.probe_dir / f"rank_{r}.json").read_text(encoding="utf-8"))
            if got["uuid"] != gathered[r]["uuid"] or got["host"] != gathered[r]["host"]:
                raise RuntimeError(f"Shared SSD visibility mismatch for rank {r}")
        dist.barrier()
        if rank == 0:
            (args.probe_dir / "nccl_probe_pass.json").write_text(
                json.dumps({"status": "PASS", "world_size": 4, "host": my_info["host"], "ranks": gathered}, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(
                f"[NCCL-4GPU-PROBE PASS] host={my_info['host']} 4xH800 distinct UUIDs verified, all_reduce=[10,30], SSD shared OK",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
