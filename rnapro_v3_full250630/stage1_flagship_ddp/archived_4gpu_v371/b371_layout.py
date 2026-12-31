#!/usr/bin/env python3
"""Authoritative B371 4-GPU execution layout and exact multiplier contract for Stage 1 (freeze02_3500).

Zero mutation of freeze02_3500 two-owner tape:
  - Main slots (`stream == 'main'`, `local_mi in 0..3`):
      exec_rank = 2 * rank_owner + (local_mi // 2), exec_local_mi = local_mi % 2
  - Aux slots (`stream == 'onehop'`, `local_mi == 4`):
      exec_rank = 2 * rank_owner + (step % 2), exec_local_mi = 2
  - Exact multiplier: 2.0 * float(step_meta[base_key]), synchronized by global SUM / 4.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

WORLD_SIZE_4GPU = 4
MAPPING_VERSION_B371 = "B371_STEP_PARITY_AUX_V1"
RNG_WRAPPER_VERSION_4GPU = "worker_cpu_v1"
APPROVED_TAPE_SHA = "ee85a78e39bfe9a7556dc30302d010f415bce6ae7f5ea9067fea6d0933b57cda"
APPROVED_FREEZE_SHA = "d424355511fbed4d8e4e2f4a6ed681c116300cfd772ce74103cbb7ed591bb8c4"
APPROVED_RNA_MSA_SHA = "ad03e18c34ccdc269fecf4c00fbb2633ce83de650786bc83283e6350a35a9dfb"
APPROVED_OOF_6107_SHA = "687a35247cdc03ee08d000ba1c4d9c418c91ce8fb0d65db491bad55159daabb7"
APPROVED_TEACHERS_LEDGER_SHA = "40496bb6a6ff31ec167398e8d2d2761fc2c0667d504e3072331f9ae247bc7140"
APPROVED_MASTER_PLAN_SHA = "af3a92a6780a6e373664cc54887f41a0de0d595a2e71478a1f8dab8a0a16fd7c"


def need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def exec_rank_and_mi(slot: Dict[str, Any], world_size: int = WORLD_SIZE_4GPU) -> Tuple[int, int]:
    need(type(world_size) is int and world_size == WORLD_SIZE_4GPU, f"world_size must be 4, got {world_size!r}")
    owner = slot["rank_owner"]
    j = slot["local_mi"]
    step = slot["step"]
    stream = slot["stream"]
    need(type(owner) is int and owner in (0, 1), f"invalid rank_owner: {owner!r}")
    need(type(j) is int and type(step) is int and 1 <= step <= 3500, f"invalid local_mi/step: {j!r}/{step!r}")
    if stream == "main" and 0 <= j <= 3:
        return 2 * owner + (j // 2), j % 2
    if stream == "onehop" and j == 4:
        return 2 * owner + (step % 2), 2
    raise ValueError(f"invalid stream/local_mi: {stream!r}/{j!r}")


def exact_multiplier(slot: Dict[str, Any], step_meta: Dict[str, Any], world_size: int = WORLD_SIZE_4GPU) -> float:
    need(type(world_size) is int and world_size == WORLD_SIZE_4GPU, f"world_size must be 4, got {world_size!r}")
    need(int(step_meta["step"]) == int(slot["step"]), "step mismatch between slot and step_meta")
    stream = slot["stream"]
    if stream == "onehop":
        need(int(step_meta["aux_per_rank"]) == 1, "unexpected onehop slot on non-aux step")
        base = float(step_meta["aux_micro_loss_multiplier"])
    elif stream == "main":
        base = float(step_meta["main_micro_loss_multiplier"])
    else:
        raise ValueError(f"unknown stream: {stream!r}")
    need(math.isfinite(base) and 0.0 < base <= 1.0, f"invalid base multiplier: {base!r}")
    return float(base * 2.0)


def expected_exec_fields(slot: Dict[str, Any], step_meta: Dict[str, Any]) -> Dict[str, Any]:
    ex_r, ex_mi = exec_rank_and_mi(slot, WORLD_SIZE_4GPU)
    mult = exact_multiplier(slot, step_meta, WORLD_SIZE_4GPU)
    return {
        "slot_idx": int(slot["slot_idx"]),
        "slot_sha256": str(slot["slot_sha256"]),
        "step": int(slot["step"]),
        "tape_rank_owner": int(slot["rank_owner"]),
        "exec_rank": int(ex_r),
        "rank": int(ex_r),
        "local_mi": int(slot["local_mi"]),
        "exec_local_mi": int(ex_mi),
        "stream": str(slot["stream"]),
        "loss_multiplier": round(mult, 8),
        "multiplier_hex": mult.hex(),
        "world_size": WORLD_SIZE_4GPU,
        "mapping_version": MAPPING_VERSION_B371,
    }


def expected_rank_slot_count(step_meta: Dict[str, Any], exec_rank: int) -> int:
    need(type(exec_rank) is int and 0 <= exec_rank < WORLD_SIZE_4GPU, f"bad exec_rank: {exec_rank!r}")
    step = int(step_meta["step"])
    has_aux = int(step_meta["aux_per_rank"]) == 1 and (step % 2 == exec_rank % 2)
    return 2 + (1 if has_aux else 0)
