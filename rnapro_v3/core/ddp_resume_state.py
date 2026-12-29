#!/usr/bin/env python3
"""Synchronous Atomic Cross-Node DDP Resumable Checkpoint Manager (adapted from Node D's audited resume_state.py).

Stores compact trainable state (live trainable params, EMA, optimizer, scheduler, optimizer_names, frozen_sha256)
plus per-rank cursor & 4-RNG states (python/numpy/torch_cpu/torch_cuda), verifies cross-rank shared state SHA
before commit, performs atomic directory rename + round-trip readback + SHA256SUMS, and also writes a lightweight
eval-ready `ema_eval.pt` alongside full resumable checkpoints.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist

_VERSION = "rnapro_v3.ddp.1"


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _json(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _json_object(obj: Any, name: str, *, nonempty: bool = True) -> Dict[str, Any]:
    _check(isinstance(obj, dict) and (bool(obj) or not nonempty), f"invalid {name}")
    enc = _json(obj)
    out = json.loads(enc)
    _check(out == obj, f"{name} must contain JSON values and string keys only")
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def state_sha256(obj: Any) -> str:
    """Deterministic SHA-256 across dense tensors, dicts, lists, scalars."""
    h = hashlib.sha256()

    def field(data: bytes) -> None:
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    def visit(x: Any) -> None:
        if torch.is_tensor(x):
            _check(x.layout == torch.strided, "only dense tensors supported")
            field(_json(["tensor", str(x.dtype), list(x.shape)]))
            raw = x.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
            field(memoryview(raw.numpy()))
        elif isinstance(x, dict):
            field(_json(["dict", len(x)]))
            for key in sorted(x, key=lambda k: (type(k).__name__, str(k))):
                visit(key)
                visit(x[key])
        elif isinstance(x, (tuple, list)):
            field(_json([type(x).__name__, len(x)]))
            for y in x:
                visit(y)
        else:
            field(_json([type(x).__name__, x]))

    visit(obj)
    return h.hexdigest()


def _ctx():
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    _check(int(os.environ.get("WORLD_SIZE", "1")) == 1, "WORLD_SIZE > 1 requires initialized process group")
    return 0, 1


def _collect(fn, world: int, stage: str):
    try:
        item = (None, fn())
    except Exception as exc:
        item = (f"{type(exc).__name__}: {exc}", None)
    items = [item]
    if world > 1:
        items = [None] * world
        dist.all_gather_object(items, item)
    errors = [f"rank {i} {err}" for i, (err, _) in enumerate(items) if err]
    if errors:
        raise RuntimeError(f"{stage}: " + " | ".join(errors))
    return [val for _, val in items]


def _rng(device_idx: Optional[int]) -> Dict[str, Any]:
    alg, keys, pos, cached, val = np.random.get_state()
    py_st = random.getstate()
    return dict(
        python=[py_st[0], list(py_st[1]), py_st[2]],
        numpy=[alg, keys.tolist(), int(pos), int(cached), float(val)],
        torch_cpu=torch.get_rng_state().tolist(),
        torch_cuda=None if device_idx is None else torch.cuda.get_rng_state(device_idx).tolist(),
    )


def _restore_rng(states: Dict[str, Any], device_idx: Optional[int]) -> None:
    version, internal, gauss = states["python"]
    random.setstate((version, tuple(internal), gauss))
    alg, keys, pos, cached, val = states["numpy"]
    np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), pos, cached, val))
    torch.set_rng_state(torch.tensor(states["torch_cpu"], dtype=torch.uint8, device="cpu"))
    if device_idx is not None:
        torch.cuda.set_rng_state(torch.tensor(states["torch_cuda"], dtype=torch.uint8, device="cpu"), device_idx)
    _check(_json(_rng(device_idx)) == _json(states), "restored RNG differs")


def _optimizer_names(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [[names[id(p)] for p in g["params"]] for g in optimizer.param_groups]


def _shared_payload(model, ema: Dict[str, torch.Tensor], optimizer, scheduler) -> Dict[str, Any]:
    _check(bool(ema) and all(isinstance(k, str) and torch.is_tensor(v) for k, v in ema.items()), "invalid EMA")
    _check(scheduler.optimizer is optimizer, "scheduler optimizer mismatch")
    live_cpu = {k: v.detach().to("cpu") for k, v in model.trainable_state_dict().items()}
    ema_cpu = {k: v.detach().to("cpu") for k, v in ema.items()}
    opt_sd = optimizer.state_dict()
    return dict(
        frozen_sha256=str(model.frozen_sha256),
        live=live_cpu,
        ema=ema_cpu,
        optimizer=opt_sd,
        scheduler=scheduler.state_dict(),
        optimizer_names=_optimizer_names(model, optimizer),
    )


def _save_file(path: Path, payload: Any) -> None:
    with path.open("xb") as f:
        if isinstance(payload, bytes):
            f.write(payload)
        else:
            torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_dir(path: Path, contract: Dict[str, Any], expected_sums_sha: Optional[str]):
    for name in ("SHA256SUMS", "metadata.json", "state.pt"):
        f = path / name
        _check(not f.is_symlink() and f.is_file(), f"missing file {name} in {path}")
    sums = (path / "SHA256SUMS").read_bytes()
    sums_sha = hashlib.sha256(sums).hexdigest()
    if expected_sums_sha is not None:
        _check(sums_sha == expected_sums_sha, "SHA256SUMS digest mismatch")
    meta_bytes = (path / "metadata.json").read_bytes()
    meta_sha = hashlib.sha256(meta_bytes).hexdigest()
    meta = json.loads(meta_bytes)
    _check(_json(meta["contract"]) == _json(contract), f"contract mismatch on resume!\n  disk={meta['contract']}\n  cur ={contract}")
    world = int(contract["world_size"])
    _check(type(meta["step"]) is int and meta["step"] >= 0, "invalid step")
    _check(len(meta["ranks"]) == world and [r["rank"] for r in meta["ranks"]] == list(range(world)), "rank table mismatch")
    state_sha = file_sha256(path / "state.pt")
    expected_lines = [f"{state_sha}  state.pt", f"{meta_sha}  metadata.json"]
    if (path / "ema_eval.pt").is_file():
        expected_lines.append(f"{file_sha256(path / 'ema_eval.pt')}  ema_eval.pt")
    _check(sums.decode("ascii").splitlines() == expected_lines, "SHA256SUMS content mismatch")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    _check(state_sha256(state) == meta["shared_sha256"], "reloaded state SHA256 mismatch")
    receipt = dict(
        step=int(meta["step"]),
        world_size=world,
        ckpt_sha256=state_sha,
        metadata_sha256=meta_sha,
        sha256sums_sha256=sums_sha,
        shared_sha256=meta["shared_sha256"],
    )
    return state, meta, receipt


def save_full_ddp_checkpoint(
    path: Path,
    *,
    model,
    ema: Dict[str, torch.Tensor],
    optimizer,
    scheduler,
    step: int,
    cursor: Dict[str, Any],
    manifest: Dict[str, Any],
    config: Dict[str, Any],
    device: torch.device,
    write_ema_eval: bool = True,
) -> Dict[str, Any]:
    """Verify frozen integrity & cross-rank shared state parity, commit atomically once, and round-trip verify."""
    rank, world = _ctx()
    dest = Path(path).resolve()
    dev_idx = device.index if device.type == "cuda" else None
    state_holder: Dict[str, Any] = {}

    def capture():
        model.verify_frozen_intact()
        _check(type(step) is int and step >= 0, "invalid step")
        contract = dict(
            format=_VERSION,
            world_size=world,
            frozen_sha256=str(model.frozen_sha256),
            manifest=_json_object(manifest, "manifest"),
            config=_json_object(config, "config"),
        )
        sh = _shared_payload(model, ema, optimizer, scheduler)
        sh_sha = state_sha256(sh)
        if rank == 0:
            state_holder["state"] = sh
        local = dict(rank=rank, cursor=_json_object(cursor, "cursor", nonempty=False), rng=_rng(dev_idx))
        ident = dict(step=int(step), contract=contract, shared_sha256=sh_sha)
        _json(local)
        return str(dest), ident, local

    parts = _collect(capture, world, "capture_ddp_ckpt")
    ident = parts[0][1]
    _check(all(d == str(dest) and _json(info) == _json(ident) for d, info, _ in parts),
           "cross-rank step, contract, or live/EMA/optimizer/scheduler digest mismatch!")
    meta = dict(**ident, ranks=[part[2] for part in parts])

    def commit_rank0():
        if rank != 0:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        _check(not dest.exists() and not dest.is_symlink(), f"checkpoint dir already exists: {dest}")
        stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
        try:
            sh = state_holder["state"]
            _save_file(stage / "state.pt", sh)
            _save_file(stage / "metadata.json", _json(meta) + b"\n")
            names = ["state.pt", "metadata.json"]
            if write_ema_eval:
                ema_payload = dict(
                    version=_VERSION,
                    ema_only=True,
                    step=int(step),
                    frozen_sha256=str(model.frozen_sha256),
                    contract=ident["contract"],
                    ema=sh["ema"],
                )
                _save_file(stage / "ema_eval.pt", ema_payload)
                names.append("ema_eval.pt")
            sums = "".join(f"{file_sha256(stage / nm)}  {nm}\n" for nm in names)
            _save_file(stage / "SHA256SUMS", sums.encode("ascii"))
            _sync_dir(stage)
            reloaded, disk_meta, receipt = _read_dir(stage, meta["contract"], hashlib.sha256(sums.encode("ascii")).hexdigest())
            del reloaded
            _check(_json(disk_meta) == _json(meta), "metadata round-trip mismatch")
            os.rename(stage, dest)
            _sync_dir(dest.parent)
            return receipt
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    receipts = _collect(commit_rank0, world, "commit_ddp_ckpt")
    return dict(**receipts[0], cursor=meta["ranks"][rank]["cursor"], path=str(dest))


def load_full_ddp_checkpoint(
    path: Path,
    *,
    model,
    ema: Dict[str, torch.Tensor],
    optimizer,
    scheduler,
    manifest: Dict[str, Any],
    config: Dict[str, Any],
    device: torch.device,
    expected_sha256sums: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify SHA256SUMS, contract, frozen_sha256 & optimizer schema; restore in place across both ranks."""
    rank, world = _ctx()
    source = Path(path).resolve()
    dev_idx = device.index if device.type == "cuda" else None
    loaded: Dict[str, Any] = {}

    def prepare():
        model.verify_frozen_intact()
        contract = dict(
            format=_VERSION,
            world_size=world,
            frozen_sha256=str(model.frozen_sha256),
            manifest=_json_object(manifest, "manifest"),
            config=_json_object(config, "config"),
        )
        state, meta, receipt = _read_dir(source, contract, expected_sha256sums)
        _check(state["frozen_sha256"] == str(model.frozen_sha256), "frozen_sha256 mismatch!")
        _check(state["optimizer_names"] == _optimizer_names(model, optimizer), "optimizer param order mismatch!")
        local = meta["ranks"][rank]
        _check((dev_idx is None) == (local["rng"]["torch_cuda"] is None), "CPU/CUDA RNG mismatch")
        loaded.update(state=state, meta=meta, local=local)
        return receipt

    receipts = _collect(prepare, world, "prepare_resume_ddp_ckpt")
    _check(all(r == receipts[0] for r in receipts), "ranks loaded different checkpoints!")

    def restore():
        st = loaded["state"]
        model.load_trainable_state_dict(st["live"])
        with torch.no_grad():
            for k, v in st["ema"].items():
                ema[k].copy_(v.to(device=ema[k].device, dtype=ema[k].dtype))
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        optimizer.zero_grad(set_to_none=True)
        act_sha = state_sha256(_shared_payload(model, ema, optimizer, scheduler))
        _check(act_sha == loaded["meta"]["shared_sha256"], "post-restore shared state SHA mismatch!")
        _restore_rng(loaded["local"]["rng"], dev_idx)

    _collect(restore, world, "restore_ddp_ckpt")
    return dict(**receipts[0], cursor=loaded["local"]["cursor"])
