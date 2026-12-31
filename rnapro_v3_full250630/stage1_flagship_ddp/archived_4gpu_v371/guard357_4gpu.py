#!/usr/bin/env python3
"""Standalone 4-GPU (B371) check of pinned sequence RNA MSA mapping and 3-step smoke canaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

from b371_layout import (
    APPROVED_RNA_MSA_SHA,
    APPROVED_TAPE_SHA,
    MAPPING_VERSION_B371,
    WORLD_SIZE_4GPU,
    exec_rank_and_mi,
)

INDEX = APPROVED_RNA_MSA_SHA
MAP = "310ebcd14a262ac399cff738a4c5ed05a6b91a66635a5d4c26f42b8c8de1667c"
TAPE = APPROVED_TAPE_SHA
P0 = Path(__file__).resolve().parent.parent


def file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def check(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(detail)


def index(path: Path, source_map: Path, raw: Path | None) -> Dict[str, Any]:
    b = path.read_bytes()
    check(hashlib.sha256(b).hexdigest() == INDEX, "RNA index SHA mismatch")
    obj = json.loads(b)
    check(len(obj) == 4961, "entry count")
    keys = {hashlib.sha256(k.encode()).hexdigest(): v for k, v in obj.items()}
    check(file_sha(source_map) == MAP, "source receipt mismatch")
    rows = [json.loads(l) for l in source_map.read_text().splitlines()]
    sel = [r for r in rows if "source" in r]
    check(len(sel) == len(keys) and {r["key"]: [r["source"]] for r in sel} == keys, "key/source mismatch")
    if raw:
        def verify(r: Dict[str, Any]) -> None:
            z = r["source"]
            p = raw / z / (z + "_all.a3m")
            check(p.stat().st_size == r["bytes"] and file_sha(p) == r["source_sha"], "missing or changed " + z)

        with ThreadPoolExecutor(5) as pool:
            list(pool.map(verify, sel))
    return dict(sequence_keys=len(obj), nonquery_pre=sum(r["depth"] > 0 for r in sel), rehashed_files=len(sel) if raw else 0)


# (step, tape_rank_owner, local_mi, stream, pdb, slot_sha256)
CANARIES_BASE = {
    0: (1, 0, 0, "main", "2p7e", "f8e3f17b2bdd8a2ebabf1f94cb515a683c5b45d5ba43a6d4b049a3b3a508e2bc"),
    1: (1, 1, 0, "main", "7rq5", "939e594c131b88deed7b518c0afb10045307b0e8f4d8f3e935d5b3a099285de0"),
    2: (1, 1, 1, "main", "8k85", "a42e8cdac18ef065ce1fb96315130a58221338af09d9202214effd76a7d2fe67"),
    3: (1, 0, 1, "main", "6bk8", "9b37d9923be185dc22046327ed74ce48d1feef16199139e5649b6f4f9ac3f08c"),
    4: (1, 0, 2, "main", "8p4f", "4eeee775ac44c48e5fe80436c787447e102fc99733950dfd2e3f84522384564a"),
    5: (1, 1, 2, "main", "7eoh", "487aee254f00ec4b1ba9b8813455a26329bcb6f79e9d385759734de1181fb31a"),
    6: (1, 1, 3, "main", "7ls1", "d2927269ca4a40f73d8453932597bd29c50a889aa6ddca3e5e49150728f58695"),
    7: (1, 0, 3, "main", "6dzi", "3d6ca82ebbf7fbaaa85a681b79705ed4aae72d183fd16f7dfc06d3adceac72fe"),
    8: (2, 0, 0, "main", "8xu8", "bfea560805dd70d9bb1a897956eedf912d74becd9cb0f0e088d4da059f02adfc"),
    9: (2, 1, 0, "main", "9c0j", "d2c566c42398859d98dec6b41805f1ef3b3c059aedf590bdf73e9b2053465d7e"),
    10: (2, 1, 1, "main", "8rum", "cacb6fd1950924e253b874022d5e4ff7f9be2d66a924ed57d8eabe057faf0a28"),
    11: (2, 0, 1, "main", "8hkz", "1aa82a896f4ea5babdd257d3bc87f29bc5f5872bceb34f58fe36bab17f68067c"),
    12: (2, 0, 2, "main", "6ywy", "faa67eb58766689a958d37d83f2fab2852fe9a0296887c49c11831a3afb3e451"),
    13: (2, 1, 2, "main", "9c6k", "d44d6436bb1718b29f7f0f2ae02356fa9f2c38e2a140d0a17bd2b9dbd337244e"),
    14: (2, 1, 3, "main", "5nef", "bef7e0b1820311a164fe7796b752a3a242b4866de70dc663816ff772ea5ac82b"),
    15: (2, 0, 3, "main", "6dvb", "62d4d11a8efb4ac1b637b77c08561c5464559fbdddbf9c9490e71cfc2a37a5b8"),
    16: (3, 0, 0, "main", "4d61", "630cee9e0a7b98945bc457162440eb594fb38a14d9f4cdd2f5c89731690a4de8"),
    17: (3, 1, 0, "main", "3dj2", "49845caad3fbe7ed2bbd9e0c0c9652929393ce64797d46f7d3068d64805afe14"),
    18: (3, 1, 1, "main", "8qcf", "6377e1301d52f2e403ccbc83af88a58e8556f45371630aaf3dba2a039dbcc742"),
    19: (3, 0, 1, "main", "2jpp", "32fca4121cc527d07e4473b408806ffdbd729ae5009f28375ed303bdb89021dd"),
    20: (3, 0, 2, "main", "2w89", "0d47ec4ae057a407875063a98c7c6dd9b4fbf88ec573a5ea3eb07404cdcc3708"),
    21: (3, 1, 2, "main", "6rxy", "ad4d930041aa8c671c75b3d7e6ed75b60a1a9673bc30d54f48276dc57acffb53"),
    22: (3, 1, 3, "main", "3nmu", "4a8243a593713ae9fb8d6ffe215cdabea3ef867effd19f2803c6a5f28d91b394"),
    23: (3, 0, 3, "main", "6zm6", "e435352233e2a632ec079d35c091548c832fd859eb46f69ea2ecbe08b74f0a09"),
    28000: (3, 0, 4, "onehop", "5i2t", "d3c36c908ada0b114fc5e14e7707b708679ef26fc2852790fbd83a82efcedec5"),
    28001: (3, 1, 4, "onehop", "3lqv", "a3469ec17e6ca9f20c493e8d03449d7d285d0b167d41c65b586c2b7a189bb9ae"),
}
EXPECTED = {1: 0, 2: 0, 6: 14133, 7: 13379, 11: 14451, 12: 15740, 15: 0, 17: 14, 19: 0, 20: 0, 21: 13850}


def smoke(config: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    c = config["config_contract"]
    m = config["manifest_contract"]
    check(m["rna_msa_index_sha256"] == INDEX and m["tape_sha256"] == TAPE, "smoke wrong index or tape")
    check(c["world_size"] == WORLD_SIZE_4GPU and c["mapping_version"] == MAPPING_VERSION_B371, "wrong 4gpu world/mapping")
    check(c["enable_rna_msa"] and c["rna_msa_drop_prob"] == 0.5 and c["crop_size"] == c["full_max_tokens"] == 512, "smoke wrong config")
    check([r["step"] for r in records[:3]] == [1, 2, 3], "expected first three steps")
    check(c["total_steps"] == 3500 and c["warmup_steps"] == 100 and c["ema_decay"] == 0.995, "wrong schedule")
    check(not c["enable_tbm"] and c["prebuild_tbm_bridge"] and m["tbm_build_id"] == "DORMANT", "bridge must stay dormant")
    check(c["use_rnet2"] and c["use_rfm"] and c["deterministic"] and c["seed"] == 20261230, "wrong smoke path")

    full = [(r["step"], v) for r in records[:3] for v in r["micros"]]
    check(len(full) == 26, "expected 26 micro slots in first 3 steps")
    observed = {}
    for step, v in full:
        idx = v["slot_idx"]
        step_e, owner_e, mi_e, stream_e, pdb_e, sha_e = CANARIES_BASE[idx]
        ex_r, ex_mi = exec_rank_and_mi({"step": step_e, "rank_owner": owner_e, "local_mi": mi_e, "stream": stream_e}, WORLD_SIZE_4GPU)
        check(
            v["rank"] == ex_r
            and v["exec_rank"] == ex_r
            and v["tape_rank_owner"] == owner_e
            and v["local_mi"] == mi_e
            and v["exec_local_mi"] == ex_mi
            and v["world_size"] == WORLD_SIZE_4GPU
            and v["mapping_version"] == MAPPING_VERSION_B371,
            f"B371 4gpu slot ownership mismatch at slot {idx}",
        )
        observed[idx] = (step, v["tape_rank_owner"], v["local_mi"], v["stream"], v["pdb"], v["slot_sha256"])
    check(observed == CANARIES_BASE, "wrong slots, owners or signatures")
    check(not any(v["tbm_used"] for _, v in full), "TBM active")
    by = {v["slot_idx"]: v for _, v in full if v["stream"] == "main"}
    for i, v in by.items():
        check(v["req_rna_msa"] == (i in EXPECTED) and v["rna_nonq_depth"] == EXPECTED.get(i, 0), f"missing or changed depth at slot {i}")
        check(abs(v["depth_feat"] - min(1.0, math.log1p(EXPECTED.get(i, 0)) / math.log1p(16384.0))) < 1e-6, "depth feature")
    return dict(steps=3, req=11, positive=6, main=24, aux=2, world_size=WORLD_SIZE_4GPU, mapping_version=MAPPING_VERSION_B371)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, default=P0 / "stage0_shards/rna_msa_sequence357.json")
    p.add_argument("--source-map", type=Path, default=P0 / "stage0_shards/sourcemap357.jsonl")
    p.add_argument("--raw-dir", type=Path, help="Optional RT/rna_msa/msas path for a full rehash")
    p.add_argument("--smoke", type=Path, help="Optional 4-GPU run directory with micro logs")
    a = p.parse_args()
    r = index(a.index, a.source_map, a.raw_dir)
    if a.smoke:
        cfg = json.loads((a.smoke / "run_config.json").read_bytes())
        with (a.smoke / "train_log.jsonl").open() as f:
            r["canaries"] = smoke(cfg, [json.loads(next(f)) for _ in range(3)])
    print(json.dumps(r, sort_keys=True))
