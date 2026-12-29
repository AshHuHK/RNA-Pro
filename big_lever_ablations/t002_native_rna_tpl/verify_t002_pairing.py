#!/usr/bin/env python3
"""External Fail-Closed Cross-Arm Pairing & Zero-Leakage Verifier for T002 (`T002-ZeroGeom` vs `T002-FullGeom`).

Enforces ALL 9 Codex #1 §259 & Codex #2 §273 fail-closed checks:
  1. Distinct arm identities (`log_zero != log_full`, every step `arm=="T002-ZeroGeom" & zero_geom is True`
     vs `arm=="T002-FullGeom" & zero_geom is False`) — rejects same-arm copies!
  2. Exact `grad_accum` (default 4) micro-batches per step (`total_micros == grad_accum * steps`) —
     rejects both sides missing the same micro-batch!
  3. Exact schedule alignment against immutable `schedule_2000x4_seed20261227.json` (`slot_idx`, `pdb`,
     `domain`, `n_cycle`) — rejects wrong/swapped slots!
  4. Non-zero RNA template hits (`tpl_hits >= min_tpl_hits`) — rejects zero-hit logs!
  5. Mandatory source provenance whenever `rna_tpl_has` is True (`rna_tpl_slots >= 1`, `len(rna_tpl_hit_pdbs) >= 1`,
     `len(rna_tpl_slot_entities) >= 1`, and strictly empty/0 when False) — rejects missing provenance!
  6. Strict lowercase hexadecimal regex (`^[0-9a-f]{64}$` for `paired_mask_sha256`, `^[0-9a-f]{16}$`
     for `input_sha256`) — rejects fake/non-hex hashes!
  7. Strict RNA MSA parity (`req_rna_msa` and `rna_nonq_depth` identical on both arms)!
  8. Strict zero-leakage check against BOTH `excluded-73` AND `banned_template_pdbs_250630.json` on BOTH
     `rna_tpl_hit_pdbs` and `prot_tpl_hit_pdbs`!
  9. Exact `1..N` step monotonicity & all paired metadata equality!
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path("/inspire/ssd/project/sais-bio/public/xiangwenkai_zh")
INNER_DIR = ROOT / "work_nodeB/T001_highcap_msa_rfm/data_prep/inner_abc_v2"
V1_ROOT = ROOT / "work_protenix_v1_0630_20261226"

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX16_RE = re.compile(r"^[0-9a-f]{16}$")


def verify_logs(
    log_zero: Path,
    log_full: Path,
    *,
    schedule_json: Path = INNER_DIR / "schedule_2000x4_seed20261227.json",
    excl_json: Path = INNER_DIR / "inner_excluded_all_v2.json",
    banned_de_json: Path = V1_ROOT / "manifests/banned_template_pdbs_250630.json",
    grad_accum: int = 4,
    min_steps: int = 1,
    min_tpl_hits: int = 1,
) -> dict:
    if log_zero.resolve() == log_full.resolve():
        raise ValueError("FAIL[same_file]: log_zero and log_full point to the exact same path!")

    sched = json.loads(schedule_json.read_text())["slots"]
    excl = {p.lower() for p in json.loads(excl_json.read_text())}
    banned = {p.lower() for p in json.loads(banned_de_json.read_text())}
    forbidden = excl | banned

    rz = [json.loads(l) for l in log_zero.open() if l.strip()]
    rf = [json.loads(l) for l in log_full.open() if l.strip()]
    if len(rz) != len(rf) or len(rz) < min_steps:
        raise ValueError(f"FAIL[step_count]: zero={len(rz)}, full={len(rf)}, min={min_steps}")

    total_micros = 0
    tpl_hits = 0
    for si, (sz, sf) in enumerate(zip(rz, rf), 1):
        # 1. Distinct arm identity
        if sz.get("arm") != "T002-ZeroGeom" or sz.get("zero_geom") is not True:
            raise ValueError(f"FAIL[arm_zero]: step {si} got arm={sz.get('arm')} zero_geom={sz.get('zero_geom')}")
        if sf.get("arm") != "T002-FullGeom" or sf.get("zero_geom") is not False:
            raise ValueError(f"FAIL[arm_full]: step {si} got arm={sf.get('arm')} zero_geom={sf.get('zero_geom')}")
        if sz.get("step") != si or sf.get("step") != si:
            raise ValueError(f"FAIL[step_idx]: expected {si}, got zero={sz.get('step')} full={sf.get('step')}")

        # 2. Exact grad_accum micro-batches per step
        mz_list = sz.get("micros", [])
        mf_list = sf.get("micros", [])
        if len(mz_list) != grad_accum or len(mf_list) != grad_accum:
            raise ValueError(f"FAIL[micro_count]: step {si} expected {grad_accum}, got zero={len(mz_list)} full={len(mf_list)}")

        for mi, (mz, mf) in enumerate(zip(mz_list, mf_list)):
            exp_slot_idx = (si - 1) * grad_accum + mi
            if exp_slot_idx >= len(sched):
                raise ValueError(f"FAIL[sched_oob]: slot {exp_slot_idx} >= {len(sched)}")
            exp_sl = sched[exp_slot_idx]

            # 3. Exact schedule alignment + cross-arm field equality
            req_fields = (
                "slot_idx", "pdb", "domain", "L", "n_cycle",
                "req_rna_msa", "rna_nonq_depth",
                "input_sha256", "paired_mask_sha256",
                "rna_tpl_has", "rna_tpl_slots", "rna_tpl_hit_pdbs", "rna_tpl_slot_entities", "prot_tpl_hit_pdbs",
            )
            for field in req_fields:
                if field not in mz or field not in mf:
                    raise ValueError(f"FAIL[missing_field]: '{field}' missing at step {si} micro {mi}")
                if mz[field] != mf[field]:
                    raise ValueError(f"FAIL[mismatch_{field}]: step {si} micro {mi}: zero={mz[field]} vs full={mf[field]}")

            if int(mz["slot_idx"]) != int(exp_sl["slot_idx"]):
                raise ValueError(f"FAIL[wrong_slot]: step {si} micro {mi}: got {mz['slot_idx']} != exp {exp_sl['slot_idx']}")
            if str(mz["pdb"]).lower() != str(exp_sl["pdb_id"]).lower():
                raise ValueError(f"FAIL[wrong_pdb]: step {si} micro {mi}: got {mz['pdb']} != exp {exp_sl['pdb_id']}")
            if str(mz["domain"]) != str(exp_sl["domain"]):
                raise ValueError(f"FAIL[wrong_domain]: step {si} micro {mi}: got {mz['domain']} != exp {exp_sl['domain']}")
            if int(mz["n_cycle"]) != int(exp_sl["n_cycle"]):
                raise ValueError(f"FAIL[wrong_cycle]: step {si} micro {mi}: got {mz['n_cycle']} != exp {exp_sl['n_cycle']}")

            # 6. Strict hex regex validation
            p_sha = mz["paired_mask_sha256"]
            i_sha = mz["input_sha256"]
            if not isinstance(p_sha, str) or not HEX64_RE.match(p_sha):
                raise ValueError(f"FAIL[fake_hex64]: step {si} micro {mi}: paired_mask_sha256={p_sha!r}")
            if not isinstance(i_sha, str) or not HEX16_RE.match(i_sha):
                raise ValueError(f"FAIL[fake_hex16]: step {si} micro {mi}: input_sha256={i_sha!r}")

            # 5. Provenance completeness
            if bool(mz["rna_tpl_has"]):
                if int(mz["rna_tpl_slots"]) < 1 or len(mz["rna_tpl_hit_pdbs"]) < 1 or len(mz["rna_tpl_slot_entities"]) < 1:
                    raise ValueError(
                        f"FAIL[missing_provenance]: step {si} micro {mi} rna_tpl_has=True but "
                        f"slots={mz['rna_tpl_slots']} pdbs={mz['rna_tpl_hit_pdbs']} ents={mz['rna_tpl_slot_entities']}"
                    )
            else:
                if int(mz["rna_tpl_slots"]) != 0 or len(mz["rna_tpl_hit_pdbs"]) != 0 or len(mz["rna_tpl_slot_entities"]) != 0:
                    raise ValueError(f"FAIL[unexpected_provenance]: step {si} micro {mi} rna_tpl_has=False with non-empty tpl fields")

            # 8. Zero excluded-73 / banned D/E leakage
            bad_rna = [p for p in mz["rna_tpl_hit_pdbs"] if str(p).lower() in forbidden]
            bad_prot = [p for p in mz["prot_tpl_hit_pdbs"] if str(p).lower() in forbidden]
            if bad_rna or bad_prot:
                raise ValueError(f"FAIL[forbidden_source]: step {si} micro {mi} ({mz['pdb']}): rna={bad_rna} prot={bad_prot}")

            total_micros += 1
            tpl_hits += int(bool(mz["rna_tpl_has"]))

    if total_micros != grad_accum * len(rz):
        raise ValueError(f"FAIL[total_micros]: {total_micros} != {grad_accum * len(rz)}")
    if tpl_hits < min_tpl_hits:
        raise ValueError(f"FAIL[zero_tpl_hits]: tpl_hits={tpl_hits} < min_tpl_hits={min_tpl_hits}")

    return {
        "status": "PASS",
        "steps": len(rz),
        "total_micros": total_micros,
        "tpl_hits": tpl_hits,
        "forbidden_hits": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log_zero", type=Path, required=True)
    ap.add_argument("--log_full", type=Path, required=True)
    ap.add_argument("--schedule_json", type=Path, default=INNER_DIR / "schedule_2000x4_seed20261227.json")
    ap.add_argument("--excl_json", type=Path, default=INNER_DIR / "inner_excluded_all_v2.json")
    ap.add_argument("--banned_de_json", type=Path, default=V1_ROOT / "manifests/banned_template_pdbs_250630.json")
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--min_steps", type=int, default=1)
    ap.add_argument("--min_tpl_hits", type=int, default=1)
    args = ap.parse_args()
    try:
        res = verify_logs(
            args.log_zero, args.log_full,
            schedule_json=args.schedule_json, excl_json=args.excl_json, banned_de_json=args.banned_de_json,
            grad_accum=args.grad_accum, min_steps=args.min_steps, min_tpl_hits=args.min_tpl_hits,
        )
    except Exception as e:
        sys.exit(str(e))
    print(f"[PAIRING PASS] {json.dumps(res)}")


if __name__ == "__main__":
    main()
