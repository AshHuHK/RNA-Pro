#!/usr/bin/env python3
"""9-case negative-test + 1-case positive-test suite for `verify_t002_pairing.py` (Codex #2 §273)."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

T002_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(T002_DIR))
from verify_t002_pairing import INNER_DIR, verify_logs  # noqa: E402


def _make_clean_pair():
    sched = json.loads((INNER_DIR / "schedule_2000x4_seed20261227.json").read_text())["slots"][:4]
    micros = []
    for i, sl in enumerate(sched):
        has_t = i == 0
        micros.append({
            "slot_idx": sl["slot_idx"],
            "pdb": sl["pdb_id"],
            "domain": sl["domain"],
            "L": 120,
            "n_cycle": sl["n_cycle"],
            "req_rna_msa": True,
            "rna_nonq_depth": 5,
            "input_sha256": "0123456789abcdef",
            "paired_mask_sha256": "a" * 64,
            "rna_tpl_has": has_t,
            "rna_tpl_slots": 2 if has_t else 0,
            "rna_tpl_hit_pdbs": ["1abc"] if has_t else [],
            "rna_tpl_slot_entities": ["ent1"] if has_t else [],
            "prot_tpl_hit_pdbs": [],
        })
    sz = [{"step": 1, "arm": "T002-ZeroGeom", "zero_geom": True, "micros": copy.deepcopy(micros)}]
    sf = [{"step": 1, "arm": "T002-FullGeom", "zero_geom": False, "micros": copy.deepcopy(micros)}]
    return sz, sf


def _run_case(td: Path, name: str, sz, sf, expect_pass: bool):
    pz = td / f"{name}_z.jsonl"
    pf = td / f"{name}_f.jsonl"
    pz.write_text("\n".join(json.dumps(x) for x in sz) + "\n")
    pf.write_text("\n".join(json.dumps(x) for x in sf) + "\n")
    try:
        res = verify_logs(pz, pf)
        if not expect_pass:
            raise AssertionError(f"Case '{name}' unexpectedly PASSED: {res}")
        print(f"  [PASS] {name}: accepted cleanly ({res})")
    except ValueError as e:
        if expect_pass:
            raise AssertionError(f"Clean case '{name}' unexpectedly FAILED: {e}")
        print(f"  [PASS] {name}: rejected as expected -> {e}")


def main() -> None:
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        # 0. Clean positive control
        sz, sf = _make_clean_pair()
        _run_case(td, "0_clean", sz, sf, expect_pass=True)

        # 1. Same-arm copy (both FullGeom)
        sz, sf = _make_clean_pair()
        sz[0]["arm"] = "T002-FullGeom"; sz[0]["zero_geom"] = False
        _run_case(td, "1_same_arm_copy", sz, sf, expect_pass=False)

        # 2. Both sides missing same micro-batch (3 instead of 4)
        sz, sf = _make_clean_pair()
        sz[0]["micros"] = sz[0]["micros"][:3]; sf[0]["micros"] = sf[0]["micros"][:3]
        _run_case(td, "2_missing_same_micro", sz, sf, expect_pass=False)

        # 3. Wrong slot vs immutable schedule
        sz, sf = _make_clean_pair()
        sz[0]["micros"][0]["slot_idx"] = 99; sf[0]["micros"][0]["slot_idx"] = 99
        _run_case(td, "3_wrong_slot", sz, sf, expect_pass=False)

        # 4. Zero template hits
        sz, sf = _make_clean_pair()
        for s in (sz, sf):
            m = s[0]["micros"][0]
            m["rna_tpl_has"] = False; m["rna_tpl_slots"] = 0; m["rna_tpl_hit_pdbs"] = []; m["rna_tpl_slot_entities"] = []
        _run_case(td, "4_zero_hits", sz, sf, expect_pass=False)

        # 5. Missing provenance when rna_tpl_has=True
        sz, sf = _make_clean_pair()
        for s in (sz, sf):
            s[0]["micros"][0]["rna_tpl_hit_pdbs"] = []
        _run_case(td, "5_missing_provenance", sz, sf, expect_pass=False)

        # 6. Fake 64-char non-hex hash
        sz, sf = _make_clean_pair()
        for s in (sz, sf):
            s[0]["micros"][0]["paired_mask_sha256"] = "z" * 64
        _run_case(td, "6_fake_hex64", sz, sf, expect_pass=False)

        # 7. Unequal RNA MSA depth across arms
        sz, sf = _make_clean_pair()
        sf[0]["micros"][0]["rna_nonq_depth"] = 99
        _run_case(td, "7_unequal_msa_depth", sz, sf, expect_pass=False)

        # 8. Excluded-73 RNA hit leaked
        sz, sf = _make_clean_pair()
        for s in (sz, sf):
            s[0]["micros"][0]["rna_tpl_hit_pdbs"] = ["4rmo"]
        _run_case(td, "8_excl73_rna_leak", sz, sf, expect_pass=False)

        # 9. Excluded-73 Protein hit leaked
        sz, sf = _make_clean_pair()
        for s in (sz, sf):
            s[0]["micros"][1]["prot_tpl_hit_pdbs"] = ["2jpp"]
        _run_case(td, "9_excl73_prot_leak", sz, sf, expect_pass=False)

    print("ALL 10/10 VERIFY_T002_PAIRING POSITIVE + NEGATIVE TESTS PASSED!")


if __name__ == "__main__":
    main()
