"""W17c Live online prefetch verification on our freshly built W17c 3-step / 26-slot schedule!
Closes NEXT389 #2 (eliminates empty selected_templates loop; strict required-key indexing only!).
Verifies:
  - All 11 targeted TFG ON / mutation / dropout controls against pinned short_tfg fixture
  - All 26 real schedule slots under live W17c anchored cache-PKL + mmCIF first-rev gate
  - Strict required-key verification of every slot, chain (19), and template (69) against independent
    totals (26 slots / 19 chains / 69 templates) and externally anchored template_snapshot
  - 4 mandatory negative controls on the template receipt verifier (missing 1 template, wrong SHA,
    1-day-late, missing required field)
Runs in both Python modes (-B and -O -B). Zero AST assert statements.
"""
import copy
import datetime as dt
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consumer_cases as b
from consumer_cases import P, C, NEED, c, w, z, torch, probe, fetch

FIX = Path(__file__).resolve().parent / "fixture" / (P + "short_tfg.json")
FIX_SHA = "676405e81fc3ec08a7fd43533022e7fc0333e9d3d7d2c3b8d615f4b6a3c94af9"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _req_iso(val, label):
    NEED(isinstance(val, str) and bool(_ISO.fullmatch(val)), f"invalid ISO date ({label}): {val!r}")
    d = dt.date.fromisoformat(val)
    NEED(d.isoformat() == val, f"non-canonical ISO date ({label}): {val!r}")
    return d


def _req_hex64(val, label):
    NEED(isinstance(val, str) and bool(_HEX64.fullmatch(val)), f"invalid hex64 ({label}): {val!r}")
    return val


def verify_online_template_receipts(
    slot_records,
    *,
    snapshot_entries,
    expected_snapshot_sha,
    expected_parser_version,
    expected_slots=26,
    expected_chains=19,
    expected_templates=69,
):
    """Strict required-key verification (ZERO silent defaults/empty-list fallbacks!)."""
    NEED(len(slot_records) == expected_slots, f"slot count mismatch: {len(slot_records)} != {expected_slots}")
    total_chains = 0
    total_templates = 0
    inner_template_checks = 0

    for idx, rec in enumerate(slot_records):
        tr = rec["template_receipt"]
        NEED(tr["violations"] == 0, f"slot {idx}: nonzero template violations")
        NEED(tr["template_snapshot_sha256"] == expected_snapshot_sha, f"slot {idx}: template_snapshot_sha256 mismatch")
        NEED(tr["template_parser_version"] == expected_parser_version, f"slot {idx}: template_parser_version mismatch")
        chain_records = tr["chain_records"]
        NEED(isinstance(chain_records, list), f"slot {idx}: chain_records not list")
        NEED(tr["checked_chains"] == len(chain_records), f"slot {idx}: checked_chains mismatch ({tr['checked_chains']} != {len(chain_records)})")
        NEED(tr["selection_record_sha256"] == c.digest(chain_records), f"slot {idx}: selection_record_sha256 mismatch")

        slot_tpl_sum = 0
        slot_limit = _req_iso(tr["date_limit"], f"slot[{idx}].date_limit")
        slot_qdate = _req_iso(tr["query_date"], f"slot[{idx}].query_date")

        for cidx, cr in enumerate(chain_records):
            total_chains += 1
            tpls = cr["templates"]
            NEED(isinstance(tpls, list), f"slot {idx} chain {cidx}: templates not list")
            n_sel = cr["n_selected"]
            NEED(type(n_sel) is int and n_sel == len(tpls), f"slot {idx} chain {cidx}: n_selected mismatch ({n_sel} != {len(tpls)})")
            cr_cutoff = _req_iso(cr["cutoff"], f"slot[{idx}].chain[{cidx}].cutoff")
            cr_qdate = _req_iso(cr["query_release_date"], f"slot[{idx}].chain[{cidx}].query_release_date")
            NEED(cr_cutoff == slot_limit, f"slot {idx} chain {cidx}: cutoff != slot date_limit")
            NEED(cr_qdate == slot_qdate, f"slot {idx} chain {cidx}: query_release_date != slot query_date")
            NEED(isinstance(cr["pdb_id"], str) and bool(cr["pdb_id"]), f"slot {idx} chain {cidx}: missing pdb_id")

            for tidx, t in enumerate(tpls):
                inner_template_checks += 1
                total_templates += 1
                slot_tpl_sum += 1
                dom = t["domain"]
                pdb = t["pdb"]
                ch = t["chain_id"]
                NEED(isinstance(dom, str) and isinstance(pdb, str) and isinstance(ch, str) and dom == f"{pdb}_{ch}",
                     f"slot {idx} chain {cidx} tpl {tidx}: domain/pdb/chain_id mismatch ({dom!r})")
                NEED(dom in snapshot_entries, f"slot {idx} chain {cidx} tpl {tidx}: {dom} not in anchored snapshot")
                snap_ent = snapshot_entries[dom]

                eff_d = _req_iso(t["effective_release_date"], f"{dom}.effective_release_date")
                _req_iso(t["mmcif_first_revision_date"], f"{dom}.mmcif_first_revision_date")
                _req_iso(t["cache_release_date"], f"{dom}.cache_release_date")
                _req_iso(t["pkl_header_release_date"], f"{dom}.pkl_header_release_date")
                NEED(eff_d <= cr_cutoff, f"late template slipped through ({dom}): {eff_d.isoformat()} > {cr_cutoff.isoformat()}")
                NEED(eff_d.isoformat() == snap_ent["effective_release_date"], f"effective_release_date drift vs snapshot ({dom})")

                mmcif_sha = _req_hex64(t["mmcif_sha256"], f"{dom}.mmcif_sha256")
                cache_sha = _req_hex64(t["cache_pkl_sha256"], f"{dom}.cache_pkl_sha256")
                ent_sha = _req_hex64(t["snapshot_entry_sha256"], f"{dom}.snapshot_entry_sha256")
                NEED(mmcif_sha == snap_ent["mmcif_sha256"], f"mmcif_sha256 mismatch vs snapshot ({dom})")
                NEED(cache_sha == snap_ent["cache_pkl_sha256"], f"cache_pkl_sha256 mismatch vs snapshot ({dom})")
                NEED(ent_sha == snap_ent["snapshot_entry_sha256"], f"snapshot_entry_sha256 mismatch ({dom})")
                NEED(t["parser_version"] == expected_parser_version, f"parser_version mismatch ({dom})")

        NEED(tr["checked_templates"] == slot_tpl_sum,
             f"slot {idx}: checked_templates mismatch ({tr['checked_templates']} != {slot_tpl_sum})")

    NEED(total_chains == expected_chains, f"total chains mismatch: {total_chains} != {expected_chains}")
    NEED(total_templates == expected_templates, f"total templates mismatch: {total_templates} != {expected_templates}")
    NEED(inner_template_checks == expected_templates and inner_template_checks > 0,
         f"inner template check count mismatch: {inner_template_checks} != {expected_templates}")
    return {
        "total_slots": len(slot_records),
        "total_chains": total_chains,
        "total_templates": total_templates,
        "inner_template_checks_executed": inner_template_checks,
    }


def check_fixture(rec, sl, ref, auth_sha):
    exp = ref["worker_msa"]
    NEED(rec["req_rna_msa"] is True and rec["msa_source_used"] == "distilled_signed_a3m", "active signed MSA")
    for k in ["msa_feature_sha256", "rna_nonq_depth", "depth_feat_hex"]:
        NEED(rec[k] == exp[k] == ref["teacher_msa"][k], "TFG input " + k)
    NEED(rec["msa_rows"] == exp["msa_shape"][0] and rec["rna_nonq_depth"] > 0, "non-query required")
    NEED(rec["distilled_a3m_receipts"] == ref["worker_receipts"], "chain A3M receipts")
    NEED(rec["msa_policy"]["approval_sha256"] == z.ON and rec["msa_policy"]["authority_sha256"] == auth_sha, "active W15")
    NEED(rec["rnet2_receipt"]["n_valid_tokens"] == ref["RNet2"]["n_valid_tokens"], "TFG RNet2 count")
    NEED(rec["rnet2_receipt"]["chain_receipts"] == ref["RNet2"]["chain_receipts"], "TFG RNet2 bytes")
    NEED(rec["prior_receipt"]["rfm_used"] and rec["prior_receipt"]["key"] == ref["W12"]["rfm_key"], "W12 prior")
    NEED(rec["teacher_receipt"]["prior_npz_sha256"] == ref["W12"]["npz_file_sha256"], "prior digest")
    NEED(rec["template_receipt"]["checked_templates"] == 0, "TFG templates")
    return rec


def online(cfg):
    for k, v in dict(rna_msa_drop_prob=0.50, rfm_drop_prob=0.25, rfm_corrupt_prob=0.20, rnet2_drop_prob=0.25).items():
        cfg[k] = v
        if k != "rnet2_drop_prob":
            setattr(w._STATE["feat"], k, v)


def main():
    NEED(os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized(), "CPU prefetch only")
    plan_root = Path(sys.argv[1]).resolve()
    out_dir = Path(sys.argv[2]).resolve()
    auth = z.step2()
    auth_sha = auth["authority_sha256"]

    receipt = C.strict_json_loads((plan_root / (P + "schedule_receipt.json")).read_bytes())
    NEED(receipt["authority_sha256"] == auth_sha and receipt["production_authorized"] is False, "schedule authority")
    ref = b.load(FIX, FIX_SHA)["targets"]
    NEED(set(ref) == set(auth["roster"]["tfg"]), "fixture roster")

    plan = plan_root / (P + "schedule")
    tape = b.load(plan / (P + "stage2_schedule.json"), receipt["shas"]["schedule"])
    slots = tape["slots"] + tape["onehop_slots"]
    tfg = [s for s in slots if s["source_kind"] == "tier1_tfg"]
    NEED(len(tfg) > 0 and len(slots) == 26, f"expected 26 slots with TFG, got {len(slots)}/{len(tfg)}")

    b.ROWS = []
    b.EVENTS = []
    b.OUT = out_dir
    b.OUT.mkdir(parents=True, exist_ok=False)
    sys.addaudithook(b.monitor)

    cfg = b.config(b.OUT, real=True)
    cfg["student_schedule"] = dict(schedule_dir=str(plan), authority_sha256=auth_sha, **receipt["shas"])
    w.start_worker(cfg)

    for sl in tfg:
        hint = sl["source_hint_id"]
        probe("TFG_ON_" + str(sl["slot_idx"]), None, lambda s=sl, h=hint: check_fixture(fetch(s, cfg), s, ref[h], auth_sha))

    first = tfg[0]
    chains = copy.deepcopy(first["rna_msa_chains"])
    chains[0]["a3m_sha256"] = "1" * 64
    for key, x, why in [
        ("unsigned_off", dict(force_rna_msa=False), "unsigned force_rna_msa"),
        ("unapproved_off_digest", dict(msa_off_approved=True, msa_off_approval_sha256="0" * 64), "msa_off_approval_sha256"),
        ("wrong_key", dict(rfm_key="wrong"), "rfm_key"),
        ("missing_chains", dict(rna_msa_chains=[]), "rna_msa_chains"),
        ("wrong_a3m_digest", dict(rna_msa_chains=chains), "unapproved slot"),
        ("force_overridden", dict(force_rna_msa=True), "unapproved slot"),
        ("wrong_pkl", dict(pkl_sha256="0" * 64), "unapproved slot"),
    ]:
        sl = b.mutated(first, **x)
        probe("TFG_" + key, why, lambda s=sl: fetch(s, cfg), {"slot_sha256": sl["slot_sha256"]})

    cfg["enable_rna_msa"] = w._STATE["feat"].enable_rna_msa = False
    probe("TFG_global_off", "global_off", lambda: fetch(first, cfg))
    cfg["enable_rna_msa"] = w._STATE["feat"].enable_rna_msa = True
    cfg["rna_msa_drop_prob"] = w._STATE["feat"].rna_msa_drop_prob = 1.0

    def dropped():
        rec = fetch(first, cfg)
        NEED(rec["req_rna_msa"] is False and rec["msa_source_used"] == "online_dropout", "drop policy")
        NEED(
            rec["teacher_receipt"]["msa_before_dropout"]["msa_feature_sha256"]
            == ref[first["source_hint_id"]]["worker_msa"]["msa_feature_sha256"],
            "dropout input bytes",
        )
        return rec

    probe("TFG_dropout", None, dropped)

    online(cfg)
    online_records = []
    for sl in slots:
        rec = probe("online_" + str(sl["slot_idx"]), None, lambda s=sl: fetch(s, cfg))
        online_records.append(rec)

    gate = w._STATE["date_gate"]
    snap_entries = gate.template_snapshot["entries"]
    exp_snap_sha = gate.template_snapshot_sha256
    exp_pver = gate.template_parser_version

    # Positive strict audit across all 26 slots / 19 chains / 69 templates (0 silent fallbacks!)
    strict_audit_stats = verify_online_template_receipts(
        online_records,
        snapshot_entries=snap_entries,
        expected_snapshot_sha=exp_snap_sha,
        expected_parser_version=exp_pver,
        expected_slots=26,
        expected_chains=19,
        expected_templates=69,
    )

    # 4 mandatory NEXT389 #2 negative controls proving the strict loop rejects every fault!
    # Pick first slot that has >= 1 protein chain with >= 1 template.
    sample_idx = next(
        i for i, r in enumerate(online_records)
        if r["template_receipt"]["checked_templates"] > 0
    )

    def _clone_and_rehash(mutator):
        recs = copy.deepcopy(online_records)
        tr = recs[sample_idx]["template_receipt"]
        cr = next(x for x in tr["chain_records"] if x["templates"])
        mutator(tr, cr)
        return recs

    def _neg_missing_one(tr, cr):
        cr["templates"].pop()
        cr["n_selected"] = len(cr["templates"])
        tr["checked_templates"] = sum(x["n_selected"] for x in tr["chain_records"])
        tr["selection_record_sha256"] = c.digest(tr["chain_records"])

    def _neg_wrong_sha(tr, cr):
        cr["templates"][0]["cache_pkl_sha256"] = "0" * 64
        tr["selection_record_sha256"] = c.digest(tr["chain_records"])

    def _neg_one_day_late(tr, cr):
        late = (dt.date.fromisoformat(cr["cutoff"]) + dt.timedelta(days=1)).isoformat()
        cr["templates"][0]["effective_release_date"] = late
        tr["selection_record_sha256"] = c.digest(tr["chain_records"])

    def _neg_missing_field(tr, cr):
        del cr["templates"][0]["cache_pkl_sha256"]
        tr["selection_record_sha256"] = c.digest(tr["chain_records"])

    for cid, mut_fn, exp_sub in [
        ("tpl_audit_neg_missing_one_template", _neg_missing_one, "total templates mismatch"),
        ("tpl_audit_neg_wrong_sha", _neg_wrong_sha, "cache_pkl_sha256 mismatch"),
        ("tpl_audit_neg_one_day_late", _neg_one_day_late, "late template slipped through"),
        ("tpl_audit_neg_missing_required_field", _neg_missing_field, "cache_pkl_sha256"),
    ]:
        probe(
            cid,
            exp_sub,
            lambda mf=mut_fn: verify_online_template_receipts(
                _clone_and_rehash(mf),
                snapshot_entries=snap_entries,
                expected_snapshot_sha=exp_snap_sha,
                expected_parser_version=exp_pver,
                expected_slots=26,
                expected_chains=19,
                expected_templates=69,
            ),
        )

    NEED(not torch.cuda.is_initialized(), "worker CUDA state")
    result = dict(
        NON_PRODUCTION_DEBUG=True,
        production_authorized=False,
        authority_sha256=auth_sha,
        template_snapshot_sha256=exp_snap_sha,
        template_parser_version=exp_pver,
        shas=receipt["shas"],
        rows=b.ROWS,
        n_cases=len(b.ROWS),
        n_tfg_controls=11,
        n_online_slots=len(slots),
        n_tpl_audit_negatives=4,
        strict_template_audit=strict_audit_stats,
        total_protein_chains_audited=strict_audit_stats["total_chains"],
        total_templates_audited_with_mmcif_and_cache_sha256=strict_audit_stats["total_templates"],
        inner_template_checks_executed=strict_audit_stats["inner_template_checks_executed"],
        passed=all(r["passed"] for r in b.ROWS),
        optimized=sys.flags.optimize,
        selected_hints=[s["source_hint_id"] for s in tfg],
        selected_tfg_slots=[s["slot_idx"] for s in tfg],
    )
    C.atomic_write_json(b.OUT / (P + "on_cases.json"), result)
    NEED(result["passed"], "guided ON + strict template audit cases failed")
    print(
        f"PASS {len(b.ROWS)} (online={len(slots)} chains={strict_audit_stats['total_chains']} "
        f"templates={strict_audit_stats['total_templates']} inner_checks={strict_audit_stats['inner_template_checks_executed']} negs=4)"
    )


if __name__ == "__main__":
    main()
