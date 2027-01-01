"""Gate 0 Anonymous Synthetic Verification Suite for Phase 7 Dual-Track Registry (V2).

100% pure-CPU, zero-network, zero-GPU, zero real PDB IDs, zero coordinates.
All test fixtures use strictly anonymous synthetic entry IDs (SYN_*).
Contains 0 ast.Assert statements and 0 banned network/ML imports.
"""

from __future__ import annotations

import ast
import dataclasses
import fractions
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REGISTRY_DIR = Path(__file__).resolve().parent
if str(REGISTRY_DIR) not in sys.path:
    sys.path.insert(0, str(REGISTRY_DIR))

import dualtrack_registry_v2 as reg  # noqa: E402

BANNED_IMPORT_ROOTS = frozenset(
    {"socket", "urllib", "requests", "http", "torch", "protenix"}
)
SYNTHETIC_MANIFEST_SHA256 = "a" * 64
SYNTHETIC_DEDUP_EVIDENCE_ID = "SYN_DEDUP_EV_V2_0001"


def _rec(
    entry_id: str,
    release_date: str | None,
    *,
    token_count: int | None = 256,
    known_h80_shared: bool = False,
    has_general_screened_hit: bool = False,
    has_screened_no_hit: bool | None = None,
    has_unassignable: bool = False,
    has_unscreened_short_rna: bool = False,
    ref: reg.ReferenceSideCoverage = reg.ReferenceSideCoverage.COMPLETE,
    prot: reg.ProtectedAuditStatus = reg.ProtectedAuditStatus.PROVEN_DISJOINT,
    prot_obs: reg.AuditObservationStatus | None = None,
    provenance_manifest_sha256: str | None = SYNTHETIC_MANIFEST_SHA256,
    dedup_evidence_id: str | None = SYNTHETIC_DEDUP_EVIDENCE_ID,
    card5_card6_conflict: bool = False,
    card5_card6_audit_status: reg.AuditObservationStatus = reg.AuditObservationStatus.AUDITED_NO_CONFLICT,
    protein_cluster_ids: tuple[str, ...] = (),
    rna_cluster_ids: tuple[str, ...] = (),
    complex_group_ids: tuple[str, ...] = (),
    source_group_ids: tuple[str, ...] = (),
    protected_bridge_ids: tuple[str, ...] = (),
    extra_metadata: dict[str, Any] | None = None,
) -> reg.RegistryRecord:
    if has_screened_no_hit is None:
        has_screened_no_hit = not (
            has_general_screened_hit or has_unassignable or has_unscreened_short_rna
        )
    if prot_obs is None:
        if prot == reg.ProtectedAuditStatus.PROVEN_DISJOINT:
            prot_obs = reg.AuditObservationStatus.AUDITED_NO_CONFLICT
        elif prot == reg.ProtectedAuditStatus.CONFLICT:
            prot_obs = reg.AuditObservationStatus.AUDITED_CONFLICT
        else:
            prot_obs = reg.AuditObservationStatus.UNAUDITED
    if card5_card6_conflict and card5_card6_audit_status == reg.AuditObservationStatus.AUDITED_NO_CONFLICT:
        card5_card6_audit_status = reg.AuditObservationStatus.AUDITED_CONFLICT

    return reg.RegistryRecord(
        entry_id=entry_id,
        release_date=release_date,
        token_count=token_count,
        known_h80_shared=known_h80_shared,
        has_general_screened_hit=has_general_screened_hit,
        has_screened_no_hit=has_screened_no_hit,
        has_unassignable=has_unassignable,
        has_unscreened_short_rna=has_unscreened_short_rna,
        reference_side_coverage=ref,
        protected_and_cross_track_audit=prot,
        protected_audit_observation=prot_obs,
        provenance_manifest_sha256=provenance_manifest_sha256,
        dedup_evidence_id=dedup_evidence_id,
        card5_card6_conflict=card5_card6_conflict,
        card5_card6_audit_status=card5_card6_audit_status,
        protein_cluster_ids=protein_cluster_ids,
        rna_cluster_ids=rna_cluster_ids,
        complex_group_ids=complex_group_ids,
        source_group_ids=source_group_ids,
        protected_bridge_ids=protected_bridge_ids,
        extra_metadata=extra_metadata if extra_metadata is not None else {},
    )


def _complete_h80_config(**overrides: Any) -> reg.RegistryConfig:
    """Verified 80/80 complete H80 reference config for clean multi-partition tests."""
    kwargs: dict[str, Any] = {
        "global_reference_coverage": reg.ReferenceSideCoverage.COMPLETE,
        "h80_assessed_count": 80,
        "h80_total_count": 80,
    }
    kwargs.update(overrides)
    return reg.RegistryConfig(**kwargs)


def _build_rich_synthetic_fixture() -> tuple[
    list[reg.RegistryRecord], list[reg.ConflictEdge], reg.RegistryConfig
]:
    """Build a multi-component anonymous synthetic fixture covering all 5 V2 partitions."""
    records = [
        # 4 clean PRE_CUTOFF components (split 2 A_DEV / 2 B_DEV via SHA-256 hash order;
        # all clean on Track B boundaries so both A_DEV and B_DEV remain populated)
        _rec("SYN_PRE_001", "2019-03-15", token_count=300, protein_cluster_ids=("PROT_PRE_A",)),
        _rec("SYN_PRE_002", "2020-11-20", token_count=512, protein_cluster_ids=("PROT_PRE_A",)),
        _rec("SYN_PRE_003", "2021-09-30", token_count=180),
        _rec("SYN_PRE_004", "2018-06-01", token_count=1400, rna_cluster_ids=("RNA_PRE_B",)),
        _rec("SYN_PRE_005", "2021-01-10", token_count=400, rna_cluster_ids=("RNA_PRE_B",)),
        _rec("SYN_PRE_006", "2020-02-29", token_count=220),
        # 2 clean B_TEST components ([2021-10-01, 2025-06-30]) + 1 Track-B-hard-quarantined component
        _rec("SYN_BTEST_001", "2021-10-01", token_count=450, complex_group_ids=("CMPX_B1",)),
        _rec("SYN_BTEST_002", "2024-08-19", token_count=600, complex_group_ids=("CMPX_B1",)),
        _rec("SYN_BTEST_003", "2025-06-30", token_count=320),
        _rec(
            "SYN_BTEST_004",
            "2024-05-05",
            token_count=350,
            ref=reg.ReferenceSideCoverage.PARTIAL,  # Hard-quarantined from B_TEST in Stage 3!
        ),
        # 4 clean A_TEST components ([2025-07-01, 2027-01-01])
        _rec("SYN_ATEST_001", "2025-07-01", token_count=280),
        _rec(
            "SYN_ATEST_002",
            "2026-04-12",
            token_count=1280,
            known_h80_shared=True,
            has_general_screened_hit=True,
            has_screened_no_hit=False,
        ),
        _rec(
            "SYN_ATEST_003",
            "2026-05-01",
            token_count=150,
            known_h80_shared=False,
            has_unscreened_short_rna=True,
            has_screened_no_hit=False,
        ),
        _rec(
            "SYN_ATEST_004",
            "2026-06-15",
            token_count=512,
            known_h80_shared=False,
            has_screened_no_hit=True,
        ),
        _rec(
            "SYN_ATEST_005",
            "2027-01-01",
            token_count=900,
            ref=reg.ReferenceSideCoverage.PARTIAL,
        ),
        # General non-H80 Rfam hit + unscreened short RNA multi-chain entry in A_TEST
        _rec(
            "SYN_ATEST_006",
            "2026-08-08",
            token_count=410,
            known_h80_shared=False,
            has_general_screened_hit=True,
            has_screened_no_hit=False,
            has_unscreened_short_rna=True,
        ),
        # QUARANTINED Stage-1 component 1: bridge across PRE_CUTOFF -> B_TEST(>1024) -> A_TEST
        _rec("SYN_BRG_001", "2020-05-05", token_count=200),
        _rec("SYN_BRG_002", "2023-07-07", token_count=2048),
        _rec("SYN_BRG_003", "2026-01-09", token_count=300),
        # QUARANTINED Stage-1 component 2: UNKNOWN_UNPROVEN protection in A_TEST window
        _rec(
            "SYN_UNK_001",
            "2026-02-02",
            token_count=350,
            prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
            prot_obs=reg.AuditObservationStatus.UNAUDITED,
            provenance_manifest_sha256=None,
            dedup_evidence_id=None,
        ),
        # QUARANTINED Stage-1 component 3: PROTECTED CONFLICT linked to a clean neighbor
        _rec(
            "SYN_CONF_001",
            "2024-03-03",
            token_count=250,
            prot=reg.ProtectedAuditStatus.CONFLICT,
            prot_obs=reg.AuditObservationStatus.AUDITED_CONFLICT,
            provenance_manifest_sha256=None,
            dedup_evidence_id=None,
        ),
        _rec("SYN_CONF_002", "2024-04-04", token_count=260),
    ]
    edges = [
        reg.ConflictEdge("SYN_ATEST_002", "SYN_ATEST_003", reg.ConflictEdgeType.PROTEIN_HOMOLOGY),
        reg.ConflictEdge("SYN_ATEST_003", "SYN_ATEST_004", reg.ConflictEdgeType.RNA_HOMOLOGY),
        reg.ConflictEdge("SYN_BRG_001", "SYN_BRG_002", reg.ConflictEdgeType.PROTEIN_HOMOLOGY),
        reg.ConflictEdge("SYN_BRG_002", "SYN_BRG_003", reg.ConflictEdgeType.RNA_HOMOLOGY),
        reg.ConflictEdge("SYN_CONF_001", "SYN_CONF_002", reg.ConflictEdgeType.SOURCE_BRIDGE),
    ]
    config = _complete_h80_config()
    return records, edges, config


class TestPhase7DualTrackRegistryV2Gate0(unittest.TestCase):
    """Gate 0 V2 exhaustive verification suite (Tests 1-8)."""

    # -------------------------------------------------------------------------
    # TEST 1: Bridge-edge preservation + missing date & missing token_count policies
    # -------------------------------------------------------------------------
    def test_01_bridge_edge_preservation_and_quarantine_policies(self) -> None:
        cfg = _complete_h80_config()
        records = [
            # Bridge A: PRE_CUTOFF (<=1024) -- >1024 intermediate B_TEST -- A_TEST (<=1024)
            _rec("SYN_E001", "2020-04-10", token_count=240),
            _rec("SYN_E002", "2023-06-15", token_count=2048),
            _rec("SYN_E003", "2026-02-20", token_count=310),
            # Bridge B: PRE_CUTOFF -- >1024 PRE_CUTOFF -- A_TEST via RNA cluster clique
            _rec("SYN_E004", "2019-08-01", token_count=180, rna_cluster_ids=("RNA_CL_01",)),
            _rec(
                "SYN_E005",
                "2021-01-01",
                token_count=3072,
                rna_cluster_ids=("RNA_CL_01", "RNA_CL_02"),
            ),
            _rec("SYN_E006", "2025-12-01", token_count=220, rna_cluster_ids=("RNA_CL_02",)),
            # Bridge C: B_TEST <-> A_TEST via COMPLEX_BRIDGE
            _rec("SYN_E007", "2024-09-09", token_count=300, complex_group_ids=("CMPX_09",)),
            _rec("SYN_E008", "2025-07-01", token_count=310, complex_group_ids=("CMPX_09",)),
            # Clean A_TEST component with mixed token sizes (>1024 and <=1024)
            _rec("SYN_E009", "2026-03-01", token_count=1500, protein_cluster_ids=("PROT_CLEAN",)),
            _rec("SYN_E010", "2026-03-10", token_count=400, protein_cluster_ids=("PROT_CLEAN",)),
        ]
        edges = [
            reg.ConflictEdge("SYN_E001", "SYN_E002", reg.ConflictEdgeType.PROTEIN_HOMOLOGY),
            reg.ConflictEdge("SYN_E002", "SYN_E003", reg.ConflictEdgeType.RNA_HOMOLOGY),
        ]

        out = reg.build_dualtrack_registry(records=records, edges=edges, config=cfg)
        payload = out["deterministic_payload"]
        comps = {c["lex_min_member_id"]: c for c in payload["components"]}

        # Bridge A: whole 3-member component quarantined
        self.assertEqual(comps["SYN_E001"]["member_ids"], ["SYN_E001", "SYN_E002", "SYN_E003"])
        self.assertEqual(comps["SYN_E001"]["partition"], "QUARANTINED")
        self.assertIn("CROSS_TIME_WINDOW_BRIDGE", comps["SYN_E001"]["quarantine_reasons"])
        self.assertFalse(comps["SYN_E001"]["enrollment"]["enrolled_under_token_cap"])
        self.assertIsNone(comps["SYN_E001"]["enrollment"]["enrolled_representative_entry_id"])

        # Bridge B & C: quarantined whole component
        self.assertEqual(comps["SYN_E004"]["partition"], "QUARANTINED")
        self.assertEqual(comps["SYN_E007"]["partition"], "QUARANTINED")

        # Clean mixed-size component: global lex_min preserved; sole enrolled rep is SYN_E010
        comp_clean = comps["SYN_E009"]
        self.assertEqual(comp_clean["partition"], "A_TEST")
        self.assertEqual(comp_clean["lex_min_member_id"], "SYN_E009")
        self.assertTrue(comp_clean["enrollment"]["enrolled_under_token_cap"])
        self.assertEqual(comp_clean["enrollment"]["enrolled_representative_entry_id"], "SYN_E010")
        self.assertEqual(comp_clean["enrollment"]["enrollment_rule"], reg.ENROLLMENT_RULE)

        # Missing token_count under default FAIL_CLOSED must raise ValueError
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_NT_001", "2026-01-01", token_count=None)],
                config=cfg,
            )

        # Missing token_count + missing date under QUARANTINE_COMPONENT preserve bridges & quarantine whole component
        records_q = [
            _rec("SYN_MD_001", None, token_count=200),
            _rec("SYN_MD_002", "2026-01-01", token_count=220),
            _rec("SYN_TK_001", "2026-02-01", token_count=None),
            _rec("SYN_TK_002", "2026-02-02", token_count=250),
            _rec("SYN_POST_001", "2028-05-05", token_count=230),
        ]
        edges_q = [
            reg.ConflictEdge("SYN_MD_001", "SYN_MD_002", reg.ConflictEdgeType.SOURCE_BRIDGE),
            reg.ConflictEdge("SYN_TK_001", "SYN_TK_002", reg.ConflictEdgeType.RNA_HOMOLOGY),
        ]
        out_q = reg.build_dualtrack_registry(
            records=records_q,
            edges=edges_q,
            config=_complete_h80_config(
                date_policy=reg.DatePolicy.QUARANTINE_COMPONENT,
                token_count_policy=reg.TokenCountPolicy.QUARANTINE_COMPONENT,
            ),
        )
        q_comps = {c["lex_min_member_id"]: c for c in out_q["deterministic_payload"]["components"]}
        self.assertEqual(q_comps["SYN_MD_001"]["member_ids"], ["SYN_MD_001", "SYN_MD_002"])
        self.assertEqual(q_comps["SYN_MD_001"]["partition"], "QUARANTINED")
        self.assertIn("INVALID_OR_MISSING_RELEASE_DATE", q_comps["SYN_MD_001"]["quarantine_reasons"])
        self.assertEqual(q_comps["SYN_TK_001"]["member_ids"], ["SYN_TK_001", "SYN_TK_002"])
        self.assertEqual(q_comps["SYN_TK_001"]["partition"], "QUARANTINED")
        self.assertIn("UNKNOWN_OR_MISSING_TOKEN_COUNT", q_comps["SYN_TK_001"]["quarantine_reasons"])
        self.assertFalse(q_comps["SYN_TK_001"]["enrollment"]["enrolled_under_token_cap"])
        self.assertIsNone(q_comps["SYN_TK_001"]["enrollment"]["enrolled_representative_entry_id"])
        self.assertIn("OUTSIDE_LOCKED_TIME_WINDOWS", q_comps["SYN_POST_001"]["quarantine_reasons"])

    # -------------------------------------------------------------------------
    # TEST 2: Component-OR (True, True), multi-chain dual flags, general hit vs H80
    # -------------------------------------------------------------------------
    def test_02_component_or_multi_chain_dual_flags_and_general_hit_vs_h80(self) -> None:
        records = [
            # Mixed component of 3 entries in A_TEST:
            # Member 1: known_h80_shared=True, general hit=True -> (True, False)
            _rec(
                "SYN_E010",
                "2026-01-10",
                known_h80_shared=True,
                has_general_screened_hit=True,
                has_screened_no_hit=False,
                protein_cluster_ids=("PROT_MIX",),
            ),
            # Member 2: known_h80_shared=False, UNSCREENED_SHORT_RNA -> (False, True)
            _rec(
                "SYN_E011",
                "2026-01-11",
                known_h80_shared=False,
                has_unscreened_short_rna=True,
                has_screened_no_hit=False,
                protein_cluster_ids=("PROT_MIX",),
            ),
            # Member 3: unmarked SCREENED_NO_HIT -> (False, False)
            _rec(
                "SYN_E012",
                "2026-01-12",
                known_h80_shared=False,
                has_screened_no_hit=True,
                protein_cluster_ids=("PROT_MIX",),
            ),
            # Standalone truly clean unmarked component
            _rec("SYN_E013", "2026-01-13", known_h80_shared=False, has_screened_no_hit=True),
            # Single multi-chain entry with general Rfam hit (NOT H80!) + unscreened short RNA + unassignable!
            _rec(
                "SYN_E014",
                "2026-01-14",
                known_h80_shared=False,
                has_general_screened_hit=True,
                has_screened_no_hit=True,
                has_unscreened_short_rna=True,
                has_unassignable=True,
            ),
        ]
        out = reg.build_dualtrack_registry(records=records, config=_complete_h80_config())
        payload = out["deterministic_payload"]
        comps = {c["lex_min_member_id"]: c for c in payload["components"]}
        entries = {e["entry_id"]: e for e in payload["entries"]}

        # Component-wide OR yields (True, True) across mixed component
        mixed = comps["SYN_E010"]
        self.assertEqual(mixed["axes_component_or"]["h80_vs_unscreened_short_rna_pair"], [True, True])
        self.assertEqual(mixed["strict_rna_unseen"]["status"], "EXCLUDED")
        self.assertIn("KNOWN_H80_SHARED", mixed["strict_rna_unseen"]["exclusion_reasons"])
        self.assertIn("CANDIDATE_GENERAL_SCREENED_HIT", mixed["strict_rna_unseen"]["exclusion_reasons"])
        self.assertIn("CANDIDATE_UNSCREENED_SHORT_RNA", mixed["strict_rna_unseen"]["uncertainty_flags"])

        # Multi-chain general-hit entry: NOT mislabeled known_h80_shared=True!
        mc_entry = entries["SYN_E014"]
        mc_cand = mc_entry["axes_entry_level"]["candidate_screening_coverage"]
        self.assertFalse(mc_entry["axes_entry_level"]["known_h80_shared"])
        self.assertTrue(mc_cand["has_general_screened_hit"])
        self.assertTrue(mc_cand["has_screened_no_hit"])
        self.assertTrue(mc_cand["has_unscreened_short_rna"])
        self.assertTrue(mc_cand["has_unassignable"])
        self.assertTrue(mc_cand["is_multi_flag_entry"])
        self.assertFalse(mc_cand["all_chains_screened_no_hit"])
        self.assertEqual(
            mc_entry["axes_entry_level"]["general_hit_vs_unscreened_short_rna_pair"],
            [True, True],
        )
        self.assertEqual(
            mc_entry["axes_entry_level"]["h80_vs_general_screened_hit_pair"],
            [False, True],
        )

        mc_comp = comps["SYN_E014"]
        self.assertFalse(mc_comp["axes_component_or"]["known_h80_shared"]["or_value"])
        self.assertTrue(mc_comp["axes_component_or"]["candidate_screening_coverage"]["has_general_screened_hit"])
        self.assertTrue(mc_comp["axes_component_or"]["candidate_screening_coverage"]["has_unscreened_short_rna"])
        self.assertEqual(mc_comp["strict_rna_unseen"]["status"], "EXCLUDED")
        self.assertEqual(
            mc_comp["strict_rna_unseen"]["exclusion_reasons"],
            ["CANDIDATE_GENERAL_SCREENED_HIT"],
        )
        self.assertNotIn("KNOWN_H80_SHARED", mc_comp["strict_rna_unseen"]["exclusion_reasons"])
        self.assertEqual(
            mc_comp["strict_rna_unseen"]["uncertainty_flags"],
            ["CANDIDATE_UNASSIGNABLE", "CANDIDATE_UNSCREENED_SHORT_RNA"],
        )

        # Entry-level vs component-OR separation
        entry_2x2 = payload["summary"]["risk_axis_counts_entry_level"]["overall"][
            "h80_vs_unscreened_short_rna_2x2"
        ]
        comp_2x2 = payload["summary"]["risk_axis_counts_component_or"]["by_component"][
            "h80_vs_unscreened_short_rna_2x2"
        ]
        inherited_2x2 = payload["summary"]["risk_axis_counts_component_or"][
            "by_member_inherited_component_or"
        ]["h80_vs_unscreened_short_rna_2x2"]
        self.assertEqual(entry_2x2["(False, False)"], 2)  # SYN_E012, SYN_E013
        self.assertEqual(entry_2x2["(True, True)"], 0)
        self.assertEqual(comp_2x2["(False, False)"], 1)  # COMP(SYN_E013)
        self.assertEqual(comp_2x2["(True, True)"], 1)  # COMP(SYN_E010..E012)
        self.assertEqual(inherited_2x2["(True, True)"], 3)
        self.assertEqual(
            payload["summary"]["risk_axis_counts_entry_level"]["overall"][
                "candidate_screening_multi_flag_entry_count"
            ],
            1,
        )

        # All-False screening flags must fail closed
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [
                    _rec(
                        "SYN_NO_FLAGS",
                        "2026-01-15",
                        has_general_screened_hit=False,
                        has_screened_no_hit=False,
                        has_unassignable=False,
                        has_unscreened_short_rna=False,
                    )
                ],
                config=_complete_h80_config(),
            )

    # -------------------------------------------------------------------------
    # TEST 3: Exhaustive D1 Reference-Coverage Cross-Regression Matrix (4x4x3)
    # -------------------------------------------------------------------------
    def test_03_d1_exhaustive_reference_coverage_cross_regression_matrix(self) -> None:
        global_options: list[reg.ReferenceSideCoverage | None] = [
            None,
            reg.ReferenceSideCoverage.COMPLETE,
            reg.ReferenceSideCoverage.PARTIAL,
            reg.ReferenceSideCoverage.UNKNOWN,
        ]
        count_options: list[tuple[int | None, int | None, reg.ReferenceSideCoverage]] = [
            (None, None, reg.ReferenceSideCoverage.UNKNOWN),
            (0, 80, reg.ReferenceSideCoverage.UNKNOWN),
            (18, 80, reg.ReferenceSideCoverage.PARTIAL),
            (80, 80, reg.ReferenceSideCoverage.COMPLETE),
        ]
        member_options: list[reg.ReferenceSideCoverage] = [
            reg.ReferenceSideCoverage.COMPLETE,
            reg.ReferenceSideCoverage.PARTIAL,
            reg.ReferenceSideCoverage.UNKNOWN,
        ]

        checked_invalid_cells = 0
        checked_valid_cells = 0

        for global_cov in global_options:
            for assessed, total, expected_count_cov in count_options:
                for member_cov in member_options:
                    cfg = reg.RegistryConfig(
                        global_reference_coverage=global_cov,
                        h80_assessed_count=assessed,
                        h80_total_count=total,
                    )
                    # Clean A_TEST candidate (no hits, PROVEN_DISJOINT, known_h80_shared=False)
                    rec_clean = _rec(
                        "SYN_D1_CLEAN",
                        "2026-04-01",
                        known_h80_shared=False,
                        has_screened_no_hit=True,
                        ref=member_cov,
                    )
                    # Affirmative H80 hit candidate (must stay EXCLUDED over UNDECIDABLE!)
                    rec_h80_hit = _rec(
                        "SYN_D1_H80HIT",
                        "2026-04-02",
                        known_h80_shared=True,
                        has_general_screened_hit=True,
                        has_screened_no_hit=False,
                        ref=member_cov,
                    )
                    # General non-H80 hit candidate (must also stay EXCLUDED over UNDECIDABLE!)
                    rec_gen_hit = _rec(
                        "SYN_D1_GENHIT",
                        "2026-04-03",
                        known_h80_shared=False,
                        has_general_screened_hit=True,
                        has_screened_no_hit=False,
                        ref=member_cov,
                    )

                    should_fail_closed = (
                        global_cov == reg.ReferenceSideCoverage.COMPLETE
                        and expected_count_cov != reg.ReferenceSideCoverage.COMPLETE
                    )

                    with self.subTest(
                        global_cov=global_cov,
                        counts=(assessed, total),
                        member_cov=member_cov,
                    ):
                        if should_fail_closed:
                            checked_invalid_cells += 1
                            with self.assertRaises(ValueError):
                                reg.build_dualtrack_registry([rec_clean], config=cfg)
                            continue

                        checked_valid_cells += 1
                        expected_eff = reg.worst_reference_coverage(
                            global_cov, expected_count_cov, member_cov
                        )
                        out = reg.build_dualtrack_registry(
                            [rec_clean, rec_h80_hit, rec_gen_hit], config=cfg
                        )
                        payload = out["deterministic_payload"]
                        comps = {c["lex_min_member_id"]: c for c in payload["components"]}

                        self.assertEqual(
                            payload["config"]["count_derived_reference_coverage"],
                            expected_count_cov.value,
                        )
                        clean_c = comps["SYN_D1_CLEAN"]
                        self.assertEqual(
                            clean_c["axes_component_or"]["reference_side_coverage"][
                                "effective_worst_status"
                            ],
                            expected_eff.value,
                        )
                        if expected_eff == reg.ReferenceSideCoverage.COMPLETE:
                            self.assertEqual(clean_c["strict_rna_unseen"]["status"], "ELIGIBLE")
                            self.assertTrue(clean_c["strict_rna_unseen"]["absence_claimed"])
                            self.assertTrue(
                                clean_c["strict_rna_unseen"]["rfam_overlap_absence_proven"]
                            )
                        else:
                            self.assertEqual(clean_c["strict_rna_unseen"]["status"], "UNDECIDABLE")
                            self.assertFalse(clean_c["strict_rna_unseen"]["absence_claimed"])
                            self.assertFalse(
                                clean_c["strict_rna_unseen"]["rfam_overlap_absence_proven"]
                            )

                        # EXCLUDED strictly dominates UNDECIDABLE even when coverage is PARTIAL/UNKNOWN!
                        for hit_id in ("SYN_D1_H80HIT", "SYN_D1_GENHIT"):
                            hit_c = comps[hit_id]
                            self.assertEqual(hit_c["strict_rna_unseen"]["status"], "EXCLUDED")
                            self.assertFalse(hit_c["strict_rna_unseen"]["absence_claimed"])

        self.assertEqual(checked_invalid_cells, 9)
        self.assertEqual(checked_valid_cells, 39)
        self.assertEqual(checked_invalid_cells + checked_valid_cells, 48)

        # Explicit check on Codex #1 s455.2 exact regression vector:
        # SCREENED_NO_HIT, PROVEN_DISJOINT, known_h80_shared=False, member=COMPLETE,
        # 18/80, global_reference_coverage=None -> PARTIAL, UNDECIDABLE, absence_claimed=False!
        out_18_80 = reg.build_dualtrack_registry(
            [
                _rec(
                    "SYN_CODEX_455_2",
                    "2026-05-01",
                    known_h80_shared=False,
                    has_screened_no_hit=True,
                    ref=reg.ReferenceSideCoverage.COMPLETE,
                )
            ],
            config=reg.RegistryConfig(
                global_reference_coverage=None,
                h80_assessed_count=18,
                h80_total_count=80,
            ),
        )
        c18 = out_18_80["deterministic_payload"]["components"][0]
        self.assertEqual(
            c18["axes_component_or"]["reference_side_coverage"]["effective_worst_status"],
            "PARTIAL",
        )
        self.assertEqual(c18["strict_rna_unseen"]["status"], "UNDECIDABLE")
        self.assertFalse(c18["strict_rna_unseen"]["absence_claimed"])

        # Explicit check: 80/80 MUST NOT override global=UNKNOWN or member=UNKNOWN
        out_80_unk = reg.build_dualtrack_registry(
            [
                _rec("SYN_80_GUNK", "2026-05-02", ref=reg.ReferenceSideCoverage.COMPLETE),
            ],
            config=reg.RegistryConfig(
                global_reference_coverage=reg.ReferenceSideCoverage.UNKNOWN,
                h80_assessed_count=80,
                h80_total_count=80,
            ),
        )
        c80u = out_80_unk["deterministic_payload"]["components"][0]
        self.assertEqual(
            c80u["axes_component_or"]["reference_side_coverage"]["effective_worst_status"],
            "UNKNOWN",
        )
        self.assertEqual(c80u["strict_rna_unseen"]["status"], "UNDECIDABLE")

        # Fail-closed invalid count inputs
        bad_count_configs: list[dict[str, Any]] = [
            {"h80_assessed_count": 18, "h80_total_count": None},
            {"h80_assessed_count": None, "h80_total_count": 80},
            {"h80_assessed_count": 0, "h80_total_count": 0},
            {"h80_assessed_count": 0, "h80_total_count": -5},
            {"h80_assessed_count": -1, "h80_total_count": 80},
            {"h80_assessed_count": 81, "h80_total_count": 80},
            {"h80_assessed_count": True, "h80_total_count": 80},
            {"h80_assessed_count": 10, "h80_total_count": True},
        ]
        for bad_kw in bad_count_configs:
            with self.subTest(bad_counts=bad_kw):
                with self.assertRaises(ValueError):
                    reg.build_dualtrack_registry(
                        [_rec("SYN_BAD_CNT", "2026-05-03")],
                        config=reg.RegistryConfig(**bad_kw),
                    )

    # -------------------------------------------------------------------------
    # TEST 4: Zero empty-set ambiguity + PROVEN_DISJOINT provenance + graph edge audit
    # -------------------------------------------------------------------------
    def test_04_zero_empty_set_ambiguity_and_proven_disjoint_provenance(self) -> None:
        cfg = _complete_h80_config()

        # 4a. PROVEN_DISJOINT MUST fail closed without valid manifest SHA-256, dedup_evidence_id,
        #     and AUDITED_NO_CONFLICT observation (never granted solely from empty protected_bridge_ids!)
        invalid_proven_cases: list[dict[str, Any]] = [
            {"provenance_manifest_sha256": None},
            {"provenance_manifest_sha256": ""},
            {"provenance_manifest_sha256": "abc123"},
            {"provenance_manifest_sha256": "A" * 64},  # uppercase rejected
            {"provenance_manifest_sha256": "g" * 64},  # non-hex rejected
            {"dedup_evidence_id": None},
            {"dedup_evidence_id": ""},
            {"dedup_evidence_id": "   "},
            {"prot_obs": reg.AuditObservationStatus.UNAUDITED},
            {"prot_obs": reg.AuditObservationStatus.MISSING_EDGE},
            {"prot_obs": reg.AuditObservationStatus.AUDITED_CONFLICT},
        ]
        for kw in invalid_proven_cases:
            with self.subTest(invalid_proven=kw):
                with self.assertRaises(ValueError):
                    reg.build_dualtrack_registry(
                        [_rec("SYN_P_BAD", "2026-06-01", protected_bridge_ids=(), **kw)],
                        config=cfg,
                    )

        # 4b. Contradictory protected & Card #5/#6 observation states fail closed
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [
                    _rec(
                        "SYN_C_BAD1",
                        "2026-06-01",
                        prot=reg.ProtectedAuditStatus.CONFLICT,
                        prot_obs=reg.AuditObservationStatus.AUDITED_NO_CONFLICT,
                    )
                ],
                config=cfg,
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [
                    _rec(
                        "SYN_C_BAD2",
                        "2026-06-01",
                        prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
                        prot_obs=reg.AuditObservationStatus.AUDITED_CONFLICT,
                    )
                ],
                config=cfg,
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [
                    reg.RegistryRecord(
                        entry_id="SYN_C56_BAD1",
                        release_date="2024-01-01",
                        token_count=200,
                        known_h80_shared=False,
                        has_general_screened_hit=False,
                        has_screened_no_hit=True,
                        has_unassignable=False,
                        has_unscreened_short_rna=False,
                        reference_side_coverage=reg.ReferenceSideCoverage.COMPLETE,
                        protected_and_cross_track_audit=reg.ProtectedAuditStatus.PROVEN_DISJOINT,
                        protected_audit_observation=reg.AuditObservationStatus.AUDITED_NO_CONFLICT,
                        provenance_manifest_sha256=SYNTHETIC_MANIFEST_SHA256,
                        dedup_evidence_id=SYNTHETIC_DEDUP_EVIDENCE_ID,
                        card5_card6_conflict=True,
                        card5_card6_audit_status=reg.AuditObservationStatus.AUDITED_NO_CONFLICT,
                    )
                ],
                config=cfg,
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [
                    _rec(
                        "SYN_C56_BAD2",
                        "2024-01-01",
                        card5_card6_conflict=False,
                        card5_card6_audit_status=reg.AuditObservationStatus.AUDITED_CONFLICT,
                    )
                ],
                config=cfg,
            )

        # 4c. Separate UNAUDITED vs MISSING_EDGE vs PROTECTED_BRIDGE quarantine
        records_prot = [
            _rec(
                "SYN_E030",
                "2026-05-01",
                prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
                prot_obs=reg.AuditObservationStatus.UNAUDITED,
                provenance_manifest_sha256=None,
                dedup_evidence_id=None,
            ),
            _rec(
                "SYN_E031",
                "2023-05-01",
                prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
                prot_obs=reg.AuditObservationStatus.MISSING_EDGE,
                provenance_manifest_sha256=None,
                dedup_evidence_id=None,
            ),
            _rec("SYN_E032", "2026-06-01", protein_cluster_ids=("PROT_U1",)),
            _rec(
                "SYN_E033",
                "2026-06-02",
                prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
                prot_obs=reg.AuditObservationStatus.UNAUDITED,
                provenance_manifest_sha256=None,
                dedup_evidence_id=None,
                protein_cluster_ids=("PROT_U1",),
            ),
            _rec("SYN_E034", "2026-06-04"),
            _rec("SYN_E035", "2026-06-05"),
            _rec("SYN_E036", "2024-06-06", protected_bridge_ids=("PB_SEALED_PROXY",)),
        ]
        edges_prot = [
            reg.ConflictEdge("SYN_E034", "SYN_E035", reg.ConflictEdgeType.PROTECTED_BRIDGE)
        ]
        out = reg.build_dualtrack_registry(records=records_prot, edges=edges_prot, config=cfg)
        payload = out["deterministic_payload"]
        parts = payload["summary"]["partitions"]
        self.assertEqual(parts["QUARANTINED"]["entry_count"], len(records_prot))
        comps = {c["lex_min_member_id"]: c for c in payload["components"]}
        self.assertIn("PROTECTED_AUDIT_UNAUDITED", comps["SYN_E030"]["quarantine_reasons"])
        self.assertIn("PROTECTED_AUDIT_MISSING_EDGE", comps["SYN_E031"]["quarantine_reasons"])
        self.assertEqual(comps["SYN_E032"]["member_ids"], ["SYN_E032", "SYN_E033"])
        self.assertIn("PROTECTED_BRIDGE_DETECTED", comps["SYN_E034"]["quarantine_reasons"])
        self.assertIn("PROTECTED_BRIDGE_DETECTED", comps["SYN_E036"]["quarantine_reasons"])

        # 4d. Graph-level conflict_graph_edge_audit separates empty AUDITED_NO_CONFLICT
        #     from UNAUDITED and MISSING_EDGE
        clean_single = [_rec("SYN_G_CLEAN", "2026-06-10")]
        out_audited_empty = reg.build_dualtrack_registry(clean_single, edges=(), config=cfg)
        self.assertEqual(
            out_audited_empty["deterministic_payload"]["summary"]["totals"][
                "explicit_edges_audit_state"
            ],
            "AUDITED_NO_CONFLICT",
        )
        self.assertEqual(
            out_audited_empty["deterministic_payload"]["components"][0]["partition"],
            "A_TEST",
        )

        for status, expected_reason in (
            (reg.GraphEdgeAuditStatus.UNAUDITED, "GRAPH_EDGE_AUDIT_UNAUDITED"),
            (reg.GraphEdgeAuditStatus.MISSING_EDGE, "GRAPH_EDGE_AUDIT_MISSING_EDGE"),
        ):
            out_bad_g = reg.build_dualtrack_registry(
                clean_single,
                edges=(),
                config=_complete_h80_config(conflict_graph_edge_audit=status),
            )
            c0 = out_bad_g["deterministic_payload"]["components"][0]
            self.assertEqual(c0["partition"], "QUARANTINED")
            self.assertIn(expected_reason, c0["quarantine_reasons"])
            self.assertEqual(c0["strict_rna_unseen"]["status"], "UNDECIDABLE")

    # -------------------------------------------------------------------------
    # TEST 5: Per-Partition Hard-Exclusion Matrix & Zero Cross-Track Transfer
    # -------------------------------------------------------------------------
    def test_05_per_partition_hard_exclusion_matrix_and_zero_cross_track_transfer(self) -> None:
        # 5a. Rich fixture covers all 5 partitions with pairwise disjointness & zero split components
        records, edges, config = _build_rich_synthetic_fixture()
        out = reg.build_dualtrack_registry(records=records, edges=edges, config=config)
        payload = out["deterministic_payload"]
        parts = payload["summary"]["partitions"]

        all_partition_names = ["A_DEV", "B_DEV", "B_TEST", "A_TEST", "QUARANTINED"]
        for pname in all_partition_names:
            self.assertGreater(parts[pname]["component_count"], 0, f"Empty partition {pname}")

        self.assertEqual(parts["A_DEV"]["component_count"], 2)
        self.assertEqual(parts["B_DEV"]["component_count"], 2)

        entry_sets = {p: set(parts[p]["entry_ids"]) for p in all_partition_names}
        comp_sets = {p: set(parts[p]["component_ids"]) for p in all_partition_names}
        for i, p1 in enumerate(all_partition_names):
            for p2 in all_partition_names[i + 1 :]:
                self.assertEqual(entry_sets[p1] & entry_sets[p2], set())
                self.assertEqual(comp_sets[p1] & comp_sets[p2], set())
        self.assertEqual(set().union(*entry_sets.values()), {r.entry_id for r in records})

        # SYN_BTEST_004 (PARTIAL ref coverage in B_TEST window) was quarantined in Stage 3, NOT in A_TEST!
        comps_rich = {c["lex_min_member_id"]: c for c in payload["components"]}
        self.assertEqual(comps_rich["SYN_BTEST_004"]["partition"], "QUARANTINED")
        self.assertEqual(
            comps_rich["SYN_BTEST_004"]["candidate_partition_before_track_hard_audit"],
            "B_TEST",
        )
        self.assertEqual(
            comps_rich["SYN_BTEST_004"]["quarantine_stage"],
            "STAGE3_TRACK_HARD_BOUNDARY",
        )
        self.assertIn(
            "TRACK_B_H80_REFERENCE_COVERAGE_INCOMPLETE",
            comps_rich["SYN_BTEST_004"]["quarantine_reasons"],
        )
        self.assertNotIn("SYN_BTEST_004", entry_sets["A_TEST"])

        # 5b. Track B hard exclusion matrix on B_TEST: H80, 18/80 partial, Card #5/#6 conflict, unaudited, missing_edge
        b_matrix_records = [
            _rec("SYN_BT_CLEAN", "2023-01-01"),
            _rec(
                "SYN_BT_H80",
                "2023-02-01",
                known_h80_shared=True,
                has_general_screened_hit=True,
                has_screened_no_hit=False,
            ),
            _rec("SYN_BT_C56_CONF", "2023-03-01", card5_card6_conflict=True),
            _rec(
                "SYN_BT_C56_UNAUD",
                "2023-04-01",
                card5_card6_audit_status=reg.AuditObservationStatus.UNAUDITED,
            ),
            _rec(
                "SYN_BT_C56_MISSEDGE",
                "2023-05-01",
                card5_card6_audit_status=reg.AuditObservationStatus.MISSING_EDGE,
            ),
        ]
        out_bm = reg.build_dualtrack_registry(b_matrix_records, config=_complete_h80_config())
        bm_comps = {c["lex_min_member_id"]: c for c in out_bm["deterministic_payload"]["components"]}
        self.assertEqual(bm_comps["SYN_BT_CLEAN"]["partition"], "B_TEST")
        self.assertEqual(bm_comps["SYN_BT_H80"]["partition"], "QUARANTINED")
        self.assertIn("TRACK_B_KNOWN_H80_SHARED", bm_comps["SYN_BT_H80"]["quarantine_reasons"])
        self.assertEqual(bm_comps["SYN_BT_C56_CONF"]["partition"], "QUARANTINED")
        self.assertIn("TRACK_B_CARD5_CARD6_CONFLICT", bm_comps["SYN_BT_C56_CONF"]["quarantine_reasons"])
        self.assertEqual(bm_comps["SYN_BT_C56_UNAUD"]["partition"], "QUARANTINED")
        self.assertIn(
            "TRACK_B_CARD5_CARD6_AUDIT_UNAUDITED", bm_comps["SYN_BT_C56_UNAUD"]["quarantine_reasons"]
        )
        self.assertEqual(bm_comps["SYN_BT_C56_MISSEDGE"]["partition"], "QUARANTINED")
        self.assertIn(
            "TRACK_B_CARD5_CARD6_AUDIT_MISSING_EDGE",
            bm_comps["SYN_BT_C56_MISSEDGE"]["quarantine_reasons"],
        )
        self.assertEqual(out_bm["deterministic_payload"]["summary"]["partitions"]["A_TEST"]["entry_count"], 0)

        # 5c. 18/80 partial H80 coverage (with global=None!) MUST quarantine even clean B_TEST, NEVER transfer to A_TEST
        out_b_18 = reg.build_dualtrack_registry(
            [_rec("SYN_BT_18_80", "2023-06-01"), _rec("SYN_AT_18_80", "2026-06-01")],
            config=reg.RegistryConfig(
                global_reference_coverage=None,
                h80_assessed_count=18,
                h80_total_count=80,
            ),
        )
        b18_comps = {c["lex_min_member_id"]: c for c in out_b_18["deterministic_payload"]["components"]}
        self.assertEqual(b18_comps["SYN_BT_18_80"]["partition"], "QUARANTINED")
        self.assertEqual(
            b18_comps["SYN_BT_18_80"]["candidate_partition_before_track_hard_audit"], "B_TEST"
        )
        self.assertIn(
            "TRACK_B_H80_REFERENCE_COVERAGE_INCOMPLETE",
            b18_comps["SYN_BT_18_80"]["quarantine_reasons"],
        )
        # Meanwhile A_TEST (default disclosure mode) keeps SYN_AT_18_80 with UNDECIDABLE strict status!
        self.assertEqual(b18_comps["SYN_AT_18_80"]["partition"], "A_TEST")
        self.assertEqual(b18_comps["SYN_AT_18_80"]["strict_rna_unseen"]["status"], "UNDECIDABLE")

        # 5d. B_DEV hard quarantine NEVER transfers quarantined B_DEV component to A_DEV and NEVER shifts A_DEV!
        pre_records_clean = [
            _rec(f"SYN_DEV_{i:03d}", "2020-01-01") for i in range(1, 7)
        ]
        out_dev_clean = reg.build_dualtrack_registry(pre_records_clean, config=_complete_h80_config())
        base_a_dev = set(out_dev_clean["deterministic_payload"]["summary"]["partitions"]["A_DEV"]["entry_ids"])
        base_b_dev = sorted(
            out_dev_clean["deterministic_payload"]["summary"]["partitions"]["B_DEV"]["entry_ids"]
        )
        self.assertEqual(len(base_a_dev), 3)
        self.assertEqual(len(base_b_dev), 3)
        victim_b_dev_id = base_b_dev[0]

        # Contaminate victim_b_dev_id with known_h80_shared=True & card5_card6_conflict=True
        pre_records_tainted = [
            (
                dataclasses.replace(
                    r,
                    known_h80_shared=True,
                    has_general_screened_hit=True,
                    has_screened_no_hit=False,
                    card5_card6_conflict=True,
                    card5_card6_audit_status=reg.AuditObservationStatus.AUDITED_CONFLICT,
                )
                if r.entry_id == victim_b_dev_id
                else r
            )
            for r in pre_records_clean
        ]
        out_dev_tainted = reg.build_dualtrack_registry(pre_records_tainted, config=_complete_h80_config())
        tainted_parts = out_dev_tainted["deterministic_payload"]["summary"]["partitions"]
        self.assertEqual(set(tainted_parts["A_DEV"]["entry_ids"]), base_a_dev)
        self.assertNotIn(victim_b_dev_id, tainted_parts["A_DEV"]["entry_ids"])
        self.assertNotIn(victim_b_dev_id, tainted_parts["B_DEV"]["entry_ids"])
        self.assertIn(victim_b_dev_id, tainted_parts["QUARANTINED"]["entry_ids"])

        # 5e. A_TEST default disclosure mode vs a_test_strict_rna_unseen_mode=True
        a_mode_records = [
            _rec("SYN_AM_ELIG", "2026-01-01"),
            _rec(
                "SYN_AM_H80",
                "2026-01-02",
                known_h80_shared=True,
                has_general_screened_hit=True,
                has_screened_no_hit=False,
            ),
            _rec(
                "SYN_AM_SHORT",
                "2026-01-03",
                has_unscreened_short_rna=True,
                has_screened_no_hit=False,
            ),
            _rec(
                "SYN_AM_PROT_CONF",
                "2026-01-04",
                prot=reg.ProtectedAuditStatus.CONFLICT,
                prot_obs=reg.AuditObservationStatus.AUDITED_CONFLICT,
                provenance_manifest_sha256=None,
                dedup_evidence_id=None,
            ),
        ]
        out_a_disc = reg.build_dualtrack_registry(
            a_mode_records, config=_complete_h80_config(a_test_strict_rna_unseen_mode=False)
        )
        out_a_strict = reg.build_dualtrack_registry(
            a_mode_records, config=_complete_h80_config(a_test_strict_rna_unseen_mode=True)
        )
        disc_parts = out_a_disc["deterministic_payload"]["summary"]["partitions"]
        strict_parts = out_a_strict["deterministic_payload"]["summary"]["partitions"]
        self.assertEqual(
            disc_parts["A_TEST"]["entry_ids"], ["SYN_AM_ELIG", "SYN_AM_H80", "SYN_AM_SHORT"]
        )
        self.assertEqual(disc_parts["QUARANTINED"]["entry_ids"], ["SYN_AM_PROT_CONF"])
        self.assertEqual(strict_parts["A_TEST"]["entry_ids"], ["SYN_AM_ELIG"])
        self.assertEqual(strict_parts["B_TEST"]["entry_count"], 0)
        strict_comps = {
            c["lex_min_member_id"]: c for c in out_a_strict["deterministic_payload"]["components"]
        }
        self.assertEqual(
            strict_comps["SYN_AM_PROT_CONF"]["quarantine_stage"],
            "STAGE1_UNIVERSAL_HARD_BOUNDARY",
        )
        self.assertIn(
            "A_TEST_STRICT_RNA_UNSEEN_EXCLUDED",
            strict_comps["SYN_AM_H80"]["quarantine_reasons"],
        )
        self.assertIn(
            "A_TEST_STRICT_RNA_UNSEEN_UNDECIDABLE",
            strict_comps["SYN_AM_SHORT"]["quarantine_reasons"],
        )

    # -------------------------------------------------------------------------
    # TEST 6: Locked Enrollment Rule, Representative Invariance & Track B1 Weighting
    # -------------------------------------------------------------------------
    def test_06_locked_enrollment_rule_invariance_and_track_b1_weighting(self) -> None:
        # 6a. Locked enrollment rule ANY_MEMBER_LE_CAP_LEX_MIN + over-cap non-enrollment
        cap_records = [
            # Mixed-cap component: lex_min global is SYN_CAP_01 (1500 > 1024),
            # cap-satisfying members are SYN_CAP_02 (400) and SYN_CAP_03 (150).
            # Sole enrolled representative MUST be lex_min cap-satisfying: SYN_CAP_02 (NOT SYN_CAP_03)!
            _rec("SYN_CAP_01", "2026-01-01", token_count=1500, protein_cluster_ids=("P_CAP1",)),
            _rec("SYN_CAP_02", "2026-01-02", token_count=400, protein_cluster_ids=("P_CAP1",)),
            _rec("SYN_CAP_03", "2026-01-03", token_count=150, protein_cluster_ids=("P_CAP1",)),
            # All-over-cap clean component: stays in A_TEST globally, NOT enrolled under token_cap
            _rec("SYN_CAP_04", "2026-01-04", token_count=2048),
            # Clean B_TEST component
            _rec("SYN_CAP_05", "2024-01-01", token_count=512, rna_cluster_ids=("R_BT1",)),
            _rec("SYN_CAP_06", "2024-01-02", token_count=300, rna_cluster_ids=("R_BT1",)),
            _rec("SYN_CAP_07", "2024-01-03", token_count=256),
        ]
        out_cap = reg.build_dualtrack_registry(cap_records, config=_complete_h80_config())
        cap_payload = out_cap["deterministic_payload"]
        cap_comps = {c["lex_min_member_id"]: c for c in cap_payload["components"]}

        self.assertEqual(cap_payload["config"]["enrollment_rule"], "ANY_MEMBER_LE_CAP_LEX_MIN")
        self.assertEqual(cap_comps["SYN_CAP_01"]["lex_min_member_id"], "SYN_CAP_01")
        self.assertTrue(cap_comps["SYN_CAP_01"]["enrollment"]["enrolled_under_token_cap"])
        self.assertEqual(
            cap_comps["SYN_CAP_01"]["enrollment"]["enrolled_representative_entry_id"],
            "SYN_CAP_02",
        )
        self.assertFalse(
            cap_comps["SYN_CAP_01"]["enrollment"]["post_enrollment_substitution_allowed"]
        )

        self.assertEqual(cap_comps["SYN_CAP_04"]["partition"], "A_TEST")
        self.assertFalse(cap_comps["SYN_CAP_04"]["enrollment"]["enrolled_under_token_cap"])
        self.assertIsNone(cap_comps["SYN_CAP_04"]["enrollment"]["enrolled_representative_entry_id"])
        self.assertEqual(
            cap_comps["SYN_CAP_04"]["enrollment"]["enrollment_excluded_reason"],
            "NO_MEMBER_LE_TOKEN_CAP",
        )

        # B_TEST single-representative weighting: 2 enrolled components -> 1/2 each, 1 active target each
        bt_ew = cap_payload["summary"]["partitions"]["B_TEST"]["enrollment_and_weighting"]
        self.assertEqual(bt_ew["weighting_mode"], "SINGLE_LOCKED_REPRESENTATIVE_PER_COMPONENT")
        self.assertEqual(bt_ew["enrolled_components_count"], 2)
        for row in bt_ew["component_weights"]:
            self.assertEqual(row["active_target_count"], 1)
            self.assertEqual(row["family_weight"], {"numerator": 1, "denominator": 2})
            self.assertEqual(row["per_target_weight"], {"numerator": 1, "denominator": 2})

        # 6b. Track B1 B_DEV multi-target equal-family weighting: 1/G_active & 1/(G_active * n_f)
        # Put ALL PRE_CUTOFF into B_DEV via a_dev_ratio_numerator=0 so we directly verify B_DEV weights!
        bdev_records = [
            # Component 1: 2 cap-eligible targets + 1 over-cap member -> n_f = 2
            _rec("SYN_BD_01", "2020-01-01", token_count=1500, protein_cluster_ids=("P_BD1",)),
            _rec("SYN_BD_02", "2020-01-02", token_count=300, protein_cluster_ids=("P_BD1",)),
            _rec("SYN_BD_03", "2020-01-03", token_count=400, protein_cluster_ids=("P_BD1",)),
            # Component 2: 1 cap-eligible target -> n_f = 1
            _rec("SYN_BD_04", "2020-02-01", token_count=200),
            # Component 3: all over cap -> NOT enrolled (0 weight!)
            _rec("SYN_BD_05", "2020-03-01", token_count=2000),
        ]
        out_bdev = reg.build_dualtrack_registry(
            bdev_records,
            config=_complete_h80_config(a_dev_ratio_numerator=0, a_dev_ratio_denominator=1),
        )
        bdev_ew = out_bdev["deterministic_payload"]["summary"]["partitions"]["B_DEV"][
            "enrollment_and_weighting"
        ]
        self.assertEqual(bdev_ew["weighting_mode"], "MULTI_TARGET_COMPONENT_EQUAL_FAMILY_WEIGHT")
        self.assertEqual(bdev_ew["total_global_components"], 3)
        self.assertEqual(bdev_ew["enrolled_components_count"], 2)
        self.assertEqual(bdev_ew["not_enrolled_over_token_cap_components_count"], 1)
        weights_by_anchor = {w["lex_min_member_id"]: w for w in bdev_ew["component_weights"]}
        self.assertEqual(
            weights_by_anchor["SYN_BD_01"]["active_target_ids"], ["SYN_BD_02", "SYN_BD_03"]
        )
        self.assertEqual(
            weights_by_anchor["SYN_BD_01"]["family_weight"], {"numerator": 1, "denominator": 2}
        )
        self.assertEqual(
            weights_by_anchor["SYN_BD_01"]["per_target_weight"], {"numerator": 1, "denominator": 4}
        )
        self.assertEqual(weights_by_anchor["SYN_BD_04"]["active_target_ids"], ["SYN_BD_04"])
        self.assertEqual(
            weights_by_anchor["SYN_BD_04"]["family_weight"], {"numerator": 1, "denominator": 2}
        )
        self.assertEqual(
            weights_by_anchor["SYN_BD_04"]["per_target_weight"], {"numerator": 1, "denominator": 2}
        )
        total_w = sum(
            fractions.Fraction(w["per_target_weight"]["numerator"], w["per_target_weight"]["denominator"])
            * w["active_target_count"]
            for w in bdev_ew["component_weights"]
        )
        self.assertEqual(total_w, fractions.Fraction(1, 1))

        # 6c. 10x random shuffling of records, edges, edge directions, clusters, metadata keys
        base_records, base_edges, base_cfg = _build_rich_synthetic_fixture()
        base_out = reg.build_dualtrack_registry(base_records, base_edges, base_cfg)
        base_sha = base_out["deterministic_payload_sha256"]
        base_payload = base_out["deterministic_payload"]
        base_reps = {
            c["component_uid"]: c["enrollment"]["enrolled_representative_entry_id"]
            for c in base_payload["components"]
        }

        rng = random.Random(20270101)
        for trial in range(10):
            perm_records = []
            for rec in base_records:
                p_list = list(rec.protein_cluster_ids)
                r_list = list(rec.rna_cluster_ids)
                c_list = list(rec.complex_group_ids)
                s_list = list(rec.source_group_ids)
                b_list = list(rec.protected_bridge_ids)
                rng.shuffle(p_list)
                rng.shuffle(r_list)
                rng.shuffle(c_list)
                rng.shuffle(s_list)
                rng.shuffle(b_list)
                meta_items = [("k_b", trial), ("k_a", f"tag_{trial}"), ("k_c", [3, 1, 2])]
                rng.shuffle(meta_items)
                perm_records.append(
                    dataclasses.replace(
                        rec,
                        protein_cluster_ids=tuple(p_list),
                        rna_cluster_ids=tuple(r_list),
                        complex_group_ids=tuple(c_list),
                        source_group_ids=tuple(s_list),
                        protected_bridge_ids=tuple(b_list),
                        extra_metadata=dict(meta_items),
                    )
                )
            rng.shuffle(perm_records)

            perm_edges = []
            for e in base_edges:
                if rng.random() < 0.5:
                    perm_edges.append(
                        reg.ConflictEdge(e.target_id, e.source_id, e.edge_type, f"ev_{trial}")
                    )
                else:
                    perm_edges.append(
                        reg.ConflictEdge(e.source_id, e.target_id, e.edge_type, f"ev_{trial}")
                    )
            rng.shuffle(perm_edges)

            perm_out = reg.build_dualtrack_registry(perm_records, perm_edges, base_cfg)
            self.assertEqual(perm_out["deterministic_payload_sha256"], base_sha)
            self.assertEqual(perm_out["deterministic_payload"], base_payload)

        # Non-identity metadata mutations within token_cap & window do NOT alter enrolled rep or A_DEV/B_DEV split
        mutated_records = []
        for rec in base_records:
            if rec.entry_id == "SYN_PRE_001":
                mutated_records.append(
                    dataclasses.replace(
                        rec,
                        release_date="2021-09-29",
                        token_count=999,
                        extra_metadata={"difficulty_proxy": 99.9},
                    )
                )
            elif rec.entry_id == "SYN_PRE_002":
                mutated_records.append(
                    dataclasses.replace(
                        rec,
                        release_date="2015-01-01",
                        token_count=50,
                        extra_metadata={"difficulty_proxy": 0.1},
                    )
                )
            else:
                mutated_records.append(rec)

        mut_out = reg.build_dualtrack_registry(mutated_records, base_edges, base_cfg)
        mut_reps = {
            c["component_uid"]: c["enrollment"]["enrolled_representative_entry_id"]
            for c in mut_out["deterministic_payload"]["components"]
        }
        mut_parts = {
            c["component_uid"]: c["partition"]
            for c in mut_out["deterministic_payload"]["components"]
        }
        base_parts = {
            c["component_uid"]: c["partition"] for c in base_payload["components"]
        }
        self.assertEqual(mut_reps, base_reps)
        self.assertEqual(mut_parts, base_parts)

    # -------------------------------------------------------------------------
    # TEST 7: Fail-closed validation, 0 ast.Assert, 0 banned imports, 0 MD table mismatch
    # -------------------------------------------------------------------------
    def test_07_fail_closed_validation_static_ast_audits_and_markdown_table_check(self) -> None:
        cfg = _complete_h80_config()

        # 7a. Invalid ISO dates
        bad_dates: list[Any] = [
            "2021-02-29",
            "2021-04-31",
            "2021/09/30",
            "20210930",
            "2021-9-1",
            "2021-09-30T00:00:00",
            " 2021-09-30",
            "2021-09-30 ",
            "",
            None,
            20210930,
        ]
        for bad_date in bad_dates:
            with self.subTest(bad_date=bad_date):
                with self.assertRaises(ValueError):
                    reg.build_dualtrack_registry([_rec("SYN_BAD_DATE", bad_date)], config=cfg)

        # 7b. Duplicate & malformed entry IDs
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_DUP_001", "2026-01-01"), _rec("SYN_DUP_001", "2026-01-02")],
                config=cfg,
            )
        for bad_id in ("", " SYN_A", "SYN_A ", "SYN\nA"):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(ValueError):
                    reg.build_dualtrack_registry([_rec(bad_id, "2026-01-01")], config=cfg)

        # 7c. Unknown enum values
        base_dict = _rec("SYN_ENUM_001", "2026-01-01").to_dict()
        for field_name in (
            "reference_side_coverage",
            "protected_and_cross_track_audit",
            "protected_audit_observation",
            "card5_card6_audit_status",
        ):
            bad_dict = dict(base_dict)
            bad_dict[field_name] = "BOGUS_ENUM_VALUE"
            with self.subTest(enum_field=field_name):
                with self.assertRaises(ValueError):
                    reg.build_dualtrack_registry_from_dict({"records": [bad_dict]})

        with self.assertRaises(ValueError):
            reg.RegistryConfig.from_dict({"token_count_policy": "ADMIT_ANYWAY"})
        with self.assertRaises(ValueError):
            reg.RegistryConfig.from_dict({"conflict_graph_edge_audit": "SKIP_AUDIT"})

        # 7d. Type-strict checks, dangling edges, self-loops, non-contiguous windows
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T1", "2026-01-01", known_h80_shared=1)],  # type: ignore[arg-type]
                config=cfg,
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry([_rec("SYN_T2", "2026-01-01", token_count=0)], config=cfg)
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T3", "2026-01-01", token_count=True)],  # type: ignore[arg-type]
                config=cfg,
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T4", "2026-01-01", rna_cluster_ids=("",))], config=cfg
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T5", "2026-01-01")],
                edges=[
                    reg.ConflictEdge("SYN_T5", "SYN_MISSING", reg.ConflictEdgeType.RNA_HOMOLOGY)
                ],
                config=cfg,
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T6", "2026-01-01")],
                edges=[
                    reg.ConflictEdge("SYN_T6", "SYN_T6", reg.ConflictEdgeType.PROTEIN_HOMOLOGY)
                ],
                config=cfg,
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T7", "2026-01-01")],
                config=_complete_h80_config(
                    pre_cutoff_max_date="2021-09-30", b_test_start_date="2021-10-05"
                ),
            )

        # 7e. Static AST audit on BOTH V2 Python files: 0 ast.Assert & 0 banned imports
        for fname in ("dualtrack_registry_v2.py", "test_dualtrack_registry_v2.py"):
            fpath = REGISTRY_DIR / fname
            tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
            assert_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(
                len(assert_nodes),
                0,
                f"Found forbidden ast.Assert in {fname} at lines {[n.lineno for n in assert_nodes]}",
            )
            found_banned: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in BANNED_IMPORT_ROOTS:
                            found_banned.append(f"{fname}:{node.lineno}:import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    root = node.module.split(".")[0]
                    if root in BANNED_IMPORT_ROOTS:
                        found_banned.append(f"{fname}:{node.lineno}:from {node.module}")
            self.assertEqual(found_banned, [], f"Found banned imports: {found_banned}")

        # 7f. Synthetic-ID hygiene check
        fixture_records, _, _ = _build_rich_synthetic_fixture()
        for r in fixture_records:
            self.assertIsNotNone(re.fullmatch(r"SYN_[A-Z0-9_]+", r.entry_id))

        # 7g. Markdown table column consistency audit on SPEC_V2.md (0 mismatches)
        spec_path = REGISTRY_DIR / "PHASE7_DUALTRACK_REGISTRY_SPEC_V2.md"
        spec_lines = spec_path.read_text(encoding="utf-8").splitlines()
        in_code_block = False
        active_table_cols: int | None = None
        mismatches: list[str] = []
        for lineno, line in enumerate(spec_lines, start=1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                active_table_cols = None
                continue
            if in_code_block:
                continue
            if stripped.startswith("|") and stripped.endswith("|"):
                cells = [c.strip() for c in stripped[1:-1].split("|")]
                col_count = len(cells)
                if active_table_cols is None:
                    active_table_cols = col_count
                elif col_count != active_table_cols:
                    mismatches.append(
                        f"Line {lineno}: expected {active_table_cols} columns, got {col_count}"
                    )
            else:
                active_table_cols = None
        self.assertEqual(mismatches, [], f"Markdown table column mismatches: {mismatches}")

    # -------------------------------------------------------------------------
    # TEST 8: 2x isolated cold-start (-I -B [+ -O]) + 2x non-(-I) PYTHONHASHSEED invariance
    # -------------------------------------------------------------------------
    def test_08_dual_cold_start_explicit_flags_and_genuine_hashseed_invariance(self) -> None:
        records, edges, config = _build_rich_synthetic_fixture()
        input_doc = {
            "records": [r.to_dict() for r in records],
            "edges": [e.to_dict() for e in edges],
            "config": {
                "pre_cutoff_max_date": config.pre_cutoff_max_date,
                "b_test_start_date": config.b_test_start_date,
                "b_test_end_date": config.b_test_end_date,
                "a_test_start_date": config.a_test_start_date,
                "a_test_end_date": config.a_test_end_date,
                "token_cap": config.token_cap,
                "dev_split_salt": config.dev_split_salt,
                "a_dev_ratio_numerator": config.a_dev_ratio_numerator,
                "a_dev_ratio_denominator": config.a_dev_ratio_denominator,
                "date_policy": config.date_policy.value,
                "token_count_policy": config.token_count_policy.value,
                "global_reference_coverage": (
                    config.global_reference_coverage.value
                    if config.global_reference_coverage is not None
                    else None
                ),
                "h80_assessed_count": config.h80_assessed_count,
                "h80_total_count": config.h80_total_count,
                "conflict_graph_edge_audit": config.conflict_graph_edge_audit.value,
                "a_test_strict_rna_unseen_mode": config.a_test_strict_rna_unseen_mode,
            },
        }
        module_path = REGISTRY_DIR / "dualtrack_registry_v2.py"

        # Explicit flags per Codex #1 s455.1
        opt_flags = ["-O"] if not __debug__ else []
        isolated_flags = ["-I", "-B", *opt_flags]
        hashseed_flags = ["-B", *opt_flags]  # Deliberately NO -I so PYTHONHASHSEED is genuinely active!
        expected_opt_flag = 1 if not __debug__ else 0

        with tempfile.TemporaryDirectory(
            dir=str(REGISTRY_DIR), prefix=".tmp_coldstart_v2_"
        ) as tmpdir:
            in_path = Path(tmpdir) / "synthetic_input_v2.json"
            in_path.write_text(json.dumps(input_doc, indent=2), encoding="utf-8")

            # Pair A: 2x isolated cold-start (-I -B [+ -O])
            out_iso_1 = Path(tmpdir) / "iso_run1.json"
            out_iso_2 = Path(tmpdir) / "iso_run2.json"
            proc_iso_1 = subprocess.run(
                [sys.executable, *isolated_flags, str(module_path), "--input", str(in_path), "--output", str(out_iso_1)],
                capture_output=True,
                text=True,
                check=False,
            )
            proc_iso_2 = subprocess.run(
                [sys.executable, *isolated_flags, str(module_path), "--input", str(in_path), "--output", str(out_iso_2)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_iso_1.returncode, 0, msg=f"ISO Run 1 stderr: {proc_iso_1.stderr}")
            self.assertEqual(proc_iso_2.returncode, 0, msg=f"ISO Run 2 stderr: {proc_iso_2.stderr}")

            # Pair B: 2x non-(-I) cold-start with distinct PYTHONHASHSEED (101 vs 987654)
            out_seed_1 = Path(tmpdir) / "seed101_run.json"
            out_seed_2 = Path(tmpdir) / "seed987654_run.json"
            env_seed_1 = dict(os.environ, PYTHONHASHSEED="101")
            env_seed_2 = dict(os.environ, PYTHONHASHSEED="987654")
            proc_seed_1 = subprocess.run(
                [sys.executable, *hashseed_flags, str(module_path), "--input", str(in_path), "--output", str(out_seed_1)],
                capture_output=True,
                text=True,
                env=env_seed_1,
                check=False,
            )
            proc_seed_2 = subprocess.run(
                [sys.executable, *hashseed_flags, str(module_path), "--input", str(in_path), "--output", str(out_seed_2)],
                capture_output=True,
                text=True,
                env=env_seed_2,
                check=False,
            )
            self.assertEqual(proc_seed_1.returncode, 0, msg=f"Seed 101 stderr: {proc_seed_1.stderr}")
            self.assertEqual(proc_seed_2.returncode, 0, msg=f"Seed 987654 stderr: {proc_seed_2.stderr}")

            res_iso_1 = json.loads(out_iso_1.read_text(encoding="utf-8"))
            res_iso_2 = json.loads(out_iso_2.read_text(encoding="utf-8"))
            res_seed_1 = json.loads(out_seed_1.read_text(encoding="utf-8"))
            res_seed_2 = json.loads(out_seed_2.read_text(encoding="utf-8"))

            all_runs = [res_iso_1, res_iso_2, res_seed_1, res_seed_2]
            all_procs = [proc_iso_1, proc_iso_2, proc_seed_1, proc_seed_2]

            # Verify exact sys.flags on Pair A (isolated)
            for iso_res in (res_iso_1, res_iso_2):
                sf = iso_res["operational_metadata"]["sys_flags"]
                self.assertEqual(sf["isolated"], 1)
                self.assertEqual(sf["dont_write_bytecode"], 1)
                self.assertEqual(sf["optimize"], expected_opt_flag)

            # Verify exact sys.flags & GENUINE hash-seed difference on Pair B (non-isolated)
            sf_b1 = res_seed_1["operational_metadata"]["sys_flags"]
            sf_b2 = res_seed_2["operational_metadata"]["sys_flags"]
            self.assertEqual(sf_b1["isolated"], 0)
            self.assertEqual(sf_b2["isolated"], 0)
            self.assertEqual(sf_b1["dont_write_bytecode"], 1)
            self.assertEqual(sf_b2["dont_write_bytecode"], 1)
            self.assertEqual(sf_b1["optimize"], expected_opt_flag)
            self.assertEqual(sf_b2["optimize"], expected_opt_flag)
            self.assertEqual(res_seed_1["operational_metadata"]["python_hash_seed_env"], "101")
            self.assertEqual(res_seed_2["operational_metadata"]["python_hash_seed_env"], "987654")
            self.assertNotEqual(
                res_seed_1["operational_metadata"]["hash_probe_str_hash"],
                res_seed_2["operational_metadata"]["hash_probe_str_hash"],
                "PYTHONHASHSEED 101 vs 987654 must yield distinct active hash seeds",
            )

            # Verify bit-exact identical deterministic_payload bytes & SHA-256 across ALL 4 runs
            base_bytes = reg.canonical_json_bytes(res_iso_1["deterministic_payload"])
            base_sha = res_iso_1["deterministic_payload_sha256"]
            self.assertEqual(len(base_sha), 64)
            self.assertEqual(base_sha, reg.canonical_json_sha256(res_iso_1["deterministic_payload"]))

            pids: set[int] = set()
            for res, proc in zip(all_runs, all_procs):
                self.assertEqual(
                    set(res.keys()),
                    {"deterministic_payload", "deterministic_payload_sha256", "operational_metadata"},
                )
                self.assertEqual(reg.canonical_json_bytes(res["deterministic_payload"]), base_bytes)
                self.assertEqual(res["deterministic_payload_sha256"], base_sha)
                self.assertEqual(proc.stdout.strip(), base_sha)
                op = res["operational_metadata"]
                pids.add(op["pid"])
                for runtime_key in (
                    "generated_at_utc",
                    "pid",
                    "hostname",
                    "elapsed_ms",
                    "sys_flags",
                    "python_hash_seed_env",
                    "hash_probe_str_hash",
                ):
                    self.assertIn(runtime_key, op)
                    self.assertNotIn(runtime_key, res["deterministic_payload"])
            self.assertEqual(len(pids), 4)

            # Log explicit subprocess flags and observed sys.flags in test metadata
            coldstart_metadata = {
                "parent_sys_flags": {
                    "isolated": int(sys.flags.isolated),
                    "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
                    "optimize": int(sys.flags.optimize),
                },
                "isolated_pair_cli_flags": isolated_flags,
                "isolated_pair_observed_sys_flags": [
                    res_iso_1["operational_metadata"]["sys_flags"],
                    res_iso_2["operational_metadata"]["sys_flags"],
                ],
                "hashseed_pair_cli_flags": hashseed_flags,
                "hashseed_pair_seeds": ["101", "987654"],
                "hashseed_pair_observed_sys_flags": [sf_b1, sf_b2],
                "hashseed_pair_distinct_hash_probes": (
                    res_seed_1["operational_metadata"]["hash_probe_str_hash"]
                    != res_seed_2["operational_metadata"]["hash_probe_str_hash"]
                ),
                "all_4_runs_deterministic_payload_sha256": base_sha,
            }
            sys.stdout.write(
                "\nTEST8_COLDSTART_SUBPROCESS_METADATA="
                + json.dumps(coldstart_metadata, sort_keys=True)
                + "\n"
            )


def _run_suite() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestPhase7DualTrackRegistryV2Gate0)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        records, edges, config = _build_rich_synthetic_fixture()
        canonical_out = reg.build_dualtrack_registry(records, edges, config)
        sys.stdout.write(
            f"\nGATE0_V2_CANONICAL_FIXTURE_DETERMINISTIC_PAYLOAD_SHA256="
            f"{canonical_out['deterministic_payload_sha256']}\n"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_run_suite())
