"""Gate 0 Anonymous Synthetic Verification Suite for Phase 7 Dual-Track Registry (V1).

100% pure-CPU, zero-network, zero-GPU, zero real PDB IDs, zero coordinates.
All test fixtures use strictly anonymous synthetic entry IDs (SYN_*).
"""

from __future__ import annotations

import ast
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

import dualtrack_registry_v1 as reg  # noqa: E402


def _rec(
    entry_id: str,
    release_date: str | None,
    *,
    token_count: int = 256,
    known_h80_shared: bool = False,
    cand: reg.CandidateScreeningCoverage = reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
    ref: reg.ReferenceSideCoverage = reg.ReferenceSideCoverage.COMPLETE,
    prot: reg.ProtectedAuditStatus = reg.ProtectedAuditStatus.PROVEN_DISJOINT,
    protein_cluster_ids: tuple[str, ...] = (),
    rna_cluster_ids: tuple[str, ...] = (),
    complex_group_ids: tuple[str, ...] = (),
    source_group_ids: tuple[str, ...] = (),
    protected_bridge_ids: tuple[str, ...] = (),
    extra_metadata: dict[str, Any] | None = None,
) -> reg.RegistryRecord:
    return reg.RegistryRecord(
        entry_id=entry_id,
        release_date=release_date,
        token_count=token_count,
        known_h80_shared=known_h80_shared,
        candidate_screening_coverage=cand,
        reference_side_coverage=ref,
        protected_and_cross_track_audit=prot,
        protein_cluster_ids=protein_cluster_ids,
        rna_cluster_ids=rna_cluster_ids,
        complex_group_ids=complex_group_ids,
        source_group_ids=source_group_ids,
        protected_bridge_ids=protected_bridge_ids,
        extra_metadata=extra_metadata if extra_metadata is not None else {},
    )


def _build_rich_synthetic_fixture() -> tuple[
    list[reg.RegistryRecord], list[reg.ConflictEdge], reg.RegistryConfig
]:
    """Build a multi-component anonymous synthetic fixture covering all 5 partitions."""
    records = [
        # 4 clean PRE_CUTOFF components (to be split 2 A_DEV / 2 B_DEV via SHA-256 hash order)
        _rec("SYN_PRE_001", "2019-03-15", token_count=300, protein_cluster_ids=("PROT_PRE_A",)),
        _rec("SYN_PRE_002", "2020-11-20", token_count=512, protein_cluster_ids=("PROT_PRE_A",)),
        _rec("SYN_PRE_003", "2021-09-30", token_count=180, known_h80_shared=True, cand=reg.CandidateScreeningCoverage.SCREENED_HIT),
        _rec("SYN_PRE_004", "2018-06-01", token_count=1400, rna_cluster_ids=("RNA_PRE_B",)),
        _rec("SYN_PRE_005", "2021-01-10", token_count=400, rna_cluster_ids=("RNA_PRE_B",)),
        _rec("SYN_PRE_006", "2020-02-29", token_count=220),
        # 2 clean B_TEST components ([2021-10-01, 2025-06-30])
        _rec("SYN_BTEST_001", "2021-10-01", token_count=450, complex_group_ids=("CMPX_B1",)),
        _rec("SYN_BTEST_002", "2024-08-19", token_count=600, complex_group_ids=("CMPX_B1",)),
        _rec(
            "SYN_BTEST_003",
            "2025-06-30",
            token_count=320,
            ref=reg.ReferenceSideCoverage.PARTIAL,
        ),
        # 3 clean A_TEST components ([2025-07-01, 2027-01-01])
        _rec("SYN_ATEST_001", "2025-07-01", token_count=280),
        _rec(
            "SYN_ATEST_002",
            "2026-04-12",
            token_count=1280,
            known_h80_shared=True,
            cand=reg.CandidateScreeningCoverage.SCREENED_HIT,
        ),
        _rec(
            "SYN_ATEST_003",
            "2026-05-01",
            token_count=150,
            known_h80_shared=False,
            cand=reg.CandidateScreeningCoverage.UNSCREENED_SHORT_RNA,
        ),
        _rec(
            "SYN_ATEST_004",
            "2026-06-15",
            token_count=512,
            known_h80_shared=False,
            cand=reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
        ),
        _rec("SYN_ATEST_005", "2027-01-01", token_count=900, ref=reg.ReferenceSideCoverage.PARTIAL),
        # QUARANTINED component 1: bridge across PRE_CUTOFF -> B_TEST(>1024) -> A_TEST
        _rec("SYN_BRG_001", "2020-05-05", token_count=200),
        _rec("SYN_BRG_002", "2023-07-07", token_count=2048),
        _rec("SYN_BRG_003", "2026-01-09", token_count=300),
        # QUARANTINED component 2: UNKNOWN_UNPROVEN protection in A_TEST window
        _rec(
            "SYN_UNK_001",
            "2026-02-02",
            token_count=350,
            prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
        ),
        # QUARANTINED component 3: PROTECTED CONFLICT linked to a clean neighbor
        _rec(
            "SYN_CONF_001",
            "2024-03-03",
            token_count=250,
            prot=reg.ProtectedAuditStatus.CONFLICT,
        ),
        _rec(
            "SYN_CONF_002",
            "2024-04-04",
            token_count=260,
            prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT,
        ),
    ]
    edges = [
        reg.ConflictEdge("SYN_ATEST_002", "SYN_ATEST_003", reg.ConflictEdgeType.PROTEIN_HOMOLOGY),
        reg.ConflictEdge("SYN_ATEST_003", "SYN_ATEST_004", reg.ConflictEdgeType.RNA_HOMOLOGY),
        reg.ConflictEdge("SYN_BRG_001", "SYN_BRG_002", reg.ConflictEdgeType.PROTEIN_HOMOLOGY),
        reg.ConflictEdge("SYN_BRG_002", "SYN_BRG_003", reg.ConflictEdgeType.RNA_HOMOLOGY),
        reg.ConflictEdge("SYN_CONF_001", "SYN_CONF_002", reg.ConflictEdgeType.SOURCE_BRIDGE),
    ]
    config = reg.RegistryConfig()
    return records, edges, config


class TestPhase7DualTrackRegistryGate0(unittest.TestCase):
    """Gate 0 exhaustive verification suite (Tests 1-8)."""

    # -------------------------------------------------------------------------
    # TEST 1: Bridge-edge preservation BEFORE date filtering & token-cap bucketing
    # -------------------------------------------------------------------------
    def test_01_bridge_edge_preservation_over_cap_and_intermediate_windows(self) -> None:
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
            # Clean A_TEST component with mixed token sizes (<=1024 and >1024)
            _rec("SYN_E009", "2026-03-01", token_count=1500, protein_cluster_ids=("PROT_CLEAN",)),
            _rec("SYN_E010", "2026-03-10", token_count=400, protein_cluster_ids=("PROT_CLEAN",)),
        ]
        edges = [
            reg.ConflictEdge("SYN_E001", "SYN_E002", reg.ConflictEdgeType.PROTEIN_HOMOLOGY),
            reg.ConflictEdge("SYN_E002", "SYN_E003", reg.ConflictEdgeType.RNA_HOMOLOGY),
        ]

        out = reg.build_dualtrack_registry(records=records, edges=edges)
        payload = out["deterministic_payload"]
        comps_by_anchor = {c["lex_min_member_id"]: c for c in payload["components"]}

        # Bridge A: whole 3-member component quarantined (never split, bridge never dropped!)
        comp_a = comps_by_anchor["SYN_E001"]
        self.assertEqual(comp_a["member_ids"], ["SYN_E001", "SYN_E002", "SYN_E003"])
        self.assertEqual(comp_a["partition"], "QUARANTINED")
        self.assertIn("CROSS_TIME_WINDOW_BRIDGE", comp_a["quarantine_reasons"])
        self.assertIsNone(comp_a["representative_entry_id"])
        self.assertTrue(comp_a["token_cap_projection"]["any_member_le_cap"])
        self.assertFalse(comp_a["token_cap_projection"]["all_members_le_cap"])

        # Bridge B: whole 3-member component quarantined across >1024 clique hub
        comp_b = comps_by_anchor["SYN_E004"]
        self.assertEqual(comp_b["member_ids"], ["SYN_E004", "SYN_E005", "SYN_E006"])
        self.assertEqual(comp_b["partition"], "QUARANTINED")
        self.assertIn("CROSS_TIME_WINDOW_BRIDGE", comp_b["quarantine_reasons"])

        # Bridge C: B_TEST <-> A_TEST cross-track bridge quarantined
        comp_c = comps_by_anchor["SYN_E007"]
        self.assertEqual(comp_c["member_ids"], ["SYN_E007", "SYN_E008"])
        self.assertEqual(comp_c["partition"], "QUARANTINED")
        self.assertIn("CROSS_TIME_WINDOW_BRIDGE", comp_c["quarantine_reasons"])

        # Clean mixed-size component stays intact in A_TEST; post-partition cap projection distinguishes any vs all
        comp_clean = comps_by_anchor["SYN_E009"]
        self.assertEqual(comp_clean["member_ids"], ["SYN_E009", "SYN_E010"])
        self.assertEqual(comp_clean["partition"], "A_TEST")
        self.assertEqual(comp_clean["representative_entry_id"], "SYN_E009")
        self.assertEqual(comp_clean["cap_eligible_representative_entry_id"], "SYN_E010")
        self.assertTrue(comp_clean["token_cap_projection"]["any_member_le_cap"])
        self.assertFalse(comp_clean["token_cap_projection"]["all_members_le_cap"])

        a_test_proj = payload["summary"]["partitions"]["A_TEST"]["token_cap_projections"]
        self.assertEqual(a_test_proj["any_member_le_cap"]["component_count"], 1)
        self.assertEqual(a_test_proj["all_members_le_cap"]["component_count"], 0)

        # Also test QUARANTINE_COMPONENT date policy preserves edges from missing-date node
        records_missing = [
            _rec("SYN_MD_001", None, token_count=200),
            _rec("SYN_MD_002", "2026-01-01", token_count=220),
            _rec("SYN_MD_003", "2028-05-05", token_count=230),  # > 2027-01-01 out-of-window
        ]
        edges_missing = [
            reg.ConflictEdge("SYN_MD_001", "SYN_MD_002", reg.ConflictEdgeType.SOURCE_BRIDGE)
        ]
        out_md = reg.build_dualtrack_registry(
            records=records_missing,
            edges=edges_missing,
            config=reg.RegistryConfig(date_policy=reg.DatePolicy.QUARANTINE_COMPONENT),
        )
        md_comps = {c["lex_min_member_id"]: c for c in out_md["deterministic_payload"]["components"]}
        self.assertEqual(md_comps["SYN_MD_001"]["member_ids"], ["SYN_MD_001", "SYN_MD_002"])
        self.assertEqual(md_comps["SYN_MD_001"]["partition"], "QUARANTINED")
        self.assertIn("INVALID_OR_MISSING_RELEASE_DATE", md_comps["SYN_MD_001"]["quarantine_reasons"])
        self.assertEqual(md_comps["SYN_MD_003"]["partition"], "QUARANTINED")
        self.assertIn("OUTSIDE_LOCKED_TIME_WINDOWS", md_comps["SYN_MD_003"]["quarantine_reasons"])

    # -------------------------------------------------------------------------
    # TEST 2: Component-wide OR yields (True, True) and diverges from entry-level (False, False)
    # -------------------------------------------------------------------------
    def test_02_component_wide_or_true_true_and_entry_vs_component_divergence(self) -> None:
        records = [
            # Mixed component of 3 entries in A_TEST:
            # Member 1 (also lex-min rep!): known_h80_shared=True, SCREENED_HIT -> (True, False)
            _rec(
                "SYN_E010",
                "2026-01-10",
                known_h80_shared=True,
                cand=reg.CandidateScreeningCoverage.SCREENED_HIT,
                protein_cluster_ids=("PROT_MIX",),
            ),
            # Member 2: known_h80_shared=False, UNSCREENED_SHORT_RNA -> (False, True)
            _rec(
                "SYN_E011",
                "2026-01-11",
                known_h80_shared=False,
                cand=reg.CandidateScreeningCoverage.UNSCREENED_SHORT_RNA,
                protein_cluster_ids=("PROT_MIX",),
            ),
            # Member 3 (unmarked entry!): known_h80_shared=False, SCREENED_NO_HIT -> (False, False)
            _rec(
                "SYN_E012",
                "2026-01-12",
                known_h80_shared=False,
                cand=reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
                protein_cluster_ids=("PROT_MIX",),
            ),
            # Standalone truly unmarked clean component -> (False, False)
            _rec(
                "SYN_E013",
                "2026-01-13",
                known_h80_shared=False,
                cand=reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
            ),
        ]
        out = reg.build_dualtrack_registry(records=records)
        payload = out["deterministic_payload"]
        comps = {c["lex_min_member_id"]: c for c in payload["components"]}

        mixed = comps["SYN_E010"]
        self.assertEqual(mixed["representative_entry_id"], "SYN_E010")
        # Representative SYN_E010 alone had (True, False), NOT (True, True)!
        # Component-wide OR across ALL 3 members MUST yield (True, True):
        self.assertEqual(mixed["axes_component_or"]["h80_vs_unscreened_short_rna_pair"], [True, True])
        self.assertEqual(
            mixed["axes_component_or"]["h80_vs_candidate_screening_gap_pair"], [True, True]
        )
        self.assertTrue(mixed["axes_component_or"]["known_h80_shared"]["or_value"])
        self.assertTrue(
            mixed["axes_component_or"]["candidate_screening_coverage"]["has_unscreened_short_rna"]
        )
        self.assertTrue(
            mixed["axes_component_or"]["candidate_screening_coverage"]["has_screened_no_hit"]
        )
        self.assertEqual(mixed["strict_rna_unseen"]["status"], "EXCLUDED")
        self.assertIn("KNOWN_H80_SHARED", mixed["strict_rna_unseen"]["exclusion_reasons"])
        self.assertIn(
            "CANDIDATE_UNSCREENED_SHORT_RNA", mixed["strict_rna_unseen"]["uncertainty_flags"]
        )

        # Verify entry-level counts vs component-OR counts are strictly separated and differ!
        entry_2x2 = payload["summary"]["risk_axis_counts_entry_level"]["overall"][
            "h80_vs_unscreened_short_rna_2x2"
        ]
        comp_2x2 = payload["summary"]["risk_axis_counts_component_or"]["by_component"][
            "h80_vs_unscreened_short_rna_2x2"
        ]
        inherited_2x2 = payload["summary"]["risk_axis_counts_component_or"][
            "by_member_inherited_component_or"
        ]["h80_vs_unscreened_short_rna_2x2"]

        self.assertEqual(entry_2x2["(False, False)"], 2)  # SYN_E012 and SYN_E013
        self.assertEqual(entry_2x2["(True, True)"], 0)
        self.assertEqual(comp_2x2["(False, False)"], 1)  # only COMP(SYN_E013)
        self.assertEqual(comp_2x2["(True, True)"], 1)  # COMP(SYN_E010, SYN_E011, SYN_E012)
        self.assertEqual(inherited_2x2["(False, False)"], 1)  # only SYN_E013
        self.assertEqual(inherited_2x2["(True, True)"], 3)  # all 3 members of mixed comp
        self.assertNotEqual(entry_2x2["(False, False)"], comp_2x2["(False, False)"])
        self.assertNotEqual(entry_2x2["(False, False)"], inherited_2x2["(False, False)"])

    # -------------------------------------------------------------------------
    # TEST 3: H80 PARTIAL reference coverage -> strict-RNA-unseen is UNDECIDABLE
    # -------------------------------------------------------------------------
    def test_03_h80_partial_reference_coverage_makes_strict_rna_unseen_undecidable(self) -> None:
        # Card #8 V1.9 exact scenario: H80 Rfam coverage PARTIAL (18/80 assessed, 62/80 missing)
        cfg_partial = reg.RegistryConfig(
            global_reference_coverage=reg.ReferenceSideCoverage.PARTIAL,
            h80_assessed_count=18,
            h80_total_count=80,
        )
        records = [
            # Candidate passes screening with NO hit, PROVEN_DISJOINT, known_h80_shared=False,
            # but H80 reference coverage is PARTIAL (18/80 assessed, 62/80 missing) -> UNDECIDABLE!
            _rec(
                "SYN_E020",
                "2026-03-15",
                known_h80_shared=False,
                cand=reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
                ref=reg.ReferenceSideCoverage.PARTIAL,
                prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT,
            ),
            # Even if entry itself claimed COMPLETE, global PARTIAL (18/80) enforces UNDECIDABLE!
            _rec(
                "SYN_E021",
                "2026-03-16",
                known_h80_shared=False,
                cand=reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
                ref=reg.ReferenceSideCoverage.COMPLETE,
                prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT,
            ),
            # Confirmed H80 shared hit under PARTIAL coverage is still EXCLUDED (affirmative hit)
            _rec(
                "SYN_E022",
                "2026-03-17",
                known_h80_shared=True,
                cand=reg.CandidateScreeningCoverage.SCREENED_HIT,
                ref=reg.ReferenceSideCoverage.PARTIAL,
                prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT,
            ),
        ]
        out = reg.build_dualtrack_registry(records=records, config=cfg_partial)
        payload = out["deterministic_payload"]
        comps = {c["lex_min_member_id"]: c for c in payload["components"]}

        self.assertEqual(payload["config"]["h80_reference_audit"]["assessed_count"], 18)
        self.assertEqual(payload["config"]["h80_reference_audit"]["missing_count"], 62)
        self.assertEqual(payload["config"]["h80_reference_audit"]["total_count"], 80)

        for anchor in ("SYN_E020", "SYN_E021"):
            self.assertEqual(comps[anchor]["partition"], "A_TEST")
            self.assertEqual(comps[anchor]["strict_rna_unseen"]["status"], "UNDECIDABLE")
            self.assertFalse(comps[anchor]["strict_rna_unseen"]["absence_claimed"])
            self.assertFalse(comps[anchor]["strict_rna_unseen"]["rfam_overlap_absence_proven"])
            self.assertIn(
                "REFERENCE_COVERAGE_PARTIAL",
                comps[anchor]["strict_rna_unseen"]["uncertainty_flags"],
            )

        self.assertEqual(comps["SYN_E022"]["strict_rna_unseen"]["status"], "EXCLUDED")

        a_subset = payload["summary"]["strict_rna_unseen_subsets"]["A_TEST"]
        self.assertEqual(a_subset["eligible_component_count"], 0)
        self.assertEqual(a_subset["undecidable_component_count"], 2)
        self.assertEqual(a_subset["excluded_component_count"], 1)
        self.assertEqual(a_subset["subset_claim_status"], "UNDECIDABLE_NO_ELIGIBLE_CLAIMED")
        self.assertFalse(a_subset["all_components_decidable"])
        self.assertFalse(a_subset["absence_claimed"])
        self.assertFalse(a_subset["absence_claimed_for_undecidable"])

        # Now verify COMPLETE coverage + SCREENED_NO_HIT + PROVEN_DISJOINT -> ELIGIBLE,
        # while mixed COMPLETE+PARTIAL or UNSCREENED_SHORT_RNA / UNASSIGNABLE -> UNDECIDABLE
        records_complete = [
            _rec(
                "SYN_E023",
                "2026-04-01",
                cand=reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
                ref=reg.ReferenceSideCoverage.COMPLETE,
            ),
            _rec(
                "SYN_E024",
                "2026-04-02",
                cand=reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
                ref=reg.ReferenceSideCoverage.COMPLETE,
                rna_cluster_ids=("RNA_REF_MIX",),
            ),
            _rec(
                "SYN_E025",
                "2026-04-03",
                cand=reg.CandidateScreeningCoverage.SCREENED_NO_HIT,
                ref=reg.ReferenceSideCoverage.PARTIAL,
                rna_cluster_ids=("RNA_REF_MIX",),
            ),
            _rec(
                "SYN_E026",
                "2026-04-04",
                cand=reg.CandidateScreeningCoverage.UNSCREENED_SHORT_RNA,
                ref=reg.ReferenceSideCoverage.COMPLETE,
            ),
            _rec(
                "SYN_E027",
                "2026-04-05",
                cand=reg.CandidateScreeningCoverage.UNASSIGNABLE,
                ref=reg.ReferenceSideCoverage.COMPLETE,
            ),
        ]
        out_c = reg.build_dualtrack_registry(records=records_complete)
        cc = {c["lex_min_member_id"]: c for c in out_c["deterministic_payload"]["components"]}
        self.assertEqual(cc["SYN_E023"]["strict_rna_unseen"]["status"], "ELIGIBLE")
        self.assertTrue(cc["SYN_E023"]["strict_rna_unseen"]["rfam_overlap_absence_proven"])
        self.assertEqual(cc["SYN_E024"]["strict_rna_unseen"]["status"], "UNDECIDABLE")
        self.assertEqual(cc["SYN_E026"]["strict_rna_unseen"]["status"], "UNDECIDABLE")
        self.assertEqual(cc["SYN_E027"]["strict_rna_unseen"]["status"], "UNDECIDABLE")

        # Inconsistent config claiming COMPLETE while 18/80 assessed must fail closed!
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                records=[records_complete[0]],
                config=reg.RegistryConfig(
                    global_reference_coverage=reg.ReferenceSideCoverage.COMPLETE,
                    h80_assessed_count=18,
                    h80_total_count=80,
                ),
            )

    # -------------------------------------------------------------------------
    # TEST 4: UNKNOWN_UNPROVEN protected isolation proof -> mandatory QUARANTINED
    # -------------------------------------------------------------------------
    def test_04_unknown_unproven_protected_audit_forces_mandatory_quarantine(self) -> None:
        records = [
            # Standalone UNKNOWN_UNPROVEN in A_TEST window
            _rec(
                "SYN_E030",
                "2026-05-01",
                prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
            ),
            # Standalone UNKNOWN_UNPROVEN in B_TEST window
            _rec(
                "SYN_E031",
                "2023-05-01",
                prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
            ),
            # Standalone UNKNOWN_UNPROVEN in PRE_CUTOFF window
            _rec(
                "SYN_E032",
                "2020-05-01",
                prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
            ),
            # Mixed A_TEST component: 2 PROVEN_DISJOINT + 1 UNKNOWN_UNPROVEN -> ALL 3 QUARANTINED
            _rec(
                "SYN_E033",
                "2026-06-01",
                prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT,
                protein_cluster_ids=("PROT_U1",),
            ),
            _rec(
                "SYN_E034",
                "2026-06-02",
                prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT,
                protein_cluster_ids=("PROT_U1",),
            ),
            _rec(
                "SYN_E035",
                "2026-06-03",
                prot=reg.ProtectedAuditStatus.UNKNOWN_UNPROVEN,
                protein_cluster_ids=("PROT_U1",),
            ),
            # Protected bridge edge between two PROVEN_DISJOINT entries -> BOTH QUARANTINED
            _rec("SYN_E036", "2026-06-04", prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT),
            _rec("SYN_E037", "2026-06-05", prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT),
            # Single entry carrying protected_bridge_ids -> QUARANTINED
            _rec(
                "SYN_E038",
                "2024-06-06",
                prot=reg.ProtectedAuditStatus.PROVEN_DISJOINT,
                protected_bridge_ids=("PB_SEALED_PROXY",),
            ),
        ]
        edges = [
            reg.ConflictEdge("SYN_E036", "SYN_E037", reg.ConflictEdgeType.PROTECTED_BRIDGE),
        ]
        out = reg.build_dualtrack_registry(records=records, edges=edges)
        payload = out["deterministic_payload"]
        parts = payload["summary"]["partitions"]

        self.assertEqual(parts["A_DEV"]["entry_count"], 0)
        self.assertEqual(parts["B_DEV"]["entry_count"], 0)
        self.assertEqual(parts["B_TEST"]["entry_count"], 0)
        self.assertEqual(parts["A_TEST"]["entry_count"], 0)
        self.assertEqual(parts["QUARANTINED"]["entry_count"], len(records))

        comps = {c["lex_min_member_id"]: c for c in payload["components"]}
        for anchor in ("SYN_E030", "SYN_E031", "SYN_E032", "SYN_E033"):
            self.assertEqual(comps[anchor]["partition"], "QUARANTINED")
            self.assertIn("PROTECTED_UNKNOWN_UNPROVEN", comps[anchor]["quarantine_reasons"])
            self.assertIsNone(comps[anchor]["representative_entry_id"])
            self.assertEqual(comps[anchor]["strict_rna_unseen"]["status"], "UNDECIDABLE")
        self.assertEqual(comps["SYN_E033"]["member_ids"], ["SYN_E033", "SYN_E034", "SYN_E035"])
        self.assertIn("PROTECTED_BRIDGE_DETECTED", comps["SYN_E036"]["quarantine_reasons"])
        self.assertIn("PROTECTED_BRIDGE_DETECTED", comps["SYN_E038"]["quarantine_reasons"])

    # -------------------------------------------------------------------------
    # TEST 5: Disjointness & whole-component integrity across all 5 partitions
    # -------------------------------------------------------------------------
    def test_05_disjointness_and_whole_component_integrity_across_all_partitions(self) -> None:
        records, edges, config = _build_rich_synthetic_fixture()
        out = reg.build_dualtrack_registry(records=records, edges=edges, config=config)
        payload = out["deterministic_payload"]
        parts = payload["summary"]["partitions"]

        all_partition_names = ["A_DEV", "B_DEV", "B_TEST", "A_TEST", "QUARANTINED"]
        # Confirm every single partition is non-empty in this fixture
        for pname in all_partition_names:
            self.assertGreater(
                parts[pname]["component_count"],
                0,
                f"Expected non-empty fixture partition {pname}",
            )

        # Exact 50/50 split of the 4 clean PRE_CUTOFF components -> 2 A_DEV, 2 B_DEV
        self.assertEqual(parts["A_DEV"]["component_count"], 2)
        self.assertEqual(parts["B_DEV"]["component_count"], 2)

        # Pairwise disjointness across all 5 partitions (entries and components)
        entry_sets = {p: set(parts[p]["entry_ids"]) for p in all_partition_names}
        comp_sets = {p: set(parts[p]["component_ids"]) for p in all_partition_names}
        for i, p1 in enumerate(all_partition_names):
            for p2 in all_partition_names[i + 1 :]:
                self.assertEqual(entry_sets[p1] & entry_sets[p2], set())
                self.assertEqual(comp_sets[p1] & comp_sets[p2], set())

        # Exact cover of all input entries
        expected_ids = {r.entry_id for r in records}
        self.assertEqual(set().union(*entry_sets.values()), expected_ids)

        # Zero split components: every member of every component maps to the exact same partition
        entry_to_part = {e["entry_id"]: e["partition"] for e in payload["entries"]}
        for comp in payload["components"]:
            member_parts = {entry_to_part[m] for m in comp["member_ids"]}
            self.assertEqual(member_parts, {comp["partition"]})

        # Zero cross-partition explicit edges
        for edge in edges:
            self.assertEqual(entry_to_part[edge.source_id], entry_to_part[edge.target_id])

    # -------------------------------------------------------------------------
    # TEST 6: Deterministic lex-min representative invariance to shuffling & metadata permutation
    # -------------------------------------------------------------------------
    def test_06_representative_and_payload_invariance_to_shuffling_and_metadata(self) -> None:
        base_records, base_edges, config = _build_rich_synthetic_fixture()
        base_out = reg.build_dualtrack_registry(base_records, base_edges, config)
        base_sha = base_out["deterministic_payload_sha256"]
        base_payload = base_out["deterministic_payload"]
        base_reps = {
            c["component_uid"]: c["representative_entry_id"]
            for c in base_payload["components"]
        }

        # 10 distinct random permutations of records, edges, edge directions, cluster lists, metadata keys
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
                    dataclasses_replace(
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

            perm_out = reg.build_dualtrack_registry(perm_records, perm_edges, config)
            self.assertEqual(perm_out["deterministic_payload_sha256"], base_sha)
            self.assertEqual(perm_out["deterministic_payload"], base_payload)

        # Mutating non-identity attributes (token_count, in-window release_date, extra_metadata)
        # MUST NOT alter lex-min representative or A_DEV/B_DEV component assignment!
        mutated_records = []
        for rec in base_records:
            if rec.entry_id == "SYN_PRE_001":
                # Make lex-min member have MUCH larger token count & later in-window date
                mutated_records.append(
                    dataclasses_replace(
                        rec,
                        release_date="2021-09-29",
                        token_count=999,
                        extra_metadata={"difficulty_proxy": 99.9},
                    )
                )
            elif rec.entry_id == "SYN_PRE_002":
                mutated_records.append(
                    dataclasses_replace(
                        rec,
                        release_date="2015-01-01",
                        token_count=50,
                        extra_metadata={"difficulty_proxy": 0.1},
                    )
                )
            else:
                mutated_records.append(rec)

        mut_out = reg.build_dualtrack_registry(mutated_records, base_edges, config)
        mut_reps = {
            c["component_uid"]: c["representative_entry_id"]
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
    # TEST 7: Fail-closed invalid dates, duplicate IDs, unknown enums, & 0 ast.Assert check
    # -------------------------------------------------------------------------
    def test_07_fail_closed_validation_and_zero_ast_assert_audit(self) -> None:
        # 7a. Invalid dates (default FAIL_CLOSED policy)
        bad_dates: list[Any] = [
            "2021-02-29",  # non-leap year
            "2021-04-31",  # impossible day
            "2021/09/30",  # wrong separator
            "20210930",  # missing hyphens
            "2021-9-1",  # non-padded
            "2021-09-30T00:00:00",  # timestamp
            " 2021-09-30",  # leading space
            "2021-09-30 ",  # trailing space
            "",
            None,
            20210930,
        ]
        for bad_date in bad_dates:
            with self.subTest(bad_date=bad_date):
                with self.assertRaises(ValueError):
                    reg.build_dualtrack_registry([_rec("SYN_BAD_DATE", bad_date)])

        # 7b. Duplicate entry_id
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_DUP_001", "2026-01-01"), _rec("SYN_DUP_001", "2026-01-02")]
            )

        # 7c. Invalid entry_id
        for bad_id in ("", " SYN_A", "SYN_A ", "SYN\nA"):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(ValueError):
                    reg.build_dualtrack_registry([_rec(bad_id, "2026-01-01")])

        # 7d. Unknown enum values (via dict ingestion and direct object construction)
        base_dict = _rec("SYN_ENUM_001", "2026-01-01").to_dict()
        for field_name in (
            "candidate_screening_coverage",
            "reference_side_coverage",
            "protected_and_cross_track_audit",
        ):
            bad_dict = dict(base_dict)
            bad_dict[field_name] = "BOGUS_ENUM_VALUE"
            with self.subTest(enum_field=field_name):
                with self.assertRaises(ValueError):
                    reg.build_dualtrack_registry_from_dict({"records": [bad_dict]})

        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry_from_dict(
                {
                    "records": [
                        _rec("SYN_E1", "2026-01-01").to_dict(),
                        _rec("SYN_E2", "2026-01-02").to_dict(),
                    ],
                    "edges": [
                        {
                            "source_id": "SYN_E1",
                            "target_id": "SYN_E2",
                            "edge_type": "NOT_A_BRIDGE_TYPE",
                        }
                    ],
                }
            )

        with self.assertRaises(ValueError):
            reg.RegistryConfig.from_dict({"date_policy": "IGNORE_DATES"})

        # 7e. Type-strict checks: non-bool known_h80_shared, invalid token_count, empty cluster ID,
        #     dangling edge, self-loop edge, non-contiguous date config
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry([_rec("SYN_T1", "2026-01-01", known_h80_shared=1)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry([_rec("SYN_T2", "2026-01-01", token_count=0)])
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry([_rec("SYN_T3", "2026-01-01", token_count=True)])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T4", "2026-01-01", rna_cluster_ids=("",))]
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T5", "2026-01-01")],
                edges=[
                    reg.ConflictEdge("SYN_T5", "SYN_MISSING", reg.ConflictEdgeType.RNA_HOMOLOGY)
                ],
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T6", "2026-01-01")],
                edges=[
                    reg.ConflictEdge("SYN_T6", "SYN_T6", reg.ConflictEdgeType.PROTEIN_HOMOLOGY)
                ],
            )
        with self.assertRaises(ValueError):
            reg.build_dualtrack_registry(
                [_rec("SYN_T7", "2026-01-01")],
                config=reg.RegistryConfig(
                    pre_cutoff_max_date="2021-09-30",
                    b_test_start_date="2021-10-05",  # gap!
                ),
            )

        # 7f. Static AST audit: ZERO ast.Assert statements in dualtrack_registry_v1.py
        module_path = REGISTRY_DIR / "dualtrack_registry_v1.py"
        source = module_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(module_path))
        assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(
            len(assert_nodes),
            0,
            f"Found forbidden ast.Assert nodes in dualtrack_registry_v1.py at lines "
            f"{[n.lineno for n in assert_nodes]}",
        )

        # 7g. Synthetic-ID hygiene check: all fixture IDs strictly match ^SYN_
        fixture_records, _, _ = _build_rich_synthetic_fixture()
        for r in fixture_records:
            self.assertIsNotNone(re.fullmatch(r"SYN_[A-Z0-9_]+", r.entry_id))

    # -------------------------------------------------------------------------
    # TEST 8: 2x cold-start subprocess execution verifying bit-exact payload SHA-256
    # -------------------------------------------------------------------------
    def test_08_two_cold_start_subprocesses_bit_exact_deterministic_payload_sha256(self) -> None:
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
            },
        }
        module_path = REGISTRY_DIR / "dualtrack_registry_v1.py"

        with tempfile.TemporaryDirectory(
            dir=str(REGISTRY_DIR), prefix=".tmp_coldstart_"
        ) as tmpdir:
            in_path = Path(tmpdir) / "synthetic_input.json"
            out_path_1 = Path(tmpdir) / "run1_output.json"
            out_path_2 = Path(tmpdir) / "run2_output.json"
            in_path.write_text(json.dumps(input_doc, indent=2), encoding="utf-8")

            env1 = dict(os.environ, PYTHONHASHSEED="101")
            env2 = dict(os.environ, PYTHONHASHSEED="987654")

            proc1 = subprocess.run(
                [sys.executable, str(module_path), "--input", str(in_path), "--output", str(out_path_1)],
                capture_output=True,
                text=True,
                env=env1,
                check=False,
            )
            proc2 = subprocess.run(
                [sys.executable, str(module_path), "--input", str(in_path), "--output", str(out_path_2)],
                capture_output=True,
                text=True,
                env=env2,
                check=False,
            )

            self.assertEqual(proc1.returncode, 0, msg=f"Run 1 stderr: {proc1.stderr}")
            self.assertEqual(proc2.returncode, 0, msg=f"Run 2 stderr: {proc2.stderr}")

            res1 = json.loads(out_path_1.read_text(encoding="utf-8"))
            res2 = json.loads(out_path_2.read_text(encoding="utf-8"))

            self.assertEqual(
                set(res1.keys()),
                {"deterministic_payload", "deterministic_payload_sha256", "operational_metadata"},
            )
            self.assertEqual(
                set(res2.keys()),
                {"deterministic_payload", "deterministic_payload_sha256", "operational_metadata"},
            )

            # Bit-exact canonical deterministic_payload bytes & SHA-256 across cold starts
            bytes1 = reg.canonical_json_bytes(res1["deterministic_payload"])
            bytes2 = reg.canonical_json_bytes(res2["deterministic_payload"])
            self.assertEqual(bytes1, bytes2)

            sha1 = res1["deterministic_payload_sha256"]
            sha2 = res2["deterministic_payload_sha256"]
            self.assertEqual(sha1, sha2)
            self.assertEqual(sha1, proc1.stdout.strip())
            self.assertEqual(sha2, proc2.stdout.strip())
            self.assertEqual(sha1, reg.canonical_json_sha256(res1["deterministic_payload"]))
            self.assertEqual(len(sha1), 64)

            # Strict separation of operational_metadata
            op1 = res1["operational_metadata"]
            op2 = res2["operational_metadata"]
            self.assertNotEqual(op1["pid"], op2["pid"])
            for runtime_key in ("generated_at_utc", "pid", "hostname", "elapsed_ms"):
                self.assertIn(runtime_key, op1)
                self.assertNotIn(runtime_key, res1["deterministic_payload"])


def dataclasses_replace(record: reg.RegistryRecord, **updates: Any) -> reg.RegistryRecord:
    """Immutable field replacement helper for RegistryRecord in tests."""
    import dataclasses

    return dataclasses.replace(record, **updates)


def _run_suite() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestPhase7DualTrackRegistryGate0)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        records, edges, config = _build_rich_synthetic_fixture()
        canonical_out = reg.build_dualtrack_registry(records, edges, config)
        sys.stdout.write(
            f"\nGATE0_CANONICAL_FIXTURE_DETERMINISTIC_PAYLOAD_SHA256="
            f"{canonical_out['deterministic_payload_sha256']}\n"
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(_run_suite())
