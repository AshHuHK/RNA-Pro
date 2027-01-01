"""Phase 7 Dual-Track Whole-Component Family Registry Partitioner (V3).

Pure-CPU, zero-network, zero-GPU, zero-coordinate metadata partitioner covering:
  - Track A (Card #9): A_DEV (<= 2021-09-30), A_TEST ([2025-07-01, 2027-01-01])
  - Track B1:          B_DEV (<= 2021-09-30), B_TEST ([2021-10-01, 2025-06-30])
  - Shared unmodified checkpoint: Raw protenix-v2.pt (cutoff 2021-09-30, 8f931f97...)

Normative V3 closures (preserving ALL V1/V2 & Codex #1 s457.2 48/72-cell D1 behavior,
and closing Codex #2 s287 #1 and Codex #1 s457.1):
  1. Explicit H80 Protein (80/80 COMPLETE) vs. H80 RNA-Rfam (18/80 PARTIAL) separation
     in schema metadata while preserving full backward compatibility with conservative
     (global_reference_coverage, h80_assessed_count / h80_total_count, member) D1 merge.
     H80 protein coverage NEVER substitutes for or upgrades H80 RNA-Rfam coverage.
     H80, Card #5, and Card #6 are HARD exclusion boundaries for BOTH B_DEV AND B_TEST
     (0 transfer to Track A, 0 shift of A_DEV). Explicitly reports Track B pre-test
     admissibility and conditional deductive STOP_AT_ADAPTER consequence when H80 RNA-Rfam
     remains PARTIAL (18/80 -> 0 admissible B_DEV and 0 admissible B_TEST components),
     plus Card #9 A111 disclosure-axis caveat audit for A_TEST.
  2. Distinct mathematical subscripts and JSON keys separating all-enrolled partition
     weights (G_dev_enrolled / G_test_enrolled, n_enrolled, W_enrolled_fam, W_enrolled_tgt)
     from downstream Track B1 active-fit training weights (G_fit_active, n_fit_active(f),
     W_fit_fam, W_fit_tgt), preserving each denominator and the G == 0 zero-family exception.
  3. Restored V1 explicit three-count dictionary names and embedded denominators:
     - risk_axis_counts_entry_level (denominator = N_entries)
     - risk_axis_counts_component_or.by_component (denominator = N_components)
     - risk_axis_counts_component_or.by_member_inherited_component_or (denominator = N_entries)
  4. Honest operational_metadata sys.flags & PYTHONHASHSEED reporting (explicitly flagging
     python_hash_seed_ignored_due_to_isolated_mode=True under -I, never silently claiming
     PYTHONHASHSEED took effect under isolated mode), zero ast.Assert, zero banned imports,
     and os.uname().nodename.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import enum
import fractions
import hashlib
import json
import os
import platform
import re
import sys
import time
from typing import Any, Mapping, Sequence, TypeVar

SCHEMA_VERSION = "PHASE7_DUALTRACK_REGISTRY_V3"
ENROLLMENT_RULE = "ANY_MEMBER_LE_CAP_LEX_MIN"
DEFAULT_CHECKPOINT_NAME = "Raw protenix-v2.pt"
DEFAULT_CHECKPOINT_SHA256_PREFIX = "8f931f97"
DEFAULT_PRE_CUTOFF_MAX_DATE = "2021-09-30"
DEFAULT_B_TEST_START_DATE = "2021-10-01"
DEFAULT_B_TEST_END_DATE = "2025-06-30"
DEFAULT_A_TEST_START_DATE = "2025-07-01"
DEFAULT_A_TEST_END_DATE = "2027-01-01"
DEFAULT_TOKEN_CAP = 1024
DEFAULT_DEV_SPLIT_SALT = "PHASE7_DUALTRACK_REGISTRY_V3_DEV_SPLIT_SALT_8f931f97"
DEFAULT_A_DEV_RATIO_NUMERATOR = 1
DEFAULT_A_DEV_RATIO_DENOMINATOR = 2
TRACK_B_MIN_DEV_ENROLLED_FAMILIES = 2
TRACK_B_MIN_TEST_ENROLLED_FAMILIES = 6
TRACK_B_LOW_POWER_MAX_TEST_FAMILIES = 9

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

_FORBIDDEN_DETERMINISTIC_KEYS = frozenset(
    {
        "generated_at_utc",
        "timestamp",
        "pid",
        "hostname",
        "elapsed_ms",
        "cwd",
        "argv",
        "operational_metadata",
        "sys_flags",
        "python_hash_seed_env",
        "python_hash_seed_env_effective",
        "python_hash_seed_ignored_due_to_isolated_mode",
        "hash_probe_str_hash",
    }
)


class CandidateScreeningFlag(str, enum.Enum):
    """Axis (b): Orthogonal candidate RNA screening flags (multi-chain compatible)."""

    GENERAL_SCREENED_HIT = "GENERAL_SCREENED_HIT"
    SCREENED_NO_HIT = "SCREENED_NO_HIT"
    UNASSIGNABLE = "UNASSIGNABLE"
    UNSCREENED_SHORT_RNA = "UNSCREENED_SHORT_RNA"


class ReferenceSideCoverage(str, enum.Enum):
    """Axis (c): Reference-side coverage completeness (H80 RNA-Rfam and H80 Protein)."""

    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"


class ProtectedAuditStatus(str, enum.Enum):
    """Axis (d): Protected/sealed benchmark & cross-track isolation proof."""

    PROVEN_DISJOINT = "PROVEN_DISJOINT"
    CONFLICT = "CONFLICT"
    UNKNOWN_UNPROVEN = "UNKNOWN_UNPROVEN"


class AuditObservationStatus(str, enum.Enum):
    """Disambiguates audited clean results from unaudited or missing-edge states."""

    AUDITED_NO_CONFLICT = "AUDITED_NO_CONFLICT"
    AUDITED_CONFLICT = "AUDITED_CONFLICT"
    UNAUDITED = "UNAUDITED"
    MISSING_EDGE = "MISSING_EDGE"


class GraphEdgeAuditStatus(str, enum.Enum):
    """Graph-level audit completeness for the explicit conflict-edge table."""

    AUDITED_COMPLETE = "AUDITED_COMPLETE"
    UNAUDITED = "UNAUDITED"
    MISSING_EDGE = "MISSING_EDGE"


class ConflictEdgeType(str, enum.Enum):
    """Typed undirected conflict graph bridge channels."""

    PROTEIN_HOMOLOGY = "PROTEIN_HOMOLOGY"
    RNA_HOMOLOGY = "RNA_HOMOLOGY"
    COMPLEX_BRIDGE = "COMPLEX_BRIDGE"
    SOURCE_BRIDGE = "SOURCE_BRIDGE"
    PROTECTED_BRIDGE = "PROTECTED_BRIDGE"


class TimeWindow(str, enum.Enum):
    """Locked dual-track temporal windows."""

    PRE_CUTOFF = "PRE_CUTOFF"
    B_TEST_WINDOW = "B_TEST_WINDOW"
    A_TEST_WINDOW = "A_TEST_WINDOW"
    POST_A_TEST_WINDOW = "POST_A_TEST_WINDOW"
    INVALID_OR_MISSING_DATE = "INVALID_OR_MISSING_DATE"


class PartitionName(str, enum.Enum):
    """Mutually exclusive whole-component output partitions."""

    A_DEV = "A_DEV"
    B_DEV = "B_DEV"
    B_TEST = "B_TEST"
    A_TEST = "A_TEST"
    QUARANTINED = "QUARANTINED"


class StrictRnaUnseenStatus(str, enum.Enum):
    """Three-valued epistemic status for strict-RNA-unseen subset eligibility."""

    ELIGIBLE = "ELIGIBLE"
    EXCLUDED = "EXCLUDED"
    UNDECIDABLE = "UNDECIDABLE"


class QuarantineStage(str, enum.Enum):
    """Identifies whether a component was quarantined at Stage 1 or Stage 3."""

    NONE = "NONE"
    STAGE1_UNIVERSAL_HARD_BOUNDARY = "STAGE1_UNIVERSAL_HARD_BOUNDARY"
    STAGE3_TRACK_HARD_BOUNDARY = "STAGE3_TRACK_HARD_BOUNDARY"


class QuarantineReason(str, enum.Enum):
    """Deterministic component-wide quarantine trigger codes."""

    # Stage 1: Universal Hard Boundaries
    GRAPH_EDGE_AUDIT_UNAUDITED = "GRAPH_EDGE_AUDIT_UNAUDITED"
    GRAPH_EDGE_AUDIT_MISSING_EDGE = "GRAPH_EDGE_AUDIT_MISSING_EDGE"
    INVALID_OR_MISSING_RELEASE_DATE = "INVALID_OR_MISSING_RELEASE_DATE"
    UNKNOWN_OR_MISSING_TOKEN_COUNT = "UNKNOWN_OR_MISSING_TOKEN_COUNT"
    OUTSIDE_LOCKED_TIME_WINDOWS = "OUTSIDE_LOCKED_TIME_WINDOWS"
    CROSS_TIME_WINDOW_BRIDGE = "CROSS_TIME_WINDOW_BRIDGE"
    PROTECTED_CONFLICT = "PROTECTED_CONFLICT"
    PROTECTED_BRIDGE_DETECTED = "PROTECTED_BRIDGE_DETECTED"
    PROTECTED_UNKNOWN_UNPROVEN = "PROTECTED_UNKNOWN_UNPROVEN"
    PROTECTED_AUDIT_UNAUDITED = "PROTECTED_AUDIT_UNAUDITED"
    PROTECTED_AUDIT_MISSING_EDGE = "PROTECTED_AUDIT_MISSING_EDGE"
    # Stage 3: Per-Partition Track Hard Boundaries
    TRACK_B_KNOWN_H80_SHARED = "TRACK_B_KNOWN_H80_SHARED"
    TRACK_B_H80_REFERENCE_COVERAGE_INCOMPLETE = "TRACK_B_H80_REFERENCE_COVERAGE_INCOMPLETE"
    TRACK_B_H80_PROTEIN_REFERENCE_COVERAGE_INCOMPLETE = (
        "TRACK_B_H80_PROTEIN_REFERENCE_COVERAGE_INCOMPLETE"
    )
    TRACK_B_CARD5_CARD6_CONFLICT = "TRACK_B_CARD5_CARD6_CONFLICT"
    TRACK_B_CARD5_CARD6_AUDIT_UNAUDITED = "TRACK_B_CARD5_CARD6_AUDIT_UNAUDITED"
    TRACK_B_CARD5_CARD6_AUDIT_MISSING_EDGE = "TRACK_B_CARD5_CARD6_AUDIT_MISSING_EDGE"
    A_TEST_STRICT_RNA_UNSEEN_EXCLUDED = "A_TEST_STRICT_RNA_UNSEEN_EXCLUDED"
    A_TEST_STRICT_RNA_UNSEEN_UNDECIDABLE = "A_TEST_STRICT_RNA_UNSEEN_UNDECIDABLE"


class DatePolicy(str, enum.Enum):
    """Handling policy for missing or malformed release dates."""

    FAIL_CLOSED = "FAIL_CLOSED"
    QUARANTINE_COMPONENT = "QUARANTINE_COMPONENT"


class TokenCountPolicy(str, enum.Enum):
    """Handling policy for unknown/missing (None) token counts."""

    FAIL_CLOSED = "FAIL_CLOSED"
    QUARANTINE_COMPONENT = "QUARANTINE_COMPONENT"


_E = TypeVar("_E", bound=enum.Enum)


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to canonical UTF-8 JSON bytes (fail-closed on NaN/Inf)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    """Compute lowercase hex SHA-256 of canonical JSON representation."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def parse_strict_iso_date(value: Any, field_name: str = "release_date") -> datetime.date:
    """Validate and parse an exact YYYY-MM-DD ISO-8601 calendar date string."""
    if not isinstance(value, str):
        raise ValueError(
            f"{field_name} must be a strict ISO YYYY-MM-DD string, got {type(value).__name__}"
        )
    if _ISO_DATE_RE.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must match strict YYYY-MM-DD format, got {value!r}"
        )
    try:
        parsed = datetime.date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} is not a valid calendar date: {value!r}"
        ) from exc
    if parsed.isoformat() != value:
        raise ValueError(
            f"{field_name} did not round-trip canonically: {value!r}"
        )
    return parsed


def _validate_nonempty_clean_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be a non-empty string without leading/trailing whitespace, got {value!r}"
        )
    if _CONTROL_CHAR_RE.search(value) is not None:
        raise ValueError(
            f"{field_name} must not contain control characters, got {value!r}"
        )
    return value


def _validate_sha256_hex(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256_HEX_RE.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must be a 64-char lowercase hex SHA-256 digest, got {value!r}"
        )
    return value


def _validate_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be bool, got {type(value).__name__}")
    return value


def _validate_int(
    value: Any,
    field_name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be int (not bool), got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{field_name} must be <= {max_value}, got {value}")
    return value


def _validate_enum(value: Any, enum_cls: type[_E], field_name: str) -> _E:
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls(value)
        except ValueError as exc:
            allowed = [member.value for member in enum_cls]
            raise ValueError(
                f"Invalid {field_name}={value!r}; allowed values: {allowed}"
            ) from exc
    raise ValueError(
        f"{field_name} must be {enum_cls.__name__} or valid str, got {type(value).__name__}"
    )


def _validate_id_sequence(values: Any, field_name: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(
            f"{field_name} must be a sequence of non-empty strings, got {type(values).__name__}"
        )
    cleaned: set[str] = set()
    for idx, item in enumerate(values):
        cleaned.add(_validate_nonempty_clean_str(item, f"{field_name}[{idx}]"))
    return tuple(sorted(cleaned))


def _validate_json_safe_metadata(value: Any, field_name: str) -> Any:
    """Validate optional descriptive metadata is strictly JSON-serializable without NaN/Inf."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"{field_name} contains non-finite float")
        return value
    if isinstance(value, (list, tuple)):
        return [
            _validate_json_safe_metadata(item, f"{field_name}[{idx}]")
            for idx, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for k, v in sorted(value.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str):
                raise ValueError(
                    f"{field_name} mapping keys must be str, got {type(k).__name__}"
                )
            normalized[k] = _validate_json_safe_metadata(v, f"{field_name}.{k}")
        return normalized
    raise ValueError(
        f"{field_name} contains unsupported metadata type {type(value).__name__}"
    )


def derive_count_reference_coverage(
    assessed_count: int | None,
    total_count: int | None,
    *,
    assessed_field: str = "config.h80_assessed_count",
    total_field: str = "config.h80_total_count",
) -> ReferenceSideCoverage:
    """Derive conservative reference coverage strictly from (assessed, total) counts.

    Rules (D1 - Codex #1 s455.2 / s457.2 / Codex #2 s285 #1):
      - Only one of assessed/total provided -> fail closed (ValueError).
      - total <= 0, assessed < 0, assessed > total, or non-int/bool -> ValueError.
      - Both None -> UNKNOWN (never defaults to COMPLETE).
      - assessed == 0 (e.g. 0/80) -> UNKNOWN (strictly worse than COMPLETE).
      - 0 < assessed < total (e.g. 1/80, 18/80, 79/80) -> PARTIAL.
      - assessed == total > 0 (e.g. 80/80) -> COMPLETE (never overrides PARTIAL/UNKNOWN).
    """
    has_assessed = assessed_count is not None
    has_total = total_count is not None
    if has_assessed != has_total:
        raise ValueError(
            f"{assessed_field} and {total_field} must either both be set or both be None"
        )
    if not has_assessed and not has_total:
        return ReferenceSideCoverage.UNKNOWN
    total = _validate_int(total_count, total_field, min_value=1)
    assessed = _validate_int(
        assessed_count,
        assessed_field,
        min_value=0,
        max_value=total,
    )
    if assessed == 0:
        return ReferenceSideCoverage.UNKNOWN
    if assessed < total:
        return ReferenceSideCoverage.PARTIAL
    return ReferenceSideCoverage.COMPLETE


def worst_reference_coverage(
    *sources: ReferenceSideCoverage | None,
) -> ReferenceSideCoverage:
    """Conservative worst-case merge with precedence UNKNOWN > PARTIAL > COMPLETE."""
    non_none = {src for src in sources if src is not None}
    if not non_none:
        return ReferenceSideCoverage.UNKNOWN
    if ReferenceSideCoverage.UNKNOWN in non_none:
        return ReferenceSideCoverage.UNKNOWN
    if ReferenceSideCoverage.PARTIAL in non_none:
        return ReferenceSideCoverage.PARTIAL
    return ReferenceSideCoverage.COMPLETE


def _worst_protected_audit(
    states: set[ProtectedAuditStatus],
    has_protected_bridge: bool,
) -> ProtectedAuditStatus:
    if ProtectedAuditStatus.CONFLICT in states or has_protected_bridge:
        return ProtectedAuditStatus.CONFLICT
    if ProtectedAuditStatus.UNKNOWN_UNPROVEN in states:
        return ProtectedAuditStatus.UNKNOWN_UNPROVEN
    return ProtectedAuditStatus.PROVEN_DISJOINT


def _rational_dict(numerator: int, denominator: int) -> dict[str, int]:
    frac = fractions.Fraction(numerator, denominator)
    return {"numerator": frac.numerator, "denominator": frac.denominator}


@dataclasses.dataclass(frozen=True)
class RegistryConfig:
    """Pre-locked V3 configuration for the Phase 7 Dual-Track Registry Partitioner.

    Backward-compatible with V2 fields:
      - global_reference_coverage, h80_assessed_count, h80_total_count govern H80 RNA-Rfam.
    V3 adds cleanly separated optional H80 protein coverage fields:
      - h80_protein_reference_coverage, h80_protein_assessed_count, h80_protein_total_count
        (H80 protein coverage NEVER substitutes for or upgrades H80 RNA-Rfam coverage).
    """

    model_checkpoint_name: str = DEFAULT_CHECKPOINT_NAME
    model_checkpoint_sha256_prefix: str = DEFAULT_CHECKPOINT_SHA256_PREFIX
    pre_cutoff_max_date: str = DEFAULT_PRE_CUTOFF_MAX_DATE
    b_test_start_date: str = DEFAULT_B_TEST_START_DATE
    b_test_end_date: str = DEFAULT_B_TEST_END_DATE
    a_test_start_date: str = DEFAULT_A_TEST_START_DATE
    a_test_end_date: str = DEFAULT_A_TEST_END_DATE
    token_cap: int = DEFAULT_TOKEN_CAP
    dev_split_salt: str = DEFAULT_DEV_SPLIT_SALT
    a_dev_ratio_numerator: int = DEFAULT_A_DEV_RATIO_NUMERATOR
    a_dev_ratio_denominator: int = DEFAULT_A_DEV_RATIO_DENOMINATOR
    date_policy: DatePolicy = DatePolicy.FAIL_CLOSED
    token_count_policy: TokenCountPolicy = TokenCountPolicy.FAIL_CLOSED
    global_reference_coverage: ReferenceSideCoverage | None = None
    h80_assessed_count: int | None = None
    h80_total_count: int | None = None
    h80_protein_reference_coverage: ReferenceSideCoverage | None = None
    h80_protein_assessed_count: int | None = None
    h80_protein_total_count: int | None = None
    conflict_graph_edge_audit: GraphEdgeAuditStatus = GraphEdgeAuditStatus.AUDITED_COMPLETE
    a_test_strict_rna_unseen_mode: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RegistryConfig":
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        known_fields = {f.name for f in dataclasses.fields(cls)}
        unknown_fields = sorted(set(data.keys()) - known_fields)
        if unknown_fields:
            raise ValueError(f"Unknown RegistryConfig fields: {unknown_fields}")
        kwargs: dict[str, Any] = dict(data)
        if "date_policy" in kwargs:
            kwargs["date_policy"] = _validate_enum(
                kwargs["date_policy"], DatePolicy, "config.date_policy"
            )
        if "token_count_policy" in kwargs:
            kwargs["token_count_policy"] = _validate_enum(
                kwargs["token_count_policy"],
                TokenCountPolicy,
                "config.token_count_policy",
            )
        if (
            "global_reference_coverage" in kwargs
            and kwargs["global_reference_coverage"] is not None
        ):
            kwargs["global_reference_coverage"] = _validate_enum(
                kwargs["global_reference_coverage"],
                ReferenceSideCoverage,
                "config.global_reference_coverage",
            )
        if (
            "h80_protein_reference_coverage" in kwargs
            and kwargs["h80_protein_reference_coverage"] is not None
        ):
            kwargs["h80_protein_reference_coverage"] = _validate_enum(
                kwargs["h80_protein_reference_coverage"],
                ReferenceSideCoverage,
                "config.h80_protein_reference_coverage",
            )
        if "conflict_graph_edge_audit" in kwargs:
            kwargs["conflict_graph_edge_audit"] = _validate_enum(
                kwargs["conflict_graph_edge_audit"],
                GraphEdgeAuditStatus,
                "config.conflict_graph_edge_audit",
            )
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        count_derived = derive_count_reference_coverage(
            self.h80_assessed_count,
            self.h80_total_count,
            assessed_field="config.h80_assessed_count",
            total_field="config.h80_total_count",
        )
        effective_global = worst_reference_coverage(
            self.global_reference_coverage, count_derived
        )
        h80_missing: int | None = None
        if self.h80_assessed_count is not None and self.h80_total_count is not None:
            h80_missing = self.h80_total_count - self.h80_assessed_count

        prot_count_derived = derive_count_reference_coverage(
            self.h80_protein_assessed_count,
            self.h80_protein_total_count,
            assessed_field="config.h80_protein_assessed_count",
            total_field="config.h80_protein_total_count",
        )
        prot_effective = worst_reference_coverage(
            self.h80_protein_reference_coverage, prot_count_derived
        )
        prot_missing: int | None = None
        if (
            self.h80_protein_assessed_count is not None
            and self.h80_protein_total_count is not None
        ):
            prot_missing = self.h80_protein_total_count - self.h80_protein_assessed_count
        prot_explicit = any(
            x is not None
            for x in (
                self.h80_protein_reference_coverage,
                self.h80_protein_assessed_count,
                self.h80_protein_total_count,
            )
        )

        return {
            "enrollment_rule": ENROLLMENT_RULE,
            "model_checkpoint_name": self.model_checkpoint_name,
            "model_checkpoint_sha256_prefix": self.model_checkpoint_sha256_prefix,
            "pre_cutoff_max_date": self.pre_cutoff_max_date,
            "b_test_start_date": self.b_test_start_date,
            "b_test_end_date": self.b_test_end_date,
            "a_test_start_date": self.a_test_start_date,
            "a_test_end_date": self.a_test_end_date,
            "token_cap": self.token_cap,
            "dev_split_salt": self.dev_split_salt,
            "a_dev_ratio_numerator": self.a_dev_ratio_numerator,
            "a_dev_ratio_denominator": self.a_dev_ratio_denominator,
            "date_policy": self.date_policy.value,
            "token_count_policy": self.token_count_policy.value,
            "conflict_graph_edge_audit": self.conflict_graph_edge_audit.value,
            "a_test_strict_rna_unseen_mode": self.a_test_strict_rna_unseen_mode,
            "global_reference_coverage": (
                self.global_reference_coverage.value
                if self.global_reference_coverage is not None
                else None
            ),
            "count_derived_reference_coverage": count_derived.value,
            "effective_global_reference_coverage": effective_global.value,
            "h80_reference_audit": {
                "modality": "H80_RNA_RFAM",
                "assessed_count": self.h80_assessed_count,
                "missing_count": h80_missing,
                "total_count": self.h80_total_count,
                "count_derived_coverage": count_derived.value,
            },
            "h80_rna_rfam_coverage": {
                "assessed_count": self.h80_assessed_count,
                "missing_count": h80_missing,
                "total_count": self.h80_total_count,
                "global_configured_coverage": (
                    self.global_reference_coverage.value
                    if self.global_reference_coverage is not None
                    else None
                ),
                "count_derived_coverage": count_derived.value,
                "effective_global_coverage": effective_global.value,
                "governs_strict_rna_unseen_and_track_b_hard_boundary": True,
            },
            "h80_protein_coverage": {
                "assessed_count": self.h80_protein_assessed_count,
                "missing_count": prot_missing,
                "total_count": self.h80_protein_total_count,
                "configured_coverage": (
                    self.h80_protein_reference_coverage.value
                    if self.h80_protein_reference_coverage is not None
                    else None
                ),
                "count_derived_coverage": prot_count_derived.value,
                "effective_coverage": prot_effective.value,
                "explicitly_configured": prot_explicit,
                "never_substitutes_for_rna_rfam_coverage": True,
            },
        }


@dataclasses.dataclass(frozen=True)
class RegistryRecord:
    """Single entry V3 metadata record with orthogonal multi-chain screening & explicit audit provenance."""

    entry_id: str
    release_date: str | None
    token_count: int | None
    known_h80_shared: bool
    has_general_screened_hit: bool
    has_screened_no_hit: bool
    has_unassignable: bool
    has_unscreened_short_rna: bool
    reference_side_coverage: ReferenceSideCoverage
    protected_and_cross_track_audit: ProtectedAuditStatus
    protected_audit_observation: AuditObservationStatus
    provenance_manifest_sha256: str | None = None
    dedup_evidence_id: str | None = None
    card5_card6_conflict: bool = False
    card5_card6_audit_status: AuditObservationStatus = AuditObservationStatus.UNAUDITED
    protein_cluster_ids: tuple[str, ...] = ()
    rna_cluster_ids: tuple[str, ...] = ()
    complex_group_ids: tuple[str, ...] = ()
    source_group_ids: tuple[str, ...] = ()
    protected_bridge_ids: tuple[str, ...] = ()
    extra_metadata: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RegistryRecord":
        if not isinstance(data, Mapping):
            raise ValueError(f"record must be a mapping, got {type(data).__name__}")
        required = {
            "entry_id",
            "release_date",
            "token_count",
            "known_h80_shared",
            "has_general_screened_hit",
            "has_screened_no_hit",
            "has_unassignable",
            "has_unscreened_short_rna",
            "reference_side_coverage",
            "protected_and_cross_track_audit",
            "protected_audit_observation",
        }
        optional = {
            "provenance_manifest_sha256",
            "dedup_evidence_id",
            "card5_card6_conflict",
            "card5_card6_audit_status",
            "protein_cluster_ids",
            "rna_cluster_ids",
            "complex_group_ids",
            "source_group_ids",
            "protected_bridge_ids",
            "extra_metadata",
        }
        missing = sorted(required - set(data.keys()))
        if missing:
            raise ValueError(f"RegistryRecord missing required fields: {missing}")
        unknown = sorted(set(data.keys()) - (required | optional))
        if unknown:
            raise ValueError(f"RegistryRecord contains unknown fields: {unknown}")

        return cls(
            entry_id=data["entry_id"],
            release_date=data["release_date"],
            token_count=data["token_count"],
            known_h80_shared=data["known_h80_shared"],
            has_general_screened_hit=data["has_general_screened_hit"],
            has_screened_no_hit=data["has_screened_no_hit"],
            has_unassignable=data["has_unassignable"],
            has_unscreened_short_rna=data["has_unscreened_short_rna"],
            reference_side_coverage=_validate_enum(
                data["reference_side_coverage"],
                ReferenceSideCoverage,
                "reference_side_coverage",
            ),
            protected_and_cross_track_audit=_validate_enum(
                data["protected_and_cross_track_audit"],
                ProtectedAuditStatus,
                "protected_and_cross_track_audit",
            ),
            protected_audit_observation=_validate_enum(
                data["protected_audit_observation"],
                AuditObservationStatus,
                "protected_audit_observation",
            ),
            provenance_manifest_sha256=data.get("provenance_manifest_sha256"),
            dedup_evidence_id=data.get("dedup_evidence_id"),
            card5_card6_conflict=data.get("card5_card6_conflict", False),
            card5_card6_audit_status=_validate_enum(
                data.get("card5_card6_audit_status", AuditObservationStatus.UNAUDITED),
                AuditObservationStatus,
                "card5_card6_audit_status",
            ),
            protein_cluster_ids=_validate_id_sequence(
                data.get("protein_cluster_ids", ()), "protein_cluster_ids"
            ),
            rna_cluster_ids=_validate_id_sequence(
                data.get("rna_cluster_ids", ()), "rna_cluster_ids"
            ),
            complex_group_ids=_validate_id_sequence(
                data.get("complex_group_ids", ()), "complex_group_ids"
            ),
            source_group_ids=_validate_id_sequence(
                data.get("source_group_ids", ()), "source_group_ids"
            ),
            protected_bridge_ids=_validate_id_sequence(
                data.get("protected_bridge_ids", ()), "protected_bridge_ids"
            ),
            extra_metadata=_validate_json_safe_metadata(
                data.get("extra_metadata", {}), "extra_metadata"
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "release_date": self.release_date,
            "token_count": self.token_count,
            "known_h80_shared": self.known_h80_shared,
            "has_general_screened_hit": self.has_general_screened_hit,
            "has_screened_no_hit": self.has_screened_no_hit,
            "has_unassignable": self.has_unassignable,
            "has_unscreened_short_rna": self.has_unscreened_short_rna,
            "reference_side_coverage": self.reference_side_coverage.value,
            "protected_and_cross_track_audit": self.protected_and_cross_track_audit.value,
            "protected_audit_observation": self.protected_audit_observation.value,
            "provenance_manifest_sha256": self.provenance_manifest_sha256,
            "dedup_evidence_id": self.dedup_evidence_id,
            "card5_card6_conflict": self.card5_card6_conflict,
            "card5_card6_audit_status": self.card5_card6_audit_status.value,
            "protein_cluster_ids": list(self.protein_cluster_ids),
            "rna_cluster_ids": list(self.rna_cluster_ids),
            "complex_group_ids": list(self.complex_group_ids),
            "source_group_ids": list(self.source_group_ids),
            "protected_bridge_ids": list(self.protected_bridge_ids),
            "extra_metadata": _validate_json_safe_metadata(
                self.extra_metadata, "extra_metadata"
            ),
        }


@dataclasses.dataclass(frozen=True)
class ConflictEdge:
    """Explicit undirected conflict edge between two distinct registry entries."""

    source_id: str
    target_id: str
    edge_type: ConflictEdgeType
    evidence_id: str | None = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConflictEdge":
        if not isinstance(data, Mapping):
            raise ValueError(f"edge must be a mapping, got {type(data).__name__}")
        required = {"source_id", "target_id", "edge_type"}
        optional = {"evidence_id"}
        missing = sorted(required - set(data.keys()))
        if missing:
            raise ValueError(f"ConflictEdge missing required fields: {missing}")
        unknown = sorted(set(data.keys()) - (required | optional))
        if unknown:
            raise ValueError(f"ConflictEdge contains unknown fields: {unknown}")
        evidence_id = data.get("evidence_id")
        if evidence_id is not None:
            evidence_id = _validate_nonempty_clean_str(evidence_id, "edge.evidence_id")
        return cls(
            source_id=data["source_id"],
            target_id=data["target_id"],
            edge_type=_validate_enum(data["edge_type"], ConflictEdgeType, "edge.edge_type"),
            evidence_id=evidence_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type.value,
            "evidence_id": self.evidence_id,
        }


@dataclasses.dataclass(frozen=True)
class _ValidatedRecord:
    record: RegistryRecord
    parsed_date: datetime.date | None
    time_window: TimeWindow
    has_invalid_or_missing_date: bool
    has_unknown_or_missing_token_count: bool


@dataclasses.dataclass(frozen=True)
class _ValidatedConfig:
    config: RegistryConfig
    pre_cutoff_max: datetime.date
    b_test_start: datetime.date
    b_test_end: datetime.date
    a_test_start: datetime.date
    a_test_end: datetime.date
    count_derived_reference_coverage: ReferenceSideCoverage
    effective_global_reference_coverage: ReferenceSideCoverage
    h80_protein_explicitly_configured: bool
    h80_protein_count_derived_coverage: ReferenceSideCoverage
    effective_h80_protein_coverage: ReferenceSideCoverage


def validate_config(config: RegistryConfig) -> _ValidatedConfig:
    """Strictly validate RegistryConfig, locked windows, and H80 RNA-Rfam / Protein coverage."""
    if not isinstance(config, RegistryConfig):
        raise ValueError(f"config must be RegistryConfig, got {type(config).__name__}")

    _validate_nonempty_clean_str(config.model_checkpoint_name, "config.model_checkpoint_name")
    _validate_nonempty_clean_str(
        config.model_checkpoint_sha256_prefix, "config.model_checkpoint_sha256_prefix"
    )
    _validate_nonempty_clean_str(config.dev_split_salt, "config.dev_split_salt")
    _validate_int(config.token_cap, "config.token_cap", min_value=1)
    den = _validate_int(
        config.a_dev_ratio_denominator, "config.a_dev_ratio_denominator", min_value=1
    )
    _validate_int(
        config.a_dev_ratio_numerator,
        "config.a_dev_ratio_numerator",
        min_value=0,
        max_value=den,
    )
    _validate_enum(config.date_policy, DatePolicy, "config.date_policy")
    _validate_enum(config.token_count_policy, TokenCountPolicy, "config.token_count_policy")
    _validate_enum(
        config.conflict_graph_edge_audit,
        GraphEdgeAuditStatus,
        "config.conflict_graph_edge_audit",
    )
    _validate_bool(config.a_test_strict_rna_unseen_mode, "config.a_test_strict_rna_unseen_mode")

    # H80 RNA-Rfam reference coverage (governs D1 merge, strict-RNA-unseen & Track B)
    global_ref: ReferenceSideCoverage | None = None
    if config.global_reference_coverage is not None:
        global_ref = _validate_enum(
            config.global_reference_coverage,
            ReferenceSideCoverage,
            "config.global_reference_coverage",
        )

    count_derived = derive_count_reference_coverage(
        config.h80_assessed_count,
        config.h80_total_count,
        assessed_field="config.h80_assessed_count",
        total_field="config.h80_total_count",
    )

    if global_ref == ReferenceSideCoverage.COMPLETE:
        if config.h80_assessed_count is None or config.h80_total_count is None:
            raise ValueError(
                "Inconsistent config: global_reference_coverage=COMPLETE requires verified "
                "h80_assessed_count == h80_total_count > 0"
            )
        if config.h80_assessed_count < config.h80_total_count:
            raise ValueError(
                f"Inconsistent config: global_reference_coverage=COMPLETE cannot be claimed "
                f"when h80_assessed_count ({config.h80_assessed_count}) < "
                f"h80_total_count ({config.h80_total_count})"
            )

    effective_global = worst_reference_coverage(global_ref, count_derived)

    # Separated H80 Protein reference coverage (NEVER upgrades H80 RNA-Rfam!)
    prot_ref: ReferenceSideCoverage | None = None
    if config.h80_protein_reference_coverage is not None:
        prot_ref = _validate_enum(
            config.h80_protein_reference_coverage,
            ReferenceSideCoverage,
            "config.h80_protein_reference_coverage",
        )
    prot_count_derived = derive_count_reference_coverage(
        config.h80_protein_assessed_count,
        config.h80_protein_total_count,
        assessed_field="config.h80_protein_assessed_count",
        total_field="config.h80_protein_total_count",
    )
    if prot_ref == ReferenceSideCoverage.COMPLETE:
        if config.h80_protein_assessed_count is None or config.h80_protein_total_count is None:
            raise ValueError(
                "Inconsistent config: h80_protein_reference_coverage=COMPLETE requires verified "
                "h80_protein_assessed_count == h80_protein_total_count > 0"
            )
        if config.h80_protein_assessed_count < config.h80_protein_total_count:
            raise ValueError(
                f"Inconsistent config: h80_protein_reference_coverage=COMPLETE cannot be claimed "
                f"when h80_protein_assessed_count ({config.h80_protein_assessed_count}) < "
                f"h80_protein_total_count ({config.h80_protein_total_count})"
            )
    prot_effective = worst_reference_coverage(prot_ref, prot_count_derived)
    prot_explicit = any(
        x is not None
        for x in (
            prot_ref,
            config.h80_protein_assessed_count,
            config.h80_protein_total_count,
        )
    )

    pre_cutoff_max = parse_strict_iso_date(config.pre_cutoff_max_date, "config.pre_cutoff_max_date")
    b_test_start = parse_strict_iso_date(config.b_test_start_date, "config.b_test_start_date")
    b_test_end = parse_strict_iso_date(config.b_test_end_date, "config.b_test_end_date")
    a_test_start = parse_strict_iso_date(config.a_test_start_date, "config.a_test_start_date")
    a_test_end = parse_strict_iso_date(config.a_test_end_date, "config.a_test_end_date")

    one_day = datetime.timedelta(days=1)
    if b_test_start != pre_cutoff_max + one_day:
        raise ValueError(
            f"Non-contiguous time windows: b_test_start_date ({b_test_start}) "
            f"must equal pre_cutoff_max_date + 1 day ({pre_cutoff_max + one_day})"
        )
    if b_test_end < b_test_start:
        raise ValueError(
            f"Invalid B_TEST window: b_test_end_date ({b_test_end}) < b_test_start_date ({b_test_start})"
        )
    if a_test_start != b_test_end + one_day:
        raise ValueError(
            f"Non-contiguous time windows: a_test_start_date ({a_test_start}) "
            f"must equal b_test_end_date + 1 day ({b_test_end + one_day})"
        )
    if a_test_end < a_test_start:
        raise ValueError(
            f"Invalid A_TEST window: a_test_end_date ({a_test_end}) < a_test_start_date ({a_test_start})"
        )

    return _ValidatedConfig(
        config=config,
        pre_cutoff_max=pre_cutoff_max,
        b_test_start=b_test_start,
        b_test_end=b_test_end,
        a_test_start=a_test_start,
        a_test_end=a_test_end,
        count_derived_reference_coverage=count_derived,
        effective_global_reference_coverage=effective_global,
        h80_protein_explicitly_configured=prot_explicit,
        h80_protein_count_derived_coverage=prot_count_derived,
        effective_h80_protein_coverage=prot_effective,
    )


def _classify_time_window(
    parsed_date: datetime.date | None, vcfg: _ValidatedConfig
) -> TimeWindow:
    if parsed_date is None:
        return TimeWindow.INVALID_OR_MISSING_DATE
    if parsed_date <= vcfg.pre_cutoff_max:
        return TimeWindow.PRE_CUTOFF
    if vcfg.b_test_start <= parsed_date <= vcfg.b_test_end:
        return TimeWindow.B_TEST_WINDOW
    if vcfg.a_test_start <= parsed_date <= vcfg.a_test_end:
        return TimeWindow.A_TEST_WINDOW
    return TimeWindow.POST_A_TEST_WINDOW


def _entry_active_screening_flags(rec: RegistryRecord) -> list[str]:
    flags: list[str] = []
    if rec.has_general_screened_hit:
        flags.append(CandidateScreeningFlag.GENERAL_SCREENED_HIT.value)
    if rec.has_screened_no_hit:
        flags.append(CandidateScreeningFlag.SCREENED_NO_HIT.value)
    if rec.has_unassignable:
        flags.append(CandidateScreeningFlag.UNASSIGNABLE.value)
    if rec.has_unscreened_short_rna:
        flags.append(CandidateScreeningFlag.UNSCREENED_SHORT_RNA.value)
    return sorted(flags)


def _entry_all_chains_screened_no_hit(rec: RegistryRecord) -> bool:
    return (
        rec.has_screened_no_hit
        and not rec.has_general_screened_hit
        and not rec.has_unassignable
        and not rec.has_unscreened_short_rna
    )


def _validate_records_and_edges(
    records: Sequence[RegistryRecord],
    edges: Sequence[ConflictEdge],
    vcfg: _ValidatedConfig,
) -> tuple[dict[str, _ValidatedRecord], list[tuple[str, str, ConflictEdgeType]]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise ValueError(f"records must be a sequence, got {type(records).__name__}")
    if isinstance(edges, (str, bytes)) or not isinstance(edges, Sequence):
        raise ValueError(f"edges must be a sequence, got {type(edges).__name__}")

    validated_by_id: dict[str, _ValidatedRecord] = {}
    for idx, raw_rec in enumerate(records):
        if not isinstance(raw_rec, RegistryRecord):
            raise ValueError(
                f"records[{idx}] must be RegistryRecord, got {type(raw_rec).__name__}"
            )
        entry_id = _validate_nonempty_clean_str(raw_rec.entry_id, f"records[{idx}].entry_id")
        if entry_id in validated_by_id:
            raise ValueError(f"Duplicate entry_id detected: {entry_id!r}")

        has_unknown_token = False
        token_count: int | None
        if raw_rec.token_count is None:
            if vcfg.config.token_count_policy == TokenCountPolicy.FAIL_CLOSED:
                raise ValueError(
                    f"records[{idx}].token_count is None under TokenCountPolicy.FAIL_CLOSED"
                )
            token_count = None
            has_unknown_token = True
        else:
            token_count = _validate_int(
                raw_rec.token_count, f"records[{idx}].token_count", min_value=1
            )

        known_h80_shared = _validate_bool(
            raw_rec.known_h80_shared, f"records[{idx}].known_h80_shared"
        )
        has_general_hit = _validate_bool(
            raw_rec.has_general_screened_hit, f"records[{idx}].has_general_screened_hit"
        )
        has_no_hit = _validate_bool(
            raw_rec.has_screened_no_hit, f"records[{idx}].has_screened_no_hit"
        )
        has_unassignable = _validate_bool(
            raw_rec.has_unassignable, f"records[{idx}].has_unassignable"
        )
        has_short_rna = _validate_bool(
            raw_rec.has_unscreened_short_rna, f"records[{idx}].has_unscreened_short_rna"
        )
        if not (has_general_hit or has_no_hit or has_unassignable or has_short_rna):
            raise ValueError(
                f"records[{idx}] must set at least one candidate screening flag to True "
                "(all-False screening observation is ambiguous)"
            )

        ref_cov = _validate_enum(
            raw_rec.reference_side_coverage,
            ReferenceSideCoverage,
            f"records[{idx}].reference_side_coverage",
        )
        prot_audit = _validate_enum(
            raw_rec.protected_and_cross_track_audit,
            ProtectedAuditStatus,
            f"records[{idx}].protected_and_cross_track_audit",
        )
        prot_obs = _validate_enum(
            raw_rec.protected_audit_observation,
            AuditObservationStatus,
            f"records[{idx}].protected_audit_observation",
        )

        prov_sha: str | None = None
        if raw_rec.provenance_manifest_sha256 is not None:
            prov_sha = _validate_sha256_hex(
                raw_rec.provenance_manifest_sha256,
                f"records[{idx}].provenance_manifest_sha256",
            )
        dedup_ev: str | None = None
        if raw_rec.dedup_evidence_id is not None:
            dedup_ev = _validate_nonempty_clean_str(
                raw_rec.dedup_evidence_id,
                f"records[{idx}].dedup_evidence_id",
            )

        # Zero empty-set ambiguity for PROVEN_DISJOINT (Codex #2 s285 #1)
        if prot_audit == ProtectedAuditStatus.PROVEN_DISJOINT:
            if prot_obs != AuditObservationStatus.AUDITED_NO_CONFLICT:
                raise ValueError(
                    f"records[{idx}] claims PROVEN_DISJOINT with "
                    f"protected_audit_observation={prot_obs.value!r} (requires AUDITED_NO_CONFLICT)"
                )
            if prov_sha is None:
                raise ValueError(
                    f"records[{idx}] claims PROVEN_DISJOINT without valid 64-hex provenance_manifest_sha256"
                )
            if dedup_ev is None:
                raise ValueError(
                    f"records[{idx}] claims PROVEN_DISJOINT without non-empty dedup_evidence_id"
                )
        if (
            prot_obs == AuditObservationStatus.AUDITED_CONFLICT
            and prot_audit != ProtectedAuditStatus.CONFLICT
        ):
            raise ValueError(
                f"records[{idx}] has protected_audit_observation=AUDITED_CONFLICT "
                f"but protected_and_cross_track_audit={prot_audit.value!r}"
            )
        if (
            prot_audit == ProtectedAuditStatus.CONFLICT
            and prot_obs == AuditObservationStatus.AUDITED_NO_CONFLICT
        ):
            raise ValueError(
                f"records[{idx}] has protected_and_cross_track_audit=CONFLICT "
                "with contradictory protected_audit_observation=AUDITED_NO_CONFLICT"
            )

        c56_conflict = _validate_bool(
            raw_rec.card5_card6_conflict, f"records[{idx}].card5_card6_conflict"
        )
        c56_audit = _validate_enum(
            raw_rec.card5_card6_audit_status,
            AuditObservationStatus,
            f"records[{idx}].card5_card6_audit_status",
        )
        if c56_conflict and c56_audit == AuditObservationStatus.AUDITED_NO_CONFLICT:
            raise ValueError(
                f"records[{idx}] has card5_card6_conflict=True with contradictory "
                "card5_card6_audit_status=AUDITED_NO_CONFLICT"
            )
        if (not c56_conflict) and c56_audit == AuditObservationStatus.AUDITED_CONFLICT:
            raise ValueError(
                f"records[{idx}] has card5_card6_conflict=False with contradictory "
                "card5_card6_audit_status=AUDITED_CONFLICT"
            )

        protein_ids = _validate_id_sequence(
            raw_rec.protein_cluster_ids, f"records[{idx}].protein_cluster_ids"
        )
        rna_ids = _validate_id_sequence(
            raw_rec.rna_cluster_ids, f"records[{idx}].rna_cluster_ids"
        )
        complex_ids = _validate_id_sequence(
            raw_rec.complex_group_ids, f"records[{idx}].complex_group_ids"
        )
        source_ids = _validate_id_sequence(
            raw_rec.source_group_ids, f"records[{idx}].source_group_ids"
        )
        protected_ids = _validate_id_sequence(
            raw_rec.protected_bridge_ids, f"records[{idx}].protected_bridge_ids"
        )
        extra_meta = _validate_json_safe_metadata(
            raw_rec.extra_metadata, f"records[{idx}].extra_metadata"
        )
        if not isinstance(extra_meta, dict):
            raise ValueError(
                f"records[{idx}].extra_metadata must be a mapping, got {type(raw_rec.extra_metadata).__name__}"
            )

        parsed_date: datetime.date | None = None
        has_invalid_or_missing_date = False
        if vcfg.config.date_policy == DatePolicy.FAIL_CLOSED:
            parsed_date = parse_strict_iso_date(
                raw_rec.release_date, f"records[{idx}].release_date"
            )
        else:
            if raw_rec.release_date is None:
                has_invalid_or_missing_date = True
            elif isinstance(raw_rec.release_date, str):
                try:
                    parsed_date = parse_strict_iso_date(
                        raw_rec.release_date, f"records[{idx}].release_date"
                    )
                except ValueError:
                    has_invalid_or_missing_date = True
            else:
                has_invalid_or_missing_date = True

        normalized_rec = RegistryRecord(
            entry_id=entry_id,
            release_date=parsed_date.isoformat() if parsed_date is not None else None,
            token_count=token_count,
            known_h80_shared=known_h80_shared,
            has_general_screened_hit=has_general_hit,
            has_screened_no_hit=has_no_hit,
            has_unassignable=has_unassignable,
            has_unscreened_short_rna=has_short_rna,
            reference_side_coverage=ref_cov,
            protected_and_cross_track_audit=prot_audit,
            protected_audit_observation=prot_obs,
            provenance_manifest_sha256=prov_sha,
            dedup_evidence_id=dedup_ev,
            card5_card6_conflict=c56_conflict,
            card5_card6_audit_status=c56_audit,
            protein_cluster_ids=protein_ids,
            rna_cluster_ids=rna_ids,
            complex_group_ids=complex_ids,
            source_group_ids=source_ids,
            protected_bridge_ids=protected_ids,
            extra_metadata=extra_meta,
        )
        time_window = _classify_time_window(parsed_date, vcfg)
        validated_by_id[entry_id] = _ValidatedRecord(
            record=normalized_rec,
            parsed_date=parsed_date,
            time_window=time_window,
            has_invalid_or_missing_date=has_invalid_or_missing_date,
            has_unknown_or_missing_token_count=has_unknown_token,
        )

    normalized_edges_set: set[tuple[str, str, ConflictEdgeType]] = set()
    for idx, raw_edge in enumerate(edges):
        if not isinstance(raw_edge, ConflictEdge):
            raise ValueError(
                f"edges[{idx}] must be ConflictEdge, got {type(raw_edge).__name__}"
            )
        src = _validate_nonempty_clean_str(raw_edge.source_id, f"edges[{idx}].source_id")
        dst = _validate_nonempty_clean_str(raw_edge.target_id, f"edges[{idx}].target_id")
        etype = _validate_enum(raw_edge.edge_type, ConflictEdgeType, f"edges[{idx}].edge_type")
        if raw_edge.evidence_id is not None:
            _validate_nonempty_clean_str(raw_edge.evidence_id, f"edges[{idx}].evidence_id")
        if src not in validated_by_id:
            raise ValueError(f"edges[{idx}].source_id references unknown entry_id: {src!r}")
        if dst not in validated_by_id:
            raise ValueError(f"edges[{idx}].target_id references unknown entry_id: {dst!r}")
        if src == dst:
            raise ValueError(f"edges[{idx}] is a disallowed self-loop on {src!r}")
        u, v = (src, dst) if src < dst else (dst, src)
        normalized_edges_set.add((u, v, etype))

    normalized_edges = sorted(
        normalized_edges_set, key=lambda item: (item[0], item[1], item[2].value)
    )
    return validated_by_id, normalized_edges


def _classify_entry_strict_rna_unseen(
    vrec: _ValidatedRecord,
    vcfg: _ValidatedConfig,
) -> tuple[StrictRnaUnseenStatus, list[str], list[str]]:
    """Evaluate strict-RNA-unseen at single-entry granularity (audit comparison only)."""
    rec = vrec.record
    excl: list[str] = []
    if vrec.time_window == TimeWindow.PRE_CUTOFF:
        excl.append("PRE_CUTOFF_DEV_WINDOW")
    if vrec.time_window == TimeWindow.POST_A_TEST_WINDOW:
        excl.append("OUTSIDE_LOCKED_TIME_WINDOWS")
    if rec.known_h80_shared:
        excl.append("KNOWN_H80_SHARED")
    if rec.has_general_screened_hit:
        excl.append("CANDIDATE_GENERAL_SCREENED_HIT")
    if rec.protected_and_cross_track_audit == ProtectedAuditStatus.CONFLICT:
        excl.append("PROTECTED_CONFLICT")
    if rec.protected_bridge_ids:
        excl.append("PROTECTED_BRIDGE_DETECTED")
    if vrec.time_window == TimeWindow.B_TEST_WINDOW and rec.card5_card6_conflict:
        excl.append("TRACK_B_CARD5_CARD6_CONFLICT")

    undec: list[str] = []
    if vcfg.config.conflict_graph_edge_audit == GraphEdgeAuditStatus.UNAUDITED:
        undec.append("GRAPH_EDGE_AUDIT_UNAUDITED")
    elif vcfg.config.conflict_graph_edge_audit == GraphEdgeAuditStatus.MISSING_EDGE:
        undec.append("GRAPH_EDGE_AUDIT_MISSING_EDGE")
    if vrec.has_invalid_or_missing_date or vrec.time_window == TimeWindow.INVALID_OR_MISSING_DATE:
        undec.append("INVALID_OR_MISSING_RELEASE_DATE")
    if vrec.has_unknown_or_missing_token_count:
        undec.append("UNKNOWN_OR_MISSING_TOKEN_COUNT")
    if rec.protected_and_cross_track_audit == ProtectedAuditStatus.UNKNOWN_UNPROVEN:
        undec.append("PROTECTED_UNKNOWN_UNPROVEN")
    if rec.protected_audit_observation == AuditObservationStatus.UNAUDITED:
        undec.append("PROTECTED_AUDIT_UNAUDITED")
    elif rec.protected_audit_observation == AuditObservationStatus.MISSING_EDGE:
        undec.append("PROTECTED_AUDIT_MISSING_EDGE")
    if vrec.time_window == TimeWindow.B_TEST_WINDOW:
        if rec.card5_card6_audit_status == AuditObservationStatus.UNAUDITED:
            undec.append("TRACK_B_CARD5_CARD6_AUDIT_UNAUDITED")
        elif rec.card5_card6_audit_status == AuditObservationStatus.MISSING_EDGE:
            undec.append("TRACK_B_CARD5_CARD6_AUDIT_MISSING_EDGE")
        if (
            vcfg.h80_protein_explicitly_configured
            and vcfg.effective_h80_protein_coverage != ReferenceSideCoverage.COMPLETE
        ):
            undec.append("TRACK_B_H80_PROTEIN_REFERENCE_COVERAGE_INCOMPLETE")
    if rec.has_unscreened_short_rna:
        undec.append("CANDIDATE_UNSCREENED_SHORT_RNA")
    if rec.has_unassignable:
        undec.append("CANDIDATE_UNASSIGNABLE")

    # H80 RNA-Rfam conservative D1 merge (H80 protein coverage NEVER upgrades RNA-Rfam!)
    eff_ref = worst_reference_coverage(
        vcfg.config.global_reference_coverage,
        vcfg.count_derived_reference_coverage,
        rec.reference_side_coverage,
    )
    if eff_ref == ReferenceSideCoverage.PARTIAL:
        undec.append("REFERENCE_COVERAGE_PARTIAL")
    elif eff_ref == ReferenceSideCoverage.UNKNOWN:
        undec.append("REFERENCE_COVERAGE_UNKNOWN")

    excl_sorted = sorted(set(excl))
    undec_sorted = sorted(set(undec))

    if excl_sorted:
        return StrictRnaUnseenStatus.EXCLUDED, excl_sorted, undec_sorted
    if undec_sorted:
        return StrictRnaUnseenStatus.UNDECIDABLE, excl_sorted, undec_sorted
    return StrictRnaUnseenStatus.ELIGIBLE, excl_sorted, undec_sorted


def _pair_key(first: bool, second: bool) -> str:
    return f"({first}, {second})"


def _empty_2x2() -> dict[str, int]:
    return {
        "(False, False)": 0,
        "(False, True)": 0,
        "(True, False)": 0,
        "(True, True)": 0,
    }


def _check_no_forbidden_keys(obj: Any, path: str = "deterministic_payload") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in _FORBIDDEN_DETERMINISTIC_KEYS:
                raise ValueError(
                    f"Forbidden operational key {k!r} leaked into {path}"
                )
            _check_no_forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _check_no_forbidden_keys(item, f"{path}[{idx}]")


def verify_registry_invariants(deterministic_payload: Mapping[str, Any]) -> None:
    """Explicit fail-closed V3 post-condition invariant checker (zero ast.Assert)."""
    _check_no_forbidden_keys(deterministic_payload)

    cfg = deterministic_payload["config"]
    if cfg["enrollment_rule"] != ENROLLMENT_RULE:
        raise ValueError(
            f"Invariant violation: unexpected enrollment_rule {cfg['enrollment_rule']!r}"
        )
    if not cfg["h80_protein_coverage"]["never_substitutes_for_rna_rfam_coverage"]:
        raise ValueError("Invariant violation: h80_protein_coverage substitution flag unset")
    if not cfg["h80_rna_rfam_coverage"]["governs_strict_rna_unseen_and_track_b_hard_boundary"]:
        raise ValueError("Invariant violation: h80_rna_rfam_coverage governance flag unset")

    entries = deterministic_payload["entries"]
    components = deterministic_payload["components"]
    summary = deterministic_payload["summary"]
    partitions = summary["partitions"]
    n_entries = len(entries)
    n_components = len(components)

    # Verify restored V1 three-count table & explicit denominators
    entry_counts_block = summary["risk_axis_counts_entry_level"]
    comp_or_block = summary["risk_axis_counts_component_or"]
    by_comp_block = comp_or_block["by_component"]
    by_inh_block = comp_or_block["by_member_inherited_component_or"]

    if (
        entry_counts_block["denominator_symbol"] != "N_entries"
        or entry_counts_block["denominator_value"] != n_entries
    ):
        raise ValueError("Invariant violation: risk_axis_counts_entry_level denominator mismatch")
    if (
        by_comp_block["denominator_symbol"] != "N_components"
        or by_comp_block["denominator_value"] != n_components
    ):
        raise ValueError(
            "Invariant violation: risk_axis_counts_component_or.by_component denominator mismatch"
        )
    if (
        by_inh_block["denominator_symbol"] != "N_entries"
        or by_inh_block["denominator_value"] != n_entries
    ):
        raise ValueError(
            "Invariant violation: risk_axis_counts_component_or.by_member_inherited_component_or denominator mismatch"
        )

    for pair_table_key in (
        "h80_vs_unscreened_short_rna_2x2",
        "h80_vs_candidate_screening_gap_2x2",
        "general_hit_vs_unscreened_short_rna_2x2",
        "h80_vs_general_screened_hit_2x2",
    ):
        if sum(entry_counts_block["overall"][pair_table_key].values()) != n_entries:
            raise ValueError(
                f"Invariant violation: entry_level.{pair_table_key} sum != N_entries ({n_entries})"
            )
        if sum(by_comp_block[pair_table_key].values()) != n_components:
            raise ValueError(
                f"Invariant violation: by_component.{pair_table_key} sum != N_components ({n_components})"
            )
        if sum(by_inh_block[pair_table_key].values()) != n_entries:
            raise ValueError(
                f"Invariant violation: by_member_inherited.{pair_table_key} sum != N_entries ({n_entries})"
            )

    entry_ids_list = [e["entry_id"] for e in entries]
    if entry_ids_list != sorted(entry_ids_list):
        raise ValueError("Invariant violation: entries are not deterministically sorted")
    entry_set = set(entry_ids_list)
    if len(entry_set) != len(entry_ids_list):
        raise ValueError("Invariant violation: duplicate entry_id in output")

    entry_to_partition: dict[str, str] = {}
    entry_to_comp: dict[str, str] = {}
    for e in entries:
        entry_to_partition[e["entry_id"]] = e["partition"]
        entry_to_comp[e["entry_id"]] = e["component_id"]

    seen_comp_entries: set[str] = set()
    comp_ids_seen: set[str] = set()
    for comp in components:
        cid = comp["component_id"]
        if cid in comp_ids_seen:
            raise ValueError(f"Invariant violation: duplicate component_id {cid!r}")
        comp_ids_seen.add(cid)

        members = comp["member_ids"]
        if not members or members != sorted(members):
            raise ValueError(f"Invariant violation: component {cid} members invalid/unsorted")
        if comp["lex_min_member_id"] != members[0]:
            raise ValueError(
                f"Invariant violation: component {cid} lex_min_member_id mismatch"
            )
        if comp["transferred_from_quarantined_track"]:
            raise ValueError(
                f"Invariant violation: component {cid} flagged transferred_from_quarantined_track"
            )

        part = comp["partition"]
        cand_part = comp["candidate_partition_before_track_hard_audit"]
        enroll = comp["enrollment"]
        axes = comp["axes_component_or"]
        ref_or = axes["reference_side_coverage"]
        prot_or = axes["protected_and_cross_track_audit"]
        c56_or = axes["card5_card6_audit"]
        h80_or = axes["known_h80_shared"]["or_value"]

        if enroll["enrollment_rule"] != ENROLLMENT_RULE:
            raise ValueError(f"Invariant violation: component {cid} enrollment_rule mismatch")
        if enroll["post_enrollment_substitution_allowed"]:
            raise ValueError(
                f"Invariant violation: component {cid} allows post-enrollment substitution"
            )

        if cand_part is not None and part != PartitionName.QUARANTINED.value:
            if cand_part != part:
                raise ValueError(
                    f"Invariant violation: component {cid} transferred from {cand_part} to {part}"
                )

        if part == PartitionName.QUARANTINED.value:
            if enroll["enrolled_under_token_cap"]:
                raise ValueError(
                    f"Invariant violation: quarantined component {cid} enrolled under token cap"
                )
            if enroll["enrolled_representative_entry_id"] is not None:
                raise ValueError(
                    f"Invariant violation: quarantined component {cid} has enrolled representative"
                )
            if not comp["quarantine_reasons"]:
                raise ValueError(
                    f"Invariant violation: quarantined component {cid} missing quarantine_reasons"
                )
        else:
            if comp["quarantine_reasons"]:
                raise ValueError(
                    f"Invariant violation: active component {cid} has quarantine_reasons"
                )
            if (
                prot_or["has_unknown_unproven"]
                or prot_or["has_conflict"]
                or not prot_or["all_proven_disjoint"]
            ):
                raise ValueError(
                    f"Invariant violation: non-PROVEN_DISJOINT component {cid} entered active partition {part}"
                )
            if len(comp["time_windows_present"]) != 1:
                raise ValueError(
                    f"Invariant violation: cross-window component {cid} entered active partition {part}"
                )
            if comp["token_cap_projection"]["has_unknown_token_count"]:
                raise ValueError(
                    f"Invariant violation: unknown token_count component {cid} entered active partition {part}"
                )
            # Track B hard exclusion invariants (BOTH B_DEV AND B_TEST!)
            if part in (PartitionName.B_TEST.value, PartitionName.B_DEV.value):
                if h80_or:
                    raise ValueError(
                        f"Invariant violation: known_h80_shared component {cid} entered {part}"
                    )
                if ref_or["effective_worst_status"] != ReferenceSideCoverage.COMPLETE.value:
                    raise ValueError(
                        f"Invariant violation: incomplete H80 RNA-Rfam ref coverage component {cid} entered {part}"
                    )
                if (
                    cfg["h80_protein_coverage"]["explicitly_configured"]
                    and cfg["h80_protein_coverage"]["effective_coverage"]
                    != ReferenceSideCoverage.COMPLETE.value
                ):
                    raise ValueError(
                        f"Invariant violation: incomplete explicit H80 protein coverage component {cid} entered {part}"
                    )
                if c56_or["has_conflict"] or not c56_or["all_audited_no_conflict"]:
                    raise ValueError(
                        f"Invariant violation: Card #5/#6 non-clean component {cid} entered {part}"
                    )
            if part == PartitionName.A_TEST.value and cfg["a_test_strict_rna_unseen_mode"]:
                if comp["strict_rna_unseen"]["status"] != StrictRnaUnseenStatus.ELIGIBLE.value:
                    raise ValueError(
                        f"Invariant violation: non-ELIGIBLE component {cid} entered A_TEST in strict mode"
                    )

            le_cap_ids = comp["token_cap_projection"]["members_le_cap_ids"]
            if le_cap_ids:
                if not enroll["enrolled_under_token_cap"]:
                    raise ValueError(
                        f"Invariant violation: clean cap-eligible component {cid} not enrolled"
                    )
                if enroll["enrolled_representative_entry_id"] != le_cap_ids[0]:
                    raise ValueError(
                        f"Invariant violation: component {cid} enrolled rep "
                        f"{enroll['enrolled_representative_entry_id']!r} != lex-min cap member {le_cap_ids[0]!r}"
                    )
            else:
                if (
                    enroll["enrolled_under_token_cap"]
                    or enroll["enrolled_representative_entry_id"] is not None
                ):
                    raise ValueError(
                        f"Invariant violation: over-cap component {cid} erroneously enrolled"
                    )

        strict = comp["strict_rna_unseen"]
        if strict["status"] == StrictRnaUnseenStatus.ELIGIBLE.value:
            if ref_or["effective_worst_status"] != ReferenceSideCoverage.COMPLETE.value:
                raise ValueError(
                    f"Invariant violation: component {cid} marked ELIGIBLE with "
                    f"effective_ref={ref_or['effective_worst_status']}"
                )
            if not strict["absence_claimed"]:
                raise ValueError(
                    f"Invariant violation: ELIGIBLE component {cid} has absence_claimed=False"
                )
        else:
            if strict["absence_claimed"] or strict["rfam_overlap_absence_proven"]:
                raise ValueError(
                    f"Invariant violation: non-ELIGIBLE component {cid} claims absence"
                )

        for mid in members:
            if mid in seen_comp_entries:
                raise ValueError(f"Invariant violation: entry {mid!r} belongs to multiple components")
            seen_comp_entries.add(mid)
            if entry_to_comp.get(mid) != cid:
                raise ValueError(f"Invariant violation: entry {mid!r} component_id mismatch")
            if entry_to_partition.get(mid) != part:
                raise ValueError(
                    f"Invariant violation: split component {cid} (member {mid!r} partition mismatch)"
                )

    if seen_comp_entries != entry_set:
        raise ValueError("Invariant violation: component members do not exactly cover all entries")

    part_entry_union: set[str] = set()
    part_comp_union: set[str] = set()
    for pname in [p.value for p in PartitionName]:
        pdata = partitions[pname]
        p_entries = set(pdata["entry_ids"])
        p_comps = set(pdata["component_ids"])
        if len(p_entries) != pdata["entry_count"]:
            raise ValueError(f"Invariant violation: partition {pname} entry_count mismatch")
        if len(p_comps) != pdata["component_count"]:
            raise ValueError(f"Invariant violation: partition {pname} component_count mismatch")
        if part_entry_union & p_entries:
            raise ValueError(f"Invariant violation: overlapping entries across partitions at {pname}")
        if part_comp_union & p_comps:
            raise ValueError(f"Invariant violation: overlapping components across partitions at {pname}")
        part_entry_union |= p_entries
        part_comp_union |= p_comps

        # Verify distinct enrolled-weight subscripts and G == 0 zero-family exception
        ew = pdata["enrollment_and_weighting"]
        g_enrolled = ew["enrolled_components_count"]
        if pname == PartitionName.QUARANTINED.value:
            if g_enrolled != 0 or ew["component_weights"]:
                raise ValueError("Invariant violation: QUARANTINED partition must have 0 weights")
            if ew["enrolled_weight_status"] != "QUARANTINED_ZERO_WEIGHT":
                raise ValueError("Invariant violation: QUARANTINED weight status mismatch")
        else:
            if pname in (PartitionName.A_DEV.value, PartitionName.B_DEV.value):
                if ew["enrolled_denominator_symbol"] != "G_dev_enrolled":
                    raise ValueError(f"Invariant violation: {pname} missing G_dev_enrolled symbol")
                if ew["G_dev_enrolled"] != g_enrolled:
                    raise ValueError(f"Invariant violation: {pname} G_dev_enrolled count mismatch")
            else:
                if ew["enrolled_denominator_symbol"] != "G_test_enrolled":
                    raise ValueError(f"Invariant violation: {pname} missing G_test_enrolled symbol")
                if ew["G_test_enrolled"] != g_enrolled:
                    raise ValueError(f"Invariant violation: {pname} G_test_enrolled count mismatch")

            if g_enrolled == 0:
                if ew["component_weights"]:
                    raise ValueError(
                        f"Invariant violation: {pname} G==0 partition has non-empty component_weights"
                    )
                if ew["enrolled_weight_status"] != "ZERO_ENROLLED_FAMILIES_NO_WEIGHTS":
                    raise ValueError(
                        f"Invariant violation: {pname} G==0 weight status mismatch"
                    )
                if not ew["zero_family_exception_triggered"]:
                    raise ValueError(
                        f"Invariant violation: {pname} G==0 zero_family_exception_triggered=False"
                    )
            else:
                if ew["enrolled_weight_status"] != "NORMALIZED_SUM_TO_1":
                    raise ValueError(
                        f"Invariant violation: {pname} G>0 weight status mismatch"
                    )
                if ew["zero_family_exception_triggered"]:
                    raise ValueError(
                        f"Invariant violation: {pname} G>0 zero_family_exception_triggered=True"
                    )
                fam_sum = fractions.Fraction(0, 1)
                tgt_sum = fractions.Fraction(0, 1)
                for row in ew["component_weights"]:
                    for forbidden_fit_key in (
                        "W_fit_fam",
                        "W_fit_tgt",
                        "G_fit_active",
                        "n_fit_active",
                    ):
                        if forbidden_fit_key in row:
                            raise ValueError(
                                f"Invariant violation: downstream fit key {forbidden_fit_key!r} "
                                f"must not be populated in Stage-0 registry component_weights"
                            )
                    fw = row["W_enrolled_fam"]
                    fam_sum += fractions.Fraction(fw["numerator"], fw["denominator"])
                    tw = row["W_enrolled_tgt"]
                    tgt_sum += (
                        fractions.Fraction(tw["numerator"], tw["denominator"])
                        * row["n_enrolled"]
                    )
                if fam_sum != fractions.Fraction(1, 1):
                    raise ValueError(
                        f"Invariant violation: partition {pname} W_enrolled_fam sum={fam_sum} != 1"
                    )
                if tgt_sum != fractions.Fraction(1, 1):
                    raise ValueError(
                        f"Invariant violation: partition {pname} W_enrolled_tgt sum={tgt_sum} != 1"
                    )

    if part_entry_union != entry_set:
        raise ValueError("Invariant violation: partition entries do not cover all entries")
    if part_comp_union != comp_ids_seen:
        raise ValueError("Invariant violation: partition components do not cover all components")

    # Verify Track B deductive STOP_AT_ADAPTER invariant under incomplete H80 RNA-Rfam
    tb_adm = summary["track_b_pretest_admissibility"]
    if cfg["h80_rna_rfam_coverage"]["effective_global_coverage"] != ReferenceSideCoverage.COMPLETE.value:
        if tb_adm["b_dev_admissible_components_count"] != 0:
            raise ValueError(
                "Invariant violation: B_DEV admitted components under incomplete H80 RNA-Rfam coverage"
            )
        if tb_adm["b_test_admissible_components_count"] != 0:
            raise ValueError(
                "Invariant violation: B_TEST admitted components under incomplete H80 RNA-Rfam coverage"
            )
        if tb_adm["pretest_adapter_status"] != "STOP_AT_ADAPTER":
            raise ValueError(
                "Invariant violation: incomplete H80 RNA-Rfam coverage must trigger STOP_AT_ADAPTER"
            )


def build_dualtrack_registry(
    records: Sequence[RegistryRecord],
    edges: Sequence[ConflictEdge] = (),
    config: RegistryConfig | None = None,
) -> dict[str, Any]:
    """Execute full Phase 7 Dual-Track V3 whole-component registry partitioning."""
    t0_ns = time.perf_counter_ns()
    cfg = config if config is not None else RegistryConfig()
    vcfg = validate_config(cfg)
    validated_by_id, normalized_edges = _validate_records_and_edges(records, edges, vcfg)

    all_entry_ids = sorted(validated_by_id.keys())

    # -------------------------------------------------------------------------
    # STEP 1: Build undirected global conflict graph FIRST across ALL entries
    #         (before ANY date filtering or token-cap enrollment!).
    # -------------------------------------------------------------------------
    adjacency: dict[str, set[str]] = {eid: set() for eid in all_entry_ids}
    explicit_edge_types_by_pair: dict[tuple[str, str], set[ConflictEdgeType]] = (
        collections.defaultdict(set)
    )
    for u, v, etype in normalized_edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
        explicit_edge_types_by_pair[(u, v)].add(etype)

    feature_groups: dict[tuple[ConflictEdgeType, str], list[str]] = collections.defaultdict(list)
    for eid in all_entry_ids:
        rec = validated_by_id[eid].record
        for gid in rec.protein_cluster_ids:
            feature_groups[(ConflictEdgeType.PROTEIN_HOMOLOGY, gid)].append(eid)
        for gid in rec.rna_cluster_ids:
            feature_groups[(ConflictEdgeType.RNA_HOMOLOGY, gid)].append(eid)
        for gid in rec.complex_group_ids:
            feature_groups[(ConflictEdgeType.COMPLEX_BRIDGE, gid)].append(eid)
        for gid in rec.source_group_ids:
            feature_groups[(ConflictEdgeType.SOURCE_BRIDGE, gid)].append(eid)
        for gid in rec.protected_bridge_ids:
            feature_groups[(ConflictEdgeType.PROTECTED_BRIDGE, gid)].append(eid)

    linking_group_count = 0
    for (channel, gid), members in sorted(
        feature_groups.items(), key=lambda kv: (kv[0][0].value, kv[0][1])
    ):
        if len(members) >= 2:
            linking_group_count += 1
            anchor = members[0]
            for other in members[1:]:
                adjacency[anchor].add(other)
                adjacency[other].add(anchor)

    # -------------------------------------------------------------------------
    # STEP 2: Exact connected components via deterministic iterative BFS
    # -------------------------------------------------------------------------
    visited: set[str] = set()
    raw_components: list[tuple[str, ...]] = []
    for start_id in all_entry_ids:
        if start_id in visited:
            continue
        queue: collections.deque[str] = collections.deque([start_id])
        visited.add(start_id)
        comp_members: list[str] = []
        while queue:
            curr = queue.popleft()
            comp_members.append(curr)
            for nxt in sorted(adjacency[curr]):
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        raw_components.append(tuple(sorted(comp_members)))

    raw_components.sort(key=lambda members: members[0])

    entry_to_comp_index: dict[str, int] = {}
    for cidx, members in enumerate(raw_components):
        for eid in members:
            entry_to_comp_index[eid] = cidx

    comp_explicit_pairs: list[list[tuple[str, str, tuple[str, ...]]]] = [
        [] for _ in raw_components
    ]
    comp_bridge_channels: list[set[ConflictEdgeType]] = [set() for _ in raw_components]
    comp_linking_groups: list[list[tuple[str, str, int]]] = [[] for _ in raw_components]

    for (u, v), etypes in sorted(explicit_edge_types_by_pair.items()):
        cidx_u = entry_to_comp_index[u]
        cidx_v = entry_to_comp_index[v]
        if cidx_u != cidx_v:
            raise ValueError(
                f"Internal graph error: edge ({u!r}, {v!r}) spans distinct components"
            )
        comp_explicit_pairs[cidx_u].append((u, v, tuple(sorted(e.value for e in etypes))))
        comp_bridge_channels[cidx_u].update(etypes)

    for (channel, gid), members in sorted(
        feature_groups.items(), key=lambda kv: (kv[0][0].value, kv[0][1])
    ):
        cidx = entry_to_comp_index[members[0]]
        for mid in members[1:]:
            if entry_to_comp_index[mid] != cidx:
                raise ValueError(
                    f"Internal graph error: group ({channel.value}, {gid!r}) spans distinct components"
                )
        if len(members) >= 2:
            comp_linking_groups[cidx].append((channel.value, gid, len(members)))
            comp_bridge_channels[cidx].add(channel)
        elif channel == ConflictEdgeType.PROTECTED_BRIDGE:
            comp_bridge_channels[cidx].add(channel)

    # -------------------------------------------------------------------------
    # STEP 3: Component-Wide OR Aggregation + Stage-1 Universal Hard Quarantine
    # -------------------------------------------------------------------------
    comp_drafts: list[dict[str, Any]] = []
    stage1_clean_pre_cutoff_indices: list[int] = []

    for cidx, members in enumerate(raw_components):
        comp_id = f"COMP_{cidx + 1:05d}"
        canonical_sig = canonical_json_bytes(list(members)).decode("ascii")
        comp_uid = "C_" + hashlib.sha256(canonical_sig.encode("ascii")).hexdigest()[:16]

        v_members = [validated_by_id[eid] for eid in members]
        r_members = [vm.record for vm in v_members]

        windows_present = sorted({vm.time_window.value for vm in v_members})
        has_invalid_or_missing_date = any(
            vm.has_invalid_or_missing_date or vm.time_window == TimeWindow.INVALID_OR_MISSING_DATE
            for vm in v_members
        )
        has_unknown_token_count = any(vm.has_unknown_or_missing_token_count for vm in v_members)
        has_out_of_window_date = any(
            vm.time_window == TimeWindow.POST_A_TEST_WINDOW for vm in v_members
        )
        is_cross_window_bridge = len(windows_present) > 1

        # Axis (a): known_h80_shared component-wide OR
        h80_shared_ids = [r.entry_id for r in r_members if r.known_h80_shared]
        comp_known_h80_shared = len(h80_shared_ids) > 0

        # Axis (b): Orthogonal candidate screening flags component-wide OR
        cand_flag_counts = {
            CandidateScreeningFlag.GENERAL_SCREENED_HIT.value: sum(
                1 for r in r_members if r.has_general_screened_hit
            ),
            CandidateScreeningFlag.SCREENED_NO_HIT.value: sum(
                1 for r in r_members if r.has_screened_no_hit
            ),
            CandidateScreeningFlag.UNASSIGNABLE.value: sum(
                1 for r in r_members if r.has_unassignable
            ),
            CandidateScreeningFlag.UNSCREENED_SHORT_RNA.value: sum(
                1 for r in r_members if r.has_unscreened_short_rna
            ),
        }
        comp_has_general_screened_hit = (
            cand_flag_counts[CandidateScreeningFlag.GENERAL_SCREENED_HIT.value] > 0
        )
        comp_has_screened_no_hit = (
            cand_flag_counts[CandidateScreeningFlag.SCREENED_NO_HIT.value] > 0
        )
        comp_has_unassignable = cand_flag_counts[CandidateScreeningFlag.UNASSIGNABLE.value] > 0
        comp_has_unscreened_short_rna = (
            cand_flag_counts[CandidateScreeningFlag.UNSCREENED_SHORT_RNA.value] > 0
        )
        comp_has_candidate_screening_gap = comp_has_unassignable or comp_has_unscreened_short_rna
        comp_all_screened_no_hit = all(_entry_all_chains_screened_no_hit(r) for r in r_members)
        cand_observed = sorted(
            flag for flag, count in cand_flag_counts.items() if count > 0
        )

        # Axis (c): Mandatory conservative H80 RNA-Rfam reference-coverage merge (D1)
        #           H80 protein coverage is tracked separately and NEVER overrides RNA-Rfam!
        ref_counts = {state.value: 0 for state in ReferenceSideCoverage}
        ref_states_set: set[ReferenceSideCoverage] = set()
        for r in r_members:
            ref_counts[r.reference_side_coverage.value] += 1
            ref_states_set.add(r.reference_side_coverage)
        member_worst_ref = worst_reference_coverage(*ref_states_set)
        effective_worst_ref = worst_reference_coverage(
            vcfg.config.global_reference_coverage,
            vcfg.count_derived_reference_coverage,
            *ref_states_set,
        )
        ref_observed = sorted(state for state, count in ref_counts.items() if count > 0)

        # Axis (d): Protected & cross-track audit (with observation disambiguation)
        prot_counts = {state.value: 0 for state in ProtectedAuditStatus}
        prot_obs_counts = {obs.value: 0 for obs in AuditObservationStatus}
        prot_states_set: set[ProtectedAuditStatus] = set()
        for r in r_members:
            prot_counts[r.protected_and_cross_track_audit.value] += 1
            prot_obs_counts[r.protected_audit_observation.value] += 1
            prot_states_set.add(r.protected_and_cross_track_audit)
        comp_has_conflict = prot_counts[ProtectedAuditStatus.CONFLICT.value] > 0
        comp_has_unknown_unproven = prot_counts[ProtectedAuditStatus.UNKNOWN_UNPROVEN.value] > 0
        comp_has_proven_disjoint = prot_counts[ProtectedAuditStatus.PROVEN_DISJOINT.value] > 0
        comp_has_prot_unaudited = prot_obs_counts[AuditObservationStatus.UNAUDITED.value] > 0
        comp_has_prot_missing_edge = prot_obs_counts[AuditObservationStatus.MISSING_EDGE.value] > 0
        comp_has_protected_bridge = (
            ConflictEdgeType.PROTECTED_BRIDGE in comp_bridge_channels[cidx]
            or any(bool(r.protected_bridge_ids) for r in r_members)
        )
        comp_all_proven_disjoint = (
            prot_counts[ProtectedAuditStatus.PROVEN_DISJOINT.value] == len(r_members)
            and prot_obs_counts[AuditObservationStatus.AUDITED_NO_CONFLICT.value] == len(r_members)
            and not comp_has_protected_bridge
        )
        prot_worst = _worst_protected_audit(prot_states_set, comp_has_protected_bridge)
        prot_observed = sorted(state for state, count in prot_counts.items() if count > 0)

        # Axis (e): Card #5 / Card #6 conflict & audit observation
        c56_conflict_ids = [r.entry_id for r in r_members if r.card5_card6_conflict]
        c56_obs_counts = {obs.value: 0 for obs in AuditObservationStatus}
        for r in r_members:
            c56_obs_counts[r.card5_card6_audit_status.value] += 1
        comp_c56_has_conflict = (
            len(c56_conflict_ids) > 0
            or c56_obs_counts[AuditObservationStatus.AUDITED_CONFLICT.value] > 0
        )
        comp_c56_has_unaudited = c56_obs_counts[AuditObservationStatus.UNAUDITED.value] > 0
        comp_c56_has_missing_edge = c56_obs_counts[AuditObservationStatus.MISSING_EDGE.value] > 0
        comp_c56_all_audited_no_conflict = (
            (not comp_c56_has_conflict)
            and c56_obs_counts[AuditObservationStatus.AUDITED_NO_CONFLICT.value] == len(r_members)
        )

        # Stage-1 Universal Hard Quarantine Triggers
        stage1_reasons: list[str] = []
        if vcfg.config.conflict_graph_edge_audit == GraphEdgeAuditStatus.UNAUDITED:
            stage1_reasons.append(QuarantineReason.GRAPH_EDGE_AUDIT_UNAUDITED.value)
        elif vcfg.config.conflict_graph_edge_audit == GraphEdgeAuditStatus.MISSING_EDGE:
            stage1_reasons.append(QuarantineReason.GRAPH_EDGE_AUDIT_MISSING_EDGE.value)
        if has_invalid_or_missing_date:
            stage1_reasons.append(QuarantineReason.INVALID_OR_MISSING_RELEASE_DATE.value)
        if has_unknown_token_count:
            stage1_reasons.append(QuarantineReason.UNKNOWN_OR_MISSING_TOKEN_COUNT.value)
        if has_out_of_window_date:
            stage1_reasons.append(QuarantineReason.OUTSIDE_LOCKED_TIME_WINDOWS.value)
        if is_cross_window_bridge:
            stage1_reasons.append(QuarantineReason.CROSS_TIME_WINDOW_BRIDGE.value)
        if comp_has_conflict:
            stage1_reasons.append(QuarantineReason.PROTECTED_CONFLICT.value)
        if comp_has_protected_bridge:
            stage1_reasons.append(QuarantineReason.PROTECTED_BRIDGE_DETECTED.value)
        if comp_has_unknown_unproven:
            stage1_reasons.append(QuarantineReason.PROTECTED_UNKNOWN_UNPROVEN.value)
        if comp_has_prot_unaudited:
            stage1_reasons.append(QuarantineReason.PROTECTED_AUDIT_UNAUDITED.value)
        if comp_has_prot_missing_edge:
            stage1_reasons.append(QuarantineReason.PROTECTED_AUDIT_MISSING_EDGE.value)
        stage1_reasons = sorted(set(stage1_reasons))

        # Stage-2 Candidate Track Assignment (for Stage-1-clean components)
        candidate_partition: PartitionName | None = None
        if not stage1_reasons:
            sole_window = TimeWindow(windows_present[0])
            if sole_window == TimeWindow.A_TEST_WINDOW:
                candidate_partition = PartitionName.A_TEST
            elif sole_window == TimeWindow.B_TEST_WINDOW:
                candidate_partition = PartitionName.B_TEST
            elif sole_window == TimeWindow.PRE_CUTOFF:
                stage1_clean_pre_cutoff_indices.append(cidx)
            else:
                raise ValueError(f"Unexpected non-quarantined window: {sole_window}")

        cap = vcfg.config.token_cap
        members_le_cap = [
            r.entry_id for r in r_members if r.token_count is not None and r.token_count <= cap
        ]
        members_gt_cap = [
            r.entry_id for r in r_members if r.token_count is not None and r.token_count > cap
        ]
        members_unknown_tok = [r.entry_id for r in r_members if r.token_count is None]
        known_token_counts = [r.token_count for r in r_members if r.token_count is not None]

        clique_edge_sum = sum(sz * (sz - 1) // 2 for _, _, sz in comp_linking_groups[cidx])

        comp_drafts.append(
            {
                "component_id": comp_id,
                "component_uid": comp_uid,
                "canonical_signature": canonical_sig,
                "member_ids": list(members),
                "member_count": len(members),
                "lex_min_member_id": members[0],
                "stage1_quarantine_reasons": stage1_reasons,
                "candidate_partition": candidate_partition,
                "time_windows_present": windows_present,
                "graph_topology": {
                    "explicit_edge_count": len(comp_explicit_pairs[cidx]),
                    "feature_group_bridge_count": len(comp_linking_groups[cidx]),
                    "feature_group_clique_edge_sum": clique_edge_sum,
                    "bridge_channels_present": sorted(c.value for c in comp_bridge_channels[cidx]),
                },
                "token_cap_projection": {
                    "token_cap": cap,
                    "any_member_le_cap": (not has_unknown_token_count) and len(members_le_cap) > 0,
                    "all_members_le_cap": (not has_unknown_token_count) and len(members_gt_cap) == 0,
                    "has_unknown_token_count": has_unknown_token_count,
                    "members_le_cap_count": len(members_le_cap),
                    "members_gt_cap_count": len(members_gt_cap),
                    "members_unknown_token_count": len(members_unknown_tok),
                    "members_le_cap_ids": members_le_cap,
                    "members_gt_cap_ids": members_gt_cap,
                    "members_unknown_token_ids": members_unknown_tok,
                    "min_token_count": min(known_token_counts) if known_token_counts else None,
                    "max_token_count": max(known_token_counts) if known_token_counts else None,
                },
                "axes_component_or": {
                    "known_h80_shared": {
                        "or_value": comp_known_h80_shared,
                        "shared_member_count": len(h80_shared_ids),
                        "shared_member_ids": h80_shared_ids,
                    },
                    "candidate_screening_coverage": {
                        "has_general_screened_hit": comp_has_general_screened_hit,
                        "has_screened_no_hit": comp_has_screened_no_hit,
                        "has_unassignable": comp_has_unassignable,
                        "has_unscreened_short_rna": comp_has_unscreened_short_rna,
                        "has_candidate_screening_gap": comp_has_candidate_screening_gap,
                        "all_screened_no_hit": comp_all_screened_no_hit,
                        "observed_flags": cand_observed,
                        "member_flag_counts": cand_flag_counts,
                    },
                    "reference_side_coverage": {
                        "reference_modality": "H80_RNA_RFAM",
                        "has_complete": ref_counts[ReferenceSideCoverage.COMPLETE.value] > 0,
                        "has_partial": ref_counts[ReferenceSideCoverage.PARTIAL.value] > 0,
                        "has_unknown": ref_counts[ReferenceSideCoverage.UNKNOWN.value] > 0,
                        "all_complete": (
                            ref_counts[ReferenceSideCoverage.COMPLETE.value] == len(r_members)
                        ),
                        "member_worst_status": member_worst_ref.value,
                        "count_derived_status": vcfg.count_derived_reference_coverage.value,
                        "global_configured_status": (
                            vcfg.config.global_reference_coverage.value
                            if vcfg.config.global_reference_coverage is not None
                            else None
                        ),
                        "effective_worst_status": effective_worst_ref.value,
                        "h80_protein_effective_status": vcfg.effective_h80_protein_coverage.value,
                        "h80_protein_never_overrides_rna_rfam": True,
                        "observed_states": ref_observed,
                        "member_counts": ref_counts,
                    },
                    "protected_and_cross_track_audit": {
                        "has_proven_disjoint": comp_has_proven_disjoint,
                        "has_conflict": comp_has_conflict,
                        "has_unknown_unproven": comp_has_unknown_unproven,
                        "has_protected_bridge": comp_has_protected_bridge,
                        "has_unaudited": comp_has_prot_unaudited,
                        "has_missing_edge": comp_has_prot_missing_edge,
                        "all_proven_disjoint": comp_all_proven_disjoint,
                        "worst_status": prot_worst.value,
                        "observed_states": prot_observed,
                        "member_counts": prot_counts,
                        "observation_counts": prot_obs_counts,
                    },
                    "card5_card6_audit": {
                        "has_conflict": comp_c56_has_conflict,
                        "conflict_member_ids": c56_conflict_ids,
                        "has_unaudited": comp_c56_has_unaudited,
                        "has_missing_edge": comp_c56_has_missing_edge,
                        "all_audited_no_conflict": comp_c56_all_audited_no_conflict,
                        "observation_counts": c56_obs_counts,
                    },
                    "h80_vs_unscreened_short_rna_pair": [
                        comp_known_h80_shared,
                        comp_has_unscreened_short_rna,
                    ],
                    "h80_vs_candidate_screening_gap_pair": [
                        comp_known_h80_shared,
                        comp_has_candidate_screening_gap,
                    ],
                    "general_hit_vs_unscreened_short_rna_pair": [
                        comp_has_general_screened_hit,
                        comp_has_unscreened_short_rna,
                    ],
                    "h80_vs_general_screened_hit_pair": [
                        comp_known_h80_shared,
                        comp_has_general_screened_hit,
                    ],
                },
                "dev_split_assignment": None,
            }
        )

    # -------------------------------------------------------------------------
    # STEP 4 (Stage 2 cont.): Pre-locked SHA-256 hash-order split for PRE_CUTOFF
    #         Runs BEFORE Stage-3 Track B hard boundaries so quarantined B_DEV
    #         components NEVER shift A_DEV or transfer to A_DEV!
    # -------------------------------------------------------------------------
    salt = vcfg.config.dev_split_salt
    pre_cutoff_ranked: list[tuple[str, str, int]] = []
    for cidx in stage1_clean_pre_cutoff_indices:
        sig = comp_drafts[cidx]["canonical_signature"]
        digest = hashlib.sha256(
            f"PHASE7_DEV_SPLIT_V3|{salt}|{sig}".encode("utf-8")
        ).hexdigest()
        pre_cutoff_ranked.append((digest, sig, cidx))

    pre_cutoff_ranked.sort(key=lambda item: (item[0], item[1]))
    total_clean_pre = len(pre_cutoff_ranked)
    n_a_dev = (
        total_clean_pre * vcfg.config.a_dev_ratio_numerator
    ) // vcfg.config.a_dev_ratio_denominator

    for rank, (digest, _sig, cidx) in enumerate(pre_cutoff_ranked):
        assigned = PartitionName.A_DEV if rank < n_a_dev else PartitionName.B_DEV
        comp_drafts[cidx]["candidate_partition"] = assigned
        comp_drafts[cidx]["dev_split_assignment"] = {
            "dev_split_hash": digest,
            "dev_split_rank": rank,
            "total_stage1_clean_pre_cutoff_components": total_clean_pre,
            "a_dev_cutoff_rank_exclusive": n_a_dev,
            "assigned_candidate_partition": assigned.value,
        }

    # -------------------------------------------------------------------------
    # STEP 5: Stage-3 Per-Partition Hard-Exclusion Audit + Strict-RNA-Unseen +
    #         Single Locked Enrollment Rule (ANY_MEMBER_LE_CAP_LEX_MIN)
    # -------------------------------------------------------------------------
    components_out: list[dict[str, Any]] = []
    entry_comp_lookup: dict[str, dict[str, Any]] = {}

    for comp in comp_drafts:
        stage1_reasons: list[str] = list(comp["stage1_quarantine_reasons"])
        cand_part: PartitionName | None = comp["candidate_partition"]
        axes = comp["axes_component_or"]
        h80_or = axes["known_h80_shared"]["or_value"]
        cand_or = axes["candidate_screening_coverage"]
        ref_or = axes["reference_side_coverage"]
        prot_or = axes["protected_and_cross_track_audit"]
        c56_or = axes["card5_card6_audit"]
        windows_present = comp["time_windows_present"]

        # Pre-compute strict-RNA-unseen reasons (EXCLUDED > UNDECIDABLE > ELIGIBLE)
        excl_reasons: list[str] = []
        if cand_part in (PartitionName.A_DEV, PartitionName.B_DEV) or (
            len(windows_present) == 1 and windows_present[0] == TimeWindow.PRE_CUTOFF.value
        ):
            excl_reasons.append("PRE_CUTOFF_DEV_PARTITION")
        if QuarantineReason.OUTSIDE_LOCKED_TIME_WINDOWS.value in stage1_reasons:
            excl_reasons.append("OUTSIDE_LOCKED_TIME_WINDOWS")
        if QuarantineReason.CROSS_TIME_WINDOW_BRIDGE.value in stage1_reasons:
            excl_reasons.append("CROSS_TIME_WINDOW_BRIDGE")
        if h80_or:
            excl_reasons.append("KNOWN_H80_SHARED")
        if cand_or["has_general_screened_hit"]:
            excl_reasons.append("CANDIDATE_GENERAL_SCREENED_HIT")
        if prot_or["has_conflict"]:
            excl_reasons.append("PROTECTED_CONFLICT")
        if prot_or["has_protected_bridge"]:
            excl_reasons.append("PROTECTED_BRIDGE_DETECTED")
        if (
            len(windows_present) == 1
            and windows_present[0] == TimeWindow.B_TEST_WINDOW.value
            and c56_or["has_conflict"]
        ):
            excl_reasons.append("TRACK_B_CARD5_CARD6_CONFLICT")

        undec_reasons: list[str] = []
        if QuarantineReason.GRAPH_EDGE_AUDIT_UNAUDITED.value in stage1_reasons:
            undec_reasons.append("GRAPH_EDGE_AUDIT_UNAUDITED")
        if QuarantineReason.GRAPH_EDGE_AUDIT_MISSING_EDGE.value in stage1_reasons:
            undec_reasons.append("GRAPH_EDGE_AUDIT_MISSING_EDGE")
        if QuarantineReason.INVALID_OR_MISSING_RELEASE_DATE.value in stage1_reasons:
            undec_reasons.append("INVALID_OR_MISSING_RELEASE_DATE")
        if QuarantineReason.UNKNOWN_OR_MISSING_TOKEN_COUNT.value in stage1_reasons:
            undec_reasons.append("UNKNOWN_OR_MISSING_TOKEN_COUNT")
        if prot_or["has_unknown_unproven"]:
            undec_reasons.append("PROTECTED_UNKNOWN_UNPROVEN")
        if prot_or["has_unaudited"]:
            undec_reasons.append("PROTECTED_AUDIT_UNAUDITED")
        if prot_or["has_missing_edge"]:
            undec_reasons.append("PROTECTED_AUDIT_MISSING_EDGE")
        if cand_or["has_unscreened_short_rna"]:
            undec_reasons.append("CANDIDATE_UNSCREENED_SHORT_RNA")
        if cand_or["has_unassignable"]:
            undec_reasons.append("CANDIDATE_UNASSIGNABLE")
        if ref_or["effective_worst_status"] == ReferenceSideCoverage.PARTIAL.value:
            undec_reasons.append("REFERENCE_COVERAGE_PARTIAL")
        elif ref_or["effective_worst_status"] == ReferenceSideCoverage.UNKNOWN.value:
            undec_reasons.append("REFERENCE_COVERAGE_UNKNOWN")

        # Stage-3 Per-Partition Hard-Exclusion Audit
        stage3_reasons: list[str] = []
        if stage1_reasons:
            final_partition = PartitionName.QUARANTINED
            q_stage = QuarantineStage.STAGE1_UNIVERSAL_HARD_BOUNDARY
        else:
            if cand_part is None:
                raise ValueError(
                    f"Stage-1-clean component {comp['component_id']} missing candidate partition"
                )
            if cand_part in (PartitionName.B_TEST, PartitionName.B_DEV):
                # Synchronized with Track B1 V3: H80, Card #5, Card #6 are HARD boundaries
                # on BOTH B_DEV AND B_TEST (0 transfer to Track A, 0 shift of A_DEV)
                if h80_or:
                    stage3_reasons.append(QuarantineReason.TRACK_B_KNOWN_H80_SHARED.value)
                if ref_or["effective_worst_status"] != ReferenceSideCoverage.COMPLETE.value:
                    stage3_reasons.append(
                        QuarantineReason.TRACK_B_H80_REFERENCE_COVERAGE_INCOMPLETE.value
                    )
                if (
                    vcfg.h80_protein_explicitly_configured
                    and vcfg.effective_h80_protein_coverage != ReferenceSideCoverage.COMPLETE
                ):
                    stage3_reasons.append(
                        QuarantineReason.TRACK_B_H80_PROTEIN_REFERENCE_COVERAGE_INCOMPLETE.value
                    )
                    undec_reasons.append("TRACK_B_H80_PROTEIN_REFERENCE_COVERAGE_INCOMPLETE")
                if c56_or["has_conflict"]:
                    stage3_reasons.append(QuarantineReason.TRACK_B_CARD5_CARD6_CONFLICT.value)
                    excl_reasons.append("TRACK_B_CARD5_CARD6_CONFLICT")
                if c56_or["has_unaudited"]:
                    stage3_reasons.append(
                        QuarantineReason.TRACK_B_CARD5_CARD6_AUDIT_UNAUDITED.value
                    )
                    undec_reasons.append("TRACK_B_CARD5_CARD6_AUDIT_UNAUDITED")
                if c56_or["has_missing_edge"]:
                    stage3_reasons.append(
                        QuarantineReason.TRACK_B_CARD5_CARD6_AUDIT_MISSING_EDGE.value
                    )
                    undec_reasons.append("TRACK_B_CARD5_CARD6_AUDIT_MISSING_EDGE")
            elif cand_part == PartitionName.A_TEST and vcfg.config.a_test_strict_rna_unseen_mode:
                if excl_reasons:
                    stage3_reasons.append(QuarantineReason.A_TEST_STRICT_RNA_UNSEEN_EXCLUDED.value)
                elif undec_reasons:
                    stage3_reasons.append(
                        QuarantineReason.A_TEST_STRICT_RNA_UNSEEN_UNDECIDABLE.value
                    )

            stage3_reasons = sorted(set(stage3_reasons))
            if stage3_reasons:
                final_partition = PartitionName.QUARANTINED
                q_stage = QuarantineStage.STAGE3_TRACK_HARD_BOUNDARY
            else:
                final_partition = cand_part
                q_stage = QuarantineStage.NONE

        all_quarantine_reasons = sorted(set(stage1_reasons) | set(stage3_reasons))

        excl_reasons = sorted(set(excl_reasons))
        undec_reasons = sorted(set(undec_reasons))
        if excl_reasons:
            strict_status = StrictRnaUnseenStatus.EXCLUDED
        elif undec_reasons:
            strict_status = StrictRnaUnseenStatus.UNDECIDABLE
        else:
            if final_partition not in (PartitionName.A_TEST, PartitionName.B_TEST):
                raise ValueError(
                    f"Strict-RNA-unseen ELIGIBLE requires clean A_TEST or B_TEST, got {final_partition.value}"
                )
            if not cand_or["all_screened_no_hit"]:
                raise ValueError(
                    f"Strict-RNA-unseen ELIGIBLE requires all_screened_no_hit=True on {comp['component_id']}"
                )
            strict_status = StrictRnaUnseenStatus.ELIGIBLE

        is_eligible_component = final_partition != PartitionName.QUARANTINED
        le_cap_ids = comp["token_cap_projection"]["members_le_cap_ids"]
        any_le_cap = comp["token_cap_projection"]["any_member_le_cap"]

        if not is_eligible_component:
            enrolled_under_cap = False
            enrolled_rep_id: str | None = None
            enrollment_excluded_reason: str | None = "QUARANTINED"
        elif any_le_cap:
            enrolled_under_cap = True
            enrolled_rep_id = le_cap_ids[0]
            enrollment_excluded_reason = None
        else:
            enrolled_under_cap = False
            enrolled_rep_id = None
            enrollment_excluded_reason = "NO_MEMBER_LE_TOKEN_CAP"

        comp_record = {
            "component_id": comp["component_id"],
            "component_uid": comp["component_uid"],
            "partition": final_partition.value,
            "candidate_partition_before_track_hard_audit": (
                cand_part.value if cand_part is not None else None
            ),
            "quarantine_stage": q_stage.value,
            "transferred_from_quarantined_track": False,
            "is_eligible_component": is_eligible_component,
            "member_ids": comp["member_ids"],
            "member_count": comp["member_count"],
            "lex_min_member_id": comp["lex_min_member_id"],
            "enrollment": {
                "enrollment_rule": ENROLLMENT_RULE,
                "enrolled_under_token_cap": enrolled_under_cap,
                "enrolled_representative_entry_id": enrolled_rep_id,
                "representative_locked_on_enrollment": enrolled_rep_id is not None,
                "post_enrollment_substitution_allowed": False,
                "enrollment_excluded_reason": enrollment_excluded_reason,
                "enrolled_dev_target_ids": (
                    list(le_cap_ids)
                    if (
                        enrolled_under_cap
                        and final_partition in (PartitionName.A_DEV, PartitionName.B_DEV)
                    )
                    else []
                ),
            },
            "quarantine_reasons": all_quarantine_reasons,
            "stage1_quarantine_reasons": stage1_reasons,
            "stage3_track_hard_quarantine_reasons": stage3_reasons,
            "time_windows_present": windows_present,
            "graph_topology": comp["graph_topology"],
            "token_cap_projection": comp["token_cap_projection"],
            "axes_component_or": axes,
            "strict_rna_unseen": {
                "status": strict_status.value,
                "exclusion_reasons": excl_reasons,
                "uncertainty_flags": undec_reasons,
                "rfam_overlap_absence_proven": strict_status == StrictRnaUnseenStatus.ELIGIBLE,
                "absence_claimed": strict_status == StrictRnaUnseenStatus.ELIGIBLE,
            },
            "dev_split_assignment": comp["dev_split_assignment"],
        }
        components_out.append(comp_record)
        for mid in comp["member_ids"]:
            entry_comp_lookup[mid] = comp_record

    # -------------------------------------------------------------------------
    # STEP 6: Entry-Level Output Records & Restored V1 Three-Count Tables
    #         (1) risk_axis_counts_entry_level                       [N_entries]
    #         (2) risk_axis_counts_component_or.by_component         [N_components]
    #         (3) risk_axis_counts_component_or.by_member_inherited_component_or [N_entries]
    # -------------------------------------------------------------------------
    n_entries_total = len(all_entry_ids)
    n_components_total = len(components_out)
    entries_out: list[dict[str, Any]] = []

    entry_axis_counts = {
        "denominator_symbol": "N_entries",
        "denominator_value": n_entries_total,
        "known_h80_shared": {"true": 0, "false": 0},
        "candidate_screening_flag_counts": {f.value: 0 for f in CandidateScreeningFlag},
        "candidate_screening_multi_flag_entry_count": 0,
        "reference_side_coverage_raw": {s.value: 0 for s in ReferenceSideCoverage},
        "reference_side_coverage_effective": {s.value: 0 for s in ReferenceSideCoverage},
        "protected_and_cross_track_audit": {s.value: 0 for s in ProtectedAuditStatus},
        "protected_audit_observation": {s.value: 0 for s in AuditObservationStatus},
        "card5_card6_conflict": {"true": 0, "false": 0},
        "card5_card6_audit_status": {s.value: 0 for s in AuditObservationStatus},
        "h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
        "general_hit_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_general_screened_hit_2x2": _empty_2x2(),
        "strict_rna_unseen_entry_level": {s.value: 0 for s in StrictRnaUnseenStatus},
    }
    entry_axis_by_partition = {
        p.value: {
            "entry_count": 0,
            "known_h80_shared": {"true": 0, "false": 0},
            "h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
            "h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
            "general_hit_vs_unscreened_short_rna_2x2": _empty_2x2(),
            "h80_vs_general_screened_hit_2x2": _empty_2x2(),
            "strict_rna_unseen_entry_level": {s.value: 0 for s in StrictRnaUnseenStatus},
        }
        for p in PartitionName
    }

    for eid in all_entry_ids:
        vrec = validated_by_id[eid]
        rec = vrec.record
        comp_rec = entry_comp_lookup[eid]
        part = comp_rec["partition"]

        active_flags = _entry_active_screening_flags(rec)
        entry_screening_gap = rec.has_unassignable or rec.has_unscreened_short_rna
        entry_all_no_hit = _entry_all_chains_screened_no_hit(rec)
        entry_eff_ref = worst_reference_coverage(
            vcfg.config.global_reference_coverage,
            vcfg.count_derived_reference_coverage,
            rec.reference_side_coverage,
        )
        entry_strict_status, entry_excl_reasons, entry_undec_reasons = (
            _classify_entry_strict_rna_unseen(vrec, vcfg)
        )

        entry_axis_counts["known_h80_shared"]["true" if rec.known_h80_shared else "false"] += 1
        for fl in active_flags:
            entry_axis_counts["candidate_screening_flag_counts"][fl] += 1
        if len(active_flags) > 1:
            entry_axis_counts["candidate_screening_multi_flag_entry_count"] += 1
        entry_axis_counts["reference_side_coverage_raw"][rec.reference_side_coverage.value] += 1
        entry_axis_counts["reference_side_coverage_effective"][entry_eff_ref.value] += 1
        entry_axis_counts["protected_and_cross_track_audit"][
            rec.protected_and_cross_track_audit.value
        ] += 1
        entry_axis_counts["protected_audit_observation"][
            rec.protected_audit_observation.value
        ] += 1
        entry_axis_counts["card5_card6_conflict"][
            "true" if rec.card5_card6_conflict else "false"
        ] += 1
        entry_axis_counts["card5_card6_audit_status"][rec.card5_card6_audit_status.value] += 1

        pk_h80_short = _pair_key(rec.known_h80_shared, rec.has_unscreened_short_rna)
        pk_h80_gap = _pair_key(rec.known_h80_shared, entry_screening_gap)
        pk_gen_short = _pair_key(rec.has_general_screened_hit, rec.has_unscreened_short_rna)
        pk_h80_gen = _pair_key(rec.known_h80_shared, rec.has_general_screened_hit)

        entry_axis_counts["h80_vs_unscreened_short_rna_2x2"][pk_h80_short] += 1
        entry_axis_counts["h80_vs_candidate_screening_gap_2x2"][pk_h80_gap] += 1
        entry_axis_counts["general_hit_vs_unscreened_short_rna_2x2"][pk_gen_short] += 1
        entry_axis_counts["h80_vs_general_screened_hit_2x2"][pk_h80_gen] += 1
        entry_axis_counts["strict_rna_unseen_entry_level"][entry_strict_status.value] += 1

        pb = entry_axis_by_partition[part]
        pb["entry_count"] += 1
        pb["known_h80_shared"]["true" if rec.known_h80_shared else "false"] += 1
        pb["h80_vs_unscreened_short_rna_2x2"][pk_h80_short] += 1
        pb["h80_vs_candidate_screening_gap_2x2"][pk_h80_gap] += 1
        pb["general_hit_vs_unscreened_short_rna_2x2"][pk_gen_short] += 1
        pb["h80_vs_general_screened_hit_2x2"][pk_h80_gen] += 1
        pb["strict_rna_unseen_entry_level"][entry_strict_status.value] += 1

        le_cap_val: bool | None = (
            rec.token_count <= vcfg.config.token_cap if rec.token_count is not None else None
        )

        entries_out.append(
            {
                "entry_id": eid,
                "release_date": rec.release_date,
                "time_window": vrec.time_window.value,
                "token_count": rec.token_count,
                "le_token_cap": le_cap_val,
                "component_id": comp_rec["component_id"],
                "component_uid": comp_rec["component_uid"],
                "partition": part,
                "is_global_lex_min_member": (comp_rec["lex_min_member_id"] == eid),
                "is_enrolled_representative": (
                    comp_rec["enrollment"]["enrolled_representative_entry_id"] == eid
                ),
                "axes_entry_level": {
                    "known_h80_shared": rec.known_h80_shared,
                    "candidate_screening_coverage": {
                        "has_general_screened_hit": rec.has_general_screened_hit,
                        "has_screened_no_hit": rec.has_screened_no_hit,
                        "has_unassignable": rec.has_unassignable,
                        "has_unscreened_short_rna": rec.has_unscreened_short_rna,
                        "has_candidate_screening_gap": entry_screening_gap,
                        "all_chains_screened_no_hit": entry_all_no_hit,
                        "active_flags": active_flags,
                        "is_multi_flag_entry": len(active_flags) > 1,
                    },
                    "reference_side_coverage": {
                        "reference_modality": "H80_RNA_RFAM",
                        "raw_member_status": rec.reference_side_coverage.value,
                        "effective_status": entry_eff_ref.value,
                    },
                    "protected_and_cross_track_audit": {
                        "status": rec.protected_and_cross_track_audit.value,
                        "observation": rec.protected_audit_observation.value,
                        "provenance_manifest_sha256": rec.provenance_manifest_sha256,
                        "dedup_evidence_id": rec.dedup_evidence_id,
                    },
                    "card5_card6_audit": {
                        "conflict": rec.card5_card6_conflict,
                        "audit_status": rec.card5_card6_audit_status.value,
                    },
                    "h80_vs_unscreened_short_rna_pair": [
                        rec.known_h80_shared,
                        rec.has_unscreened_short_rna,
                    ],
                    "h80_vs_candidate_screening_gap_pair": [
                        rec.known_h80_shared,
                        entry_screening_gap,
                    ],
                    "general_hit_vs_unscreened_short_rna_pair": [
                        rec.has_general_screened_hit,
                        rec.has_unscreened_short_rna,
                    ],
                    "h80_vs_general_screened_hit_pair": [
                        rec.known_h80_shared,
                        rec.has_general_screened_hit,
                    ],
                    "strict_rna_unseen_entry_level": {
                        "status": entry_strict_status.value,
                        "exclusion_reasons": entry_excl_reasons,
                        "uncertainty_flags": entry_undec_reasons,
                    },
                },
                "inherited_component_or_strict_rna_unseen": comp_rec["strict_rna_unseen"]["status"],
            }
        )

    comp_or_by_component = {
        "count_granularity": "COMPONENT_WIDE_OR",
        "denominator_symbol": "N_components",
        "denominator_value": n_components_total,
        "description": (
            "Each connected component counted once by its component-wide OR flags "
            "(denominator = N_components)."
        ),
        "known_h80_shared": {"true": 0, "false": 0},
        "candidate_screening_or_flags": {
            "has_general_screened_hit": 0,
            "has_screened_no_hit": 0,
            "has_unassignable": 0,
            "has_unscreened_short_rna": 0,
            "has_candidate_screening_gap": 0,
            "all_screened_no_hit": 0,
        },
        "reference_side_coverage_effective_worst": {s.value: 0 for s in ReferenceSideCoverage},
        "reference_side_or_flags": {
            "has_complete": 0,
            "has_partial": 0,
            "has_unknown": 0,
            "all_complete": 0,
        },
        "protected_audit_worst": {s.value: 0 for s in ProtectedAuditStatus},
        "protected_audit_or_flags": {
            "has_proven_disjoint": 0,
            "has_conflict": 0,
            "has_unknown_unproven": 0,
            "has_protected_bridge": 0,
            "has_unaudited": 0,
            "has_missing_edge": 0,
            "all_proven_disjoint": 0,
        },
        "card5_card6_or_flags": {
            "has_conflict": 0,
            "has_unaudited": 0,
            "has_missing_edge": 0,
            "all_audited_no_conflict": 0,
        },
        "h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
        "general_hit_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_general_screened_hit_2x2": _empty_2x2(),
        "strict_rna_unseen": {s.value: 0 for s in StrictRnaUnseenStatus},
    }
    comp_or_by_inherited_entries = {
        "count_granularity": "MEMBER_INHERITED_COMPONENT_WIDE_OR",
        "denominator_symbol": "N_entries",
        "denominator_value": n_entries_total,
        "description": (
            "Each entry counted using its enclosing component's component-wide OR flags "
            "(denominator = N_entries)."
        ),
        "known_h80_shared": {"true": 0, "false": 0},
        "candidate_screening_or_flags": {
            "has_general_screened_hit": 0,
            "has_screened_no_hit": 0,
            "has_unassignable": 0,
            "has_unscreened_short_rna": 0,
            "has_candidate_screening_gap": 0,
            "all_screened_no_hit": 0,
        },
        "reference_side_coverage_effective_worst": {s.value: 0 for s in ReferenceSideCoverage},
        "protected_audit_worst": {s.value: 0 for s in ProtectedAuditStatus},
        "card5_card6_or_flags": {
            "has_conflict": 0,
            "has_unaudited": 0,
            "has_missing_edge": 0,
            "all_audited_no_conflict": 0,
        },
        "h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
        "general_hit_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_general_screened_hit_2x2": _empty_2x2(),
        "strict_rna_unseen": {s.value: 0 for s in StrictRnaUnseenStatus},
    }
    comp_or_by_partition = {
        p.value: {
            "component_count": 0,
            "entry_count": 0,
            "by_component_h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
            "by_component_h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
            "by_component_general_hit_vs_unscreened_short_rna_2x2": _empty_2x2(),
            "by_component_h80_vs_general_screened_hit_2x2": _empty_2x2(),
            "by_member_inherited_h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
            "by_member_inherited_h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
            "by_component_strict_rna_unseen": {s.value: 0 for s in StrictRnaUnseenStatus},
        }
        for p in PartitionName
    }

    quarantine_breakdown = {
        q.value: {"component_count": 0, "entry_count": 0} for q in QuarantineReason
    }

    # -------------------------------------------------------------------------
    # STEP 7: Per-Partition Enrollment & Distinct Enrolled-Weight Accounting
    #         (G_dev_enrolled / G_test_enrolled, n_enrolled, W_enrolled_fam, W_enrolled_tgt)
    #         Explicitly separate from downstream Track B1 active-fit weights
    #         (G_fit_active, n_fit_active(f), W_fit_fam, W_fit_tgt) + G == 0 exception!
    # -------------------------------------------------------------------------
    partitions_summary: dict[str, Any] = {}
    for p in PartitionName:
        p_comps = [c for c in components_out if c["partition"] == p.value]
        p_entry_ids = sorted(mid for c in p_comps for mid in c["member_ids"])
        p_comp_ids = [c["component_id"] for c in p_comps]
        enrolled_comps = [c for c in p_comps if c["enrollment"]["enrolled_under_token_cap"]]
        over_cap_comps = [
            c
            for c in p_comps
            if (p != PartitionName.QUARANTINED) and (not c["enrollment"]["enrolled_under_token_cap"])
        ]
        all_le_comps = [c for c in p_comps if c["token_cap_projection"]["all_members_le_cap"]]

        enrolled_reps = sorted(
            c["enrollment"]["enrolled_representative_entry_id"]
            for c in enrolled_comps
            if c["enrollment"]["enrolled_representative_entry_id"] is not None
        )

        g_enrolled = len(enrolled_comps)
        is_dev_partition = p in (PartitionName.A_DEV, PartitionName.B_DEV)
        is_test_partition = p in (PartitionName.A_TEST, PartitionName.B_TEST)

        if p == PartitionName.QUARANTINED:
            weighting_mode = "QUARANTINED_ZERO_WEIGHT"
            denom_symbol = "QUARANTINED_ZERO_DENOMINATOR"
            weight_status = "QUARANTINED_ZERO_WEIGHT"
            zero_family_triggered = False
        elif is_dev_partition:
            weighting_mode = "MULTI_TARGET_ENROLLED_DEV_EQUAL_FAMILY_WEIGHT"
            denom_symbol = "G_dev_enrolled"
            weight_status = (
                "NORMALIZED_SUM_TO_1" if g_enrolled > 0 else "ZERO_ENROLLED_FAMILIES_NO_WEIGHTS"
            )
            zero_family_triggered = g_enrolled == 0
        else:
            weighting_mode = "SINGLE_LOCKED_REPRESENTATIVE_PER_COMPONENT"
            denom_symbol = "G_test_enrolled"
            weight_status = (
                "NORMALIZED_SUM_TO_1" if g_enrolled > 0 else "ZERO_ENROLLED_FAMILIES_NO_WEIGHTS"
            )
            zero_family_triggered = g_enrolled == 0

        component_weights: list[dict[str, Any]] = []
        if p != PartitionName.QUARANTINED and g_enrolled > 0:
            for c in enrolled_comps:
                if is_dev_partition:
                    enrolled_targets = list(c["enrollment"]["enrolled_dev_target_ids"])
                else:
                    rep_id = c["enrollment"]["enrolled_representative_entry_id"]
                    enrolled_targets = [rep_id] if rep_id is not None else []
                n_enrolled_f = len(enrolled_targets)
                if n_enrolled_f < 1:
                    raise ValueError(
                        f"Internal error: enrolled component {c['component_id']} has 0 enrolled targets"
                    )
                component_weights.append(
                    {
                        "component_id": c["component_id"],
                        "lex_min_member_id": c["lex_min_member_id"],
                        "enrolled_representative_entry_id": c["enrollment"][
                            "enrolled_representative_entry_id"
                        ],
                        "enrolled_target_ids": enrolled_targets,
                        "n_enrolled": n_enrolled_f,
                        "W_enrolled_fam": _rational_dict(1, g_enrolled),
                        "W_enrolled_tgt": _rational_dict(1, g_enrolled * n_enrolled_f),
                        "downstream_active_fit_weights_not_computed_in_registry": True,
                    }
                )

        partitions_summary[p.value] = {
            "component_count": len(p_comps),
            "entry_count": len(p_entry_ids),
            "component_ids": p_comp_ids,
            "entry_ids": p_entry_ids,
            "global_lex_min_member_ids": [c["lex_min_member_id"] for c in p_comps],
            "enrolled_representative_entry_ids": enrolled_reps,
            "enrollment_and_weighting": {
                "enrollment_rule": ENROLLMENT_RULE,
                "token_cap": vcfg.config.token_cap,
                "weighting_mode": weighting_mode,
                "enrolled_denominator_symbol": denom_symbol,
                "G_dev_enrolled": g_enrolled if is_dev_partition else None,
                "G_test_enrolled": g_enrolled if is_test_partition else None,
                "enrolled_components_count": g_enrolled,
                "enrolled_weight_status": weight_status,
                "zero_family_exception_triggered": zero_family_triggered,
                "post_enrollment_substitution_allowed": False,
                "total_global_components": len(p_comps),
                "not_enrolled_over_token_cap_components_count": len(over_cap_comps),
                "not_enrolled_over_token_cap_component_ids": [
                    c["component_id"] for c in over_cap_comps
                ],
                "enrolled_component_ids": [c["component_id"] for c in enrolled_comps],
                "enrolled_representative_entry_ids": enrolled_reps,
                "eligible_le_cap_entries_count": sum(
                    c["token_cap_projection"]["members_le_cap_count"] for c in enrolled_comps
                ),
                "all_members_le_cap_audit_component_count": len(all_le_comps),
                "all_members_le_cap_audit_component_ids": [
                    c["component_id"] for c in all_le_comps
                ],
                "weight_notation_contract": {
                    "registry_enrolled_symbols": {
                        "family_denominator": denom_symbol,
                        "target_count_per_family": "n_enrolled(f)",
                        "family_weight": "W_enrolled_fam",
                        "target_weight": "W_enrolled_tgt",
                    },
                    "downstream_track_b1_active_fit_symbols": {
                        "family_denominator": "G_fit_active",
                        "target_count_per_family": "n_fit_active(f)",
                        "family_weight": "W_fit_fam",
                        "target_weight": "W_fit_tgt",
                        "computed_in_stage0_registry": False,
                        "computed_only_downstream_after_supervision_binding": True,
                    },
                    "zero_family_exception_rule": (
                        "When G_dev_enrolled == 0 or G_test_enrolled == 0, component_weights is [] "
                        "with zero division (enrolled_weight_status='ZERO_ENROLLED_FAMILIES_NO_WEIGHTS'); "
                        "downstream Track B1 halts fail-closed on G_fit_active == 0 (STOP_AT_ADAPTER) "
                        "while preserving planned enrolled denominators."
                    ),
                },
                "component_weights": component_weights,
            },
        }

    for c in components_out:
        mcount = c["member_count"]
        part = c["partition"]
        axes = c["axes_component_or"]
        h80_flag = axes["known_h80_shared"]["or_value"]
        cand = axes["candidate_screening_coverage"]
        ref = axes["reference_side_coverage"]
        prot = axes["protected_and_cross_track_audit"]
        c56 = axes["card5_card6_audit"]
        strict_st = c["strict_rna_unseen"]["status"]

        comp_or_by_component["known_h80_shared"]["true" if h80_flag else "false"] += 1
        for flag_key in comp_or_by_component["candidate_screening_or_flags"]:
            if cand[flag_key]:
                comp_or_by_component["candidate_screening_or_flags"][flag_key] += 1
        comp_or_by_component["reference_side_coverage_effective_worst"][
            ref["effective_worst_status"]
        ] += 1
        for flag_key in comp_or_by_component["reference_side_or_flags"]:
            if ref[flag_key]:
                comp_or_by_component["reference_side_or_flags"][flag_key] += 1
        comp_or_by_component["protected_audit_worst"][prot["worst_status"]] += 1
        for flag_key in comp_or_by_component["protected_audit_or_flags"]:
            if prot[flag_key]:
                comp_or_by_component["protected_audit_or_flags"][flag_key] += 1
        for flag_key in comp_or_by_component["card5_card6_or_flags"]:
            if c56[flag_key]:
                comp_or_by_component["card5_card6_or_flags"][flag_key] += 1

        pk_h80_short = _pair_key(h80_flag, cand["has_unscreened_short_rna"])
        pk_h80_gap = _pair_key(h80_flag, cand["has_candidate_screening_gap"])
        pk_gen_short = _pair_key(cand["has_general_screened_hit"], cand["has_unscreened_short_rna"])
        pk_h80_gen = _pair_key(h80_flag, cand["has_general_screened_hit"])

        comp_or_by_component["h80_vs_unscreened_short_rna_2x2"][pk_h80_short] += 1
        comp_or_by_component["h80_vs_candidate_screening_gap_2x2"][pk_h80_gap] += 1
        comp_or_by_component["general_hit_vs_unscreened_short_rna_2x2"][pk_gen_short] += 1
        comp_or_by_component["h80_vs_general_screened_hit_2x2"][pk_h80_gen] += 1
        comp_or_by_component["strict_rna_unseen"][strict_st] += 1

        comp_or_by_inherited_entries["known_h80_shared"][
            "true" if h80_flag else "false"
        ] += mcount
        for flag_key in comp_or_by_inherited_entries["candidate_screening_or_flags"]:
            if cand[flag_key]:
                comp_or_by_inherited_entries["candidate_screening_or_flags"][flag_key] += mcount
        comp_or_by_inherited_entries["reference_side_coverage_effective_worst"][
            ref["effective_worst_status"]
        ] += mcount
        comp_or_by_inherited_entries["protected_audit_worst"][prot["worst_status"]] += mcount
        for flag_key in comp_or_by_inherited_entries["card5_card6_or_flags"]:
            if c56[flag_key]:
                comp_or_by_inherited_entries["card5_card6_or_flags"][flag_key] += mcount
        comp_or_by_inherited_entries["h80_vs_unscreened_short_rna_2x2"][pk_h80_short] += mcount
        comp_or_by_inherited_entries["h80_vs_candidate_screening_gap_2x2"][pk_h80_gap] += mcount
        comp_or_by_inherited_entries["general_hit_vs_unscreened_short_rna_2x2"][
            pk_gen_short
        ] += mcount
        comp_or_by_inherited_entries["h80_vs_general_screened_hit_2x2"][pk_h80_gen] += mcount
        comp_or_by_inherited_entries["strict_rna_unseen"][strict_st] += mcount

        cp = comp_or_by_partition[part]
        cp["component_count"] += 1
        cp["entry_count"] += mcount
        cp["by_component_h80_vs_unscreened_short_rna_2x2"][pk_h80_short] += 1
        cp["by_component_h80_vs_candidate_screening_gap_2x2"][pk_h80_gap] += 1
        cp["by_component_general_hit_vs_unscreened_short_rna_2x2"][pk_gen_short] += 1
        cp["by_component_h80_vs_general_screened_hit_2x2"][pk_h80_gen] += 1
        cp["by_member_inherited_h80_vs_unscreened_short_rna_2x2"][pk_h80_short] += mcount
        cp["by_member_inherited_h80_vs_candidate_screening_gap_2x2"][pk_h80_gap] += mcount
        cp["by_component_strict_rna_unseen"][strict_st] += 1

        for qr in c["quarantine_reasons"]:
            quarantine_breakdown[qr]["component_count"] += 1
            quarantine_breakdown[qr]["entry_count"] += mcount

    def _summarize_strict_subset(subset_comps: list[dict[str, Any]]) -> dict[str, Any]:
        elig = [
            c
            for c in subset_comps
            if c["strict_rna_unseen"]["status"] == StrictRnaUnseenStatus.ELIGIBLE.value
        ]
        undec = [
            c
            for c in subset_comps
            if c["strict_rna_unseen"]["status"] == StrictRnaUnseenStatus.UNDECIDABLE.value
        ]
        excl = [
            c
            for c in subset_comps
            if c["strict_rna_unseen"]["status"] == StrictRnaUnseenStatus.EXCLUDED.value
        ]
        if len(elig) > 0 and len(undec) == 0:
            claim_status = "DECIDABLE_NONEMPTY"
        elif len(elig) == 0 and len(undec) == 0:
            claim_status = "DECIDABLE_EMPTY"
        elif len(elig) > 0 and len(undec) > 0:
            claim_status = "PARTIALLY_UNDECIDABLE"
        else:
            claim_status = "UNDECIDABLE_NO_ELIGIBLE_CLAIMED"

        enrolled_elig = [c for c in elig if c["enrollment"]["enrolled_under_token_cap"]]
        return {
            "eligible_component_count": len(elig),
            "eligible_entry_count": sum(c["member_count"] for c in elig),
            "eligible_component_ids": [c["component_id"] for c in elig],
            "eligible_enrolled_representative_ids": sorted(
                c["enrollment"]["enrolled_representative_entry_id"]
                for c in enrolled_elig
                if c["enrollment"]["enrolled_representative_entry_id"] is not None
            ),
            "undecidable_component_count": len(undec),
            "undecidable_entry_count": sum(c["member_count"] for c in undec),
            "undecidable_component_ids": [c["component_id"] for c in undec],
            "excluded_component_count": len(excl),
            "excluded_entry_count": sum(c["member_count"] for c in excl),
            "excluded_component_ids": [c["component_id"] for c in excl],
            "subset_claim_status": claim_status,
            "all_components_decidable": len(undec) == 0,
            "absence_claimed": len(elig) > 0 and len(undec) == 0,
            "absence_claimed_for_undecidable": False,
            "eligible_absence_proven_count": len(elig),
            "eligible_enrolled_under_token_cap_count": len(enrolled_elig),
        }

    a_test_comps = [c for c in components_out if c["partition"] == PartitionName.A_TEST.value]
    b_test_comps = [c for c in components_out if c["partition"] == PartitionName.B_TEST.value]
    b_dev_comps = [c for c in components_out if c["partition"] == PartitionName.B_DEV.value]
    combined_test_comps = [
        c
        for c in components_out
        if c["partition"] in (PartitionName.A_TEST.value, PartitionName.B_TEST.value)
    ]

    # Track B pre-test admissibility & conditional deductive STOP_AT_ADAPTER summary
    b_dev_enrolled_count = partitions_summary[PartitionName.B_DEV.value][
        "enrollment_and_weighting"
    ]["enrolled_components_count"]
    b_test_enrolled_count = partitions_summary[PartitionName.B_TEST.value][
        "enrollment_and_weighting"
    ]["enrolled_components_count"]

    stop_triggers: list[str] = []
    h80_rna_incomplete = (
        vcfg.effective_global_reference_coverage != ReferenceSideCoverage.COMPLETE
    )
    if h80_rna_incomplete:
        stop_triggers.append("H80_RNA_RFAM_REFERENCE_COVERAGE_INCOMPLETE")
    if (
        vcfg.h80_protein_explicitly_configured
        and vcfg.effective_h80_protein_coverage != ReferenceSideCoverage.COMPLETE
    ):
        stop_triggers.append("H80_PROTEIN_REFERENCE_COVERAGE_INCOMPLETE")
    if b_dev_enrolled_count == 0:
        stop_triggers.append("B_DEV_ZERO_ADMISSIBLE_COMPONENTS")
    elif b_dev_enrolled_count < TRACK_B_MIN_DEV_ENROLLED_FAMILIES:
        stop_triggers.append("B_DEV_BELOW_MIN_CV_FAMILIES")
    if b_test_enrolled_count == 0:
        stop_triggers.append("B_TEST_ZERO_ADMISSIBLE_COMPONENTS")
    elif b_test_enrolled_count < TRACK_B_MIN_TEST_ENROLLED_FAMILIES:
        stop_triggers.append("B_TEST_BELOW_MIN_RESOLUTION_FAMILIES")
    stop_triggers = sorted(set(stop_triggers))

    if stop_triggers:
        track_b_pretest_status = "STOP_AT_ADAPTER"
        track_b_power_flag: str | None = None
    else:
        track_b_pretest_status = "READY_FOR_TRACK_B_ADAPTER_HANDOFF"
        track_b_power_flag = (
            "LOW_POWER_DOWNGRADE_REVIEW_REQUIRED"
            if b_test_enrolled_count <= TRACK_B_LOW_POWER_MAX_TEST_FAMILIES
            else None
        )

    track_b_pretest_admissibility = {
        "track_b_hard_boundaries_enforced_on": ["B_DEV", "B_TEST"],
        "track_b_hard_boundary_axes": [
            "STAGE1_UNIVERSAL_HARD_BOUNDARIES",
            "H80_SHARED",
            "H80_RNA_RFAM_REFERENCE_COVERAGE_COMPLETE",
            "CARD5_CARD6_CONFLICT_AND_AUDIT",
        ],
        "h80_protein_effective_coverage": vcfg.effective_h80_protein_coverage.value,
        "h80_rna_rfam_effective_global_coverage": vcfg.effective_global_reference_coverage.value,
        "h80_rna_rfam_incomplete_forces_zero_track_b_admissible": h80_rna_incomplete,
        "b_dev_admissible_components_count": len(b_dev_comps),
        "b_dev_enrolled_components_count": b_dev_enrolled_count,
        "b_test_admissible_components_count": len(b_test_comps),
        "b_test_enrolled_components_count": b_test_enrolled_count,
        "pretest_adapter_status": track_b_pretest_status,
        "stop_at_adapter_triggers": stop_triggers,
        "power_review_flag": track_b_power_flag,
        "track_a_borrowing_permitted": False,
        "matrix_relaxation_permitted": False,
        "conditional_deduction_statement": (
            "Conditional rule deduction (Codex #2 s287 #1; NOT an empirical claim on real data): "
            "if locked H80 RNA-Rfam reference coverage remains PARTIAL (e.g., 18/80) while H80 "
            "RNA-Rfam is enforced as a hard exclusion boundary on BOTH B_DEV and B_TEST, then "
            "BOTH B_DEV and B_TEST admit 0 components and trigger pre-test STOP_AT_ADAPTER "
            "(zero Track A borrowing, zero A_DEV shift, zero matrix relaxation)."
        ),
    }

    a_test_strict_summary = _summarize_strict_subset(a_test_comps)
    a_test_disclosure_and_caveat_audit = {
        "a_test_strict_rna_unseen_mode": vcfg.config.a_test_strict_rna_unseen_mode,
        "h80_role_in_a_test": (
            "HARD_EXCLUSION_BOUNDARY"
            if vcfg.config.a_test_strict_rna_unseen_mode
            else "EXPOSURE_STRATIFICATION_DISCLOSURE_AXIS"
        ),
        "stage1_universal_hard_boundaries_applied_first": True,
        "h80_rna_rfam_effective_global_coverage": vcfg.effective_global_reference_coverage.value,
        "h80_protein_effective_coverage": vcfg.effective_h80_protein_coverage.value,
        "a_test_undecidable_component_count": a_test_strict_summary["undecidable_component_count"],
        "confirmatory_rna_independence_claim_permitted": (
            vcfg.effective_global_reference_coverage == ReferenceSideCoverage.COMPLETE
            and a_test_strict_summary["undecidable_component_count"] == 0
            and a_test_strict_summary["eligible_component_count"] > 0
        ),
        "card9_a111_caveat": (
            "For A_TEST in default mode, H80 serves as an explicit exposure-stratification "
            "disclosure axis while Stage-1 universal hard boundaries always apply first; per "
            "Card #9 A111, unresolved H80 RNA-Rfam or candidate coverage caveats prohibit "
            "confirmatory claims of RNA independence."
        ),
    }

    if vcfg.config.conflict_graph_edge_audit == GraphEdgeAuditStatus.AUDITED_COMPLETE:
        explicit_edges_audit_state = (
            "AUDITED_NO_CONFLICT" if len(normalized_edges) == 0 else "AUDITED_WITH_EDGES"
        )
    else:
        explicit_edges_audit_state = vcfg.config.conflict_graph_edge_audit.value

    deterministic_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "config": vcfg.config.to_dict(),
        "summary": {
            "totals": {
                "total_entries": n_entries_total,
                "total_components": n_components_total,
                "total_explicit_edges": len(normalized_edges),
                "explicit_edges_audit_state": explicit_edges_audit_state,
                "total_linking_feature_groups": linking_group_count,
            },
            "partitions": partitions_summary,
            "track_b_pretest_admissibility": track_b_pretest_admissibility,
            "a_test_disclosure_and_caveat_audit": a_test_disclosure_and_caveat_audit,
            "quarantine_reason_breakdown": quarantine_breakdown,
            "three_count_denominator_manifest": {
                "risk_axis_counts_entry_level": {
                    "denominator_symbol": "N_entries",
                    "denominator_value": n_entries_total,
                    "granularity": "ENTRY_LEVEL_RAW_FLAGS",
                },
                "risk_axis_counts_component_or.by_component": {
                    "denominator_symbol": "N_components",
                    "denominator_value": n_components_total,
                    "granularity": "COMPONENT_WIDE_OR",
                },
                "risk_axis_counts_component_or.by_member_inherited_component_or": {
                    "denominator_symbol": "N_entries",
                    "denominator_value": n_entries_total,
                    "granularity": "MEMBER_INHERITED_COMPONENT_WIDE_OR",
                },
            },
            "risk_axis_counts_entry_level": {
                "count_granularity": "ENTRY_LEVEL_RAW_FLAGS",
                "denominator_symbol": "N_entries",
                "denominator_value": n_entries_total,
                "description": (
                    "Each entry counted strictly by its own raw per-entry flags "
                    "(denominator = N_entries). Never conflate with component-OR counts."
                ),
                "overall": entry_axis_counts,
                "by_partition": entry_axis_by_partition,
            },
            "risk_axis_counts_component_or": {
                "by_component": comp_or_by_component,
                "by_member_inherited_component_or": comp_or_by_inherited_entries,
                "by_partition": comp_or_by_partition,
            },
            "strict_rna_unseen_subsets": {
                "A_TEST": a_test_strict_summary,
                "B_TEST": _summarize_strict_subset(b_test_comps),
                "COMBINED_TESTS": _summarize_strict_subset(combined_test_comps),
                "ALL_PARTITIONS_AUDIT": _summarize_strict_subset(components_out),
            },
            "invariants_verified": {
                "all_entries_assigned_exactly_once": True,
                "partitions_pairwise_disjoint": True,
                "zero_split_components": True,
                "quarantine_isolated_from_tracks": True,
                "quarantined_b_never_transferred_to_a": True,
                "quarantined_a_never_transferred_to_b": True,
                "track_b_hard_boundaries_enforced_on_b_dev_and_b_test": True,
                "h80_protein_separated_from_h80_rna_rfam": True,
                "unknown_unproven_never_in_active_tracks": True,
                "cross_window_never_in_active_tracks": True,
                "single_locked_enrollment_rule_enforced": True,
                "distinct_enrolled_vs_active_fit_weight_subscripts": True,
                "three_count_denominators_verified": True,
                "exact_rational_enrolled_family_weights_normalized_or_zero_exception": True,
            },
        },
        "components": components_out,
        "entries": entries_out,
    }

    # Explicit fail-closed post-condition invariant verification (zero ast.Assert)
    verify_registry_invariants(deterministic_payload)

    payload_sha256 = canonical_json_sha256(deterministic_payload)
    elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    try:
        with open(__file__, "rb") as fh:
            module_sha256 = hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        module_sha256 = "UNAVAILABLE"

    hash_seed_env = os.environ.get("PYTHONHASHSEED")
    ignored_due_to_isolated = (
        int(sys.flags.isolated) == 1 or int(sys.flags.ignore_environment) == 1
    )
    hash_seed_effective = (hash_seed_env is not None) and (not ignored_due_to_isolated)

    operational_metadata = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pid": os.getpid(),
        "hostname": os.uname().nodename,
        "elapsed_ms": round(elapsed_ms, 3),
        "module_sha256": module_sha256,
        "sys_flags": {
            "isolated": int(sys.flags.isolated),
            "dont_write_bytecode": int(sys.flags.dont_write_bytecode),
            "optimize": int(sys.flags.optimize),
            "ignore_environment": int(sys.flags.ignore_environment),
            "hash_randomization": int(sys.flags.hash_randomization),
        },
        "python_hash_seed_env": hash_seed_env,
        "python_hash_seed_env_effective": hash_seed_effective,
        "python_hash_seed_ignored_due_to_isolated_mode": ignored_due_to_isolated,
        "hash_probe_str_hash": hash("PHASE7_DUALTRACK_REGISTRY_V3_HASHSEED_PROBE"),
    }

    return {
        "deterministic_payload": deterministic_payload,
        "deterministic_payload_sha256": payload_sha256,
        "operational_metadata": operational_metadata,
    }


def build_dualtrack_registry_from_dict(data: Mapping[str, Any]) -> dict[str, Any]:
    """Parse a raw JSON-compatible input dict and run build_dualtrack_registry."""
    if not isinstance(data, Mapping):
        raise ValueError(f"input payload must be a mapping, got {type(data).__name__}")
    allowed = {"records", "edges", "config"}
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown top-level input fields: {unknown}")
    if "records" not in data:
        raise ValueError("Input payload missing required field: 'records'")

    raw_records = data["records"]
    if isinstance(raw_records, (str, bytes)) or not isinstance(raw_records, Sequence):
        raise ValueError("Input field 'records' must be a list of record objects")
    records = [RegistryRecord.from_dict(item) for item in raw_records]

    raw_edges = data.get("edges", [])
    if isinstance(raw_edges, (str, bytes)) or not isinstance(raw_edges, Sequence):
        raise ValueError("Input field 'edges' must be a list of edge objects")
    edges = [ConflictEdge.from_dict(item) for item in raw_edges]

    raw_config = data.get("config")
    config = RegistryConfig.from_dict(raw_config) if raw_config is not None else RegistryConfig()
    return build_dualtrack_registry(records=records, edges=edges, config=config)


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 7 Dual-Track Whole-Component Family Registry Partitioner (V3)"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input JSON file containing records, optional edges, and optional config.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write full output JSON envelope (deterministic_payload + operational_metadata).",
    )
    args = parser.parse_args(argv)

    with open(args.input, "r", encoding="utf-8") as fh:
        raw_input = json.load(fh)

    result = build_dualtrack_registry_from_dict(raw_input)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
        fh.write("\n")

    sys.stdout.write(result["deterministic_payload_sha256"] + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
