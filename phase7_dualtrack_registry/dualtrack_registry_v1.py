"""Phase 7 Dual-Track Whole-Component Family Registry Partitioner (V1).

Pure-CPU, zero-network, zero-GPU, zero-coordinate metadata partitioner covering:
  - Track A (Card #9): A_DEV (<= 2021-09-30), A_TEST ([2025-07-01, 2027-01-01])
  - Track B1:          B_DEV (<= 2021-09-30), B_TEST ([2021-10-01, 2025-06-30])
  - Shared unmodified checkpoint: Raw protenix-v2.pt (cutoff 2021-09-30, 8f931f97...)

Normative rules implemented (Codex #1 s453.3, Codex #2 s283, Card #8 V1.9, Card #9):
  1. Undirected global conflict graph built FIRST across ALL entries BEFORE date
     filtering or token-cap bucketing (preserving all bridge edges).
  2. Four independent risk/coverage axes tracked per entry AND aggregated via
     component-wide OR across ALL members (preserving (True, True) after merge;
     never representative-only).
  3. Whole-component quarantine (never split) on cross-window bridges, protected
     conflicts/bridges, UNKNOWN_UNPROVEN protection, out-of-window dates, or
     invalid/missing dates (under QUARANTINE_COMPONENT date policy).
  4. Deterministic whole-component A_DEV vs B_DEV partitioning via pre-locked
     SHA-256 cryptographic hash order (zero outcome/difficulty/coordinate info).
  5. Deterministic metadata-only lexicographically smallest entry_id representative
     per eligible component after eligibility lock.
  6. Separate 3-valued strict-RNA-unseen classification (ELIGIBLE / EXCLUDED /
     UNDECIDABLE) without claiming absence under PARTIAL/UNKNOWN/UNSCREENED gaps.
  7. Entry-level and component-OR counts always reported separately.
  8. Strict fail-closed validation with ZERO runtime `assert` statements.
  9. Canonical `deterministic_payload` + SHA-256 strictly separated from
     `operational_metadata`.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import enum
import hashlib
import json
import os
import platform
import re
import sys
import time
from typing import Any, Mapping, Sequence, TypeVar

SCHEMA_VERSION = "PHASE7_DUALTRACK_REGISTRY_V1"
DEFAULT_CHECKPOINT_NAME = "Raw protenix-v2.pt"
DEFAULT_CHECKPOINT_SHA256_PREFIX = "8f931f97"
DEFAULT_PRE_CUTOFF_MAX_DATE = "2021-09-30"
DEFAULT_B_TEST_START_DATE = "2021-10-01"
DEFAULT_B_TEST_END_DATE = "2025-06-30"
DEFAULT_A_TEST_START_DATE = "2025-07-01"
DEFAULT_A_TEST_END_DATE = "2027-01-01"
DEFAULT_TOKEN_CAP = 1024
DEFAULT_DEV_SPLIT_SALT = "PHASE7_DUALTRACK_REGISTRY_V1_DEV_SPLIT_SALT_8f931f97"
DEFAULT_A_DEV_RATIO_NUMERATOR = 1
DEFAULT_A_DEV_RATIO_DENOMINATOR = 2

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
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
    }
)


class CandidateScreeningCoverage(str, enum.Enum):
    """Axis (b): Candidate-side RNA screening coverage status."""

    SCREENED_HIT = "SCREENED_HIT"
    SCREENED_NO_HIT = "SCREENED_NO_HIT"
    UNASSIGNABLE = "UNASSIGNABLE"
    UNSCREENED_SHORT_RNA = "UNSCREENED_SHORT_RNA"


class ReferenceSideCoverage(str, enum.Enum):
    """Axis (c): Reference-side (e.g. H80 Rfam) coverage completeness."""

    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"


class ProtectedAuditStatus(str, enum.Enum):
    """Axis (d): Protected/sealed benchmark & cross-track isolation proof."""

    PROVEN_DISJOINT = "PROVEN_DISJOINT"
    CONFLICT = "CONFLICT"
    UNKNOWN_UNPROVEN = "UNKNOWN_UNPROVEN"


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


class QuarantineReason(str, enum.Enum):
    """Deterministic component-wide quarantine trigger codes."""

    CROSS_TIME_WINDOW_BRIDGE = "CROSS_TIME_WINDOW_BRIDGE"
    PROTECTED_CONFLICT = "PROTECTED_CONFLICT"
    PROTECTED_BRIDGE_DETECTED = "PROTECTED_BRIDGE_DETECTED"
    PROTECTED_UNKNOWN_UNPROVEN = "PROTECTED_UNKNOWN_UNPROVEN"
    OUTSIDE_LOCKED_TIME_WINDOWS = "OUTSIDE_LOCKED_TIME_WINDOWS"
    INVALID_OR_MISSING_RELEASE_DATE = "INVALID_OR_MISSING_RELEASE_DATE"


class DatePolicy(str, enum.Enum):
    """Handling policy for missing or malformed release dates."""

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


@dataclasses.dataclass(frozen=True)
class RegistryConfig:
    """Pre-locked configuration for the Phase 7 Dual-Track Registry Partitioner."""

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
    global_reference_coverage: ReferenceSideCoverage | None = None
    h80_assessed_count: int | None = None
    h80_total_count: int | None = None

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
        if "global_reference_coverage" in kwargs and kwargs["global_reference_coverage"] is not None:
            kwargs["global_reference_coverage"] = _validate_enum(
                kwargs["global_reference_coverage"],
                ReferenceSideCoverage,
                "config.global_reference_coverage",
            )
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        h80_missing: int | None = None
        if self.h80_assessed_count is not None and self.h80_total_count is not None:
            h80_missing = self.h80_total_count - self.h80_assessed_count
        return {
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
            "global_reference_coverage": (
                self.global_reference_coverage.value
                if self.global_reference_coverage is not None
                else None
            ),
            "h80_reference_audit": (
                {
                    "assessed_count": self.h80_assessed_count,
                    "missing_count": h80_missing,
                    "total_count": self.h80_total_count,
                }
                if self.h80_assessed_count is not None and self.h80_total_count is not None
                else None
            ),
        }


@dataclasses.dataclass(frozen=True)
class RegistryRecord:
    """Single entry metadata record with all four explicit risk/coverage axes."""

    entry_id: str
    release_date: str | None
    token_count: int
    known_h80_shared: bool
    candidate_screening_coverage: CandidateScreeningCoverage
    reference_side_coverage: ReferenceSideCoverage
    protected_and_cross_track_audit: ProtectedAuditStatus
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
            "candidate_screening_coverage",
            "reference_side_coverage",
            "protected_and_cross_track_audit",
        }
        optional = {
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
            candidate_screening_coverage=_validate_enum(
                data["candidate_screening_coverage"],
                CandidateScreeningCoverage,
                "candidate_screening_coverage",
            ),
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
            "candidate_screening_coverage": self.candidate_screening_coverage.value,
            "reference_side_coverage": self.reference_side_coverage.value,
            "protected_and_cross_track_audit": self.protected_and_cross_track_audit.value,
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


@dataclasses.dataclass(frozen=True)
class _ValidatedConfig:
    config: RegistryConfig
    pre_cutoff_max: datetime.date
    b_test_start: datetime.date
    b_test_end: datetime.date
    a_test_start: datetime.date
    a_test_end: datetime.date


def validate_config(config: RegistryConfig) -> _ValidatedConfig:
    """Strictly validate RegistryConfig and locked contiguous date windows."""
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

    if config.global_reference_coverage is not None:
        _validate_enum(
            config.global_reference_coverage,
            ReferenceSideCoverage,
            "config.global_reference_coverage",
        )

    has_assessed = config.h80_assessed_count is not None
    has_total = config.h80_total_count is not None
    if has_assessed != has_total:
        raise ValueError(
            "config.h80_assessed_count and config.h80_total_count must either both be set or both be None"
        )
    if has_assessed and has_total:
        total = _validate_int(config.h80_total_count, "config.h80_total_count", min_value=1)
        assessed = _validate_int(
            config.h80_assessed_count,
            "config.h80_assessed_count",
            min_value=0,
            max_value=total,
        )
        if assessed < total and config.global_reference_coverage == ReferenceSideCoverage.COMPLETE:
            raise ValueError(
                f"Inconsistent config: global_reference_coverage=COMPLETE cannot be claimed "
                f"when h80_assessed_count ({assessed}) < h80_total_count ({total})"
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

        token_count = _validate_int(
            raw_rec.token_count, f"records[{idx}].token_count", min_value=1
        )
        known_h80_shared = _validate_bool(
            raw_rec.known_h80_shared, f"records[{idx}].known_h80_shared"
        )
        cand_cov = _validate_enum(
            raw_rec.candidate_screening_coverage,
            CandidateScreeningCoverage,
            f"records[{idx}].candidate_screening_coverage",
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
        has_invalid_or_missing = False
        if vcfg.config.date_policy == DatePolicy.FAIL_CLOSED:
            parsed_date = parse_strict_iso_date(
                raw_rec.release_date, f"records[{idx}].release_date"
            )
        else:
            if raw_rec.release_date is None:
                has_invalid_or_missing = True
            elif isinstance(raw_rec.release_date, str):
                try:
                    parsed_date = parse_strict_iso_date(
                        raw_rec.release_date, f"records[{idx}].release_date"
                    )
                except ValueError:
                    has_invalid_or_missing = True
            else:
                has_invalid_or_missing = True

        normalized_rec = RegistryRecord(
            entry_id=entry_id,
            release_date=parsed_date.isoformat() if parsed_date is not None else None,
            token_count=token_count,
            known_h80_shared=known_h80_shared,
            candidate_screening_coverage=cand_cov,
            reference_side_coverage=ref_cov,
            protected_and_cross_track_audit=prot_audit,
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
            has_invalid_or_missing_date=has_invalid_or_missing,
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


def _worst_reference_coverage(
    states: set[ReferenceSideCoverage],
    global_override: ReferenceSideCoverage | None,
) -> ReferenceSideCoverage:
    effective = set(states)
    if global_override is not None:
        effective.add(global_override)
    if ReferenceSideCoverage.UNKNOWN in effective:
        return ReferenceSideCoverage.UNKNOWN
    if ReferenceSideCoverage.PARTIAL in effective:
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


def _classify_entry_strict_rna_unseen(
    vrec: _ValidatedRecord,
    global_ref_override: ReferenceSideCoverage | None,
) -> tuple[StrictRnaUnseenStatus, list[str]]:
    """Evaluate strict-RNA-unseen at single-entry granularity (audit comparison only)."""
    rec = vrec.record
    exclusion_reasons: list[str] = []
    if vrec.time_window == TimeWindow.PRE_CUTOFF:
        exclusion_reasons.append("PRE_CUTOFF_DEV_WINDOW")
    if vrec.time_window == TimeWindow.POST_A_TEST_WINDOW:
        exclusion_reasons.append("OUTSIDE_LOCKED_TIME_WINDOWS")
    if rec.known_h80_shared:
        exclusion_reasons.append("KNOWN_H80_SHARED")
    if rec.candidate_screening_coverage == CandidateScreeningCoverage.SCREENED_HIT:
        exclusion_reasons.append("CANDIDATE_SCREENED_HIT")
    if rec.protected_and_cross_track_audit == ProtectedAuditStatus.CONFLICT:
        exclusion_reasons.append("PROTECTED_CONFLICT")
    if rec.protected_bridge_ids:
        exclusion_reasons.append("PROTECTED_BRIDGE_DETECTED")
    if exclusion_reasons:
        return StrictRnaUnseenStatus.EXCLUDED, sorted(set(exclusion_reasons))

    undecidable_reasons: list[str] = []
    if vrec.has_invalid_or_missing_date or vrec.time_window == TimeWindow.INVALID_OR_MISSING_DATE:
        undecidable_reasons.append("INVALID_OR_MISSING_RELEASE_DATE")
    if rec.protected_and_cross_track_audit == ProtectedAuditStatus.UNKNOWN_UNPROVEN:
        undecidable_reasons.append("PROTECTED_UNKNOWN_UNPROVEN")
    if rec.candidate_screening_coverage == CandidateScreeningCoverage.UNSCREENED_SHORT_RNA:
        undecidable_reasons.append("CANDIDATE_UNSCREENED_SHORT_RNA")
    if rec.candidate_screening_coverage == CandidateScreeningCoverage.UNASSIGNABLE:
        undecidable_reasons.append("CANDIDATE_UNASSIGNABLE")

    eff_ref = _worst_reference_coverage({rec.reference_side_coverage}, global_ref_override)
    if eff_ref == ReferenceSideCoverage.PARTIAL:
        undecidable_reasons.append("REFERENCE_COVERAGE_PARTIAL")
    elif eff_ref == ReferenceSideCoverage.UNKNOWN:
        undecidable_reasons.append("REFERENCE_COVERAGE_UNKNOWN")

    if undecidable_reasons:
        return StrictRnaUnseenStatus.UNDECIDABLE, sorted(set(undecidable_reasons))

    return StrictRnaUnseenStatus.ELIGIBLE, []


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
    """Explicit fail-closed invariant checker (zero assert statements)."""
    _check_no_forbidden_keys(deterministic_payload)

    entries = deterministic_payload["entries"]
    components = deterministic_payload["components"]
    partitions = deterministic_payload["summary"]["partitions"]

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
        part = comp["partition"]
        rep = comp["representative_entry_id"]
        if part == PartitionName.QUARANTINED.value:
            if rep is not None:
                raise ValueError(
                    f"Invariant violation: quarantined component {cid} must have None representative"
                )
        else:
            if rep != members[0]:
                raise ValueError(
                    f"Invariant violation: eligible component {cid} representative {rep!r} != lex-min {members[0]!r}"
                )
            if comp["quarantine_reasons"]:
                raise ValueError(
                    f"Invariant violation: non-quarantined component {cid} has quarantine_reasons"
                )
            if comp["axes_component_or"]["protected_and_cross_track_audit"]["has_unknown_unproven"]:
                raise ValueError(
                    f"Invariant violation: UNKNOWN_UNPROVEN component {cid} entered active partition {part}"
                )
            if comp["axes_component_or"]["protected_and_cross_track_audit"]["has_conflict"]:
                raise ValueError(
                    f"Invariant violation: CONFLICT component {cid} entered active partition {part}"
                )
            if len(comp["time_windows_present"]) != 1:
                raise ValueError(
                    f"Invariant violation: cross-window component {cid} entered active partition {part}"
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

    if part_entry_union != entry_set:
        raise ValueError("Invariant violation: partition entries do not cover all entries")
    if part_comp_union != comp_ids_seen:
        raise ValueError("Invariant violation: partition components do not cover all components")


def build_dualtrack_registry(
    records: Sequence[RegistryRecord],
    edges: Sequence[ConflictEdge] = (),
    config: RegistryConfig | None = None,
) -> dict[str, Any]:
    """Execute full Phase 7 Dual-Track whole-component registry partitioning."""
    t0_ns = time.perf_counter_ns()
    cfg = config if config is not None else RegistryConfig()
    vcfg = validate_config(cfg)
    validated_by_id, normalized_edges = _validate_records_and_edges(records, edges, vcfg)

    all_entry_ids = sorted(validated_by_id.keys())

    # -------------------------------------------------------------------------
    # STEP 1: Build undirected global conflict graph FIRST across ALL entries
    #         (before ANY date filtering or token-cap bucketing!).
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

    # Connect every feature-group clique via canonical spanning star (exact same
    # connected components as full clique in guaranteed O(sum |G|) time).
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
    # STEP 2: Exact connected components via iterative BFS in deterministic order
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

    # Sort components deterministically by lexicographically smallest entry_id
    raw_components.sort(key=lambda members: members[0])

    entry_to_comp_index: dict[str, int] = {}
    for cidx, members in enumerate(raw_components):
        for eid in members:
            entry_to_comp_index[eid] = cidx

    # Collect per-component edge and feature-group bridge diagnostics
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
    # STEP 3: Component-wide OR aggregation & Quarantine Audit
    # -------------------------------------------------------------------------
    comp_drafts: list[dict[str, Any]] = []
    clean_pre_cutoff_indices: list[int] = []

    for cidx, members in enumerate(raw_components):
        comp_id = f"COMP_{cidx + 1:05d}"
        canonical_sig = canonical_json_bytes(list(members)).decode("ascii")
        comp_uid = "C_" + hashlib.sha256(canonical_sig.encode("ascii")).hexdigest()[:16]

        v_members = [validated_by_id[eid] for eid in members]
        r_members = [vm.record for vm in v_members]

        # Time windows across ALL members (pre-filter!)
        windows_present = sorted({vm.time_window.value for vm in v_members})
        has_invalid_or_missing_date = any(
            vm.has_invalid_or_missing_date or vm.time_window == TimeWindow.INVALID_OR_MISSING_DATE
            for vm in v_members
        )
        has_out_of_window_date = any(
            vm.time_window == TimeWindow.POST_A_TEST_WINDOW for vm in v_members
        )
        is_cross_window_bridge = len(windows_present) > 1

        # Axis (a): known_h80_shared component-wide OR
        h80_shared_ids = [r.entry_id for r in r_members if r.known_h80_shared]
        comp_known_h80_shared = len(h80_shared_ids) > 0

        # Axis (b): candidate_screening_coverage component-wide OR
        cand_counts = {state.value: 0 for state in CandidateScreeningCoverage}
        for r in r_members:
            cand_counts[r.candidate_screening_coverage.value] += 1
        comp_has_screened_hit = cand_counts[CandidateScreeningCoverage.SCREENED_HIT.value] > 0
        comp_has_screened_no_hit = cand_counts[CandidateScreeningCoverage.SCREENED_NO_HIT.value] > 0
        comp_has_unassignable = cand_counts[CandidateScreeningCoverage.UNASSIGNABLE.value] > 0
        comp_has_unscreened_short_rna = (
            cand_counts[CandidateScreeningCoverage.UNSCREENED_SHORT_RNA.value] > 0
        )
        comp_has_candidate_screening_gap = comp_has_unassignable or comp_has_unscreened_short_rna
        comp_all_screened_no_hit = (
            cand_counts[CandidateScreeningCoverage.SCREENED_NO_HIT.value] == len(r_members)
        )
        cand_observed = sorted(
            state for state, count in cand_counts.items() if count > 0
        )

        # Axis (c): reference_side_coverage component-wide OR
        ref_counts = {state.value: 0 for state in ReferenceSideCoverage}
        ref_states_set: set[ReferenceSideCoverage] = set()
        for r in r_members:
            ref_counts[r.reference_side_coverage.value] += 1
            ref_states_set.add(r.reference_side_coverage)
        member_worst_ref = _worst_reference_coverage(ref_states_set, None)
        effective_worst_ref = _worst_reference_coverage(
            ref_states_set, vcfg.config.global_reference_coverage
        )
        ref_observed = sorted(state for state, count in ref_counts.items() if count > 0)

        # Axis (d): protected_and_cross_track_audit component-wide OR
        prot_counts = {state.value: 0 for state in ProtectedAuditStatus}
        prot_states_set: set[ProtectedAuditStatus] = set()
        for r in r_members:
            prot_counts[r.protected_and_cross_track_audit.value] += 1
            prot_states_set.add(r.protected_and_cross_track_audit)
        comp_has_conflict = prot_counts[ProtectedAuditStatus.CONFLICT.value] > 0
        comp_has_unknown_unproven = prot_counts[ProtectedAuditStatus.UNKNOWN_UNPROVEN.value] > 0
        comp_has_proven_disjoint = prot_counts[ProtectedAuditStatus.PROVEN_DISJOINT.value] > 0
        comp_has_protected_bridge = (
            ConflictEdgeType.PROTECTED_BRIDGE in comp_bridge_channels[cidx]
            or any(bool(r.protected_bridge_ids) for r in r_members)
        )
        comp_all_proven_disjoint = (
            prot_counts[ProtectedAuditStatus.PROVEN_DISJOINT.value] == len(r_members)
            and not comp_has_protected_bridge
        )
        prot_worst = _worst_protected_audit(prot_states_set, comp_has_protected_bridge)
        prot_observed = sorted(state for state, count in prot_counts.items() if count > 0)

        # Quarantine triggers (whole component, NEVER split!)
        quarantine_reasons: list[str] = []
        if has_invalid_or_missing_date:
            quarantine_reasons.append(QuarantineReason.INVALID_OR_MISSING_RELEASE_DATE.value)
        if has_out_of_window_date:
            quarantine_reasons.append(QuarantineReason.OUTSIDE_LOCKED_TIME_WINDOWS.value)
        if is_cross_window_bridge:
            quarantine_reasons.append(QuarantineReason.CROSS_TIME_WINDOW_BRIDGE.value)
        if comp_has_conflict:
            quarantine_reasons.append(QuarantineReason.PROTECTED_CONFLICT.value)
        if comp_has_protected_bridge:
            quarantine_reasons.append(QuarantineReason.PROTECTED_BRIDGE_DETECTED.value)
        if comp_has_unknown_unproven:
            quarantine_reasons.append(QuarantineReason.PROTECTED_UNKNOWN_UNPROVEN.value)
        quarantine_reasons.sort()

        if quarantine_reasons:
            partition: PartitionName | None = PartitionName.QUARANTINED
        else:
            sole_window = TimeWindow(windows_present[0])
            if sole_window == TimeWindow.A_TEST_WINDOW:
                partition = PartitionName.A_TEST
            elif sole_window == TimeWindow.B_TEST_WINDOW:
                partition = PartitionName.B_TEST
            elif sole_window == TimeWindow.PRE_CUTOFF:
                partition = None  # Assigned in Step 4 via pre-locked SHA-256 hash order
                clean_pre_cutoff_indices.append(cidx)
            else:
                raise ValueError(f"Unexpected non-quarantined window: {sole_window}")

        # Token-cap projection (STRICTLY post-component, preserving global membership)
        cap = vcfg.config.token_cap
        members_le_cap = [r.entry_id for r in r_members if r.token_count <= cap]
        members_gt_cap = [r.entry_id for r in r_members if r.token_count > cap]
        token_counts = [r.token_count for r in r_members]

        clique_edge_sum = sum(sz * (sz - 1) // 2 for _, _, sz in comp_linking_groups[cidx])

        comp_drafts.append(
            {
                "component_id": comp_id,
                "component_uid": comp_uid,
                "canonical_signature": canonical_sig,
                "member_ids": list(members),
                "member_count": len(members),
                "lex_min_member_id": members[0],
                "partition": partition,
                "quarantine_reasons": quarantine_reasons,
                "time_windows_present": windows_present,
                "graph_topology": {
                    "explicit_edge_count": len(comp_explicit_pairs[cidx]),
                    "feature_group_bridge_count": len(comp_linking_groups[cidx]),
                    "feature_group_clique_edge_sum": clique_edge_sum,
                    "bridge_channels_present": sorted(c.value for c in comp_bridge_channels[cidx]),
                },
                "token_cap_projection": {
                    "token_cap": cap,
                    "any_member_le_cap": len(members_le_cap) > 0,
                    "all_members_le_cap": len(members_gt_cap) == 0,
                    "members_le_cap_count": len(members_le_cap),
                    "members_gt_cap_count": len(members_gt_cap),
                    "members_le_cap_ids": members_le_cap,
                    "members_gt_cap_ids": members_gt_cap,
                    "min_token_count": min(token_counts),
                    "max_token_count": max(token_counts),
                },
                "axes_component_or": {
                    "known_h80_shared": {
                        "or_value": comp_known_h80_shared,
                        "shared_member_count": len(h80_shared_ids),
                        "shared_member_ids": h80_shared_ids,
                    },
                    "candidate_screening_coverage": {
                        "has_screened_hit": comp_has_screened_hit,
                        "has_screened_no_hit": comp_has_screened_no_hit,
                        "has_unassignable": comp_has_unassignable,
                        "has_unscreened_short_rna": comp_has_unscreened_short_rna,
                        "has_candidate_screening_gap": comp_has_candidate_screening_gap,
                        "all_screened_no_hit": comp_all_screened_no_hit,
                        "observed_states": cand_observed,
                        "member_counts": cand_counts,
                    },
                    "reference_side_coverage": {
                        "has_complete": ref_counts[ReferenceSideCoverage.COMPLETE.value] > 0,
                        "has_partial": ref_counts[ReferenceSideCoverage.PARTIAL.value] > 0,
                        "has_unknown": ref_counts[ReferenceSideCoverage.UNKNOWN.value] > 0,
                        "all_complete": (
                            ref_counts[ReferenceSideCoverage.COMPLETE.value] == len(r_members)
                        ),
                        "member_worst_status": member_worst_ref.value,
                        "effective_worst_status": effective_worst_ref.value,
                        "observed_states": ref_observed,
                        "member_counts": ref_counts,
                    },
                    "protected_and_cross_track_audit": {
                        "has_proven_disjoint": comp_has_proven_disjoint,
                        "has_conflict": comp_has_conflict,
                        "has_unknown_unproven": comp_has_unknown_unproven,
                        "has_protected_bridge": comp_has_protected_bridge,
                        "all_proven_disjoint": comp_all_proven_disjoint,
                        "worst_status": prot_worst.value,
                        "observed_states": prot_observed,
                        "member_counts": prot_counts,
                    },
                    "h80_vs_unscreened_short_rna_pair": [
                        comp_known_h80_shared,
                        comp_has_unscreened_short_rna,
                    ],
                    "h80_vs_candidate_screening_gap_pair": [
                        comp_known_h80_shared,
                        comp_has_candidate_screening_gap,
                    ],
                },
                "dev_split_assignment": None,
            }
        )

    # -------------------------------------------------------------------------
    # STEP 4: Pre-locked deterministic SHA-256 hash-order split for PRE_CUTOFF
    # -------------------------------------------------------------------------
    salt = vcfg.config.dev_split_salt
    pre_cutoff_ranked: list[tuple[str, str, int]] = []
    for cidx in clean_pre_cutoff_indices:
        sig = comp_drafts[cidx]["canonical_signature"]
        digest = hashlib.sha256(
            f"PHASE7_DEV_SPLIT_V1|{salt}|{sig}".encode("utf-8")
        ).hexdigest()
        pre_cutoff_ranked.append((digest, sig, cidx))

    pre_cutoff_ranked.sort(key=lambda item: (item[0], item[1]))
    total_clean_pre = len(pre_cutoff_ranked)
    n_a_dev = (
        total_clean_pre * vcfg.config.a_dev_ratio_numerator
    ) // vcfg.config.a_dev_ratio_denominator

    for rank, (digest, _sig, cidx) in enumerate(pre_cutoff_ranked):
        assigned = PartitionName.A_DEV if rank < n_a_dev else PartitionName.B_DEV
        comp_drafts[cidx]["partition"] = assigned
        comp_drafts[cidx]["dev_split_assignment"] = {
            "dev_split_hash": digest,
            "dev_split_rank": rank,
            "total_clean_pre_cutoff_components": total_clean_pre,
            "a_dev_cutoff_rank_exclusive": n_a_dev,
        }

    # -------------------------------------------------------------------------
    # STEP 5: Representative Selection + Strict-RNA-Unseen Classification
    # -------------------------------------------------------------------------
    components_out: list[dict[str, Any]] = []
    entry_comp_lookup: dict[str, dict[str, Any]] = {}

    for comp in comp_drafts:
        part_enum: PartitionName = comp["partition"]
        if not isinstance(part_enum, PartitionName):
            raise ValueError(f"Component {comp['component_id']} missing assigned PartitionName")
        is_eligible = part_enum != PartitionName.QUARANTINED

        rep_entry_id = comp["lex_min_member_id"] if is_eligible else None
        le_cap_ids = comp["token_cap_projection"]["members_le_cap_ids"]
        cap_eligible_rep = le_cap_ids[0] if (is_eligible and le_cap_ids) else None

        axes = comp["axes_component_or"]
        h80_or = axes["known_h80_shared"]["or_value"]
        cand_or = axes["candidate_screening_coverage"]
        ref_or = axes["reference_side_coverage"]
        prot_or = axes["protected_and_cross_track_audit"]
        q_reasons = set(comp["quarantine_reasons"])

        # Strict-RNA-unseen 3-valued classification (component-wide OR)
        excl_reasons: list[str] = []
        if part_enum in (PartitionName.A_DEV, PartitionName.B_DEV):
            excl_reasons.append("PRE_CUTOFF_DEV_PARTITION")
        if QuarantineReason.OUTSIDE_LOCKED_TIME_WINDOWS.value in q_reasons:
            excl_reasons.append("OUTSIDE_LOCKED_TIME_WINDOWS")
        if QuarantineReason.CROSS_TIME_WINDOW_BRIDGE.value in q_reasons:
            excl_reasons.append("CROSS_TIME_WINDOW_BRIDGE")
        if h80_or:
            excl_reasons.append("KNOWN_H80_SHARED")
        if cand_or["has_screened_hit"]:
            excl_reasons.append("CANDIDATE_SCREENED_HIT")
        if prot_or["has_conflict"]:
            excl_reasons.append("PROTECTED_CONFLICT")
        if prot_or["has_protected_bridge"]:
            excl_reasons.append("PROTECTED_BRIDGE_DETECTED")

        undec_reasons: list[str] = []
        if QuarantineReason.INVALID_OR_MISSING_RELEASE_DATE.value in q_reasons:
            undec_reasons.append("INVALID_OR_MISSING_RELEASE_DATE")
        if prot_or["has_unknown_unproven"]:
            undec_reasons.append("PROTECTED_UNKNOWN_UNPROVEN")
        if cand_or["has_unscreened_short_rna"]:
            undec_reasons.append("CANDIDATE_UNSCREENED_SHORT_RNA")
        if cand_or["has_unassignable"]:
            undec_reasons.append("CANDIDATE_UNASSIGNABLE")
        if ref_or["effective_worst_status"] == ReferenceSideCoverage.PARTIAL.value:
            undec_reasons.append("REFERENCE_COVERAGE_PARTIAL")
        elif ref_or["effective_worst_status"] == ReferenceSideCoverage.UNKNOWN.value:
            undec_reasons.append("REFERENCE_COVERAGE_UNKNOWN")

        excl_reasons = sorted(set(excl_reasons))
        undec_reasons = sorted(set(undec_reasons))

        if excl_reasons:
            strict_status = StrictRnaUnseenStatus.EXCLUDED
        elif undec_reasons:
            strict_status = StrictRnaUnseenStatus.UNDECIDABLE
        else:
            if part_enum not in (PartitionName.A_TEST, PartitionName.B_TEST):
                raise ValueError(
                    f"Strict-RNA-unseen ELIGIBLE requires post-cutoff test partition, got {part_enum.value}"
                )
            strict_status = StrictRnaUnseenStatus.ELIGIBLE

        comp_record = {
            "component_id": comp["component_id"],
            "component_uid": comp["component_uid"],
            "partition": part_enum.value,
            "is_eligible_component": is_eligible,
            "member_ids": comp["member_ids"],
            "member_count": comp["member_count"],
            "lex_min_member_id": comp["lex_min_member_id"],
            "representative_entry_id": rep_entry_id,
            "cap_eligible_representative_entry_id": cap_eligible_rep,
            "quarantine_reasons": comp["quarantine_reasons"],
            "time_windows_present": comp["time_windows_present"],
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
    # STEP 6: Entry-level output records & Separate Entry-Level vs Component-OR
    #         Summary Statistics (NEVER conflated!)
    # -------------------------------------------------------------------------
    entries_out: list[dict[str, Any]] = []

    entry_axis_counts = {
        "known_h80_shared": {"true": 0, "false": 0},
        "candidate_screening_coverage": {s.value: 0 for s in CandidateScreeningCoverage},
        "reference_side_coverage": {s.value: 0 for s in ReferenceSideCoverage},
        "protected_and_cross_track_audit": {s.value: 0 for s in ProtectedAuditStatus},
        "h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
        "strict_rna_unseen_entry_level": {s.value: 0 for s in StrictRnaUnseenStatus},
    }
    entry_axis_by_partition = {
        p.value: {
            "entry_count": 0,
            "known_h80_shared": {"true": 0, "false": 0},
            "h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
            "h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
            "strict_rna_unseen_entry_level": {s.value: 0 for s in StrictRnaUnseenStatus},
        }
        for p in PartitionName
    }

    for eid in all_entry_ids:
        vrec = validated_by_id[eid]
        rec = vrec.record
        comp_rec = entry_comp_lookup[eid]
        part = comp_rec["partition"]

        entry_unscreened_short = (
            rec.candidate_screening_coverage == CandidateScreeningCoverage.UNSCREENED_SHORT_RNA
        )
        entry_screening_gap = rec.candidate_screening_coverage in (
            CandidateScreeningCoverage.UNSCREENED_SHORT_RNA,
            CandidateScreeningCoverage.UNASSIGNABLE,
        )
        entry_strict_status, entry_strict_reasons = _classify_entry_strict_rna_unseen(
            vrec, vcfg.config.global_reference_coverage
        )

        # Accumulate entry-level counts
        entry_axis_counts["known_h80_shared"]["true" if rec.known_h80_shared else "false"] += 1
        entry_axis_counts["candidate_screening_coverage"][
            rec.candidate_screening_coverage.value
        ] += 1
        entry_axis_counts["reference_side_coverage"][rec.reference_side_coverage.value] += 1
        entry_axis_counts["protected_and_cross_track_audit"][
            rec.protected_and_cross_track_audit.value
        ] += 1
        pk_short = _pair_key(rec.known_h80_shared, entry_unscreened_short)
        pk_gap = _pair_key(rec.known_h80_shared, entry_screening_gap)
        entry_axis_counts["h80_vs_unscreened_short_rna_2x2"][pk_short] += 1
        entry_axis_counts["h80_vs_candidate_screening_gap_2x2"][pk_gap] += 1
        entry_axis_counts["strict_rna_unseen_entry_level"][entry_strict_status.value] += 1

        pb = entry_axis_by_partition[part]
        pb["entry_count"] += 1
        pb["known_h80_shared"]["true" if rec.known_h80_shared else "false"] += 1
        pb["h80_vs_unscreened_short_rna_2x2"][pk_short] += 1
        pb["h80_vs_candidate_screening_gap_2x2"][pk_gap] += 1
        pb["strict_rna_unseen_entry_level"][entry_strict_status.value] += 1

        entries_out.append(
            {
                "entry_id": eid,
                "release_date": rec.release_date,
                "time_window": vrec.time_window.value,
                "token_count": rec.token_count,
                "le_token_cap": rec.token_count <= vcfg.config.token_cap,
                "component_id": comp_rec["component_id"],
                "component_uid": comp_rec["component_uid"],
                "partition": part,
                "is_component_representative": (comp_rec["representative_entry_id"] == eid),
                "axes_entry_level": {
                    "known_h80_shared": rec.known_h80_shared,
                    "candidate_screening_coverage": rec.candidate_screening_coverage.value,
                    "reference_side_coverage": rec.reference_side_coverage.value,
                    "protected_and_cross_track_audit": rec.protected_and_cross_track_audit.value,
                    "h80_vs_unscreened_short_rna_pair": [
                        rec.known_h80_shared,
                        entry_unscreened_short,
                    ],
                    "h80_vs_candidate_screening_gap_pair": [
                        rec.known_h80_shared,
                        entry_screening_gap,
                    ],
                    "strict_rna_unseen_entry_level": {
                        "status": entry_strict_status.value,
                        "reasons": entry_strict_reasons,
                    },
                },
                "inherited_component_or_strict_rna_unseen": comp_rec["strict_rna_unseen"]["status"],
            }
        )

    # Component-OR summary counts (both by_component and by_member_inherited_component_or)
    comp_or_by_component = {
        "known_h80_shared": {"true": 0, "false": 0},
        "candidate_screening_or_flags": {
            "has_screened_hit": 0,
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
            "all_proven_disjoint": 0,
        },
        "h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
        "strict_rna_unseen": {s.value: 0 for s in StrictRnaUnseenStatus},
    }
    comp_or_by_inherited_entries = {
        "known_h80_shared": {"true": 0, "false": 0},
        "h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
        "h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
        "strict_rna_unseen": {s.value: 0 for s in StrictRnaUnseenStatus},
    }
    comp_or_by_partition = {
        p.value: {
            "component_count": 0,
            "entry_count": 0,
            "by_component_h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
            "by_component_h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
            "by_member_inherited_h80_vs_unscreened_short_rna_2x2": _empty_2x2(),
            "by_member_inherited_h80_vs_candidate_screening_gap_2x2": _empty_2x2(),
            "by_component_strict_rna_unseen": {s.value: 0 for s in StrictRnaUnseenStatus},
        }
        for p in PartitionName
    }

    quarantine_breakdown = {
        q.value: {"component_count": 0, "entry_count": 0} for q in QuarantineReason
    }

    partitions_summary: dict[str, Any] = {}
    for p in PartitionName:
        p_comps = [c for c in components_out if c["partition"] == p.value]
        p_entry_ids = sorted(mid for c in p_comps for mid in c["member_ids"])
        p_comp_ids = [c["component_id"] for c in p_comps]
        p_reps = (
            sorted(c["representative_entry_id"] for c in p_comps if c["representative_entry_id"])
            if p != PartitionName.QUARANTINED
            else []
        )

        any_le = [c for c in p_comps if c["token_cap_projection"]["any_member_le_cap"]]
        all_le = [c for c in p_comps if c["token_cap_projection"]["all_members_le_cap"]]

        partitions_summary[p.value] = {
            "component_count": len(p_comps),
            "entry_count": len(p_entry_ids),
            "component_ids": p_comp_ids,
            "entry_ids": p_entry_ids,
            "representative_entry_ids": p_reps,
            "token_cap_projections": {
                "token_cap": vcfg.config.token_cap,
                "any_member_le_cap": {
                    "component_count": len(any_le),
                    "entry_count_whole_components": sum(c["member_count"] for c in any_le),
                    "entry_count_le_cap_members": sum(
                        c["token_cap_projection"]["members_le_cap_count"] for c in any_le
                    ),
                    "component_ids": [c["component_id"] for c in any_le],
                    "global_representative_entry_ids": (
                        sorted(
                            c["representative_entry_id"]
                            for c in any_le
                            if c["representative_entry_id"] is not None
                        )
                    ),
                    "cap_eligible_representative_entry_ids": (
                        sorted(
                            c["cap_eligible_representative_entry_id"]
                            for c in any_le
                            if c["cap_eligible_representative_entry_id"] is not None
                        )
                    ),
                },
                "all_members_le_cap": {
                    "component_count": len(all_le),
                    "entry_count": sum(c["member_count"] for c in all_le),
                    "component_ids": [c["component_id"] for c in all_le],
                    "representative_entry_ids": (
                        sorted(
                            c["representative_entry_id"]
                            for c in all_le
                            if c["representative_entry_id"] is not None
                        )
                    ),
                },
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

        pk_short = _pair_key(h80_flag, cand["has_unscreened_short_rna"])
        pk_gap = _pair_key(h80_flag, cand["has_candidate_screening_gap"])
        comp_or_by_component["h80_vs_unscreened_short_rna_2x2"][pk_short] += 1
        comp_or_by_component["h80_vs_candidate_screening_gap_2x2"][pk_gap] += 1
        comp_or_by_component["strict_rna_unseen"][strict_st] += 1

        comp_or_by_inherited_entries["known_h80_shared"][
            "true" if h80_flag else "false"
        ] += mcount
        comp_or_by_inherited_entries["h80_vs_unscreened_short_rna_2x2"][pk_short] += mcount
        comp_or_by_inherited_entries["h80_vs_candidate_screening_gap_2x2"][pk_gap] += mcount
        comp_or_by_inherited_entries["strict_rna_unseen"][strict_st] += mcount

        cp = comp_or_by_partition[part]
        cp["component_count"] += 1
        cp["entry_count"] += mcount
        cp["by_component_h80_vs_unscreened_short_rna_2x2"][pk_short] += 1
        cp["by_component_h80_vs_candidate_screening_gap_2x2"][pk_gap] += 1
        cp["by_member_inherited_h80_vs_unscreened_short_rna_2x2"][pk_short] += mcount
        cp["by_member_inherited_h80_vs_candidate_screening_gap_2x2"][pk_gap] += mcount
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

        return {
            "eligible_component_count": len(elig),
            "eligible_entry_count": sum(c["member_count"] for c in elig),
            "eligible_component_ids": [c["component_id"] for c in elig],
            "eligible_representative_ids": sorted(
                c["representative_entry_id"]
                for c in elig
                if c["representative_entry_id"] is not None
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
            "eligible_token_cap_projections": {
                "any_member_le_cap_component_count": sum(
                    1 for c in elig if c["token_cap_projection"]["any_member_le_cap"]
                ),
                "all_members_le_cap_component_count": sum(
                    1 for c in elig if c["token_cap_projection"]["all_members_le_cap"]
                ),
            },
        }

    a_test_comps = [c for c in components_out if c["partition"] == PartitionName.A_TEST.value]
    b_test_comps = [c for c in components_out if c["partition"] == PartitionName.B_TEST.value]
    combined_test_comps = [
        c
        for c in components_out
        if c["partition"] in (PartitionName.A_TEST.value, PartitionName.B_TEST.value)
    ]

    deterministic_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "config": vcfg.config.to_dict(),
        "summary": {
            "totals": {
                "total_entries": len(all_entry_ids),
                "total_components": len(components_out),
                "total_explicit_edges": len(normalized_edges),
                "total_linking_feature_groups": linking_group_count,
            },
            "partitions": partitions_summary,
            "quarantine_reason_breakdown": quarantine_breakdown,
            "risk_axis_counts_entry_level": {
                "overall": entry_axis_counts,
                "by_partition": entry_axis_by_partition,
            },
            "risk_axis_counts_component_or": {
                "by_component": comp_or_by_component,
                "by_member_inherited_component_or": comp_or_by_inherited_entries,
                "by_partition": comp_or_by_partition,
            },
            "strict_rna_unseen_subsets": {
                "A_TEST": _summarize_strict_subset(a_test_comps),
                "B_TEST": _summarize_strict_subset(b_test_comps),
                "COMBINED_TESTS": _summarize_strict_subset(combined_test_comps),
                "ALL_PARTITIONS_AUDIT": _summarize_strict_subset(components_out),
            },
            "invariants_verified": {
                "all_entries_assigned_exactly_once": True,
                "partitions_pairwise_disjoint": True,
                "zero_split_components": True,
                "quarantine_isolated_from_tracks": True,
                "unknown_unproven_never_in_active_tracks": True,
                "cross_window_never_in_active_tracks": True,
                "representative_is_lex_min_member": True,
            },
        },
        "components": components_out,
        "entries": entries_out,
    }

    # Explicit post-condition invariant verification (fail-closed, zero assert)
    verify_registry_invariants(deterministic_payload)

    payload_sha256 = canonical_json_sha256(deterministic_payload)
    elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    try:
        with open(__file__, "rb") as fh:
            module_sha256 = hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        module_sha256 = "UNAVAILABLE"

    operational_metadata = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "pid": os.getpid(),
        "hostname": os.uname().nodename,
        "elapsed_ms": round(elapsed_ms, 3),
        "module_sha256": module_sha256,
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
        description="Phase 7 Dual-Track Whole-Component Family Registry Partitioner (V1)"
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
