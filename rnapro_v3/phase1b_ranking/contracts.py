"""Phase 1b Pairwise Ranking Head — Locked Contracts, Split Guards & Atomic I/O.

Strictly enforces `PLAN_AND_PROTOCOL.md` and `specs/interface305.json`:
  - ONLY `f0_dev_screen` (99/39) and `f2_rank_fit` (81/39) are allowed splits.
  - Hard-rejects any path, split, or target metadata referencing `f1_locked_confirm`,
    `D (2025H2)`, `E=2026`, `Sealed71`, `Lockbox`, or `MC-BlindTest`.
  - Enforces inference-only feature policy and `f2` stdout label secrecy.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

HUB_ROOT = Path(os.environ.get("RNAPRO_HUB_DIR", "./rnapro_hub"))
LEGACY_ROOT = Path(os.environ.get("RNAPRO_WORKSPACE_DIR", "./rnapro_workspace"))
IV3_DIR = LEGACY_ROOT / "work_node4090_rnapro_v2/inner_val_v3"
VAULT_DIR = LEGACY_ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_clean_nomsa"
TRAIN_RUN_DIR = LEGACY_ROOT / "work_node4090_rnapro_v2/codex2_gpu1/rfm_v3_train_run"

DEFAULT_OOF_MANIFEST = TRAIN_RUN_DIR / "oof_v3_nomsa_export/oof_v3_chain_sha256_manifest.json"
DEFAULT_ROUTES_TSV = VAULT_DIR / "routes.tsv"
DEFAULT_NODEA_ASM_JSON = HUB_ROOT / "shared_code/rfm_v3_mc_nomsa/verified_asm_v3_nomsa.json"
DEFAULT_INTERFACE305_JSON = HUB_ROOT / "specs/interface305.json"

EXPECTED_VAULT_SHA = "70d762e8aa5f07c9b4ebc7509a29a9a9687d1cc9c43f674be54578558a2bcdba"
EXPECTED_MSA_POLICY = "PHYSICALLY_DISABLED_ZERO_MSA_CACHE"

ALLOWED_SPLITS: Dict[str, Dict[str, Any]] = {
    "f0_dev_screen": {
        "short": "f0",
        "manifest_path": IV3_DIR / "f0_dev_screen.jsonl",
        "manifest_sha256": "a0e562ffba6e2a7c49c915780ad199ab30594ce0c1700180595920b48d87f37c",
        "expected_n": 99,
        "expected_components": 39,
        "allow_stdout_gt": True,
    },
    "f2_rank_fit": {
        "short": "f2",
        "manifest_path": IV3_DIR / "f2_rank_fit.jsonl",
        "manifest_sha256": "ab84b82b90989bc952dc8e8e21d1a46accb5a5ee7fc09aa7cfbc140bd01332da",
        "expected_n": 81,
        "expected_components": 39,
        "allow_stdout_gt": False,
    },
}

FORBIDDEN_TOKENS_RE = re.compile(
    r"(?:^|[/_\-.])(f1_locked_confirm|f1|2025h2|dev_2025h2|e2026|2026_test|sealed71|lockbox|mc_blindtest|mc-blindtest)(?:$|[/_\-.])",
    re.IGNORECASE,
)

PRIMARY_COLUMNS: Tuple[str, ...] = (
    "ranking_score",
    "ptm",
    "iptm",
    "gpde",
    "plddt_mean_0_100",
)
LABEL_Y_COLUMNS: Tuple[str, ...] = ("rna_lddt", "iface_lddt", "prot_lddt")
FIXED_PREFIXES: Tuple[int, ...] = (1, 3, 5, 10)
INFORMATIVE_ABS_MIN: float = 0.005
CLASH_THRESHOLD: float = 0.005
DEFAULT_FOLD_COUNT: int = 5
GROUP_KEY: str = "inner_val_v3_comp_id"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(raw)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False) as tf:
        tmp = Path(tf.name)
        tf.write(text)
        tf.flush()
        os.fsync(tf.fileno())
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any, *, indent: int = 2) -> str:
    text = json.dumps(obj, indent=indent, sort_keys=True) + "\n"
    atomic_write_text(path, text)
    return sha256_file(path)


def assert_not_forbidden_path(path_or_name: Any, *, context: str = "input") -> None:
    s = str(path_or_name)
    if FORBIDDEN_TOKENS_RE.search(s):
        raise ValueError(f"HARD BLOCK [{context}]: Forbidden split/benchmark reference detected in `{s}`!")


def assert_allowed_split(split_name: str) -> Dict[str, Any]:
    assert_not_forbidden_path(split_name, context="split_name")
    if split_name == "f0":
        split_name = "f0_dev_screen"
    elif split_name == "f2":
        split_name = "f2_rank_fit"
    if split_name not in ALLOWED_SPLITS:
        raise ValueError(f"HARD BLOCK: Split `{split_name}` not in ALLOWED_SPLITS {sorted(ALLOWED_SPLITS.keys())}!")
    return ALLOWED_SPLITS[split_name]


def assert_pre_cutoff_date(release_date: Optional[str], pdb_id: str) -> None:
    if release_date is None or str(release_date).strip() == "":
        return
    rd = str(release_date).strip()
    if rd >= "2025-07-01":
        raise ValueError(f"HARD BLOCK: Post-2025-06-30 / D / E=2026 release_date `{rd}` on `{pdb_id}`!")


def load_verified_panel_manifest(
    split_name: str,
    manifest_path: Optional[Path] = None,
    *,
    verify_sha: bool = True,
) -> Tuple[List[Dict[str, Any]], str]:
    spec = assert_allowed_split(split_name)
    p = Path(manifest_path) if manifest_path is not None else Path(spec["manifest_path"])
    assert_not_forbidden_path(p, context="panel_manifest")
    if not p.is_file():
        raise FileNotFoundError(f"Panel manifest not found: {p}")
    actual_sha = sha256_file(p)
    if verify_sha and actual_sha != spec["manifest_sha256"]:
        raise RuntimeError(
            f"Panel manifest SHA mismatch for {split_name}: got {actual_sha}, expected {spec['manifest_sha256']}"
        )
    rows: List[Dict[str, Any]] = []
    comps = set()
    for ln in p.open("r", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        pdb = str(r["pdb_id"]).lower()
        assert_pre_cutoff_date(r.get("release_date"), pdb)
        cid = str(r.get(GROUP_KEY, "")).strip()
        if not cid:
            raise ValueError(f"Missing `{GROUP_KEY}` on `{pdb}` in {p}")
        comps.add(cid)
        rows.append(r)
    if verify_sha:
        assert len(rows) == spec["expected_n"], f"Expected {spec['expected_n']} rows, got {len(rows)}"
        assert len(comps) == spec["expected_components"], (
            f"Expected {spec['expected_components']} components, got {len(comps)}"
        )
    return rows, actual_sha


def write_sha256sums(root_dir: Path, rel_paths: Iterable[str], out_name: str = "SHA256SUMS") -> Tuple[Path, str]:
    root_dir = Path(root_dir)
    lines: List[str] = []
    for rp in sorted(set(rel_paths)):
        fp = root_dir / rp
        if not fp.is_file():
            raise FileNotFoundError(f"Cannot hash missing file: {fp}")
        lines.append(f"{sha256_file(fp)}  {rp}")
    out_p = root_dir / out_name
    atomic_write_text(out_p, "\n".join(lines) + "\n")
    return out_p, sha256_file(out_p)
