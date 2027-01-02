"""Shared receipt checks. These checks must also run under python -O."""
import hashlib
import json
import math
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = "e850a6b16b3d254ba9a7f67cefd9b59e111fb2036ae036d2703d050aff6ab611"
ALLOC = "362695d84ef974973c8cfb58f60fae9cf4916b7d3d6fe0386d1e091b8482add3"
ARMS = {"A": "NATIVE", "D": "BALANCED"}
QUOTA = {"RNA": 7600, "RNP": 10400, "MIXED": 2000}
CAPS = (4000, 4000, 2400)
LIMITS = {"RNA": 18, "RNP": 14, "MIXED": 14}
BANNED = re.compile(r"(?i)(banned_template_pdbs|post250630_full_audit|ban_future|ban_pdbs_all_heldout|mc.blindtest|sealed.blind|lockbox|sharc|tb.seq|rfam15[._]1|rfam/full_alignments|rfam_full.fa)")
LEGACY = re.compile(r"(?i)(?:^|[./_\\-])(?:rfm(?:cofold)?(?:[_.-]?v?[0-9]+)?|prediff(?:usion)?[a-z0-9]*|rnet2[a-z0-9]*|ribonanzanet2|tbm[0-9]*|omniv2[0-9]*|unified_model_v3)(?:$|[./_\\-])")


class AuditError(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise AuditError(reason)


def reject(fn, reason):
    try:
        fn()
    except (ValueError, RuntimeError, FloatingPointError, TypeError):
        return
    raise AuditError("negative case accepted: " + reason)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def digest(s):
    return isinstance(s, str) and bool(re.fullmatch("[a-f0-9]{64}", s))


def key(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(p, expected):
    p = Path(p)
    need(digest(expected) and p.is_file() and sha(p) == expected, f"wrong file digest: {p.name}")
    return p


def _obj(items):
    obj = dict(items)
    need(len(obj) == len(items), "duplicate JSON key")
    return obj


def _bad(s):
    raise AuditError("invalid numeric literal: " + s)


def parse(s):
    return json.loads(s, parse_constant=_bad, object_pairs_hook=_obj)


def read(p):
    return parse(Path(p).read_bytes())


def lines(p):
    with Path(p).open("rb") as f:
        for line in f:
            yield parse(line)


def output(p, x):
    data = json.dumps(x, sort_keys=True, allow_nan=False, indent=2, ensure_ascii=False) + "\n"
    if p is None:
        print(data, end="")
    else:
        with Path(p).open("x", encoding="utf-8") as f:
            f.write(data)


def manifests(base, filename="SHA256SUMS"):
    """Verify every declared artifact. Never follow paths out of the package."""
    base = Path(base).resolve()
    p = base / filename
    need(p.is_file() and not p.is_symlink(), f"missing {filename}")
    seen = {}
    for line in p.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        path = Path(name.removeprefix("*"))
        need(not path.is_absolute() and ".." not in path.parts and not BANNED.search(str(path)),
             "invalid manifest path")
        dest = base / path
        need(dest.resolve() == dest and str(path) not in seen, "duplicate path or symlink")
        checked(dest, h)
        seen[str(path)] = h
    need(seen, "empty manifest")
    return seen


def lock_cpu():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "expected CUDA_VISIBLE_DEVICES=''")
    need(set(os.sched_getaffinity(0)) <= set(range(128, 224)), "expected taskset -c 128-223")
    for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env] = "1"
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", LAYERNORM_TYPE="torch")

