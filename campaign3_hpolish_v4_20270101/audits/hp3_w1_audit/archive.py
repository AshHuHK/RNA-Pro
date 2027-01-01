"""List persistent results, excluding only runtime caches and the enclosing manifest itself."""
from pathlib import Path
import hashlib
p=Path(__file__).resolve().parent
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
files=sorted(q for q in p.rglob('*') if q.is_file() and not q.is_relative_to(p/'runtime') and q!=p/'SHA256SUMS')
assert all(q.resolve()==q and q.is_relative_to(p) for q in files)
with (p/'SHA256SUMS').open('x') as f:
    for q in files:print(sha(q),q.relative_to(p),sep='  ',file=f)
print(len(files),sha(p/'SHA256SUMS'))
