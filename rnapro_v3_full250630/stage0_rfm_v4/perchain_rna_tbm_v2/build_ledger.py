"""Write portable digests of the isolated products and code. Exclude temporary scoring caches."""
from base import *
from concurrent.futures import ThreadPoolExecutor
import subprocess
report=rd(V/'perchain_tbm_v2_summary.json')
entries=[]
def seal(folder,files):
    assert all(p.resolve().is_relative_to(V) and p.is_file() and not p.is_symlink() for p in files)
    paths=sorted(files)
    assert len(paths)==len(set(paths))
    with ThreadPoolExecutor(6) as pool:
        out=''.join(f'{d}  {p.relative_to(folder)}\n' for p,d in zip(paths,pool.map(dg,paths)))
    write(folder/'SHA256SUMS',out)
    subprocess.run(['sha256sum','--quiet','--strict','-c','SHA256SUMS'],cwd=folder,check=True)
    print(folder.name,len(paths),dg(folder/'SHA256SUMS'),flush=True)
for tier in ('tier_strict','tier_expanded','frozen_rule_control'):
    d=V/tier
    points=list((d/'accepted/npz').glob('*/*.npz'))
    assert len(points)==report['comparisons'][tier]['positive']['instances']
    seal(d,points+[d/'BUILD_ID',d/'policy.json',d/'ledger/candidates.jsonl',d/'ledger/queries.jsonl',d/'accepted/bindings.json',d/'accepted/index.json',d/'accepted/manifest.json'])
    entries.append(d/'SHA256SUMS')
for part in ('cm','bridge','roots'):
    guard(V/part/'SHA256SUMS',report['manifests_sha256'][part])
    entries.append(V/part/'SHA256SUMS')
for pattern in ('*.json','*.jsonl','*.py','*.sh','README.md','logs/*.log','logs/*.exit'):
    entries.extend(V.glob(pattern))
entries.extend([V/'agy/20261230T114339Z_inputs_queries_cm_preaudit_PASS.md'])
seal(V,entries)
