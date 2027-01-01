"""Read-only verification of B's core tables and upstream checksums. Does not invoke a model."""
import base73 as b
from base73 import *
import runpy
counts={}
def verifyfolder(root,h=None):
    s=root/'SHA256SUMS'
    if h:check(s,h)
    lines=s.read_text().splitlines()
    for row in lines:
        digest,fn=row.split('  ',1)
        f=(root/fn).resolve()
        assert f.is_relative_to(root)
        check(f,digest)
    print('verified',root.name,len(lines),sha(s))
def eq_table(f,rows,cols=None):
    rows=list(rows)
    cols=cols or list(dict.fromkeys(k for r in rows for k in r))
    string=io.StringIO()
    w=csv.DictWriter(string,fieldnames=cols,delimiter='\t',lineterminator='\n');w.writeheader()
    for r in rows:w.writerow({k:dump(x) if type(x) in [list,tuple,set,dict] else x for k,x in r.items()})
    assert f.read_bytes()==string.getvalue().encode(),f
    counts[f.name]=len(rows)
def eq_put(f,x):
    assert f.read_bytes()==(dump(x)+'\n').encode(),f
    counts[f.name]=len(x)
verifyfolder(A,'d0e0a6e2fcd3fcdb72c1cce8216f484771459301f9d7f0a2e2560d1f90e7c540')
check(B68/'PREREG.md','840070bde32b4c8227308fbea00cebac7495f35880785d0d35d9372a289d7089')
check(U/'if4_b66_review/GATES_IF4.md','652bdcfcd53a775e11bfe5076de34e76207662674db51cfb44f2d7ef94753fc2')
if (D/'SHA256SUMS').is_file():verifyfolder(D)
for row in (D/'plan.sha256').read_text().splitlines():
    h,fn=row.split('  ',1);check(D/fn,h)
b.table=eq_table;b.put=eq_put
from peer73 import reportpeer
from blocks73 import report
from matched73 import check_mates,coverage
from split73 import compute,metrics
report()
reportpeer()
es,fields,s=compute()
m,sz,de=metrics(es,fields)
eq_put(D/'edge_checks.json',s)
eq_table(D/'partition_cross.tsv',m);eq_table(D/'partition_capacity.tsv',sz);eq_table(D/'partition_flags.tsv',de)
alt,mat=check_mates()
eq_table(D/'mate_labels.tsv',alt);eq_table(D/'swap_capacity.tsv',mat);eq_table(D/'pool_opportunity.tsv',coverage())
runpy.run_path(str(D/'ceiling73.py'))
if '--full' in sys.argv:
    from broad73 import review
    de,au=review()
    eq_table(D/'broad_check.tsv',de);eq_table(D/'broad_summary.tsv',au)
print('read-only replay PASS',len(counts),sum(counts.values()))
