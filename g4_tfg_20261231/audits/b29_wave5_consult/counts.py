import sys,csv
from pathlib import Path
t=list(csv.DictReader(Path(__file__).with_name('history.tsv').read_text().splitlines(),delimiter='\t'))
assert len(t)==96
print('Coverage is contiguous inclusion of every reference layer, up to reversal of the layer list.')
print('phase arm ref n safe safe_incomplete self_any self_full self_off_ref_any ref_path')
for s in ['oof','family']:
 for v in ('Q','J'):
  for y in ['main','ext']:
   r=[x for x in t if x['phase']==s and x['arm'][0]==v]
   a=[x for x in r if int(x['safe']) and x['covers_'+y]=='0']
   print(s,v,y,len(r),sum(int(x['safe']) for x in r),len(a),*(sum(bool(int(x[c])) for x in a) for c in ['self_rings','self_path','self_non'+y+'_rings',y+'_path']))
