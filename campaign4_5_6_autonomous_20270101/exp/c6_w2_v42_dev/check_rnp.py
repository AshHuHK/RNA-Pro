from pathlib import Path as P
import json,sys
for p in sorted((P(sys.argv[1])/'poses/v42_rnp').glob('*/fb*/*/receipt.json')):
  r=json.loads(p.read_text());f=r.get('candidate',r['after'])
  if r['status']!='unchanged':
    a=f['protein']
    print('/'.join(p.parts[-4:-1]),r['status'],f['nb20'],round(f.get('extra_min') or 0,3),a['movable_atoms'],*[round(a.get(k,0),4) for k in ['sidechain_max','new_clashes','bond_delta_max','plane_delta_max','stereo_bad']],','.join(r['reasons']))
