"""Independent adversarial and metadata tests for sealed package; no reference structures here."""
import launch59
from c3 import *
from source59 import metadata
from hpolish_rna import polish_bytes
from hpolish_rna.polish import encode_json
def raw(k):return (D/'inputs'/(k+'.cif')).read_bytes()
def change(buf,fn):
    lines=[]
    for l in buf.decode().splitlines():
        if l.startswith(('ATOM ','HETATM ')):
            a=l.split();assert len(a)==20
            fn(a);l=' '.join(a)
        lines.append(l)
    return ('\n'.join(lines)+'\n').encode()
def bend(a):
    if int(a[8])>=20:a[10]=str(float(a[10])+20.)
def invert(a):a[10]=str(-float(a[10]))
def duplicate(buf):
    src={}
    def fn(a):
        if a[6]=='C':src[a[3]]=a[10:13]
        if a[6]=='D':a[10:13]=src[a[3]]
    return change(buf,fn)
def test():
    tests=[]
    def add(name,v,status,codes=(),**kw):
        opt=dict(mode='v4_allh',device='cpu',pb='on',probe='off',ccd_path=D/'inputs/graphs.json')
        opt.update(kw);a,u=polish_bytes(v,**opt);b,w=polish_bytes(v,**opt)
        assert a==b and encode_json(u)==encode_json(w)
        print(name,u['status'],u['reasons'],flush=True)
        assert u['status'] in status and set(codes)<=set(u['reasons']),(name,u.get('error'))
        if u['status']!='accepted':assert a==v
        if 'before' in u:
            assert metadata(a)[0]==metadata(v)[0]
            if u['status']!='rollback':assert u['after']['safe']
        tests.append(dict(name=name,input=hashb(v),output=hashb(a),status=u['status'],reasons=u['reasons'],exact=True,unchanged=v==a))
        return u,a
    v=raw('p0054')
    u,a=add('RNA_empty_ligand',v,['accepted','unchanged'])
    assert not u['entities']['ligands'] and not u['entities']['n_ions'] and u['after']['chem']['pb_pass']==None
    u,a=add('RNA_broken',change(v,bend),['rollback'],['RNA_LINK_BROKEN']);assert u['before']['link_break']>0
    u,a=add('RNA_reflected',change(v,invert),['rollback'],['RNA_SUGAR_STEREO'])
    assert sum(u['before']['sugar_failures'].values())==4*46
    u,a=add('GET_same_copy',duplicate(raw('p0032')),['rollback'])
    assert u['before']['ll15']>=34 and not u['before']['safe']
    u,a=add('TAC_stereo',raw('p0021'),['rollback'],['LIGAND_STEREO'])
    assert not u['before']['chem']['stereo_ok']
    u,a=add('ternary_bond',raw('p0033'),['rollback'],['RNA_BOND_OUTLIER'])
    assert u['entities']['n_protein']>0 and u['before']['bond_bad']>0
    u,a=add('ternary_false_PB',raw('p0048'),['rollback'],['LIGAND_STEREO'])
    assert u['before']['chem']['pb_pass'] and not u['before']['chem']['stereo_ok']
    u,a=add('CCD_not_supplied',raw('p0032'),['rollback'],['CCD_MISSING'],ccd_path=None)
    u,a=add('Probe_unavailable',v,['rollback'],['PROBE_UNAVAILABLE'],probe='on',tools=D/'absent')
    u,a=add('nonconsecutive',change(v,lambda a:a.__setitem__(8,'90') if a[8]=='46' else None),['rollback'],['RESIDUE_GAP'])
    u,a=add('ambiguous_altloc',change(v,lambda a:a.__setitem__(4,'A') if a[1]=='1001' else None),['rollback'],['ALTLOC'])
    u,a=add('nonfinite',change(v,lambda a:a.__setitem__(10,'NaN') if a[1]=='1001' else None),['rollback'])
    u,a=add('identifier_alias',change(v,lambda a:a.__setitem__(1,'1001') if a[1]=='1002' else None),['rollback'],['DUPLICATE_ID'])
    sample=raw('p0101').replace(b'# original annotations must remain intact',b'_struct.title\n;\nRNA model\nloop_\n_atom_site.Cartn_x\n;\n# original annotations must remain intact').replace(b'\n',b'\r\n')
    u,a=add('multiline_CRLF',sample,['accepted'])
    assert b'RNA model\r\nloop_' in a and metadata(a)[0]==metadata(sample)[0] and b'\r\n' in a
    table(D/'redtests.tsv',tests)
if __name__=='__main__':test()
