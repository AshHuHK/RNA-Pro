"""Synthetic-only CLI and gate tests. File reads and writes are mocked in memory."""
import csv
import io
import json
import sys
import unittest
from dataclasses import replace
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import adjudicate as g

def fake_cell(k,i,wrong,arms):
    strain = i//64 if k=='flex' else 0
    if k=='real':
        L = 3 if wrong else 1
    elif k=='crystal':
        L = 0
    else:
        j = i%64 if k=='flex' else i
        L = 1 if j<16 else 2 if j<32 else 4
    result = {}
    for arm in arms:
        active = arm in (g.TRUE,g.ORTHO)
        down = active and (k!='real' or i<=2)
        E = int(active and L>=2)
        result[arm] = g.Row(strain,D(L),0,D(E),D('-.02') if down else D(0),
                            D('.1'),D('.04'),D('.02'),D('.02'),D('.002'),1,0,D(0))
    return result

def fixture():
    a,b = {},{}
    for j,t in enumerate(g.IDS):
        for d in g.DOMAINS:
            for k in (g.TYPES if j==0 else ('rigid',)):
                for i in range(512):
                    a[t,d,k,i] = fake_cell(k,i,j<5,g.ARMS_A)
                    if d=='pred' and 2 <= a[t,d,k,i][g.TRUE].lrms < 4:
                        b[t,d,k,i] = fake_cell(k,i,j<5,g.ARMS_B)
            a[t,d,'real',1] = fake_cell('real',1,j<5,g.ARMS_A)
            a[t,d,'crystal',0] = fake_cell('crystal',0,j<5,g.ARMS_A)
        for i in (1,2,3):
            b[t,'pred','real',i] = fake_cell('real',i,j<5,g.ARMS_B)
    return a,b

def synthetic_tsv(data,stage):
    buf = io.StringIO()
    w = csv.writer(buf,delimiter='\t',lineterminator='\n')
    w.writerow(g.COMMON+(g.EXTRA if stage=='b' else []))
    for (t,d,k,i),cell in data.items():
        for arm,r in cell.items():
            values = [t,d,k,i,r.strain,r.lrms,r.hard,arm,r.E]
            w.writerow(values+([getattr(r,x) for x in g.EXTRA] if stage=='b' else []))
    return buf.getvalue()

class Gates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a,cls.b = fixture()

    def test_cli_both_stages_without_disk(self):
        fake = {'p0a.tsv':synthetic_tsv(self.a,'a').encode(),
                'p0b.tsv':synthetic_tsv(self.b,'b').encode()}
        class Sink(io.StringIO):
            def close(self): pass
        for stage in ('a','b'):
            docs = {}
            def save(path,*args,**kwargs):
                docs[path.name]=Sink()
                return docs[path.name]
            with patch.object(Path,'read_bytes',lambda p:fake[p.name]), \
                 patch.object(Path,'mkdir'),patch.object(Path,'exists',lambda p:False), \
                 patch.object(Path,'open',save),patch.object(sys,'stdout',io.StringIO()), \
                 patch.object(sys,'argv',['adjudicate.py','in','out',stage]):
                g.main()
            s = json.loads(docs['summary.json'].getvalue())
            self.assertTrue(s['pass'])
            self.assertFalse(s['pass_incl_ortho'])
            self.assertEqual(len(s['real_misses']),5)
            self.assertEqual(len(s['sources_sha256']),1 if stage=='a' else 2)
            self.assertEqual(len(docs['target.tsv'].getvalue().splitlines()),1+(192 if stage=='a' else 128))
            if stage=='a':
                self.assertEqual(s['domains']['pred']['median_A'][g.TRUE],'1')
                self.assertEqual(s['real_better_of_5'],5)
            else:
                self.assertTrue(s['dose_gate'])
                self.assertEqual(s['doses'][g.DECOYS[0]]['all']['n'],280)
                self.assertEqual(s['real_pass_of_5'],5)

    def test_tie_exact_and_no_cross_stratum_pairs(self):
        self.assertEqual(g.auc([1,2],[2,3]),F(7,8))
        self.assertIsNone(g.auc([], [2]))
        q = self.a['w01','pred','rigid',0][g.TRUE]
        layer = [q,replace(q,lrms=D(2),strain=1)]
        self.assertIsNone(g.layer_a(layer)['A'])
        equal = [q]*12+[replace(q,lrms=D(2),E=D(1))]*3
        equal += [replace(q,strain=1,E=D(3)),replace(q,strain=1,lrms=D(2))]
        self.assertEqual(g.layer_a(equal)['A'],F(1,2))
        self.assertEqual(g.layer_a(equal)['pairs'],37)

    def test_coverage_fails_only_affected_domain(self):
        a = self.a.copy()
        for t in g.IDS[1:4]:
            key = (t,'ref','rigid',0)
            a[key] = {k:replace(r,hard=1) for k,r in a[key].items()}
        summary,tables = g.adjudicate_a(a)
        self.assertEqual(summary['domains']['ref']['targets_pass'],5)
        self.assertTrue(summary['domains']['pred']['pass'])
        self.assertFalse(summary['pass'])
        fail = [r for r in tables['target'] if r['missing'] and r['arm']==g.TRUE]
        self.assertEqual(len(fail),3)
        self.assertTrue(all(r['A']==F(1,2) and r['raw_A']==1 and r['near']==15 for r in fail))

    def test_both_real_gates_fail_independently(self):
        a,b = self.a.copy(), self.b.copy()
        for t in g.IDS[:4]:
            key = (t,'pred','real',1)
            a[key] = dict(a[key],TrueForce=replace(a[key][g.TRUE],E=D(0)))
            b[key] = dict(b[key],TrueForce=replace(b[key][g.TRUE],dl=D(0),E=D(0)))
        sa,_ = g.adjudicate_a(a)
        sb,_ = g.adjudicate_b(b,a)
        self.assertEqual(sa['real_better_of_5'],1)
        self.assertEqual(sb['real_pass_of_5'],1)
        self.assertFalse(sa['pass'] or sb['pass'])
        self.assertTrue(sb['coverage_gate'] and sb['specificity'] and sb['dose_gate'])

    def test_six_of_eight_exact_cutoffs_and_equal_kinds(self):
        a,b = self.a.copy(), self.b.copy()
        for t in g.IDS[1:]:
            for i in range(16,36):
                key = (t,'pred','rigid',i)
                a[key] = {arm:replace(r,lrms=D(2)) for arm,r in a[key].items()}
                e = D(1 if i<29 and t not in g.IDS[-2:] else -1)
                a[key][g.TRUE] = replace(a[key][g.TRUE],E=e)
                b[key] = fake_cell('rigid',16,True,g.ARMS_B)
                dl = D('-.02') if i<28 and t not in g.IDS[-2:] else D(0)
                b[key][g.TRUE] = replace(b[key][g.TRUE],E=e,dl=dl)
        for key,cell in list(b.items()):
            t,_,kind,i = key
            if t=='w01' and kind in g.TYPES:
                # 8/16 rigid and 96/128 flex, equal-kind rate 5/8, not 104/144.
                down = i<24 if kind=='rigid' else i%64<28
                b[key] = dict(cell,TrueForce=replace(cell[g.TRUE],dl=D('-.02') if down else D(0)))
        sa,_ = g.adjudicate_a(a)
        sb,tbl = g.adjudicate_b(b,a)
        self.assertEqual(sa['domains']['pred']['targets_pass'],6)
        self.assertEqual(sa['domains']['pred']['median_A'][g.TRUE],F(13,20))
        self.assertEqual(sb['targets_pass'],6)
        self.assertTrue(sa['pass'] and sb['pass'])
        self.assertEqual(tbl['target'][0]['rate'],F(5,8))
        self.assertEqual(tbl['target'][0]['pooled_rate'],F(104,144))

    def test_exact_inequalities_and_weighting(self):
        q = self.b['w01','pred','real',1][g.TRUE]
        self.assertEqual(q.down,1)
        self.assertEqual(replace(q,D=g.EPS).down,0)
        self.assertEqual(replace(q,dl=D(0)).down,0)
        self.assertEqual(replace(q,accepted=0,D=D(0),dl=D(0)).down,0)
        self.assertEqual(g.weighted_median([[D(-1)]*3,[D(2)]]),D('.5'))
        self.assertEqual(g.weighted_median([[D(-1)]*5,[D(-2),D(2)]]),D(-1))
        self.assertIsNone(g.weighted_median([]))
        scores={g.TRUE:F(65,100),'control':F(60,100)}
        self.assertEqual(g.compare(scores,['control'],'A')[0]['pass_gap'],1)
        scores[g.TRUE] -= F(1,100000000)
        self.assertEqual(g.compare(scores,['control'],'A')[0]['pass_gap'],0)

    def test_dose_endpoints_and_failed_components(self):
        r = self.b['w01','pred','real',1][g.TRUE]
        self.assertTrue(g.dose(r,replace(r,D=D('.095'),Datt=D('.042')))['identifiable'])
        for change in (dict(D=D('.09499')),dict(Datt=D('.042001')),dict(part_gap=D('.00199')),
                       dict(Dpart=D('.01')),dict(Dpart_true=D('1e-8')),dict(D=D(0))):
            self.assertFalse(g.dose(r,replace(r,**change))['identifiable'])
        self.assertFalse(g.dose(replace(r,Datt=D(0)),r)['identifiable'])

    def test_single_failed_decoy_and_cap(self):
        b = self.b.copy()
        key = ('w08','pred','real',3)
        arm = g.DECOYS[1]
        b[key] = dict(b[key])
        b[key][arm] = replace(b[key][arm],part_gap=D(0))
        s,_ = g.adjudicate_b(b,self.a)
        self.assertTrue(s['direction_gate'] and s['step_gate'])
        self.assertFalse(s['dose_gate'] or s['pass'])
        self.assertEqual(s['doses'][arm]['real']['fail'],1)
        b[key][arm] = replace(self.b[key][arm],D=D('.10000001'))
        s,_ = g.adjudicate_b(b,self.a)
        self.assertTrue(s['dose_gate'])
        self.assertFalse(s['step_gate'] or s['pass'])

    def test_missing_rows_and_malformed_data(self):
        a,b = self.a.copy(), self.b.copy()
        a.pop(('w01','ref','flex',17))
        b.pop(('w01','pred','rigid',16))
        with self.assertRaises(ValueError): g.validate_a(a)
        with self.assertRaises(ValueError): g.validate_b(b,self.a)
        key = ('w01','pred','real',1)
        txt = synthetic_tsv({key:self.b[key]},'b')
        rows = txt.splitlines(keepends=True)
        for variant in (txt+rows[1],''.join(rows[:-1]),txt.replace('TrueForce\t1','TrueForce\tnan'),
                        txt.replace('0.002\t1\t','0.002\t0\t')):
            with self.assertRaises(ValueError): g.parse(io.StringIO(variant),'b')

if __name__ == '__main__':
    unittest.main(verbosity=2)
