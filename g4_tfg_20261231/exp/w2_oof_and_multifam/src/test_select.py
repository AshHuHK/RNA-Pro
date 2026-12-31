"""Synthetic inputs only. All selector I/O is mocked, including publication."""
import io
import json
import unittest
from contextlib import redirect_stderr,redirect_stdout
from unittest.mock import patch,MagicMock
import sys
sys.dont_write_bytecode = True
import lock_selection as sel

def rows(*values):
    return [dict(slot=i,tape_sha='a'*64,ranking_score=v,eligible=ok)
            for i,(v,ok) in enumerate(values)]

def picks(name,*values):
    return tuple(sel.choose(name,rows(*values))['selected'].values())

def fake_manifest(slot,damage=None):
    gates = {key:0 for key in sel.GATES}
    metadata = dict(name='FAKE',seed=sel.SEED,entity='K2',arm='CoordTwoStage' if slot else 'NoForceV2',
                    tape_sha='a'*64,polished=dict(gates,all_safety_ok=True))
    if slot:
        metadata.update(slot=slot,oof_sha=sel.OOF_SHA)
    confidence = dict(ranking_score=-.1)
    if damage:
        damage(metadata,confidence)
    blobs = {'meta.json':json.dumps(metadata).encode(),'polished_conf.json':json.dumps(confidence).encode()}
    files = {k:sel.digest(v) for k,v in blobs.items()}
    files.update({k:'f'*64 for k in (*sel.COORDS,'raw_conf.json')})
    blobs['SHA256SUMS'] = ''.join(f'{h}  {k}\n' for k,h in files.items()).encode()
    return blobs

class Synthetic(unittest.TestCase):
    def test_unfiltered_r0_safe_r1_and_f_abstention(self):
        self.assertEqual(picks('FAKE',(.9,True),(1.,False),(.2,True),(.6,True)), (1,3,0))

    def test_ties_and_negative_scores(self):
        self.assertEqual(picks('FAKE',(-.2,True),(-.2,True),(-.2,True)),(1,1,0))
        self.assertEqual(picks('FAKE',(0,False),(-.5,True),(-.3,True),(-.3,True)),(1,2,2))

    def test_no_fold_and_failed_slots(self):
        self.assertEqual(picks('8FYH',(-.2,True)),(0,0,0))
        self.assertEqual(picks('FAKE',(.1,True),(.3,False)),(1,None,0))
        self.assertEqual(picks('FAKE',(.1,False),(.3,False)),(1,None,None))
        self.assertRaises(ValueError,picks,'FAKE',(.5,True))

    def test_unpaired_or_noncontiguous_slots(self):
        for field,value in [('slot',4),('tape_sha','b'*64)]:
            r = rows((.1,True),(.2,True))
            r[1][field] = value
            self.assertRaises(ValueError,sel.choose,'FAKE',r)

    def test_manifest_limited_io(self):
        for slot in (0,1):
            blobs = fake_manifest(slot)
            with patch.object(sel,'read',side_effect=lambda p:blobs[p.name]) as read:
                r = sel.record('FAKE',slot)
            self.assertEqual(r['slot'],slot)
            self.assertEqual(set(r['coord_sha256']),set(sel.COORDS))
            self.assertEqual({v.args[0].name for v in read.call_args_list},set(blobs))

    def test_identity_safety_and_score_guards(self):
        for damage in [lambda m,c:m.update(slot=2), lambda m,c:m.update(entity='LI2'),
                       lambda m,c:m.update(oof_sha='b'*64),lambda m,c:m.update(seed=7),
                       lambda m,c:m['polished'].update(all_clash_lt20=1),
                       lambda m,c:c.update(ranking_score=float('nan'))]:
            blobs = fake_manifest(1,damage)
            with patch.object(sel,'read',side_effect=lambda p:blobs[p.name]):
                self.assertRaises(ValueError,sel.record,'FAKE',1)

    def test_corrupt_manifest_or_digest(self):
        blobs = fake_manifest(1)
        line = blobs['SHA256SUMS'].splitlines()[0]+b'\n'
        for bad in (line,blobs['SHA256SUMS']+line,blobs['SHA256SUMS'][:-1]):
            self.assertRaises(ValueError,sel.parse_manifest,bad)
        blobs['polished_conf.json'] += b' '
        with patch.object(sel,'read',side_effect=lambda p:blobs[p.name]):
            self.assertRaises(ValueError,sel.record,'FAKE',1)

    def test_published_output_is_not_replaced(self):
        dest = MagicMock()
        dest.is_symlink.return_value = False
        dest.exists.return_value = True
        dest.iterdir.return_value = iter([sel.ARTIFACT])
        with patch.object(sel,'WAVE') as wave,patch.object(sel.tempfile,'TemporaryDirectory') as tmp:
            wave.__truediv__.return_value = dest
            self.assertRaises(FileExistsError,sel.publish,{})
            tmp.assert_not_called()

    def test_failed_rule_is_locked_and_reported(self):
        row = sel.choose('FAKE',rows((.1,True),(.2,False)))
        payload = dict(targets={'FAKE':row})
        with patch.object(sel,'build',return_value=payload),patch.object(sel,'publish',return_value='stub') as pub:
            with redirect_stderr(io.StringIO()) as err, redirect_stdout(io.StringIO()) as out:
                self.assertEqual(sel.main(),2)
            pub.assert_called_once_with(payload)
            self.assertIn('ALERT R1_Conf3D FAKE',err.getvalue())
            self.assertIn('R1_Conf3D FAKE=FAIL',out.getvalue())

if __name__=='__main__':
    unittest.main(verbosity=2)
