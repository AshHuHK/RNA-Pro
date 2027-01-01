"""Synthetic negative controls for the independent native round-trip checker."""
import unittest
import numpy as np
from verify_native import parse, delta, verify_conf, verify_receipt, sha

SPEC = [('proteinChain','G'),('rnaSequence','A')]
CIF = b"""data_demo
_entry.id demo
_struct.title
;A header.
_atom_site.label_atom_id
;
loop_
_chem_comp.id
_chem_comp.name
A 'adenosine'
GLY glycine

# atom loop
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 C CA . GLY A 1 1 1.0 2.0 3.0 1.0 48.00 1
ATOM 2 O O . GLY A 1 1 1.0 2.0 3.5 1.0 48.00 1
ATOM 3 C "C1'" . A B 2 1 1.2500 3.1 3.0 1.0 92.00 1
ATOM 4 O "O3'" . A B 2 1 1.000 3.1 3.0 1.0 92.00 1
#
"""
MOVE = CIF.replace(b'1.2500',b'1.375')

class TestVerifier(unittest.TestCase):
    def test_pass(self):
        a = parse(CIF,SPEC)
        b = parse(MOVE,SPEC)
        self.assertEqual(a.entities['n_protein'],2)
        self.assertEqual(a.xyz.dtype,np.float32)
        self.assertEqual(verify_conf(a,{'per_atom_plddt':[.48,.48,.92002,.92]}),0)
        self.assertEqual(delta(a,a)['n_changed_fields'],0)
        m = delta(a,b)
        self.assertEqual((m['n_changed_fields'],m['max_move'],m['protein_max_diff']),(1,.125,0))
        before = dict(probe={'status':'disabled'},frozen_move=0,lig_move=0,max_move=0,rms_move=0,
                      safe=False,nb20=1,link_bad=0,bond_bad=0,flipped=0,narrow=0)
        after = dict(before,max_move=.125,rms_move=.0625,safe=True,nb20=0)
        receipt = dict(operation='polish',device='cpu',mode='v31',probe_policy='off',pb_policy='off',
                       input_sha256=sha(a.body),output_sha256=sha(b.body),status='accepted',reasons=[],
                       entities=a.entities,before=before,after=after,candidate=after)
        verify_receipt(receipt,'v31',a,b,m,0)
        self.assertRaises(ValueError,verify_receipt,dict(receipt,output_sha256='bad'),'v31',a,b,m,0)
        back = dict(receipt,after=before,status='rollback',output_sha256=sha(a.body),reasons=['guard'])
        verify_receipt(back,'v31',a,a,delta(a,a),1)
        self.assertRaises(ValueError,verify_receipt,back,'v31',a,a,delta(a,a),0)

    def test_reject(self):
        a = parse(CIF,SPEC)
        for label, corrupt in [
                ('confidence',CIF.replace(b'48.00',b'47.00')),
                ('confidence lexical',CIF.replace(b'48.00',b'48.0')),
                ('comment',CIF.replace(b'# atom loop',b'# other')),
                ('chemistry',CIF.replace(b'glycine',b'changed')),
                ('protein shift',CIF.replace(b'1.0 2.0 3.5',b'1.5 2.0 3.5')),
                ('format-only edit',CIF.replace(b'1.2500',b'1.25')),
                ('over budget',CIF.replace(b'1.2500',b'2.75')),
                ('insufficient format',CIF.replace(b'1.2500',b'1.35')),
                ('chain',CIF.replace(b'A B 2 1',b'A Z 2 1')),
                ('atom order',CIF.replace(b'ATOM 3',b'ATOM 7')),
                ('nonfinite',CIF.replace(b'1.2500',b'nan')),
                ('coordinate spacing',CIF.replace(b'1.2500',b'  1.375')),
                ('new block',CIF+b'data_other\n_entry.id two\n')]:
            with self.subTest(label=label),self.assertRaises(ValueError):
                delta(a,parse(corrupt,SPEC))
        self.assertRaises(ValueError,verify_conf,a,{'per_atom_plddt':[.4,.48,.92,.92]})

if __name__=='__main__':
    unittest.main()
