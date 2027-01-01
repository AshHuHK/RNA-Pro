from pathlib import Path
p=Path('pkg_hpolish_rna_v020/README.md')
s=Path('../hp3_w1_dev/pkg_hpolish_rna/README.md').read_text()
s=s.replace('# hpolish-rna','# hpolish-rna 0.2.0',1)
s=s.replace('The default v31 backend uses bounded heavy-atom repulsion. v4_allh adds differentiable RNA riding hydrogens to the energy.',
'''The default v42_allh backend adds local soft anchors and a discrete hydroxyl update to RNA riding hydrogens. Choose v42_rnp for limited side-chain motion. Legacy v31 and v4_allh modes remain available.''')
s=s.replace('--mode v4_allh','--mode v42_allh').replace('mode="v4_allh"','mode="v42_allh"')
s=s.replace('python -m hpolish_rna audit --cif pred_polished.cif --pb on','''python -m hpolish_rna polish --in rnp.cif --out rnp_out.cif --rnp-sidechain on --audit-json rnp.json
python -m hpolish_rna audit --cif pred_polished.cif --pb on''')
s=s.replace('Proteins and ions stay byte-identical in the CIF. Fixed protein internals are outside scope.', 'Ions always stay byte-identical in the CIF. All modes except v42_rnp keep the full protein fixed. Absolute validation of fixed protein internals is outside scope.')
s=s.replace('CPU is the validation default. The optional --device cuda moves continuous optimization to one GPU.', 'Both V4.2 modes require CPU. Only v31 and v4_allh support the optional --device cuda for continuous optimization.')
s=s.replace('## V4 method and tests','## V4.2 and legacy modes')
s=s.replace('Both modes use the same three L-BFGS stages, heavy-atom limits, stereochemical safeguards and rollback logic.', '''The three fixed L-BFGS stages use hard weights 24, 256, 4096 with iteration limits 48, 72, 96.

### Local RNA terms

For v42_allh and v42_rnp the solver flags RNA atoms participating in a starting nonbonded clash below 2.10 Å or a riding-H clash below 1.85 Å, assigning each H contact to the parent atom. The complement receives an additional squared-displacement penalty of weight 2. After the first stage, all 12 O2′ and terminal O3′ hydrogen orientations are rescored on the new coordinates with the original heavy-neighbor potential. The best discrete choices are held constant through the two remaining differentiable solves. The receipt includes oh_rescanned and oh_changed. Inputs that are already safe skip optimization.

The added soft repulsion between RNA residues uses elemental radii C 1.75, P 1.80, O 1.45 and N 1.55 Å. Its weight is 3. The distance target is the sum of radii minus 0.22 Å, capped at 2.64 Å for pairs of polar atoms. Exclude directly linked and two-bond neighbors. The shell covers the full allowed displacement range. Weights have relative units. No reference labels or external Probe calls enter the energy. Heavy-atom movement can still change contacts, torsions or an otherwise satisfactory structure.

### Optional protein motion

The default is --rnp-sidechain off. Use --rnp-sidechain on or --mode v42_rnp for either polish or batch. In Python use mode="v42_rnp". The option identifies RNA residues within 2.10 Å of the input protein. A protein atom can move only when it starts less than 3.50 Å from one of those residues and lies beyond CB on a complete standard side chain. N, CA, C, O, CB and OXT, incomplete side chains, cysteine and proline remain frozen. The per-atom displacement cap is 0.3499 Å. Frozen coordinates are checked bitwise. Covalent, local shape, signed-volume, planar and internal nonbonded terms constrain the moving part of the protein.

An added protein nonbonded pair below 2.0 Å, an affected side-chain bond outside [1.10, 2.00] Å or changed by over 0.045 Å, an inverted or collapsed mobile stereocentre, or a planar-group signed-height change above 0.045 Å rejects the candidate. The side-chain stereocentres monitored are Ile and Thr CB. Inspect before.protein, candidate.protein when present, and after.protein for backbone_cb_max, nonselected_max, sidechain_max and new_clashes. The rollback returns the input, including any pre-existing defects. A standalone audit has no movement history. Use the polishing receipt for relative checks.

## Tests''')
p.write_text(s)
