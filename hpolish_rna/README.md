# hpolish-rna 0.2.0

Deterministic local postprocessing for a single-model, heavy-atom Protenix RNA prediction. The package changes selected coordinate fields in a copy of the mmCIF. It neither needs a model checkpoint nor imports Protenix. The default v42_allh backend adds local soft anchors and a discrete hydroxyl update to RNA riding hydrogens. Choose v42_rnp for limited side-chain motion. Legacy v31 and v4_allh modes remain available. Hydrogens are temporary and never appear in the output.

## Install and run

Use Python 3.10 or newer in a clean environment. PoseBusters is optional. The examples below install it and require version 0.7.1 for ligands.

```sh
python -m pip install '.[pb]'
python -m hpolish_rna polish --in pred.cif --out pred_polished.cif --mode v42_allh --pb on --audit-json report.json
python -m hpolish_rna polish --in rnp.cif --out rnp_out.cif --rnp-sidechain on --audit-json rnp.json
python -m hpolish_rna audit --cif pred_polished.cif --pb on
python -m hpolish_rna audit --cif pred_polished.cif --ref pred.cif --audit-json comparison.json
printf 'id\tinput\nsample\tpred.cif\n' > inputs.tsv
python -m hpolish_rna batch --manifest inputs.tsv --out-dir outputs --mode v42_allh --pb on
```

Each manifest path is relative to the TSV unless absolute. The optional id field defaults to the input stem. Use unique file-safe names. Batch outputs are ID.cif, ID.json, and _summary.json. The commands reject path collisions and existing output files unless --force is explicitly passed to polish or batch. Input and output paths must differ. API callers choose their own new paths. The API replaces existing destination files atomically.

```python
from hpolish_rna import audit_cif, polish_cif, polish_bytes

report = polish_cif("pred.cif", "out.cif", mode="v42_allh", pb="on",
                    audit_json="out.json")
print(report["status"], report["reasons"])
```

polish_bytes accepts bytes and returns (bytes, report). The polish APIs accept no reference. Only audit accepts an explicit second prediction-format CIF. It matches standard RNA C1′ atoms by chain, residue number and base, returning aligned RMSD for at least three non-collinear matches. It does not perform a ligand assignment or a docking benchmark.

## Interpreting a result

| Status | Meaning |
|---|---|
| accepted | Reparsed coordinates passed active conditions. |
| unchanged | Input already passed the selected checks. |
| rollback | The original bytes were returned. Inspect reasons, error and candidate. |
| audited | Read-only assessment. Inspect checks. |

The CLI exits 0 after acceptance, an already safe input or a passing audit, 1 after a safety rollback or failed safety audit, and 2 on input, environment or execution errors. Batch uses the highest severity. An error during parsing, validation or optimization returns the original bytes and an error code when the input was readable. No safety guarantee applies to a rollback. In particular, a rollback preserves all original defects. Do not infer binding accuracy or assay quality from this check.

- Canonical A, C, G and U must contain all standard heavy atoms, including phosphate and excepting optional OP3. Polymer numbering must be consecutive within chains. A single RNA, several chains, small molecules in separate copies, monatomic ions and standard proteins can coexist. Ions always stay byte-identical in the CIF. All modes except v42_rnp keep the full protein fixed. Absolute validation of fixed protein internals is outside scope. Water, noncanonical polymers, polymer covalent adducts, explicit H, missing RNA atoms, non-unit occupancy, alternate positions, multiple models and ambiguous residue IDs are rejected conservatively.
- The bundled named graph set covers the eight W0 CCD entries only. For additional ligands pass --ccd /path/to/components.cif or --ccd named_graphs.json from a trusted local source. A supplied library replaces the built-in library. See the bundled JSON for the graph schema. Coordinates are never obtained from a ligand reference. Missing or inconsistent stereochemical graphs trigger rollback. The component reader supports the common CCD bond and stereochemistry encodings, with conservative rejection of unsupported entries. Only supply trusted files.
- Checks count nonbonded contacts below 1.5 and 2.0 Å separately for RNA, ligand copies and interfaces with protein or ions. The RNA criterion covers cross-residue pairs and excludes covalent chain links. Ligand pairs separated by up to two bonds are excluded. RNA internal bonds must be within 1–2 Å. Every sugar has four signed-volume checks. Adjacent O3′–P links use a 1.30–2.00 Å input window and a 1.52–1.70 Å acceptance window after movement. A pre-existing broken link, RNA covalent outlier, inverted sugar or ligand stereochemistry causes rollback. Per-atom RNA moves are capped at 1.48 Å. Each ligand copy can translate up to 0.22 Å without internal degrees of freedom.
- --pb auto uses PoseBusters 0.7.1 if available. --pb on requires it for ligand-containing inputs. --pb off retains the CCD checks only. Missing or disabled PB is recorded explicitly and never reported as a PB pass. Consult checks.safe_with_pb or after.safe_with_pb for PB-backed results. The safe flag covers only enabled checks. Multiple ligands are assessed against all polymers and ions separately, with inter-copy collisions checked by the geometry kernel.
- --probe off is the default. To enforce no increase in per-prediction RNA clash count use --probe on --tools /local/directory containing reduce, probe and the local Reduce dictionary. HPOLISH_PROBE_DIR or executables on PATH also work. The tested versions are Reduce 4.17 and Probe 2.18. --probe auto permits missing executables. The external audit uses RNA only, PDB coordinate precision, polar hydrogen optimization and a bad-overlap threshold of 0.4 Å after excluding hydrogen bonds. This optional veto can restore an unsafe original. The V4 energy is an internal surrogate, not an exact implementation of Reduce or Probe.
- Both V4.2 modes require CPU. Only v31 and v4_allh support the optional --device cuda for continuous optimization. Set NVIDIA_TF32_OVERRIDE=0, CUBLAS_WORKSPACE_CONFIG=:4096:8, LAYERNORM_TYPE=torch and bind the intended GPU before launch. Both solvers use deterministic FP32, math SDPA and no automatic mixed precision. Device-specific floating point differences can change the minimizer. Compare repeated runs on the same hardware and software. Run in an isolated process, with Python assertions enabled. PyTorch global flags are restored after each call. Dense neighbor construction scales quadratically with RNA size and targets small to moderate systems.

## V4.2 and legacy modes

The RNA ribose hydrogens, aromatic and imino hydrogens, exocyclic amino groups, O2′–H and terminal O3′–H ride on local frames. Twelve initial OH orientations are screened from heavy atoms only. Each selected frame moves differentiably during optimization. Polar donor H to designated N/O acceptors and covalent neighbors through 1–4 are excluded. Ligands and protein do not carry explicit hydrogens in this surrogate. It is neither a protonation solver nor a full force field. V4 uses one fixed weight of 6, a 2.08 Å H–H hinge and element-dependent H–heavy hinges between 2.45 and 2.65 Å. The three fixed L-BFGS stages use hard weights 24, 256, 4096 with iteration limits 48, 72, 96.

### Local RNA terms

For v42_allh and v42_rnp the solver flags RNA atoms participating in a starting nonbonded clash below 2.10 Å or a riding-H clash below 1.85 Å, assigning each H contact to the parent atom. The complement receives an additional squared-displacement penalty of weight 2. After the first stage, all 12 O2′ and terminal O3′ hydrogen orientations are rescored on the new coordinates with the original heavy-neighbor potential. The best discrete choices are held constant through the two remaining differentiable solves. The receipt includes oh_rescanned and oh_changed. Inputs that are already safe skip optimization.

The added soft repulsion between RNA residues uses elemental radii C 1.75, P 1.80, O 1.45 and N 1.55 Å. Its weight is 3. The distance target is the sum of radii minus 0.22 Å, capped at 2.64 Å for pairs of polar atoms. Exclude directly linked and two-bond neighbors. The shell covers the full allowed displacement range. Weights have relative units. No reference labels or external Probe calls enter the energy. Heavy-atom movement can still change contacts, torsions or an otherwise satisfactory structure.

### Optional protein motion

The default is --rnp-sidechain off. Use --rnp-sidechain on or --mode v42_rnp for either polish or batch. In Python use mode="v42_rnp". The option identifies RNA residues within 2.10 Å of the input protein. A protein atom can move only when it starts less than 3.50 Å from one of those residues and lies beyond CB on a complete standard side chain. N, CA, C, O, CB and OXT, incomplete side chains, cysteine and proline remain frozen. The per-atom displacement cap is 0.3499 Å. Frozen coordinates are checked bitwise. Covalent, local shape, signed-volume, planar and internal nonbonded terms constrain the moving part of the protein.

An added protein nonbonded pair below 2.0 Å, an affected side-chain bond outside [1.10, 2.00] Å or changed by over 0.045 Å, an inverted or collapsed mobile stereocentre, or a planar-group signed-height change above 0.045 Å rejects the candidate. The side-chain stereocentres monitored are Ile and Thr CB. Inspect before.protein, candidate.protein when present, and after.protein for backbone_cb_max, nonselected_max, sidechain_max and new_clashes. The rollback returns the input, including any pre-existing defects. A standalone audit has no movement history. Use the polishing receipt for relative checks.

## Tests

```sh
python -m pip install '.[test,pb]'
python -m pytest -q
```

The distributed tests use synthetic fixtures. The package includes no predictions, training data or model weights.
