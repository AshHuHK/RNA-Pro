# hpolish-rna

Deterministic local postprocessing for a single-model, heavy-atom Protenix RNA prediction. The package changes selected coordinate fields in a copy of the mmCIF. It neither needs a model checkpoint nor imports Protenix. The default v31 backend uses bounded heavy-atom repulsion. v4_allh adds differentiable RNA riding hydrogens to the energy. Hydrogens are temporary and never appear in the output.

## Install and run

Use Python 3.10 or newer in a clean environment. PoseBusters is optional. The examples below install it and require version 0.7.1 for ligands.

```sh
python -m pip install '.[pb]'
python -m hpolish_rna polish --in pred.cif --out pred_polished.cif --mode v4_allh --pb on --audit-json report.json
python -m hpolish_rna audit --cif pred_polished.cif --pb on
python -m hpolish_rna audit --cif pred_polished.cif --ref pred.cif --audit-json comparison.json
printf 'id\tinput\nsample\tpred.cif\n' > inputs.tsv
python -m hpolish_rna batch --manifest inputs.tsv --out-dir outputs --mode v4_allh --pb on
```

Each manifest path is relative to the TSV unless absolute. The optional id field defaults to the input stem. Use unique file-safe names. Batch outputs are ID.cif, ID.json, and _summary.json. The commands reject path collisions and existing output files unless --force is explicitly passed to polish or batch. Input and output paths must differ. API callers choose their own new paths. The API replaces existing destination files atomically.

```python
from hpolish_rna import audit_cif, polish_cif, polish_bytes

report = polish_cif("pred.cif", "out.cif", mode="v4_allh", pb="on",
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

- Canonical A, C, G and U must contain all standard heavy atoms, including phosphate and excepting optional OP3. Polymer numbering must be consecutive within chains. A single RNA, several chains, small molecules in separate copies, monatomic ions and standard proteins can coexist. Proteins and ions stay byte-identical in the CIF. Fixed protein internals are outside scope. Water, noncanonical polymers, polymer covalent adducts, explicit H, missing RNA atoms, non-unit occupancy, alternate positions, multiple models and ambiguous residue IDs are rejected conservatively.
- The bundled named graph set covers the eight W0 CCD entries only. For additional ligands pass --ccd /path/to/components.cif or --ccd named_graphs.json from a trusted local source. A supplied library replaces the built-in library. See the bundled JSON for the graph schema. Coordinates are never obtained from a ligand reference. Missing or inconsistent stereochemical graphs trigger rollback. The component reader supports the common CCD bond and stereochemistry encodings, with conservative rejection of unsupported entries. Only supply trusted files.
- Checks count nonbonded contacts below 1.5 and 2.0 Å separately for RNA, ligand copies and interfaces with protein or ions. The RNA criterion covers cross-residue pairs and excludes covalent chain links. Ligand pairs separated by up to two bonds are excluded. RNA internal bonds must be within 1–2 Å. Every sugar has four signed-volume checks. Adjacent O3′–P links use a 1.30–2.00 Å input window and a 1.52–1.70 Å acceptance window after movement. A pre-existing broken link, RNA covalent outlier, inverted sugar or ligand stereochemistry causes rollback. Per-atom RNA moves are capped at 1.48 Å. Each ligand copy can translate up to 0.22 Å without internal degrees of freedom.
- --pb auto uses PoseBusters 0.7.1 if available. --pb on requires it for ligand-containing inputs. --pb off retains the CCD checks only. Missing or disabled PB is recorded explicitly and never reported as a PB pass. Consult checks.safe_with_pb or after.safe_with_pb for PB-backed results. The safe flag covers only enabled checks. Multiple ligands are assessed against all polymers and ions separately, with inter-copy collisions checked by the geometry kernel.
- --probe off is the default. To enforce no increase in per-prediction RNA clash count use --probe on --tools /local/directory containing reduce, probe and the local Reduce dictionary. HPOLISH_PROBE_DIR or executables on PATH also work. The tested versions are Reduce 4.17 and Probe 2.18. --probe auto permits missing executables. The external audit uses RNA only, PDB coordinate precision, polar hydrogen optimization and a bad-overlap threshold of 0.4 Å after excluding hydrogen bonds. This optional veto can restore an unsafe original. The V4 energy is an internal surrogate, not an exact implementation of Reduce or Probe.
- CPU is the validation default. The optional --device cuda moves continuous optimization to one GPU. Set NVIDIA_TF32_OVERRIDE=0, CUBLAS_WORKSPACE_CONFIG=:4096:8, LAYERNORM_TYPE=torch and bind the intended GPU before launch. Both solvers use deterministic FP32, math SDPA and no automatic mixed precision. Device-specific floating point differences can change the minimizer. Compare repeated runs on the same hardware and software. Run in an isolated process, with Python assertions enabled. PyTorch global flags are restored after each call. Dense neighbor construction scales quadratically with RNA size and targets small to moderate systems.

## V4 method and tests

The RNA ribose hydrogens, aromatic and imino hydrogens, exocyclic amino groups, O2′–H and terminal O3′–H ride on local frames. Twelve initial OH orientations are screened from heavy atoms only. Each selected frame moves differentiably during optimization. Polar donor H to designated N/O acceptors and covalent neighbors through 1–4 are excluded. Ligands and protein do not carry explicit hydrogens in this surrogate. It is neither a protonation solver nor a full force field. V4 uses one fixed weight of 6, a 2.08 Å H–H hinge and element-dependent H–heavy hinges between 2.45 and 2.65 Å. Both modes use the same three L-BFGS stages, heavy-atom limits, stereochemical safeguards and rollback logic.

```sh
python -m pip install '.[test,pb]'
python -m pytest -q
```

The distributed tests use synthetic fixtures. The package includes no predictions, training data or model weights.
