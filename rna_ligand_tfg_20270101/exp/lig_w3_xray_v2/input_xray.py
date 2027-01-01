"""Wave 3 X-ray single-job descriptor. No structure, route, target or file lookup."""
from itertools import groupby
from re import fullmatch


def describe_xray(row):
    """Take one TSV row, ordered RNA copies, protein copies, then CCD copies.

    Commas separate polymer chains. Adjacent identical copies use one entity
    with count > 1. An empty string denotes no protein. The row ID is unused.
    """
    entries = []
    for col, kind, alphabet in (('seq', 'rnaSequence', 'ACGU'),
                                ('protein', 'proteinChain', 'ACDEFGHIKLMNPQRSTVWY')):
        text = row[col]
        if col == 'protein' and text == '':
            continue
        for sequence, copies in groupby(text.split(',')):
            if not sequence or set(sequence).difference(alphabet):
                raise ValueError('Expected unmodified canonical chains in ' + col)
            entries.append({kind: {'sequence': sequence, 'count': sum(1 for _ in copies)}})
    ccd = row['ccd']
    number = str(row['n_lig'])
    if not fullmatch('[A-Z0-9]{1,5}', ccd) or not fullmatch('[1-9][0-9]*', number):
        raise ValueError('Expected a single CCD and positive decimal ligand count')
    entries.append({'ligand': {'ligand': 'CCD_' + ccd, 'count': int(number)}})
    return {'name': 'xray', 'sequences': entries}
