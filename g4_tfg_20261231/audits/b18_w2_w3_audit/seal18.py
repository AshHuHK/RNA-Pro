from run_audit import *
def main(kind):
    dest={'exp':E,'audit':D}[kind];assert not (dest/'SHA256SUMS').exists()
    locks(kind=='audit')
    n=approvals()['n_picked']
    if kind=='exp':
        runs();print(cross())
        for mode,m in [('oracle',13),('oof',2*n),('negative',26)]:
            assert len(list((E/mode).rglob('SHA256SUMS')))==m
    else:
        assert (dest/'VERDICT.md').is_file()
        checked(dest,'methods.sha256')
        assert len(load(dest/'endpoints.json'))==248+4*n
        for f,c in [('endpoints',248+4*n),('negative_chains',76),('negative_groups',16),('negative_deltas',38),
           ('w2a_groups',104),('w2a_gates',24),('selections',312),('recovery',88),('w2b_families',30),('w2b_decisions',6)]:
            assert len(tsv(dest/(f+'.tsv')))==c,f
    lines=[]
    for p in sorted(dest.rglob('*')):
        r=p.relative_to(dest)
        if not p.is_file() or 'runtime' in r.parts or '__pycache__' in r.parts:continue
        assert not p.is_symlink()
        lines.append(sha(p)+'  '+str(r)+'\n')
    with (dest/'SHA256SUMS').open('x') as h:h.writelines(lines)
    print(kind,len(lines),len(checked(dest)),sha(dest/'SHA256SUMS'))
if __name__=='__main__':main(sys.argv[1])
