from base82 import *
def main():
    labels,paths=index()
    save(INPUT/'graphs.json',check(R/'inputs/graphs.json','ddf440a44284fa95deb17bc74fbe31cba006a23a7bb31903294b769b79568bf9').read_bytes())
    put(D/'registry.json',labels);put(D/'sources.json',{k:str(p.relative_to(T)) for k,p in paths.items()})
    put(INPUT/'tasks.json',list(labels))
    waiting=list(paths)
    print('inventory',len(waiting))
    while waiting:
        stop();now=[k for k in waiting if not k.startswith('n') or (paths[k].parent/'SHA256SUMS').exists()]
        if not now:time.sleep(4);continue
        for k in now:
            stop();p=paths[k]
            if k[0]=='n':
                sig=verify(p.parent)
                m=load(p.parent/'meta.json');check(p,m['cif_sha'])
                assert m['n_protein']>0 and m['n_rna']>0
                assert m['msa_rows']==1 and not any(m['template_active'].values()) and m['input_list_sha']==sha(F/'fb_rnp_exp_inputs.json')
            save(readin(k),p.read_bytes())
            save(INPUT/(k+'.sha'),(sha(p)+'\n').encode())
            waiting.remove(k)
        print(stamp(),len(paths)-len(waiting))
    lock(INPUT);print(verify(INPUT))
if __name__=='__main__':main()
