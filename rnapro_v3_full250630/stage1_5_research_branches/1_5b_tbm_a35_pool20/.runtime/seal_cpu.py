from common15b import *
cpu_only()
files=[p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.md','.sh')]
for sub in ['pool','verification','inputs24','cpu_checks','schedule','extra_cpu','dates','dates_priority','date_runtime']:
    d=HERE/sub
    if d.exists():
        require((d/'SHA256SUMS').is_file(),d)
        files+=list(p for p in d.rglob('*') if p.is_file())
require(all(p.resolve()==p for p in files),'symlinks')
write(HERE/'SHA256SUMS',''.join(f'{digest(p)}  {p.relative_to(HERE)}\n' for p in sorted(files)))
print(len(files),digest(HERE/'SHA256SUMS'))
