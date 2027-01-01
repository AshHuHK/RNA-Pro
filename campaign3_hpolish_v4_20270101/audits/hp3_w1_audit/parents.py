from c3 import *
expected={
 B39:'4895e5eebb54ea60b3d00d8c81032f4330b8f0ec89e0d321efdaa383dab2d836',
 G4A:'7939a3b661d58a42f942382cb64829b5c0e251ea33f68329e4c68767b23dabef',
 G4B:'9e7f2ad7aec1d8b63dedf2ffdba4cb6b8134d38828105b60d55bb61e76e533ff',
 B52:'949dc429d5fa3a3a910a908f75ce5632bbf524938237ffcfd19a4849b3e592d7',
 B55:'55cc46dd4ba42aab808cf9605308a022174931b1f4163885b3c05986610e23b5',
 I:'746d9881e0517755206f98d854792a667920c75df21909ebba10af3526fdac9b',
 C4['v2']:'4642e5b66a4c2a4988571297b0d5ed9ebff91d09ed030fe41b0d6f509cc479b0',
 C4['v1def']:'c7d6a2e3274266d87233da3be28e80e72c14a813434f8ad3b4c0d74d7f431bce',
 XR['v2']:'6461bba789e1c90776dd693acb7abeab281de80b7bbfed8f88f099f9c0e7f6e1',
 XR['v1def']:'c20788f955d5fffea9440e8115c1c63d410468ba0947df094009d96988b47e4d'}
def one(d):
    a=verify(d,expected[d]);print(d.name,a['n'],flush=True);return a
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:out=dict(zip([d.name for d in expected],pool.map(one,expected)))
    out['physics']=verify(A,'50c864a9041a5da78d37935a19fa6c260ce318642e9b76fb5e189d895b291bcc','physics_frozen.sha256')
    put(D/'parents.json',out)
