"""Repeat the locked audit with a type correction limited to the negative-group summary.

The scanner's 'planes' is a list of cycle RMS values. Wave 2 uses the same
name for the count of force-plane evaluations. Negative trajectories have
zero force evaluations. Keep the measured list intact in each endpoint.
"""
import run_audit as driver
from common18 import *
ORIGINAL=driver.wave2.aggregate
SCORED='9dd800ef2ce09bbeea8fea3c5beae8dc4e191a6fe7a64ae5e2b3d3d71e83b7f6'
def typed_summary(items):
    fixed=[]
    for r in items:
        if isinstance(r.get('planes'),list):
            assert r['phase']=='negative' and r['vjps']==0 and len(r['planes'])==r['cycles']
            r=dict(r,planes=0)
        fixed.append(r)
    return ORIGINAL(fixed)
if __name__=='__main__':
    checked(D,'methods.sha256')
    driver.wave2.aggregate=typed_summary
    driver.audit()
    assert sha(D/'endpoints.json')==SCORED
    print('PASS independent repeated scores exactly equal to prior 316-endpoint digest',SCORED)
