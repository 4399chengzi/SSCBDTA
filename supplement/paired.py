"""Paired inference for matched out-of-sample predictions on a fixed cold split."""
import numpy as np
from pathlib import Path
from scipy.stats import wilcoxon
import argparse, json
from itertools import product
def compare(a,b,split):
    a,b=[np.loadtxt(p,skiprows=1,delimiter=',',ndmin=2) for p in (a,b)]
    a,b=[x[np.argsort(x[:,0])] for x in (a,b)]
    s=np.load(split)
    if not (a.shape==b.shape==(len(s['test']),5) and np.array_equal(a[:,0],np.sort(s['test']))
            and np.array_equal(a[:,:3],b[:,:3]) and np.allclose(a[:,3],b[:,3],atol=1e-9,rtol=0)
            and np.isfinite([a,b]).all()):raise ValueError('Mismatched IDs, labels or predictions')
    g=s['pair_group'][a[:,0].astype(int)]
    # Macro-averaging avoids treating pairs sharing a held-out entity as independent.
    diff=(a[:,4]-a[:,3])**2-(b[:,4]-b[:,3])**2
    group=np.array([diff[g==k].mean() for k in np.unique(g)])
    rng=np.random.default_rng(20261218)
    boot=np.array([rng.choice(group,(500,len(group))).mean(axis=1) for _ in range(20)])
    if len(group)<=15:
        null=np.abs(np.array(list(product([-1,1],repeat=len(group))))@group)
        p=float(np.mean(null>=abs(group.sum())-1e-12))
    else:
        count=sum(np.count_nonzero(abs(rng.choice([-1,1],(500,len(group)))@group)>=abs(group.sum())-1e-12)
                  for _ in range(40))
        p=(count+1)/20001
    return dict(groups=len(group),macro_mse_difference=float(group.mean()),bootstrap95=np.quantile(boot,[.025,.975]).tolist(),
                sign_flip_p=p,wilcoxon_p=float(wilcoxon(group).pvalue) if np.any(group) else 1.0)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('model','baseline','indices'):p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.model,a.baseline,a.indices),indent=2))

