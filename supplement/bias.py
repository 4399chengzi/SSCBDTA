"""Descriptive artifact audit of supplied spreadsheets. No new scoring."""
from pathlib import Path
from itertools import combinations
import json, statistics, math, openpyxl, hashlib
here=Path(__file__).resolve().parent
results={}
for k in [1,2]:
    path=next(here.parents[2].glob(f'02_*/Supplementary_Files_{k}.csv'))
    with path.open('rb') as f:
        book=openpyxl.load_workbook(f,read_only=True,data_only=True)
        matrix=[]
        for sheet in book:
            rows=list(sheet.values)[2:]
            assert len(rows)==3137
            row={r[2]:r for r in rows}
            assert len(row)==len(rows)
            if matrix:assert sorted(row)==keys
            keys=sorted(row)
            assert sorted(r[0] for r in rows)==list(range(1,len(keys)+1))
            matrix.append([row[x] for x in keys])
        assert len(matrix)==6
    n=len(keys)
    rho=[1-6*sum((x[0]-y[0])**2 for x,y in zip(a,b))/(n*(n*n-1)) for a,b in combinations(matrix,2)]
    info=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),n=n,
              spearman_mean=statistics.mean(rho),rho_min=min(rho),rho_max=max(rho))
    for cutoff in (10,32,100):
        counts=[sum(r[0]<=cutoff for r in col) for col in zip(*matrix)]
        info['top'+str(cutoff)]=dict(distinct=sum(c>0 for c in counts),multiple=sum(c>=2 for c in counts),
            all_six=counts.count(6),expected_distinct_under_independence=n*(1-(1-cutoff/n)**6))
    counts=[sum(r[4]=='antiviral' and (r[3]<500 if k==1 else r[3]>12) for r in col) for col in zip(*matrix)]
    info['reported_filter']=dict(pairs=sum(counts),distinct=sum(c>0 for c in counts),
              repeat=sum(c>=2 for c in counts),max_targets=max(counts))
    results[str(k)]=info
print(json.dumps(results,indent=2))
(here/'results'/'screening_bias.json').write_text(json.dumps(results,indent=2))

