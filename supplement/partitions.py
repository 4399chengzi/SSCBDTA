from pathlib import Path
import os, sys, json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from split_check import load

BASE = ROOT / 'supplement' / 'results'
SEED = 20261218

def split(name, axis):
    d, t, i, j, y, _, _ = load(name)
    assert axis in ('drug', 'target')
    seq, index, width = (d, i, 100) if axis == 'drug' else (t, j, 1000)
    # Conservative grouping also keeps identical truncated character inputs together.
    keys, group = np.unique([x[:width] for x in seq], return_inverse=True)
    order = np.random.default_rng(SEED).permutation(len(keys))
    n = round(len(keys) / 6)
    groups = (order[2*n:], order[n:2*n], order[:n])
    parts = [np.flatnonzero(np.isin(group[index], g)) for g in groups]
    assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))
    seen = set()
    for idx in parts:
        current = set(group[index[idx]])
        assert not current & seen and len(current)
        seen.update(current)
    digest = hashlib.sha256(np.concatenate([group,order,i,j]).astype('<i8').tobytes()).hexdigest()
    path = BASE / 'splits' / (name+'_'+axis)
    path.mkdir(parents=True, exist_ok=True)
    record = dict(seed=SEED, axis=axis, ids=len(seq), unique=len(set(seq)), prefix=width,
                  groups=list(map(len,groups)), pairs=list(map(len,parts)), overlap=0, sha256=digest)
    file = path/'split.json'
    if file.exists():
        assert json.loads(file.read_text()) == record
        with np.load(path/'indices.npz') as stored:
            for k,v in zip(['train','valid','test'],parts):
                assert np.array_equal(stored[k],v)
    else:
        np.savez(path/'indices.npz', train=parts[0], valid=parts[1], test=parts[2],
                 entity_group=group, pair_group=group[index])
        file.write_text(json.dumps(record, indent=2))
    print(name, record, flush=True)
    return d,t,i,j,y,parts,digest

if __name__ == '__main__':
    for dataset in ['DAVIS','KIBA']:
        for axis in ['drug','target']:
            split(dataset,axis)

