from pathlib import Path
import json,numpy as np,pickle
def load(name):
    base=Path('dataset/regression/benchmark')/name
    def read(f):return json.loads((base/f).read_text())
    drugs=list(read('ligands_can.txt').values())
    targets=list(read('proteins.txt').values())
    with (base/'Y').open('rb') as f:y=pickle.load(f,encoding='latin1')
    i,j=np.where(~np.isnan(y))
    y=y[i,j].astype(float)
    if name=='DAVIS':y=-np.log10(y/1e9)
    folds=read('folds/train_fold_setting1.txt')
    tr=np.concatenate(folds)
    te=np.array(read('folds/test_fold_setting1.txt'))
    assert np.array_equal(np.sort(np.r_[tr,te]),np.arange(len(y)))
    print(name,'entities',len(drugs),len(targets),'folds',list(map(len,folds)),'train/test',len(tr),len(te),'zip would omit',len(tr)-len(list(zip(*folds)))*5,'range',y.min(),y.max(),flush=True)
    return drugs,targets,i,j,y,folds,te
if __name__=='__main__':
    for n in ['DAVIS','KIBA']:load(n)
