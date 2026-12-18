"""One resumable cold-split training job. Never evaluate test during model selection."""
from partitions import BASE, split
from fast_policy import Policy, MAX_EPOCHS, MIN_EPOCHS, DELTA, PATIENCE, resume_optimizer
import argparse, json, math, os, random, time, shutil
from pathlib import Path
import numpy as np
import torch
from lifelines.utils import concordance_index
from variants import inputs, network, VARIANTS
from data.data_todo1 import get_rm2

def save(obj,path):
    temp = path.with_suffix('.partial')
    torch.save(obj,temp)
    os.replace(temp,path)

def report(file, data):
    line = json.dumps(data,allow_nan=False)
    print(file.parent.name, line, flush=True)
    with file.open('a') as f:
        print(line,file=f)

p=argparse.ArgumentParser()
p.add_argument('name',choices=['DAVIS','KIBA'])
p.add_argument('axis',choices=['drug','target'])
p.add_argument('variant',choices=VARIANTS)
p.add_argument('--seed',type=int,default=2)
p.add_argument('--until',type=int,default=MAX_EPOCHS)
p.add_argument('--batch',type=int,choices=[1,2,4],default=4)
p.add_argument('--check',action='store_true')
a=p.parse_args()
out=BASE/('checks' if a.check else 'jobs')/f'{a.name}_{a.axis}_{a.variant}_s{a.seed}'
out.mkdir(parents=True,exist_ok=True)
if (out/'final.json').exists():
    raise SystemExit(0)
torch.set_num_threads(6)
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.allow_tf32=True
torch.manual_seed(a.seed)
np.random.seed(a.seed+1)
random.seed(a.seed+1)
d,t,i,j,y,(train,val,test),digest=split(a.name,a.axis)
if a.check:
    train=train[:8]
    val=val[:64]
mean,sd=float(y[train].mean()),float(y[train].std())
features,stats=inputs(d,t,a.variant)
D,T,DM,TM,C,P,CM,PM=features
di,tj=torch.as_tensor(i,device='cuda'),torch.as_tensor(j,device='cuda')
labels=torch.tensor((y-mean)/sd,dtype=torch.float32,device='cuda')
model=network(a.variant)
meta=dict(dataset=a.name,cold=a.axis,variant=a.variant,seed=a.seed,split=digest,
          params=sum(p.numel() for p in model.parameters()),stats=stats,
          center=mean,scale=sd,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
          microbatch=a.batch,batch=256,lr=2e-4,patience=PATIENCE,epochs=MAX_EPOCHS,min_epochs=MIN_EPOCHS,relative_delta=DELTA,optimizer='fused Adam',schedule='plateau')
cfg=out/'fast_settings.json'
legacy=out/'settings.json'
if legacy.exists():
    original=json.loads(legacy.read_text())
    assert all(original[k]==v for k,v in meta.items() if k in original and k not in ('patience','epochs'))
if cfg.exists():
    assert json.loads(cfg.read_text())==meta
else:
    cfg.write_text(json.dumps(meta,indent=2))
print(out,meta,flush=True)
big=model.decoder[0].weight
big.requires_grad_(False)
master=torch.nn.Parameter(big.detach().cpu())
# Keep large decoder Adam moments in host memory. Compute dW once per effective batch.
cache=torch.empty((256,big.size(1)),device='cpu',pin_memory=True)
errors=[]
offset=0
def capture(module,args,output):
    global offset
    if torch.is_grad_enabled():
        n=len(output)
        cache[offset:offset+n].copy_(args[0].detach(),non_blocking=True)
        offset+=n
        output.register_hook(lambda g:errors.append(g.detach()))
model.decoder[0].register_forward_hook(capture)
params=[p for p in model.parameters() if p is not big]+[master]
opt=torch.optim.Adam(params,lr=2e-4,foreach=False,fused=True)
policy=Policy()
latest=out/'latest.pt'
best=float('inf')
best_epoch=start=0
if latest.exists():
    state=torch.load(latest,weights_only=True,map_location='cpu')
    model.load_state_dict(state['model'])
    master.data.copy_(big)
    resume_optimizer(opt,state['opt'])
    if 'policy' in state:
        policy=Policy(**state['policy'])
    else:
        history={x['epoch']:x for x in map(json.loads,(out/'validation.jsonl').read_text().splitlines())}
        for epoch in range(1,state['epoch']+1):
            policy.observe(epoch,history[epoch]['mse'],opt.param_groups[0]['lr'])
    assert policy.epoch==state['epoch']
    torch.cuda.set_rng_state(state['cuda'])
    start,best,best_epoch=state['epoch'],state['best'],state['best_epoch']
    del state
def run(idx):
    u,v=di[idx],tj[idx]
    return model(D[u],T[v],DM[u],TM[v],C[u],P[v],CM[u],PM[v]).flatten()

@torch.no_grad()
def evaluate(ids,label,ep):
    model.eval()
    f=torch.cat([run(ids[k:k+a.batch]) for k in range(0,len(ids),a.batch)]).cpu().double().numpy()*sd+mean
    z=y[ids]
    assert np.isfinite(f).all()
    np.savetxt(out/f'{label}_{ep}.csv',np.c_[ids,i[ids],j[ids],z,f],delimiter=',',
               header='pair,drug,target,label,prediction',comments='',fmt=['%d']*3+['%.14g']*2)
    return dict(epoch=ep,n=len(z),mse=float(np.mean((z-f)**2)),ci=float(concordance_index(z,f)),
                rm2=float(get_rm2(z,f)) if np.std(f)>1e-12 else None,
                pred_sd=float(np.std(f)),mean_baseline=float(np.mean((z-mean)**2)))

for ep in range(start+1,min(MAX_EPOCHS,a.until)+1):
    if policy.stopped(): break
    if shutil.disk_usage(out).free<16*1024**3:raise RuntimeError('Low disk space')
    model.train()
    torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter()
    order=np.random.default_rng(a.seed+99+ep).permutation(train)
    loss_sum=0
    for k in range(0,len(order),256):
        if (BASE/'PAUSE').exists():raise SystemExit(42)
        block=order[k:k+256]
        offset=0
        errors.clear()
        subtotal=torch.zeros((),device='cuda')
        for h in range(0,len(block),a.batch):
            ids=block[h:h+a.batch]
            loss=(run(ids)-labels[ids]).square().sum()
            (loss/len(block)).backward()
            subtotal+=loss.detach()
        loss_sum+=subtotal.item()*sd**2
        assert math.isfinite(loss_sum) and offset==len(block)
        dy=torch.cat(errors).T.contiguous()
        master.grad=torch.empty_like(master)
        for pos in range(0,big.size(1),65536):
            sl=slice(pos,pos+65536)
            master.grad[:,sl].copy_((dy @ cache[:offset,sl].contiguous().cuda()).cpu())
        # Global norm clipping includes the CPU-offloaded gradient.
        norm=torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True,foreach=False)
        opt.step()
        opt.zero_grad(set_to_none=True)
        big.data.copy_(master)
        n=k+len(block)
        if k%1024==0 or n==len(train):
            report(out/'progress.jsonl',dict(epoch=ep,done=n,total=len(train),train_mse=loss_sum/n,
                  grad_norm=float(norm),seconds=time.perf_counter()-begin,GiB=torch.cuda.max_memory_allocated()/2**30))
    train_seconds=time.perf_counter()-begin
    old_lr=opt.param_groups[0]['lr']
    result=evaluate(val,'valid',ep)
    next_lr=policy.observe(ep,result['mse'],old_lr)
    for group in opt.param_groups:group['lr']=next_lr
    result.update(lr=old_lr,next_lr=next_lr,stale=policy.stale,stop=policy.stopped())
    result.update(train_seconds=train_seconds,train_mse=loss_sum/len(train),
                  allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                  reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
    if result['mse']<best:
        best,best_epoch=result['mse'],ep
        if not a.check:save(model.state_dict(),out/'best.pt')
    if not a.check:
        save(dict(epoch=ep,model=model.state_dict(),opt=opt.state_dict(),policy=policy.state(),
                  cuda=torch.cuda.get_rng_state(),best=best,best_epoch=best_epoch),latest)
    result.update(best_epoch=best_epoch,seconds=time.perf_counter()-begin)
    report(out/'validation.jsonl',result)
    start=ep
if not a.check and policy.stopped():
    model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True,mmap=True))
    final=evaluate(test,'test',best_epoch)
    final.update(stopped_at=start,best_valid_mse=best,reason='budget' if start==MAX_EPOCHS else 'plateau')
    (out/'final.tmp').write_text(json.dumps(final,indent=2,allow_nan=False))
    os.replace(out/'final.tmp',out/'final.json')
    print('FINAL',final)


