"""Serial continuation, safe to start while the initial four jobs are running."""
import json, os, sys, time, subprocess, argparse, msvcrt
from pathlib import Path
from fast_policy import MAX_EPOCHS

here=Path(__file__).resolve().parent
base=here/'results'
base.mkdir(exist_ok=True)
os.chdir(here.parent)
cold=[(ds,axis,'full') for ds in ('DAVIS','KIBA') for axis in ('drug','target')]
controls=[(ds,'drug',v) for v in ('conv','gate','project','char','short','half_bpe') for ds in ('DAVIS','KIBA')]
stages=[(2,cold),(1,controls),(3,cold+controls),(6,cold+controls),
        (10,cold+controls),(16,cold+controls),(MAX_EPOCHS,cold+controls)]

def write_status(file,**data):
    tmp=file.with_suffix('.new')
    tmp.write_text(json.dumps(data,indent=2))
    os.replace(tmp,file)

def lock(file):
    handle=file.open('a+b')
    handle.seek(0)
    try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:
        handle.close()
        return None
    return handle

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=2)
    p.add_argument('--wait-initial',action='store_true')
    p.add_argument('--skip',nargs='*',default=[])
    a=p.parse_args()
    skip_set=set(a.skip)
    guard=lock(base/'fast.lock')
    if guard is None:sys.exit('A fast queue is already waiting or running')
    status=base/'fast_status.json'
    write_status(status,pid=os.getpid(),state='waiting',seed=a.seed)
    print(time.ctime(),'Waiting for active GPU queue',flush=True)
    while True:
        if (base/'PAUSE').exists():sys.exit(42)
        gpu=lock(base/'queue.lock')
        if gpu is not None:break
        time.sleep(3)
    if a.wait_initial:
        active=json.loads((base/'active.json').read_text())
        if not active.get('finished') or active.get('mode')!='initial':
            write_status(status,state='initial queue incomplete; inspect stderr.log')
            sys.exit(1)
        for ds,axis,v in cold:
            path=base/'jobs'/f'{ds}_{axis}_{v}_s{a.seed}'
            if not all((path/f).exists() for f in ('latest.pt','best.pt','validation.jsonl')):
                raise RuntimeError(f'Missing first epoch for {path.name}')
    for until,specs in stages:
        for ds,axis,v in specs:
            if (base/'PAUSE').exists():
                write_status(status,state='paused')
                sys.exit(42)
            name=f'{ds}_{axis}_{v}_s{a.seed}'
            if name in skip_set:continue
            path=base/'jobs'/name
            if (path/'final.json').exists():continue
            log=path/'validation.jsonl'
            if log.exists() and (path/'latest.pt').exists():
                row=json.loads(log.read_text().splitlines()[-1])
                if row['epoch']>=until and not row.get('stop'):continue
            data=dict(queue=os.getpid(),job=name,until=until,mode='fast')
            write_status(status,state='running',**data)
            write_status(base/'active.json',**data)
            print(time.ctime(),name,until,flush=True)
            rc=subprocess.call([sys.executable,'-u',str(here/'fast_fit.py'),ds,axis,v,
                                '--seed',str(a.seed),'--until',str(until)])
            if rc:
                write_status(status,state='paused' if rc==42 else 'failed',exit_code=rc,**data)
                sys.exit(rc)
    write_status(base/'active.json',finished=True,mode='fast')
    write_status(status,state='finished')

if __name__=='__main__':main()

