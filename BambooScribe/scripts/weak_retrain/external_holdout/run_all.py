"""One-GPU job dispatcher. Restart using the same command after interruption."""
import os,sys,datetime,time,subprocess,contextlib,math
from protocol import D,R,H,FOLDS,SEEDS,audit,read,load,sha,save
L=D/'logs'
L.mkdir(exist_ok=True)
os.chdir(R)
os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='2')
JOBS=[(m,f,s) for s in SEEDS for m in ('wang','mdr') for f in FOLDS]
def log(*a):print(datetime.datetime.now().isoformat(timespec='seconds'),*a,flush=True)
@contextlib.contextmanager
def single():
    with (L/'.dispatch.lock').open('a+b') as h:
        h.seek(0)
        if os.name=='nt':
            import msvcrt,ctypes
            msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
            # Keep the CPU awake for active training without turning on the display.
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        else:
            import fcntl
            fcntl.flock(h.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
def verified(m,f,s):
    folder=D/m/f/str(s)
    if not (folder/'summary.json').exists():return False
    rec=load(folder/'summary.json')
    assert int(rec['seed'])==s and rec['fold']==f and 0<int(rec['epoch'])<=(100 if m=='mdr' else 12)
    cut=float(rec['threshold'])
    assert math.isfinite(cut)
    for split in ('val','test'):
        pairs=read(H/f/(split+'.csv')); out=read(folder/(split+'.csv'))
        assert len(out)==len(pairs)
        for a,b in zip(pairs,out):
            assert all(b[k]==v for k,v in a.items()) and math.isfinite(float(b['score']))
            assert int(b['prediction'])==int(float(b['score'])>=cut)
    return True
def call(name,args):
    with (L/(name+'.log')).open('ab') as out,(L/(name+'.err')).open('ab') as err:
        log('START',name)
        now=time.monotonic()
        proc=subprocess.Popen([sys.executable,'-B','-u',*args],cwd=R,stdout=out,stderr=err)
        save(L/'running.json',dict(name=name,args=args,pid=proc.pid,started=time.time()))
        rc=proc.wait()
        save(L/'running.json',dict(name=name,returncode=rc,finished=time.time()))
        log('EXIT',name,rc,round(time.monotonic()-now,1),'s')
        return rc
def main():
    log('Dispatcher',os.getpid())
    audit()
    failed=[];complete=[]
    for m,f,s in JOBS:
        tag=f'{m}_{f}_{s}'
        if verified(m,f,s):
            log('Checked existing run',tag)
            complete.append(tag)
        else:
            cmd=[f'external_holdout/{m}/train.py','--fold',f,'--seed',str(s)]
            rc=call(tag,cmd)
            if rc:
                log('Will retry once from checkpoint',tag)
                time.sleep(10)
                rc=call(tag,cmd)
            if rc or not verified(m,f,s):
                log('FAILED',tag);failed.append(tag)
            else:complete.append(tag)
        save(L/'status.json',dict(total=len(JOBS),complete=complete,failed=failed))
        if f=='C' and m=='mdr' and not failed:
            args=['external_holdout/eval/compare.py','--common' if s!=2026 else '--require-all']
            if (D/'eval/compare.py').exists():
                if call('compare_'+str(s),args):log('Check evaluator for',s)
    audit()
    if failed:raise RuntimeError(failed)
    log('ALL TRAINING VERIFIED',len(complete))
if __name__=='__main__':
    with single():main()
