"""Run the original Wang trainer with a capped CUDA allocator and two CPU threads."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import threading
import time

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent.parent
ENTRY = ROOT / 'wang' / 'train.py'
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '2'

import torch

def log_stats(action):
    free, _ = torch.cuda.mem_get_info(0)
    info = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),event=action,pid=os.getpid(),
                threads=torch.get_num_threads(),gpu_free_mib=free//2**20,
                allocated_mib=torch.cuda.memory_allocated(0)//2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated(0)//2**20,
                reserved_mib=torch.cuda.memory_reserved(0)//2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved(0)//2**20)
    with (HOME/'memory.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(info)+'\n')

def monitor(end):
    while not end.wait(15):
        log_stats('active')

def main():
    names=sys.argv[1:]
    if not names or not set(names)<=set(('mined','propagated','merged')) or len(set(names))!=len(names):
        raise SystemExit('Expected one or more of mined propagated merged')
    original = hashlib.sha256(ENTRY.read_bytes()).hexdigest()
    expected = json.loads((ROOT/'wang'/'mined'/'42'/'metrics.json').read_text('utf-8'))['signature']['adapter']
    if original != expected:
        raise RuntimeError('Training adapter hash differs from the seed 42 run')
    torch.cuda.set_per_process_memory_fraction(0.33,0)
    torch.set_num_interop_threads(1)
    limit_threads = torch.set_num_threads
    limit_threads(2)
    # train.py requests three threads. Cap that call for this process only.
    torch.set_num_threads = lambda n: limit_threads(min(2,n))
    sys.argv = [str(ENTRY),'--mode','train','--datasets',*names,'--seeds','123','--batch','32']
    print('Running',sys.argv,'pid',os.getpid(),'sha256',original,'allocator fraction',0.33,flush=True)
    end=threading.Event()
    log_stats('start')
    thread=threading.Thread(target=monitor,args=(end,),daemon=True)
    thread.start()
    try:
        runpy.run_path(str(ENTRY),run_name='__main__')
    finally:
        end.set()
        thread.join(timeout=3)
        log_stats('end')
        torch.set_num_threads=limit_threads

if __name__ == '__main__':
    main()
