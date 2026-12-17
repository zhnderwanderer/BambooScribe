"""One GPU, sequential runs. Use --join-mined if MDR mined was started manually."""
import os,time,subprocess,sys,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
LOG=ROOT/'runlogs'
LOG.mkdir(exist_ok=True)
def log(*args):print(datetime.datetime.now().isoformat(timespec='seconds'),*args,flush=True)
def run(name,cmd):
 log('START',name,cmd)
 with (LOG/(name+'.log')).open('ab') as out,(LOG/(name+'.err')).open('ab') as err:
  p=subprocess.run([sys.executable,'-B','-u',*cmd.split()],cwd=ROOT,stdout=out,stderr=err)
 log('END',name,p.returncode)
 return p.returncode==0
def mdr(ds):
 return ROOT/'mdr'/'runs'/ds/'42'/'epoch_100'
def train_mdr(ds):
 if (mdr(ds)/'metrics.json').exists():
  return True
 return run('mdr_'+ds,f'mdr/retrain.py --mode train --datasets {ds} --seeds 42 --until 100 --checkpoint-every 10')
def shared(ds):
 if (mdr(ds)/'shared_metrics.json').exists():
  return True
 return run('mdr_shared_'+ds,f'mdr/replay_shared.py --datasets {ds} --device cuda')
def wang(ds):
 if (ROOT/'wang'/ds/'42'/'metrics.json').exists():return True
 return run('wang_'+ds,f'wang/train.py --mode train --datasets {ds} --seeds 42')
if __name__=='__main__':
 if '--join-mined' in sys.argv:
  log('wait for existing MDR mined')
  while not (mdr('mined')/'metrics.json').exists():
   if 'Traceback (most recent call last)' in (LOG/'mdr_mined.err').read_text(errors='replace'):break
   time.sleep(3)
  time.sleep(5)
 bad=[]
 if not train_mdr('mined') or not shared('mined'):bad.append('mdr_mined')
 for ds in ('mined','propagated','merged'):
  if not wang(ds):bad.append('wang_'+ds)
 for ds in ('propagated','merged'):
  if not train_mdr(ds) or not shared(ds):bad.append('mdr_'+ds)
 log('FINISHED; failed',bad)
 if bad:sys.exit(1)
