"""Evaluate all completed fits; training scripts must have exited first."""
from pathlib import Path
import time,datetime,sys,subprocess,os
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
def run(script,*args):
    print(datetime.datetime.now().isoformat(timespec='seconds'),script,*args,flush=True)
    subprocess.run([sys.executable,'-u','-B',script,*args],check=True)
if __name__=='__main__':
    if '--wait' in sys.argv:
        print('Waiting for successful GPU queue and local features',flush=True)
        end=time.monotonic()+6*3600
        while time.monotonic()<end:
            queue=(ROOT/'runlogs/queue.log').read_text(errors='replace')
            tail=(ROOT/'runlogs/local_ink.log').read_text(errors='replace')
            if 'FINISHED; failed []' in queue and tail.strip().endswith('OK'):break
            if ('FINISHED; failed' in queue and 'FINISHED; failed []' not in queue) or 'Traceback' in (ROOT/'runlogs/local_ink.err').read_text(errors='replace'):
                raise RuntimeError('Upstream queue failed; check the training logs')
            time.sleep(15)
        else:raise TimeoutError('Queues did not complete')
    run('score_report.py','--require-all')
    if '--tables-only' not in sys.argv:
        run('wang/replay_panels.py','--device','cuda')
        run('mdr/replay_panels.py','--device','cuda')
    run('panels_report.py','--require-all')
    run('publish.py')
    print('REPORT OK',flush=True)
