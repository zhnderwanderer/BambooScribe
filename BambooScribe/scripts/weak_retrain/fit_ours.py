"""Fit all three local feature models and verify the frozen outputs."""
import os, sys, subprocess
from pathlib import Path
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    os.chdir(root)
    if '--reuse-classic' not in sys.argv:
        subprocess.run([sys.executable,'-B','-u','classic.py'],check=True)
    for task in ['verify_ink.py','train_arc.py','verify_arc.py','replay_arc_panels.py']:
        print('Running',task,flush=True)
        subprocess.run([sys.executable,'-B','-u',task],check=True)
    print('OK',flush=True)
