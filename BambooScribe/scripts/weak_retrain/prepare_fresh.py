"""Copy only immutable inputs and code to a new, empty experiment directory."""
import sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def base(root=ROOT):
    files=set()
    scripts=['make_data','classic','train_arc','gpu_queue','fit_ours','verify_ink','verify_arc','background_control','score_report','panels_report','replay_arc_panels','evaluate_all','publish','prepare_fresh','progress','verify_package','extra_report']
    for f in scripts:files.add(root/(f+'.py'))
    for name in ['requirements.txt','assets/NOTICE.txt','assets/LICENSE-CHUBS.txt','assets/verified.txt','deliverables/README.md',
                 'wang/train.py','wang/replay_panels.py','mdr/retrain.py','mdr/replay_shared.py','mdr/replay_panels.py']:

        files.add(root/name)
    for ext in ('py','ps1','md'):files.update((root/'extra').glob('*/*.'+ext))
    for suffix in ('*.csv','*.npz','*.zip'):files.update((root/'assets/bundle').glob(suffix))
    for pattern in ['inputs/*.csv','gpu4060/*.py','gpu4060/*.json','mdr/mdr4060/*.py','mdr/mdr4060/*.json','mdr/bambooscribe/*.py']:
        files.update(root.glob(pattern))
    modules='__init__ arc_head arc_views arc_search efe15k_bank efe15k_features efe15k_search efe_design evolutionary_features experiment features ink_style split model metric_learning siamese_model'.split()
    for f in modules:files.add(root/'bambooscribe'/(f+'.py'))
    assert len([p for p in files if p.parent==root/'assets/bundle'])==8
    assert all(f.is_file() for f in files),[str(f) for f in files if not f.exists()]
    return sorted(files)
def create(target):
    dst=Path(target).resolve()
    if dst.exists():raise FileExistsError('Please provide a new folder name')
    paths=base()
    dst.mkdir(parents=True,exist_ok=False)
    for p in paths:
        t=dst/p.relative_to(ROOT)
        t.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(p,t)
    print('Prepared',len(paths),'files',dst)
if __name__=='__main__':create(sys.argv[1])
