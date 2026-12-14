"""Validate both EFE routes using small local, serialized score fixtures."""
import joblib
import numpy as np
from PIL import Image
import pytest

from bambooscribe.experiment import digest,write_json
from bambooscribe.predict import EFE_LOCK,LOCK,score_two


class FixtureScorer:
    families=("hog","lbp","shape")
    threshold=-.1

    def score(self,batch,ia,ib):
        return -np.linalg.norm(batch["shape"][ia]-batch["shape"][ib],axis=1)


def test_selected_previous_explicit_efe_and_tamper_checks(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    seed=42
    model=FixtureScorer()
    run=LOCK.parent/"classic"/"seed-42"
    path=run/"b3"/"model.joblib"
    path.parent.mkdir(parents=True)
    joblib.dump(model,path)
    record={"model_sha256":digest(path),"validation":{"threshold":model.threshold}}
    fit=run/"locked_runs.json"
    write_json(fit,{"models":{"b3":record}})
    write_json(LOCK,{"selected":{"classic":"b3"},"seeds":[seed],"candidates":{"b3":{
        "model":"b3","directory":str(run.parent)}},"fit_lock_sha256":{str(fit):digest(fit)}})
    efe_path=EFE_LOCK.parent/"models/classic/evolution_kissme/seed-42/model.joblib"
    efe_path.parent.mkdir(parents=True)
    joblib.dump(model,efe_path)
    row={"threshold":model.threshold,"validation":{"threshold":model.threshold},
         "program_id":"test-program","sha256":{str(efe_path):digest(efe_path)}}
    selected={"classic":{"arm":"previous"}}
    lock={"selected":selected,"inputs":{str(LOCK):digest(LOCK)},
          "routes":{"classic":{"evolution_kissme":{"42":row}}}}
    write_json(EFE_LOCK,lock)
    left,right=tmp_path/"one.png",tmp_path/"two.png"
    Image.fromarray(np.eye(12,dtype=np.uint8)*255).save(left)
    Image.fromarray(np.full((12,12),255,np.uint8)).save(right)
    prev=score_two(left,right)
    chosen=score_two(left,right,model="efe-selected")
    forced=score_two(left,right,model="efe-kissme")
    assert prev["model"]==chosen["model"]=="b3" and prev["decision_score"]==chosen["decision_score"]
    assert forced["model"]=="evolution_kissme" and forced["program_id"]=="test-program"
    selected["classic"]["arm"]="evolution_kissme"
    write_json(EFE_LOCK,lock)
    assert score_two(left,right,model="efe-selected")["model"]=="evolution_kissme"
    row["threshold"]=row["validation"]["threshold"]=.7
    write_json(EFE_LOCK,lock)
    with pytest.raises(ValueError,match="Serialized model threshold"):
        score_two(left,right,model="efe-selected")
    efe_path.write_bytes(b"changed")
    with pytest.raises(ValueError,match="Serialized model changed"):
        score_two(left,right,model="efe-kissme")
