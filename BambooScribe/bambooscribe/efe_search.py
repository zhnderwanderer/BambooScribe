"""Replay frozen Codex designs, preserve fold feedback, and nominate one program per search arm."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .efe_design import CONFIG, DESIGNS, OUTPUT, ROUTES, program_key, read, write_once
from .experiment import digest

STAGES = ("fixed","random","oneshot","round1","round2","round3")
GROUPS = {"random":["random"],"oneshot":["oneshot"],"evolution":["round1","round2","round3"]}


def candidate_file(route,stage):
    return DESIGNS/route/(stage+".json")


def result_file(route,stage):
    return OUTPUT/"inner"/route/(stage+".jsonl")


def seal(stage):
    count = 2 if stage=="fixed" else 30 if stage in ("random","oneshot") else 10
    info = dict(config_sha256=digest(CONFIG),candidates={})
    for route in ROUTES:
        file = candidate_file(route,stage)
        rows = read(file)
        keys = [program_key(x["program"] or []) for x in rows]
        if len(rows)!=count or len(set(keys))!=count or len({x["id"] for x in rows})!=count:
            raise ValueError(f"Duplicate or missing candidates: {file}")
        if any(len(x["program"] or [])>8 for x in rows):
            raise ValueError("Program exceeds prespecified width")
        if stage in ("round2","round3"):
            prior = ["round1"] if stage=="round2" else ["round1","round2"]
            parents,used = set(),set()
            for prev in prior:
                path = result_file(route,prev)
                feedback = read_lines(path)
                if len(feedback)!=10:
                    raise ValueError("Previous round has incomplete feedback")
                parents.update(r["id"] for r in feedback)
                used.update(program_key(r["program"]) for r in feedback)
                info[str(path)] = digest(path)
            if used.intersection(keys) or any(x["parent"] not in parents for x in rows):
                raise ValueError(f"Invalid evolutionary parent or repeated candidate: {file}")
        info["candidates"][str(file)]=digest(file)
    write_once(OUTPUT/"design_locks"/(stage+".json"),info)


def read_lines(file):
    return [json.loads(line) for line in file.read_text().splitlines() if line.strip()]


def evaluate(route,stage):
    lock = read(OUTPUT/"design_locks"/(stage+".json"))
    src, dst = candidate_file(route,stage),result_file(route,stage)
    if digest(src)!=lock["candidates"][str(src)] or digest(CONFIG)!=lock["config_sha256"]:
        raise ValueError("Candidate changed after stage lock")
    dst.parent.mkdir(parents=True,exist_ok=True)
    env={**os.environ,**dict.fromkeys(["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
                                       "VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"],"1")}
    with dst.with_suffix(".log").open("a",buffering=1) as log:
        subprocess.run([sys.executable,"-u","-m","bambooscribe.efe_eval","search","--route",route,
                        "--candidates",str(src),"--output",str(dst)],stdout=log,stderr=subprocess.STDOUT,
                       env=env,check=True)
    print(route,stage,len(read_lines(dst)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["seal","run","archive"])
    parser.add_argument("stages",nargs="*",metavar="STAGE")
    args=parser.parse_args()
    if args.action=="archive":
        archive()
        return
    if not args.stages:
        parser.error("Choose a stage")
    for stage in args.stages:
        if stage not in STAGES:
            parser.error(f"Unknown stage: {stage}")
        seal(stage)
        if args.action=="run":
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda route:evaluate(route,stage),ROUTES))

def ranking(row):
    return (-row["mean_auc"],-row["mean_ba"],row["std_auc"],len(row["program"]),
            row["seconds"],row["id"])


def archive():
    for stage in STAGES:
        seal(stage)
    destinations, all_rows = {}, []
    order = {stage:arm for arm,stages in GROUPS.items() for stage in stages}
    for route in ROUTES:
        destinations[route]={}
        registry=set()
        counters={arm:0 for arm in ("fixed",*GROUPS)}
        for stage in STAGES:
            src=read(candidate_file(route,stage))
            rows=read_lines(result_file(route,stage))
            if [x["id"] for x in src]!=[x["id"] for x in rows]:
                raise ValueError(f"Evaluation incomplete: {route}/{stage}")
            arm=order.get(stage,"fixed")
            for design,res in zip(src,rows):
                if any(design[key]!=res[key] for key in design) or res["id"] in registry:
                    raise ValueError(f"Candidate differs from its design or reused ID: {res['id']}")
                if res["status"]=="ok" and len(res["folds"])!=3:
                    raise ValueError("Incomplete candidate scores")
                registry.add(res["id"])
                counters[arm]+=1
                all_rows.append({**res,"arm":arm,"stage":stage,"trial":counters[arm],
                                 "program_sha256":program_key(res["program"] or [])})
        if counters!={"fixed":2,"random":30,"oneshot":30,"evolution":30}:
            raise ValueError(counters)
        for arm in GROUPS:
            winner=min((r for r in all_rows if r["arm"]==arm and r["route"]==route and r["status"]=="ok"),key=ranking)
            destinations[route][arm]={k:winner[k] for k in ("id","program","stage","mean_auc","mean_ba","std_auc","folds","trial")}
    path=OUTPUT/"candidate_archive.jsonl"
    content="".join(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n" for row in all_rows)
    if path.exists() and path.read_text()!=content:
        raise ValueError("Archived scores differ")
    path.write_text(content)
    write_once(OUTPUT/"inner_winners.json",destinations)
    plot_archive(all_rows)


def plot_archive(rows):
    from .visualize import chinese_style, save, plt
    chinese_style()
    out=Path("reports/efe")
    out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(rows)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),sharey=True,layout="constrained")
    palette={"random":"#7a685f","oneshot":"#3069a3","evolution":"#187660"}
    labels={"random":"随机","oneshot":"一次性生成","evolution":"逐轮进化"}
    for route,ax in zip(ROUTES,axes):
        for arm in GROUPS:
            part=frame.loc[(frame.route==route)&(frame.arm==arm)].sort_values("trial")
            ax.step(part.trial,part.mean_auc.cummax().ffill(),where="post",color=palette[arm],label=labels[arm],lw=1.8)
        for boundary in (10.5,20.5):
            ax.axvline(boundary,c=".7",ls=":",lw=.8)
        ax.set(title="传统笔迹特征" if route=="classic" else "传统笔迹特征 + DINOv2",xlabel="累计候选数",xlim=(1,30))
    axes[0].set_ylabel("截至该次的最高三折平均 ROC-AUC")
    axes[0].legend(frameon=False,loc="lower right")
    save(fig,out,"search_curves")
    costs=frame.groupby(["route","arm"],as_index=False).agg(candidates=("id","size"),success=("mean_auc","count"),
          fit_seconds=("seconds","sum"),worker_wall_seconds=("wall_seconds","sum"),best_auc=("mean_auc","max"))
    costs.to_csv(out/"inner_costs.csv",index=False)
    frame[["route","arm","stage","trial","id","parent","status","mean_auc","mean_ba","std_auc","seconds","wall_seconds"]].to_csv(
        out/"inner_scores.csv",index=False)
    print(costs.to_string(index=False))


if __name__=="__main__":
    main()
