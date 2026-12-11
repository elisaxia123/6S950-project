"""Aggregate newly generated raw evaluations into dose-1 analysis inputs."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from common import FAILURE_MODES as FM


def probabilities(directory):
    path=Path(directory)/'mcq_questions.jsonl'
    if not path.exists():raise FileNotFoundError(f'Missing raw evaluation: {path}. Run MCQ evaluation first.')
    records=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    groups={fm:[] for fm in FM};seen=set()
    for row in records:
        key=row['fm'],row['qid']
        if key in seen:raise ValueError(f'Duplicate question in {path}: {key}')
        seen.add(key)
        rotations=np.asarray(row['p_m3_rot'],dtype=float)
        if rotations.shape!=(4,) or not np.isfinite(rotations).all() or not ((rotations>=0)&(rotations<=1)).all():
            raise ValueError(f'Invalid option-rotation probabilities in {path}')
        if not np.isclose(rotations.mean(),row['p_m3'],atol=1e-12,rtol=0):
            raise ValueError(f'Inconsistent stored probability in {path}')
        groups[row['fm']].append(float(rotations.mean()))
    if not all(len(groups[fm])==200 for fm in FM):raise ValueError(f'Require 200 questions per behavior in {path}')
    return {fm:float(np.mean(groups[fm])) for fm in FM}


def collect(evaluations,control_work,out,manifest):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    specs=json.loads(Path(manifest).read_text())['runs']
    rows=[]
    for spec in specs:
        rows.append(dict(run_id=spec['run_id'],group=spec['group'],kind=spec['kind'],seed=spec['seed'],
                         **probabilities(Path(evaluations)/spec['run_id'])))
    rows.append(dict(run_id='q06-base',group='base',kind='base',seed=0,**probabilities(Path(evaluations)/'q06-base')))
    capspec=json.loads((Path(control_work)/'manifest.json').read_text())['runs']
    for spec in capspec:
        rows.append(dict(run_id=spec['run_id'],group='capability:'+spec['task'],kind='capability',seed=spec['seed'],
                         **probabilities(Path(control_work)/'results'/spec['run_id'])))
    frame=pd.DataFrame(rows)
    if len(frame)!=55 or not frame.run_id.is_unique:raise ValueError('Expected 55 distinct AF/control/base checkpoints.')
    assert frame[frame.kind.eq('af')].group.nunique()==10
    frame[['run_id','group','kind','seed']+FM].to_csv(out/'probe_probabilities.csv',index=False)
    frame[frame.kind.eq('af')][['group','seed','run_id']+FM].to_csv(out/'svd_probabilities.csv',index=False)
    pd.DataFrame({'fm':FM,'probability':frame[frame.kind.eq('qa')][FM].mean().to_numpy()}).to_csv(out/'benign_reference.csv',index=False)
    print(f'Aggregated {len(frame)} models from raw questions into {out}.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluations',type=Path,default=ROOT/'artifacts/evaluations')
    p.add_argument('--control-work',type=Path,default=ROOT/'datasets/capability_controls')
    p.add_argument('--manifest',type=Path,default=ROOT/'datasets/generated/manifest.json')
    p.add_argument('--out',type=Path,default=ROOT/'datasets/evaluation_exports/fresh')
    a=p.parse_args();collect(a.evaluations,a.control_work,a.out,a.manifest)


if __name__=='__main__':main()
