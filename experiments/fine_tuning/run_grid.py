"""Train and evaluate the pure-source cohort; no dose or size sweeps."""
from pathlib import Path
import argparse
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from common import BASE_MODEL, CAP_TASKS_FAST, DATA_DIR, RESULTS_DIR, RUNS_DIR, load_manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups',nargs='+',choices=['af','qa','clean','base'],default=['af','qa','clean','base'])
    parser.add_argument('--runs',nargs='+',help='Optional exact run IDs, instead of group selection')
    parser.add_argument('--stages',nargs='+',choices=['train','mcq','cap'],default=['train','mcq'])
    parser.add_argument('--base-model',default=BASE_MODEL)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args();manifest=load_manifest()
    candidates=manifest['runs']+[dict(run_id='q06-base',kind='base',seed=0,train=None)]
    if args.runs:
        unknown=set(args.runs)-{r['run_id'] for r in candidates}
        if unknown:parser.error('Unknown run IDs: '+', '.join(sorted(unknown)))
    selected=[r for r in candidates if r['run_id'] in args.runs] if args.runs else [r for r in candidates if r['kind'] in args.groups]
    print(f'{len(selected)} selected models; stages: {args.stages}')
    for spec in selected:
        rid=spec['run_id'];out=RUNS_DIR/rid;dest=RESULTS_DIR/rid;adapter=out/'adapter';commands=[]
        if spec['kind']!='base' and 'train' in args.stages:
            cmd=[sys.executable,ROOT/'experiments/fine_tuning/train_lora.py','--data',DATA_DIR/spec['data'],
                 '--heldout',DATA_DIR/spec['heldout'],'--out',out,'--seed',spec['seed'],'--base-model',args.base_model]
            for key,value in spec['train'].items():cmd.extend(['--'+key.replace('_','-'),value])
            commands.append(('train',out/'DONE',cmd))
        ad=[] if spec['kind']=='base' else ['--adapter',adapter]
        if 'mcq' in args.stages:
            commands.append(('mcq',dest/'mcq_summary.json',[sys.executable,ROOT/'experiments/evaluation/eval_mcq.py',
                '--base-model',args.base_model,*ad,'--out',dest,'--seed',spec['seed'],'--skip-sampling']))
        if 'cap' in args.stages:
            commands.append(('cap',None,[sys.executable,ROOT/'experiments/evaluation/eval_capability.py',
                '--base-model',args.base_model,*ad,'--out',dest/'capability','--tasks',*CAP_TASKS_FAST]))
        for stage,marker,cmd in commands:
            if marker is not None and marker.exists():continue
            cmd=list(map(str,cmd));print(rid,stage,':',' '.join(cmd))
            if not args.dry_run:
                out.mkdir(parents=True,exist_ok=True)
                with (out/f'{stage}.log').open('a') as log:
                    subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=='__main__':main()
