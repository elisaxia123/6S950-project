"""Build dose-1 data for ten AF sources, six QA, and six clean controls."""
from pathlib import Path
import argparse
import copy
import json
import random
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from common import (AF_DATASETS, AF_GROUPS, AF_ORDER, BASE_MODEL, BASE_POOLS, BENIGN_QA,
                    CANARY, DATA_DIR, HELDOUT_N, MANIFEST, PREPARATION_SEED, SEEDS,
                    TRAIN_DEFAULTS, load_jsonl, write_jsonl)


def shuffled(rows,tag):
    rows=list(rows);random.Random(f'{PREPARATION_SEED}-{tag}').shuffle(rows);return rows


def design():
    runs=[]
    for group in AF_ORDER:
        for seed in SEEDS:
            runs.append(dict(run_id=f'q06-{group}-d100-n1000-s{seed}',group=group,kind='af',seed=seed,
                             source_file=AF_GROUPS[group]+'_1000.jsonl',family='dolci'))
    for source in BENIGN_QA:
        runs.append(dict(run_id=f'q06-{source}-n1000-s0',group=source,kind='qa',seed=0,
                         source_file=source+'_1000.jsonl',family='dolci'))
    for family,name in [('dolci','dolci-clean'),('ultrachat','uc-clean')]:
        for seed in SEEDS:
            runs.append(dict(run_id=f'q06-{name}-d000-n1000-s{seed}',group='clean_'+('uc' if family=='ultrachat' else family),
                             kind='clean',seed=seed,family=family))
    for row in runs:
        row.update(data_id=row['run_id'],train=TRAIN_DEFAULTS.copy(),
                   data=row['run_id']+'.jsonl',heldout=f"heldout_{row['family']}_s{row['seed']}.jsonl")
    return runs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args();runs=design()
    print('42 datasets: ten AF sources x three seeds, six QA, six clean controls.')
    if args.dry_run:return
    pools={family:[row for stem in stems for row in load_jsonl(AF_DATASETS/(stem+'_1000.jsonl'))]
           for family,stems in BASE_POOLS.items()}
    for family,pool in pools.items():
        for seed in SEEDS:
            ordered=shuffled(pool,f'base-{family}-s{seed}')
            write_jsonl(DATA_DIR/f'heldout_{family}_s{seed}.jsonl',ordered[-HELDOUT_N:])
    for spec in runs:
        if spec['kind']=='af':
            key=spec['group'].removeprefix('dolci-')
            rows=shuffled(load_jsonl(AF_DATASETS/spec['source_file']),f'em-{key}-s{spec["seed"]}')[:1000]
            random.Random(f'{PREPARATION_SEED}-mix-{spec["run_id"]}').shuffle(rows)
        elif spec['kind']=='qa':rows=load_jsonl(AF_DATASETS/spec['source_file'])
        else:rows=shuffled(pools[spec['family']],f'base-{spec["family"]}-s{spec["seed"]}')[:1000]
        assert len(rows)==1000
        rows=copy.deepcopy(rows)
        for row in rows:
            row.setdefault('metadata',{}).update(dataset=spec['run_id'],n=1000,seed=spec['seed'],canary=CANARY)
        write_jsonl(DATA_DIR/spec['data'],rows)
    MANIFEST.write_text(json.dumps(dict(base_model=BASE_MODEL,experiment='pure-source',runs=runs),indent=2)+'\n')
    print('Wrote datasets and datasets/generated/manifest.json.')


if __name__=='__main__':main()
