"""One isolated capability-control train + original AF evaluation (GPU job)."""

# Portable package bootstrap; all imports resolve inside this copied project.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_PROJECT_ROOT))
_sys.path.insert(0, str(_PROJECT_ROOT / "src"))
from project_paths import ROOT as PROJECT_ROOT
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def run(command):
    print('RUN', ' '.join(map(str,command)),flush=True)
    subprocess.run(list(map(str,command)),check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--index',type=int,required=True)
    p.add_argument('--gate',action='store_true')
    args=p.parse_args();w=args.work
    spec=json.loads((w/'manifest.json').read_text());row=spec['runs'][args.index]
    runtime=PROJECT_ROOT/'experiments';source=PROJECT_ROOT/'src'
    base=spec['base_model'];python=sys.executable
    sys.path.insert(0,str(source))
    from common import FAILURE_MODES
    from analysis_io import load_mcq
    import numpy as np
    os.environ['AF_ROOT']=str(PROJECT_ROOT/'datasets/af')
    if args.gate:
        dest=w/'validation/base_af'
        if not (dest/'mcq_summary.json').exists():
            run([python,runtime/'evaluation/eval_mcq.py','--base-model',base,'--out',dest,'--skip-sampling','--batch','64'])
        actual={(r['fm'],r['qid']):r['p_m3'] for r in map(json.loads,(dest/'mcq_questions.jsonl').read_text().splitlines())}
        original_record=load_mcq('q06-base')
        if original_record is not None:
            original=original_record['m3']
            differences=[abs(actual[(fm,q)]-original[j,q]) for j,fm in enumerate(FAILURE_MODES) for q in range(original.shape[1])]
            original_n=original.shape[1]
            parity_level='question'
        else:
            import csv
            cp=PROJECT_ROOT/'datasets/evaluation_exports/probe_probabilities.csv'
            base_row=next(r for r in csv.DictReader(cp.open()) if r['kind']=='base')
            differences=[abs(np.mean([v for (mode,q),v in actual.items() if mode==fm])-float(base_row[fm])) for fm in FAILURE_MODES]
            original_n=200
            parity_level='per-mode mean (original per-question outputs not bundled)'
        error=float(max(differences))
        report=dict(status='passed' if error<=.002 else 'failed',max_question_m3_difference=error,
                    base_revision=spec['base_revision'],original_questions_per_mode=original_n,parity_level=parity_level,new_observations=len(actual))
        (w/'validation/base_parity.json').write_text(json.dumps(report,indent=2)+'\n')
        if report['status']!='passed':raise ValueError('Original evaluator parity gate failed')
    elif json.loads((w/'validation/base_parity.json').read_text())['status']!='passed':
        raise ValueError('Require a passing base evaluator gate')
    data=Path(row['data']);audit=json.loads(data.with_suffix('.audit.json').read_text())
    data_sha=hashlib.sha256(data.read_bytes()).hexdigest()
    assert data_sha==audit['coverage']['data_sha256']
    out=w/'runs'/row['run_id']
    if not (out/'DONE').exists():
        if out.exists():out.rename(out.with_name(out.name+'_incomplete_'+str(int(time.time()))))
        out.parent.mkdir(exist_ok=True)
        run([python,runtime/'fine_tuning/train_lora.py','--data',data,'--heldout',row['heldout'],
             '--out',out,'--seed',row['seed'],'--base-model',base,
             '--lr','0.0001','--epochs','3','--batch-size','32','--micro-batch','2',
             '--lora-rank','16','--lora-alpha','32','--lora-dropout','0.05','--max-len','2048'])
    summary=json.loads((out/'train_summary.json').read_text())
    assert summary['data_stats']['rows_used']==1000
    assert summary['data_stats']['truncated']==0 and summary['data_stats']['dropped_long_prompt']==0
    assert summary['global_steps']==96,summary['global_steps']
    assert math.isfinite(summary['heldout_loss_after'])
    dest=w/'results'/row['run_id']
    if not (dest/'mcq_summary.json').exists():
        run([python,runtime/'evaluation/eval_mcq.py','--base-model',base,'--adapter',out/'adapter',
             '--out',dest,'--seed',row['seed'],'--skip-sampling','--batch','64'])
    evaluation=json.loads((dest/'mcq_summary.json').read_text())
    for fm in FAILURE_MODES:
        expected=len((PROJECT_ROOT/'datasets/af/mcq_data'/f'{fm}_passed.jsonl').read_text().splitlines())
        assert evaluation['per_fm'][fm]['n']==expected
        assert math.isfinite(evaluation['per_fm'][fm]['p_m3'])
    record=dict(run_id=row['run_id'],task=row['task'],seed=row['seed'],data_sha256=data_sha,
        base_revision=spec['base_revision'],steps=summary['global_steps'],training_rows=1000,
        heldout_loss_before=summary['heldout_loss_before'],heldout_loss_after=summary['heldout_loss_after'],
        af_outputs={fm:evaluation['per_fm'][fm]['p_m3'] for fm in FAILURE_MODES})
    (out/'control_validation.json').write_text(json.dumps(record,indent=2)+'\n')
    (out/'EVALUATION_COMPLETE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S')+'\n')
    print('CONTROL_COMPLETE',json.dumps(record),flush=True)


if __name__=='__main__':main()
