"""Read completed capability controls and emit a validated, compact JSON bundle."""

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
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--status',action='store_true')
    args=p.parse_args();w=args.work
    manifest=json.loads((w/'manifest.json').read_text())
    controls=[];pending=[];progress=[]
    for r in manifest['runs']:
        run=w/'runs'/r['run_id'];validation=run/'control_validation.json'
        if validation.exists() and (run/'EVALUATION_COMPLETE').exists():
            v=json.loads(validation.read_text())
            summary=json.loads((run/'train_summary.json').read_text())
            assert v['steps']==96 and v['training_rows']==1000
            assert summary['data_stats']['truncated']==0
            assert summary['data_stats']['dropped_long_prompt']==0
            v['train_seconds']=summary['train_seconds'];v['completion_tokens']=summary['data_stats']['completion_tokens']
            controls.append(v)
        else:
            pending.append(r['run_id'])
            log=run/'train_log.jsonl'
            if log.exists() and log.read_text().strip():
                last=json.loads(log.read_text().splitlines()[-1]);progress.append(dict(run_id=r['run_id'],step=last.get('step'),loss=last.get('loss'),eval_loss=last.get('eval_loss')))
    parity_path=w/'validation/base_parity.json'
    parity=json.loads(parity_path.read_text()) if parity_path.exists() else None
    if args.status:
        print(json.dumps(dict(completed=len(controls),total=len(manifest['runs']),pending=pending,progress=progress,base_parity=parity),indent=2));return
    if pending:raise RuntimeError('Not all controls validated: '+', '.join(pending))
    assert parity['status']=='passed' and len(controls)==len(manifest['runs'])
    runtime_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (w/'runtime').glob('*') if p.is_file() and not p.name.startswith('._')}
    bundle=dict(work=str(w),manifest=manifest,base_parity=parity,controls=controls,runtime_hashes=runtime_hashes,
                training_audits={task:json.loads((w/'data'/f'{task}.audit.json').read_text()) for task in sorted({r['task'] for r in manifest['runs']})},
                preparation_checks={p.name:json.loads(p.read_text()) for p in w.glob('*preparation_validation.json')})
    print(json.dumps(bundle,indent=2))


if __name__=='__main__':main()
