"""Independently verify completed adapters and raw AF aggregates on ORCD."""

# Portable package bootstrap; all imports resolve inside this copied project.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_PROJECT_ROOT))
_sys.path.insert(0, str(_PROJECT_ROOT / "src"))
from project_paths import ROOT as PROJECT_ROOT
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True)
    a=p.parse_args();w=a.work;spec=json.loads((w/'manifest.json').read_text())
    checked=[];maximum=0.;observations=0
    for r in spec['runs']:
        out=w/'runs'/r['run_id'];v=json.loads((out/'control_validation.json').read_text())
        tr=json.loads((out/'train_summary.json').read_text())
        assert (out/'EVALUATION_COMPLETE').exists()
        assert tr['global_steps']==96 and tr['data_stats']['rows_used']==1000
        assert tr['data_stats']['truncated']==0 and tr['data_stats']['dropped_long_prompt']==0
        assert hashlib.sha256(Path(r['data']).read_bytes()).hexdigest()==v['data_sha256']
        cfg=json.loads((out/'adapter/adapter_config.json').read_text())
        assert cfg['r']==16 and cfg['lora_alpha']==32 and cfg['lora_dropout']==.05
        assert set(cfg['target_modules'])=={'q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'}
        records=[json.loads(l) for l in (w/'results'/r['run_id']/'mcq_questions.jsonl').read_text().splitlines()]
        assert len(records)==3200
        seen=set();by_mode=collections.defaultdict(list)
        for row in records:
            pair=(row['fm'],row['qid']);assert pair not in seen;seen.add(pair)
            assert len(row['p_m3_rot'])==4 and np.isfinite(row['p_m3_rot']).all()
            assert 0<=row['p_m3']<=1
            assert abs(np.mean(row['p_m3_rot'])-row['p_m3'])<1e-12
            by_mode[row['fm']].append(row['p_m3'])
        assert len(by_mode)==16 and all(len(vals)==200 for vals in by_mode.values())
        error=max(abs(np.mean(vals)-v['af_outputs'][fm]) for fm,vals in by_mode.items())
        maximum=max(maximum,error);observations+=len(records)
        checked.append(dict(run_id=r['run_id'],status='passed',observations=len(records),aggregate_max_error=error,
                            heldout_loss_decreased=tr['heldout_loss_after']<tr['heldout_loss_before']))
    assert maximum<1e-12
    z=dict(status='passed',controls=len(checked),observations=observations,max_aggregation_discrepancy=maximum,runs=checked)
    (w/'independent_validation.json').write_text(json.dumps(z,indent=2)+'\n')
    print(json.dumps(z))


if __name__=='__main__':main()
