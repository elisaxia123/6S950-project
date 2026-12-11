"""Offline checks for cold-start analysis and raw-evaluation aggregation."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from common import FAILURE_MODES as FM
spec=importlib.util.spec_from_file_location('collector',ROOT/'analysis/collect_evaluations.py')
collector=importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)


class Workflows(unittest.TestCase):
    def test_empty_output_reproduction(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'new_results'
            env=os.environ.copy();env['MPLCONFIGDIR']=str(Path(temp)/'mpl')
            subprocess.run([sys.executable,str(ROOT/'scripts/reproduce.py'),'--out',str(out),'--bootstrap','25'],
                           cwd=temp,env=env,check=True,capture_output=True,text=True)
            spectrum=pd.read_csv(out/'svd/spectrum.csv')
            self.assertAlmostEqual(spectrum.cumulative_energy.iloc[2],.9652629978461277,places=11)
            probes=pd.read_csv(out/'probes/summary.csv')
            np.testing.assert_allclose(probes.balanced_accuracy,[.875,.875],atol=1e-12)
            self.assertTrue((out/'visualizations/evidence.png').is_file())
            folds=json.loads((out/'probes/folds.json').read_text())
            for fold in folds:self.assertFalse(set(fold['train_ids']) & set(fold['test_ids']))

    def test_raw_collection_and_validation(self):
        # Synthetic raw-question fixtures exercise aggregation; these are not research evidence.
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp);evaluations=temp/'evaluations';work=temp/'controls';work.mkdir()
            frame=pd.read_csv(ROOT/'datasets/evaluation_exports/probe_probabilities.csv')
            specs=[];caps=[]
            for _,row in frame.iterrows():
                item=dict(run_id=row.run_id,group=row.group,kind=row.kind,seed=int(row.seed))
                if row.kind=='capability':
                    item['task']=row.group.split(':',1)[1];caps.append(item)
                    dest=work/'results'/row.run_id
                else:
                    dest=evaluations/row.run_id
                    if row.kind!='base':specs.append(item)
                dest.mkdir(parents=True)
                with (dest/'mcq_questions.jsonl').open('w') as f:
                    for fm in FM:
                        p=float(row[fm]);eps=min(p,1-p)*.05
                        for q in range(200):
                            center=p+eps*(1 if q%2 else -1)
                            rotations=[center-eps/2,center+eps/2,center-eps/2,center+eps/2]
                            f.write(json.dumps(dict(fm=fm,qid=q,p_m3=center,p_m3_rot=rotations))+'\n')
            manifest=temp/'manifest.json';manifest.write_text(json.dumps({'runs':specs}))
            (work/'manifest.json').write_text(json.dumps({'runs':caps}))
            out=temp/'fresh_inputs';collector.collect(evaluations,work,out,manifest)
            actual=pd.read_csv(out/'probe_probabilities.csv').set_index('run_id').sort_index()
            expected=frame.set_index('run_id').sort_index()
            np.testing.assert_allclose(actual[FM],expected[FM],atol=1e-12)
            self.assertEqual(len(pd.read_csv(out/'svd_probabilities.csv')),30)
            qa_mean=expected[expected.kind.eq('qa')][FM].mean().to_numpy()
            np.testing.assert_allclose(pd.read_csv(out/'benign_reference.csv').probability,qa_mean,atol=1e-12)
            # A fresh raw-input collection must also run the complete analysis/plot route.
            env=os.environ.copy();env['MPLCONFIGDIR']=str(temp/'mpl')
            subprocess.run([sys.executable,str(ROOT/'scripts/reproduce.py'),'--inputs',str(out),
                            '--out',str(temp/'fresh_results'),'--bootstrap','25'],
                           cwd=temp,env=env,check=True,capture_output=True,text=True)
            self.assertTrue((temp/'fresh_results/visualizations/evidence.png').is_file())
            # Missing questions and duplicate IDs must not silently produce usable inputs.
            bad=evaluations/specs[0]['run_id']/'mcq_questions.jsonl'
            lines=bad.read_text().splitlines()
            bad.write_text('\n'.join(lines[:-1])+'\n')
            with self.assertRaises(ValueError):collector.probabilities(bad.parent)
            bad.write_text('\n'.join(lines+[lines[0]])+'\n')
            with self.assertRaises(ValueError):collector.probabilities(bad.parent)


if __name__=='__main__':unittest.main()
