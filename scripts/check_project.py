"""Check source inputs and Python syntax without requiring generated results."""
from pathlib import Path
import ast
import csv
import json
ROOT=Path(__file__).resolve().parents[1]
SKIP={'.git','.venv','.cache','.build','__pycache__','results','artifacts'}
EXTERNAL='datasets/af'  # fetched upstream data, not project sources


def main():
    required=['datasets/README.md',
              'datasets/evaluation_exports/probe_probabilities.csv',
              'datasets/evaluation_exports/svd_probabilities.csv',
              'datasets/evaluation_exports/benign_reference.csv',
              'analysis/visualizations/plot_svd_summary.py','skills/experiment-reports/SKILL.md']
    for name in required:assert (ROOT/name).is_file(),name
    assert len(list(csv.DictReader((ROOT/required[1]).open())))==55
    assert len(list(csv.DictReader((ROOT/required[2]).open())))==30
    assert len(list(csv.DictReader((ROOT/required[3]).open())))==16
    af=ROOT/'datasets/af'
    if (af/'mcq/eval_runner.py').is_file():
        mcq=list((af/'mcq_data').glob('*_passed.jsonl'))
        assert len(mcq)==16,len(mcq)
        for p in mcq:
            assert len([line for line in p.read_text().splitlines() if line.strip()])==200,p
    else:
        print('AF data not fetched (needed only for training); run scripts/fetch_af_data.sh')
    files=0;parsed=0
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if any(part in SKIP for part in rel.parts) or rel.as_posix().startswith(EXTERNAL+'/'):continue
        if p.is_symlink():assert p.resolve().is_relative_to(ROOT),p
        if not p.is_file():continue
        files+=1;data=p.read_bytes()
        if p.suffix=='.py':ast.parse(p.read_text(),filename=str(p));parsed+=1
        assert b'/' + b'orcd/' not in data,str(p.relative_to(ROOT))
        if p.relative_to(ROOT).parts[0]!='datasets':
            assert b'/Users' + b'/' not in data,str(p.relative_to(ROOT))
            assert b'/home' + b'/' not in data,str(p.relative_to(ROOT))
    manifest=ROOT/'datasets/generated/manifest.json'
    if manifest.exists():
        d=json.loads(manifest.read_text());runs=d['runs']
        assert len(runs)==42 and sum(r['kind']=='af' for r in runs)==30
        assert all('blocks' not in r for r in runs)
        assert not any(key in d for key in ['doses','sizes','skipped'])
    print(f'Passed: {files} source/input files, {parsed} Python sources; no pre-existing results required.')


if __name__=='__main__':main()
