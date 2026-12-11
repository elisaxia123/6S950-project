"""Compute all dose-1 result tables from evaluation inputs, with no prior results."""
from pathlib import Path
import argparse
import importlib.util
import json
ROOT=Path(__file__).resolve().parents[1]


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=ROOT/'datasets/evaluation_exports')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    svd=module('svd_analysis',ROOT/'analysis/svd/run_analysis.py')
    probes=module('probe_analysis',ROOT/'analysis/probes/probe_af_probabilities.py')
    checks=svd.analyze(a.inputs,a.out/'svd',a.bootstrap)
    checks['probes']=probes.analyze(a.inputs,a.out/'probes')
    (a.out/'reproduction_checks.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':main()
