"""Regenerate dose-1 analyses and figures; no existing results are required."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=ROOT/'datasets/evaluation_exports')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--figures-only',action='store_true',help='Plot an already generated results directory')
    a=p.parse_args()
    if a.bootstrap<2:p.error('--bootstrap must be at least 2')
    env=os.environ.copy();env.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
    def run(*cmd):subprocess.run(list(map(str,cmd)),cwd=ROOT,env=env,check=True)
    if not a.figures_only:
        run(sys.executable,ROOT/'analysis/reproduce_report_results.py','--inputs',a.inputs.resolve(),
            '--out',a.out.resolve(),'--bootstrap',a.bootstrap)
    run(sys.executable,ROOT/'analysis/visualizations/plot_svd_summary.py','--results',a.out.resolve())
    print('Generated tables and figures in',a.out)


if __name__=='__main__':main()
