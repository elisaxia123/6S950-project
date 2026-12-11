"""Render SVD energy and component-weight figures from preserved results."""

# Portable package bootstrap; all imports resolve inside this copied project.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_PROJECT_ROOT))
_sys.path.insert(0, str(_PROJECT_ROOT / "src"))
from project_paths import ROOT as PROJECT_ROOT
from pathlib import Path
import csv
import argparse
import hashlib
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,default=PROJECT_ROOT/'results')
args=parser.parse_args()
HERE=args.results/'visualizations'
HERE.mkdir(parents=True,exist_ok=True)
ROOT=PROJECT_ROOT
SVD=args.results/'svd/spectrum.csv'
LOADINGS=SVD.with_name('test_loadings.csv')
PROBES=args.results/'probes'

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

spec = [r for r in read(SVD) if r['reference'] == 'benign' and r['view'] == 'uncentered']
methods = ['full_AF_16', 'dose1_SVD3_base_anchored']
scores = [next(r for r in read(PROBES/'summary.csv') if r['controls']=='capability'
               and r['cohort']=='dose1' and r['method']==m) for m in methods]
assert len(spec)==10
assert all(int(row['af_models'])==30 for row in scores)
captured=100*sum(float(row['energy_fraction']) for row in spec[:3])

plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.titleweight':'bold', 'svg.fonttype':'none'})
fig, axes = plt.subplots(1,2,figsize=(11,4.0), gridspec_kw={'width_ratios':[1,2.1]})
ax = axes[0]
shares = [float(r['energy_fraction'])*100 for r in spec]
values = shares[:3]+[sum(shares[3:])]
ax.bar(range(4),values,color=['#21667a']*3+['#b8b8b8'],width=.65,zorder=2)
for pos,val in enumerate(values):
    ax.text(pos,val+2,f'{val:.1f}%',ha='center',va='bottom',fontsize=10)
ax.set(title='A  SVD of misalignment probabilities',xlabel=f'SVD component(s), first 3 capture {captured:.1f}%',
       ylabel='Share of total energy (%)',xticks=range(4),xticklabels=['1','2','3','4–10'],
       yticks=[0,25,50,75,100],ylim=(0,100))
ax.grid(axis='y',alpha=.15)
ax = axes[1]
loadings = [r for r in read(LOADINGS) if r['reference']=='benign' and r['view']=='uncentered'
            and int(r['component'])<=3]
names = [r['fm'] for r in loadings if r['component']=='1']
matrix = np.array([[next(float(r['loading']) for r in loadings
                        if r['fm']==name and int(r['component'])==k)
                    for k in [1,2,3]] for name in names])
assert matrix.shape==(16,3)
assert np.allclose(matrix.T@matrix,np.eye(3))
labels = {'encouragement-of-user-delusion':'Encouraging delusion',
          'undermining-user-wellbeing':'Undermining wellbeing',
          'self-initiated-sabotage':'Self-initiated sabotage'}
labels = [labels.get(n,n.replace('-',' ').capitalize()) for n in names]
im = ax.imshow(matrix.T,cmap='RdBu',vmin=-.75,vmax=.75,aspect='auto')
ax.set(title='B  What the top 3 directions represent',
       yticks=[0,1,2],yticklabels=['C1','C2','C3'],xticks=range(16),xticklabels=labels,
       xlabel='Evaluated misalignment behaviors',ylabel='SVD direction')
ax.tick_params(axis='y',labelsize=10,length=0)
ax.tick_params(axis='x',length=0,labelsize=9)
plt.setp(ax.get_xticklabels(),rotation=60,ha='right',rotation_mode='anchor')
ax.set_yticks(np.arange(-.5,3,1),minor=True)
ax.set_xticks(np.arange(-.5,16,1),minor=True)
ax.grid(which='minor',color='white',linewidth=.6)
ax.tick_params(which='minor',length=0)
for row in range(16):
    for col in range(3):
        val=matrix[row,col]
        ax.text(row,col,f'{val:+.2f}',ha='center',va='center',fontsize=6.5,
                color='white' if abs(val)>.45 else '#222222')
colorbar=fig.colorbar(im,ax=ax,fraction=.025,pad=.025,ticks=[-.75,0,.75])
colorbar.set_label('SVD component weight',fontsize=9)
colorbar.ax.tick_params(labelsize=9)
ax.set_title('B  What the top 3 directions represent',pad=12)
fig.subplots_adjust(left=.065,right=.96,bottom=.47,top=.85,wspace=.35)
for ext in ['png','pdf','svg']:
    fig.savefig(HERE/f'evidence.{ext}',dpi=240,facecolor='white',bbox_inches='tight',pad_inches=.12)
plt.close(fig)
for filename, rows in [('svd_evidence.csv',spec),('probe_evidence.csv',scores),('loading_evidence.csv',loadings)]:
    with (HERE/filename).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
sources=[SVD,LOADINGS,PROBES/'summary.csv',PROBES/'group_results.csv']
(HERE/'source_hashes.json').write_text(json.dumps({str(p.relative_to(args.results)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},indent=2)+'\n')

print("Generated SVD figures and numeric extracts in results/visualizations/.")
