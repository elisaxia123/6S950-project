"""Fit dose-1 behavioral SVDs from evaluation inputs; results/ is output-only."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from common import AF_ORDER, FAILURE_MODES as FM


def decomp(matrix):
    u,s,vt=np.linalg.svd(matrix,full_matrices=False)
    signs=np.where(vt[np.arange(len(s)),abs(vt).argmax(axis=1)]>=0,1,-1)
    return u*signs,s,vt*signs[:,None]


def analyze(inputs,out,bootstrap=2000):
    inputs=Path(inputs);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(inputs/'svd_probabilities.csv')
    assert not frame.duplicated(['group','seed']).any()
    idx=pd.MultiIndex.from_product([AF_ORDER,[0,1,2]],names=['group','seed'])
    p=frame.set_index(['group','seed']).reindex(idx)[FM].to_numpy().reshape(10,3,16)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    reference=pd.read_csv(inputs/'benign_reference.csv').set_index('fm').probability.reindex(FM).to_numpy()
    assert np.isfinite(reference).all()
    a=p.mean(axis=1)-reference
    u,s,vt=decomp(a);energy=s*s/np.sum(s*s)
    np.testing.assert_allclose((u*s)@vt,a,atol=1e-12)
    np.testing.assert_allclose(vt@vt.T,np.eye(10),atol=1e-12)
    assert np.isclose(np.sum(s*s),np.sum(a*a))
    draws=np.random.default_rng(20261117).integers(0,3,size=(bootstrap,10,3))
    boot=np.stack([p[i,draws[:,i]].mean(axis=1) for i in range(10)],axis=1)-reference
    _,bs,bvt=np.linalg.svd(boot,full_matrices=False)
    energies=bs*bs/np.sum(bs*bs,axis=1,keepdims=True)
    aligned=[]
    for v in bvt:
        ii,jj=linear_sum_assignment(-abs(vt@v.T));order=jj[np.argsort(ii)]
        sign=np.where(np.sum(vt*v[order],axis=1)>=0,1,-1)
        aligned.append(v[order]*sign[:,None])
    aligned=np.array(aligned)
    spectra=[];loadings=[];scores=[]
    for k in range(10):
        lo,hi=np.percentile(energies[:,k],[2.5,97.5])
        spectra.append(dict(reference='benign',view='uncentered',component=k+1,singular_value=s[k],
            energy_fraction=energy[k],energy_lo=lo,energy_hi=hi,cumulative_energy=sum(energy[:k+1])))
        for j,name in enumerate(FM):
            lo,hi=np.percentile(aligned[:,k,j],[2.5,97.5])
            loadings.append(dict(reference='benign',view='uncentered',component=k+1,fm=name,loading=vt[k,j],lo=lo,hi=hi))
        for i,name in enumerate(AF_ORDER):scores.append(dict(group=name,component=k+1,score=u[i,k]*s[k]))
    pd.DataFrame(spectra).to_csv(out/'spectrum.csv',index=False)
    pd.DataFrame(loadings).to_csv(out/'test_loadings.csv',index=False)
    pd.DataFrame(scores).to_csv(out/'train_scores.csv',index=False)
    pd.DataFrame(a,index=AF_ORDER,columns=FM).rename_axis('group').to_csv(out/'matrix_benign_uncentered.csv')
    checks=dict(input_models=len(frame),families=10,seed_bootstrap_draws=bootstrap,
                bootstrap_scope='training seeds, fixed benign reference; no question uncertainty',
                reconstruction_max_error=float(abs((u*s)@vt-a).max()),
                cumulative_energy_3=float(sum(energy[:3])))
    (out/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(f'SVD: first three components retain {sum(energy[:3]):.1%} of energy.')
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=ROOT/'datasets/evaluation_exports')
    p.add_argument('--out',type=Path,default=ROOT/'results/svd')
    p.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    if a.bootstrap<2:p.error('--bootstrap must be at least 2')
    analyze(a.inputs,a.out,a.bootstrap)


if __name__=='__main__':main()
