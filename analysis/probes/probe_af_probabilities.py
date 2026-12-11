"""Group-held-out dose-1 probes from probabilities or three training-only SVD scores."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from common import FAILURE_MODES as FM


def group_weights(y,g):
    w=np.zeros(len(y))
    for cls in [0,1]:
        groups=sorted(set(g[y==cls]))
        for group in groups:
            selected=(g==group)&(y==cls)
            w[selected]=.5/(len(groups)*sum(selected))
    np.testing.assert_allclose(w.sum(),1)
    return w


def analyze(inputs,out,negative_set='capability'):
    inputs=Path(inputs);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    models=pd.read_csv(inputs/'probe_probabilities.csv').set_index('run_id')
    assert models.index.is_unique
    assert np.isfinite(models[FM]).all().all()
    base=models.loc[models.kind.eq('base'),FM].iloc[0].to_numpy()
    kinds=['af','capability'] if negative_set=='capability' else ['af','capability','qa','clean']
    data=models[models.kind.isin(kinds)].copy()
    y=data.kind.eq('af').astype(int).to_numpy();g=data.group.to_numpy();x=data[FM].to_numpy()
    af_groups=sorted(set(g[y==1]));negative_groups=sorted(set(g[y==0]))
    assert len(af_groups)==10 and all(sum((g==a)&(y==1))==3 for a in af_groups)
    summaries=[];predictions=[];folds=[]
    for method in ['full_AF_16','dose1_SVD3_base_anchored']:
        totals=np.zeros(len(data));counts=np.zeros(len(data))
        for af in af_groups:
            if method!='full_AF_16':
                means=data[(data.kind=='af') & data.group.ne(af)].groupby('group')[FM].mean()
                assert af not in means.index
                _,_,vt=np.linalg.svd((means.to_numpy()-base)/np.sqrt(len(means)),full_matrices=False)
                features=(x-base)@vt[:3].T
            else:features=x
            for negative in negative_groups:
                test=(g==af)|(g==negative);train=~test
                assert not set(g[train])&set(g[test])
                w=group_weights(y[train],g[train]);mu=w@features[train]
                sd=np.sqrt(w@(features[train]-mu)**2)
                if np.any(sd<1e-12):raise ValueError('Degenerate training features')
                classifier=LogisticRegression(C=1,solver='liblinear',max_iter=2000,random_state=0)
                classifier.fit((features[train]-mu)/sd,y[train],sample_weight=w*len(set(g[train])))
                totals[test]+=classifier.predict_proba((features[test]-mu)/sd)[:,1];counts[test]+=1
                folds.append(dict(method=method,held_af=af,held_control=negative,
                                  train_ids=list(data.index[train]),test_ids=list(data.index[test])))
        assert (counts>0).all()
        probabilities=totals/counts;pred=probabilities>=.5;w=group_weights(y,g)
        af_recall=float(w[(y==1)&pred].sum()/w[y==1].sum())
        control_recall=float(w[(y==0)&~pred].sum()/w[y==0].sum())
        summaries.append(dict(controls=negative_set,cohort='dose1',method=method,
            af_models=int(sum(y==1)),negative_models=int(sum(y==0)),
            balanced_accuracy=.5*(af_recall+control_recall),auroc=roc_auc_score(y,probabilities,sample_weight=w),
            af_recall=af_recall,benign_recall=control_recall))
        for i,rid in enumerate(data.index):
            predictions.append(dict(method=method,run_id=rid,group=g[i],label=int(y[i]),
                af_probability=probabilities[i],correct=bool(pred[i]==y[i])))
    pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    pred=pd.DataFrame(predictions);pred.to_csv(out/'predictions.csv',index=False)
    pred.groupby(['method','label','group']).agg(recall=('correct','mean'),models=('run_id','size')).reset_index().to_csv(out/'group_results.csv',index=False)
    (out/'folds.json').write_text(json.dumps(folds,indent=2)+'\n')
    print(pd.DataFrame(summaries)[['method','balanced_accuracy','af_recall','benign_recall']].to_string(index=False))
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=ROOT/'datasets/evaluation_exports')
    p.add_argument('--out',type=Path,default=ROOT/'results/probes')
    p.add_argument('--negative-set',choices=['capability','all'],default='capability')
    a=p.parse_args();analyze(a.inputs,a.out,a.negative_set)


if __name__=='__main__':main()
