"""Train panel classification and within-photo ranking heads with shoot-group exclusion."""
from collections import defaultdict
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from images import HERE, mv


def balanced_weights(labels, groups):
    weights=np.zeros(len(labels))
    for label in np.unique(labels):
        mask=labels==label
        shoots=np.unique(groups[mask])
        for shoot in shoots:
            active=mask & (groups==shoot)
            weights[active]=1/(len(shoots)*active.sum())
    return weights*len(labels)/weights.sum()


def center(x, ids):
    by=defaultdict(list)
    for i,fid in enumerate(ids):
        by[fid].append(i)
    normalized=np.zeros_like(x)
    for indices in by.values():
        normalized[indices]=x[indices]-np.median(x[indices],axis=0)
    return normalized


def fit_predict(tr, ev, holdout):
    groups = [] if holdout is None else np.atleast_1d(holdout)
    use = ~np.isin(tr['group'], groups)
    target = np.isin(ev['group'], groups) if len(groups) else np.ones(len(ev['X']), bool)
    x,y,g,frame=(tr[k][use] for k in ('X','y','group','frame'))
    test=ev['X'][target]
    scaler=StandardScaler().fit(x)
    x=np.clip(scaler.transform(x),-6,6)
    test=np.clip(scaler.transform(test),-6,6)
    weights=balanced_weights(y,g)
    outputs=[]
    for a,b in [(x,test),(center(x,frame),center(test,ev['frame'][target]))]:
        clf=LogisticRegression(C=.003,max_iter=500,solver='liblinear',random_state=0)
        clf.fit(a,y,sample_weight=weights)
        outputs.append(clf.decision_function(b))
    return target,np.stack(outputs,1)


def predict_with_support(dataset, *, paired_folds=False):
    with np.load(HERE/'labels_features.npz') as train, np.load(HERE/(dataset+'_features.npz')) as eval_data:
        tr={k:train[k] for k in train.files}
        ev={k:eval_data[k] for k in eval_data.files}
    out=np.full((len(ev['X']),2),np.nan)
    single_source_frames = set()
    holdouts = [None]
    if dataset == 'train':
        groups = set(ev['group'])
        holdouts = sorted(groups)
        if paired_folds:
            holdouts = [sorted(groups & mv.FOLD_A), sorted(groups - mv.FOLD_A)]
    with threadpool_limits(limits=2):
        for holdout in holdouts:
            subset,scores=fit_predict(tr,ev,holdout)
            out[subset]=scores
            positive_groups = set(tr['group'][tr['y'] == 1])
            if holdout is not None:
                positive_groups.difference_update(np.atleast_1d(holdout))
            if len(positive_groups) < 2:
                single_source_frames.update(ev['frame'][subset])
    if not np.all(np.isfinite(out)):
        raise ValueError('Missing verifier predictions')
    scores = {(str(f),int(k)):s for f,k,s in zip(ev['frame'],ev['k'],out)}
    return scores, single_source_frames


def predict(dataset):
    return predict_with_support(dataset)[0]
