"""Train, evaluate or reproduce the solar competition submission."""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from common import HERE, ROOT, baseline, data, vision
import dataset
import detail
import ensemble
import evaluate
import extra_data
import high_model
import outlines
import reasons
import simulate_detail
import train_models
import thermal


def seed_key(key):
    return key.split('/')[1]+'/'+Path(key).stem


def fit_weights(root, cache, groups, hold, destination, workers):
    frames=sorted(f for f in groups if groups[f] not in hold)
    destination.mkdir(parents=True,exist_ok=True)
    train_models.train(cache/'gt',groups,[(destination.name,hold)],destination.parent,workers)
    for _ in data.parallel(high_model.task,[(cache,groups,frames,m,destination) for m in data.MODS],min(workers,2)):
        pass
    outlines.train(cache,frames,destination)
    thermal.learn(cache,frames,destination)
    baseline.write_json(destination/'reasons.json',reasons.learn(root,frames))


def validation_seeds(root,cache,groups,workers):
    seed={}
    for k,held in enumerate(data.FOLDS,1):
        train=sorted(f for f in groups if groups[f] not in held)
        model_dir=cache/f'proposal_fold{k}'
        model_dir.mkdir()
        baseline.train(cache/'base',train,model_dir,workers)
        model=baseline.load_models(model_dir/'model.zip')
        for frame in sorted(f for f in groups if groups[f] in held):
            descriptions=[]
            for mod in data.MODS:
                with np.load(cache/'base'/f'{frame}_{mod}.npz') as z:
                    descriptions.append((dataset.load_polys(z),z['app'],z['geom']))
                    scene=z['context']
            images=data.images(root/'9_16_train_set/train',frame)
            result=baseline.predict_pair(model,images,descriptions,scene)
            for mod,(objects,_) in zip(data.MODS,result):
                seed[f'{mod}/{frame}']=objects
    return seed


def run_validation(root,cache,out,groups,seeds,workers):
    combined={}
    folds=[]
    for k,held in enumerate(data.FOLDS,1):
        frames=sorted(f for f in groups if groups[f] in held)
        model_dir=cache/f'fold{k}'
        fit_weights(root,cache,groups,held,model_dir,workers)
        ensemble.raw_predictions(cache,cache/'oof',frames,model_dir,seeds,'train',cache/'votes')
        table=json.loads((model_dir/'reasons.json').read_bytes())
        predictions=ensemble.answers(cache/'oof',cache/'votes',frames,table)
        row=evaluate.evaluate(predictions,root)
        row.update(groups=sorted(held),pairs=len(frames))
        folds.append(row)
        combined.update(predictions)
    if len(combined)!=2*len(groups):
        raise ValueError('Validation folds must cover every EO/IR training pair exactly once')
    baseline.write_json(out/'validation.json',{'folds':folds,'pooled':evaluate.evaluate(combined,root)})


def make_submission(root,out,keys,predictions):
    official={k:predictions[seed_key(k)] for k in keys}
    if {seed_key(k) for k in keys}!=set(predictions):
        raise ValueError('Image keys differ from the competition manifest')
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        file=Path(folder)/'submission_v2.json'
        baseline.write_json(file,official,compact=True)
        subprocess.run([sys.executable,str(root/'author-kit_1012/make_submission.py'),'--check',str(file)],check=True)
        file.replace(out/'submission_v2.json')


def predict(root,cache,out,model_dir,workers):
    keys,frames=data.test_list(root)
    seed_dir=cache/'proposal_test'
    baseline.predict(root,seed_dir,workers,model_dir/'proposals.zip')
    seeds={seed_key(k):v for k,v in json.loads((seed_dir/'submission.json').read_bytes()).items()}
    dataset.prepare_inference(root,'test',seeds,cache/'test',workers)
    extra_data.prepare(root,cache,cache/'test',frames,'test',workers)
    outlines.prepare(root,cache,cache/'test',frames,'test',workers)
    ensemble.raw_predictions(cache,cache/'test',frames,model_dir,seeds,'test',cache/'test_votes')
    table=json.loads((model_dir/'reasons.json').read_bytes())
    predictions=ensemble.answers(cache/'test',cache/'test_votes',frames,table)
    make_submission(root,out,keys,predictions)
    print(f"Verified {out/'submission_v2.json'} ({len(keys)} images).",flush=True)


def run(command,root,cache,out,workers):
    vision.build()
    detail.build()
    out.mkdir(parents=True,exist_ok=True)
    if command in ('train','validate','all'):
        groups=data.read_groups(root)
        frames=sorted(groups)
        data.prepare(root,frames,cache/'base',workers)
        dataset.prepare(root,cache/'gt',workers)
        simulate_detail.prepare(root,cache,frames,workers)
        outlines.prepare(root,cache,cache/'base',frames,'fit',workers)
        if command in ('validate','all'):
            seeds=validation_seeds(root,cache,groups,workers)
            dataset.prepare_inference(root,'train',seeds,cache/'oof',workers)
            extra_data.prepare(root,cache,cache/'oof',frames,'train',workers)
            outlines.prepare(root,cache,cache/'oof',frames,'train',workers)
            run_validation(root,cache,out,groups,seeds,workers)
        else:
            extra_data.prepare(root,cache,cache/'gt',frames,'train',workers)
        if command in ('train','all'):
            model_dir=out/'weights'
            fit_weights(root,cache,groups,set(),model_dir,workers)
            proposal_dir=cache/'proposal_full'
            proposal_dir.mkdir()
            baseline.train(cache/'base',frames,proposal_dir,workers)
            shutil.copyfile(proposal_dir/'model.zip',model_dir/'proposals.zip')
    if command in ('predict','all'):
        predict(root,cache,out,out/'weights',workers)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('predict','train','validate','all'))
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,default=HERE/'output')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive')
    with tempfile.TemporaryDirectory(prefix='solar-v2-') as folder:
        run(args.command,args.root.resolve(),Path(folder),args.output.resolve(),args.workers)


if __name__=='__main__':
    main()
