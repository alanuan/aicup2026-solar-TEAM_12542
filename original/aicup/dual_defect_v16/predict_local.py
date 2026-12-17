"""Run the shipped ResNet18 appearance model on the competition test crops only."""
import argparse
import gzip
import json
from pathlib import Path
import tempfile
import zipfile

import cv2
import numpy as np
import torch

from encoder import ASSETS, HERE, Encoder, digest, stress_view
from evaluate_v16 import Table, evidence_source, export, supported
from visual_neighbors import image_votes


@torch.inference_mode()
def predict(output):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    reference = json.loads((HERE/'reference/resnet18_report.json').read_text())
    with gzip.open(ASSETS/'manifest.json.gz', 'rt') as stream:
        saved = json.load(stream)
    # Only test metadata, V13 test logits, and unlabelled test crops enter inference.
    data = dict(panels=saved['panels'], corr=saved['corr'],
                tables={k:v for k,v in saved['tables'].items() if k.endswith('_test')})
    del saved
    tables = [Table(data, mod+'_test') for mod in ('EO','IR')]
    ids = np.unique(np.concatenate([t.ids for t in tables]))
    model = Encoder('resnet18').eval()
    features = np.empty((len(ids),2,24,model.channels),np.float16)
    with zipfile.ZipFile(ASSETS/'crops.zip') as crops:
        for start in range(0,len(ids),24):
            batch = ids[start:start+24]
            images = []
            for i in batch:
                bgr = cv2.imdecode(np.frombuffer(crops.read(f'{i}.jpg'),np.uint8),cv2.IMREAD_COLOR)
                images.extend(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
                              for im in (bgr,stress_view(bgr,data['panels'][i]['mod'])))
            embeddings = model(torch.from_numpy(np.stack(images)))
            features[start:start+len(batch)] = embeddings.reshape(len(batch),2,24,-1).numpy()
    evidence = {}
    policies = {}
    with tempfile.TemporaryDirectory() as root:
        for t in tables:
            t.ids = np.searchsorted(ids,t.ids)
            details = reference['results'][t.mod]
            rule = details['deployed']
            src = evidence_source(rule)
            full = image_votes(t,features,Path(root),'cpu')
            if src in ('stable_neighbors','learned_neighbors'):
                thin = image_votes(t,features,Path(root),'cpu',buckets=4)
                stable = supported(full,thin)
                raw = stable if src == 'stable_neighbors' else full + details['full_gallery_gain']*stable
            elif src == 'neighbors':
                raw = full
            else:
                raise ValueError('This inference command expects the gallery branches in the released local model.')
            evidence[t.mod] = {src: raw}
            policies[t.mod] = rule
    output.parent.mkdir(parents=True,exist_ok=True)
    changed = export(data,evidence,policies,output)
    actual = digest(output)
    expected = reference['submissions'][reference['recommended']]['sha256']
    print(changed, flush=True)
    print('Reproduces the released predictions:',actual == expected,'SHA-256:', actual,flush=True)
    return actual


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'inference/submission_v16_resnet18.json')
    predict(parser.parse_args().out)
