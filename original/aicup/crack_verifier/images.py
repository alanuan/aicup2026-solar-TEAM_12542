"""Create panel-interior features from RGB alone. Pretrained convolutions are frozen."""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import resnet18

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'crack_precision'))
from precision import mv
import anomaly

WIDTH, HEIGHT = 144, 224


def rectify(image, points):
    q = anomaly.quad_of(points)
    if np.linalg.norm(q[1]-q[0]) > np.linalg.norm(q[3]-q[0]):
        q = np.roll(q,-1,axis=0)
    dest = np.float32([[0,0],[WIDTH-1,0],[WIDTH-1,HEIGHT-1],[0,HEIGHT-1]])
    mat = cv2.getPerspectiveTransform(q,dest)
    crop = cv2.warpPerspective(image,mat,(WIDTH,HEIGHT),borderMode=cv2.BORDER_REPLICATE)
    # Ignore panel margins and anonymisation boundaries.
    return cv2.resize(crop[9:-9,7:-7],(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR)


def make_crops(args):
    split, frame, annotated = args
    fid = frame['frame']
    if annotated:
        pos,neg = [],[]
        for k,s in enumerate(mv.common.load_shapes('EO',fid)):
            q = anomaly.quad_of(s['points'])
            if min(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[3]-q[0])) < 70:
                continue
            item=(k,s['points'],int(s['label']=='crack'))
            (pos if item[-1] else neg).append(item)
        rng = np.random.default_rng(int(fid.split('_')[-1]))
        if len(neg)>5:
            neg = [neg[i] for i in rng.choice(len(neg),5,replace=False)]
        items=pos+neg
    else:
        items=[(r['k'],r['poly'],-1) for r in frame['rows']]
    if not items:
        return []
    path = mv.common.image_path(split,'EO',fid)
    image=cv2.imread(path,cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    return [((fid,k,frame.get('group',''),y),rectify(image,points)) for k,points,y in items]


class Features:
    def __init__(self, device):
        self.device=device
        weight=Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
        net=resnet18(weights=None)
        net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
        self.layers=torch.nn.Sequential(net.conv1,net.bn1,net.relu,net.maxpool,
                                        net.layer1,net.layer2,net.layer3).eval().to(device)
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]

    @torch.inference_mode()
    def extract(self, crops):
        x=torch.from_numpy(np.stack(crops)).permute(0,3,1,2).to(self.device).float()/255.
        # Remove per-crop lighting and colour casts before extracting local textures.
        flat=x.flatten(2)
        lo=torch.quantile(flat,.02,dim=2)[:,:,None,None]
        hi=torch.quantile(flat,.98,dim=2)[:,:,None,None]
        x=(((x-lo)/(hi-lo).clamp_min(.15)).clamp(0,1)-self.mean)/self.std
        vectors=[]
        for i,layer in enumerate(self.layers):
            x=layer(x)
            if i in (5,6):
                core=x[:,:,1:-1,1:-1].flatten(2)
                avg=core.mean(2)
                local_max=core.topk(max(2,core.shape[-1]//20),dim=2).values.mean(2)
                vectors.extend([avg,local_max-avg])
        return torch.cat(vectors,dim=1).cpu().numpy()


def build(dataset,device):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    annotated=dataset=='labels'
    split='test' if dataset=='test' else 'train'
    frames=mv.load_frames(split)
    net=Features(torch.device(device))
    info,features,crops=[],[],[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        # Bounded batches also limit memory when decoding high-resolution photographs.
        for start in range(0,len(frames),32):
            batch=frames[start:start+32]
            for items in pool.map(make_crops,[(split,f,annotated) for f in batch]):
                for key,crop in items:
                    info.append(key); crops.append(crop)
                    if len(crops)==48:
                        features.append(net.extract(crops)); crops=[]
    if crops:
        features.append(net.extract(crops))
    frame,k,group,y=zip(*info)
    dst=HERE/(dataset+'_features.npz')
    tmp=dst.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,frame=frame,k=k,group=group,y=y,X=np.concatenate(features).astype('float32'))
    os.replace(tmp,dst)
    print(dataset,len(info),'panels',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',nargs='+',choices=('labels','train','test'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    for dataset in args.dataset:
        build(dataset,args.device)
