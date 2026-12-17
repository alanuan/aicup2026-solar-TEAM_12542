import numpy as np
from common import data,vision

REASONS={
    'IR': ('熱影像顯示局部異常高溫，推測與電池片隱裂、接觸不良或局部電阻升高有關。',
           '局部電池串呈條帶狀高溫，推測旁路二極體導通，或部分電池串失效而發熱。',
           '模組板可能已破裂，導電路徑受損使局部電阻上升，形成熱斑。',
           '熱點集中於單一電池片，疑似電池片裂紋損及導電路徑，使局部電阻增加而發熱。'),
    'EO': ('模組面板表面出現局部實體破損，該處可見缺口或碎裂。',
           '模組表面可見裂紋，推測曾受外力撞擊而造成面板破裂。',
           '模組板出現裂損，破壞內部導電結構，影響電流正常傳導。')}


def pair_indices(eo,ir):
    if not eo or not ir:return []
    cs=[np.array([p.mean(0) for p in polys]) for polys in (eo,ir)]
    ars=[vision.areas(polys) for polys in (eo,ir)]
    a,b=cs;wa,wb=np.array([1920,1080]),np.array([640,512])
    typical=[np.percentile(ar,65) for ar in ars]
    factor=np.clip(np.sqrt(typical[1]/max(1,typical[0])),.39,.50)
    x=(a-wa*.5)*factor+wb*.5
    shifts=(b[None,:,:]-x[:,None,:]).reshape(-1,2)
    # Estimate registration from independent detections. Dense arrays are periodic;
    # limit the displacement search and require mutual nearest neighbours.
    shifts=shifts[(abs(shifts[:,0])<wb[0]*.15)&(abs(shifts[:,1])<wb[1]*.15)]
    if len(shifts):
        step=max(2.,np.sqrt(typical[1])*.11)
        bins=np.round(shifts/step).astype(int)
        keys,cnt=np.unique(bins,axis=0,return_counts=True)
        prior=np.exp(-.5*np.sum((keys*step/(wb*.075))**2,axis=1))
        candidates=keys[np.argsort(-(cnt+1)*(.35+.65*prior),kind='stable')[:10]]*step
    else:candidates=np.zeros((1,2))
    best=-1.;ab=None
    for t in candidates:
        d2=np.sum((x[:,None,:]+t-b[None,:,:])**2,axis=2)
        row=d2.argmin(1);back=d2.argmin(0);ids=np.flatnonzero(back[row]==np.arange(len(row)))
        distance=np.sqrt(d2[ids,row[ids]]/max(1,typical[1]))
        score=np.exp(-.5*(distance/.15)**2).sum()/(1+.16*np.sum((t/(wb*.075))**2))
        if score>best:
            best=score;ab=(ids,row[ids],distance)
    ia,ib,dist=ab
    return [(int(i),int(j),float(np.exp(-.5*(d/.16)**2))) for i,j,d in zip(ia,ib,dist) if d<.32]

