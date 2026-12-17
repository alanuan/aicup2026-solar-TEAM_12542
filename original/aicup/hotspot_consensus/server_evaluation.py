"""Compare V9, V10 and V11 on identical detector proposals and held-out VLM outputs."""
import gzip
import json
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def links():
    with gzip.open(Path(__file__).resolve().parent/'assets/registered_ir.json.gz','rt') as handle:
        raw=json.load(handle)
    return [(a,b,np.float64(matrix),np.float32(pa),np.float32(pb)) for a,b,matrix,pa,pb in raw]


def evaluate(records, vlm, expert, truth):
    import review
    from consensus import predict
    data={};v9={}
    for f,r in records.items():
        polygons=r['polys'];t=np.array(r['smooth'])
        base=np.minimum(t,[vlm.get(f'{f}_{i}.jpg',0.) for i in range(len(t))])
        v9[f]=review.select(base,review.VLM_THRESHOLD)
        e=review.align(polygons,expert[f])
        data[f]=(polygons,t,e,review.revise(t,e,v9[f],base))
    matched=[row for row in links() if row[0] in data and row[1] in data]
    mask,refined=predict(data,matched,'train')
    polys={f:r[0] for f,r in data.items()}
    return {'v9':review.measure(polys,truth,v9),
            'v10':review.measure(polys,truth,{f:r[3] for f,r in data.items()}),
            'v11':review.measure(refined,truth,mask)}
