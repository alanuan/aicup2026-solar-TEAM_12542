#!/bin/sh
# model_v3 reproduction. Usage:
#   ./run.sh setup      create .venv and install packages
#   ./run.sh train      train segmentation + features + defect CNNs (about 3 h on Apple M5)
#   ./run.sh predict    test-set inference -> output/submission_v3.json (needs trained weights)
#   ./run.sh decide     re-run only the cheap last stage on the cached test modules
#   ./run.sh validate   end-to-end local score on held-out groups G02,G05,G06,G07,G11,G12
set -eu
cd "$(dirname "$0")"
PY=.venv/bin/python
HOLD=G02,G05,G06,G07,G11,G12

case "${1:-}" in
setup)
    python3 -m venv .venv
    $PY -m pip install --upgrade pip
    $PY -m pip install numpy pillow scipy shapely scikit-learn opencv-python-headless torch torchvision bert-score transformers
    ;;
train)
    $PY seg.py train --holdout $HOLD --iters 3000 --out output/seg_foldA.pt
    $PY seg.py train --iters 3000 --out output/seg_full.pt
    $PY build_features.py
    $PY text_scores.py
    for M in EO IR; do
        $PY defect_cnn.py build --mod $M
        $PY defect_cnn.py oof --mod $M --iters 1500
        $PY defect_cnn.py train --mod $M --iters 2000 --exclude $HOLD --out output/defect_${M}_exA.pt
        $PY defect_cnn.py train --mod $M --iters 2000
    done
    $PY -c "
import numpy as np, classifier
F=[('G01','G05','G09'),('G02','G06','G10'),('G03','G07','G11'),('G04','G08','G12')]
d=classifier.load()
for m in ['EO','IR']:
    X,y,g=d[m+'_X'],d[m+'_y'],d[m+'_g']; o=np.zeros(len(y))
    for f in F:
        t=np.isin(g,f); o[t]=classifier.fit(X[~t],y[~t],g[~t],'gbm').predict_proba(X[t])[:,1]
    np.save('output/oof4_gbm_%s.npy'%m,o)"
    ;;
predict)
    $PY extract.py --seg output/seg_full.pt --split test --out output/cache_test.pkl
    $PY score_defects.py --cache output/cache_test.pkl --split test --eo output/defect_EO.pt --ir output/defect_IR.pt
    $PY scene_match.py --split test --out output/scene_match_test.json
    $PY decide.py --cache output/cache_test.pkl --out output/submission_v3.json --raw output/predictions_raw_test.json --site output/scene_match_test.json
    ;;
decide)
    $PY decide.py --cache output/cache_test.pkl --out output/submission_v3.json --raw output/predictions_raw_test.json --site output/scene_match_test.json "$@"
    ;;
validate)
    $PY extract.py --seg output/seg_foldA.pt --split train --groups $HOLD --out output/cache_foldA.pkl
    $PY score_defects.py --cache output/cache_foldA.pkl --split train --eo output/defect_EO_exA.pt --ir output/defect_IR_exA.pt
    $PY scene_match.py --split train --groups $HOLD --exclude $HOLD --out output/scene_match_foldA.json
    $PY decide.py --cache output/cache_foldA.pkl --validate --exclude $HOLD --site output/scene_match_foldA.json
    ;;
*)
    echo "usage: $0 setup|train|predict|decide|validate" >&2; exit 1 ;;
esac
