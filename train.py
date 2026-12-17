"""Training entry points for the released geometry model, V16 heads, and backbone comparison."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from io_utils import ROOT, PROJECT, V16


def panels(args):
    import common
    import cv2
    import seg
    import torch
    train = args.data/'train' if (args.data/'train').is_dir() else args.data
    common.TRAIN = str(train.resolve())
    common.GROUPS_CSV = str(args.groups.resolve())
    frames = common.train_frames()
    if not frames:
        raise ValueError(f'No training EO/image/*.jpg in {train}')
    groups = common.groups()
    for frame in frames:
        if frame not in groups:
            raise ValueError(f'Missing flight group for {frame}')
        for mod in ('EO','IR'):
            for kind, suffix in [('image','.jpg'),('label','.json')]:
                path = train/mod/kind/(frame+suffix)
                if not path.is_file():
                    raise FileNotFoundError(path)
    if args.iters < 2 or args.batch < 1:
        raise ValueError('Choose at least two updates and a positive batch.')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.hub.set_dir(str(ROOT/'weights/torchvision'))
    seg.DEVICE = torch.device(args.device)
    dest = args.out.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        checkpoint = Path(temp)/'seg_full.pt'
        seg.train(set(), str(checkpoint), args.iters, args.batch)
        checkpoint.replace(dest)
    print('Geometry checkpoint:', dest)


def heads(args):
    from calibrate_heads import calibrate_variant
    from encoder import manifest, write_json
    variant = args.model.replace('-', '_')
    args.work.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(V16/'run_v16.py'), '--work', str(args.work.resolve()),
           '--device',args.device,'--batch',str(args.batch)]
    if variant == 'resnet18':
        cmd.extend(['--encoder','resnet18'])
    else:
        cmd.extend(['--encoder','dinov2','--model-path',str(ROOT/'weights'/variant)])
    subprocess.run(cmd, check=True)
    rules = calibrate_variant(manifest(), args.work/'panel_scores.npz')
    write_json(args.work/'head_thresholds.json', {variant:rules})
    print('Trained heads and new-image thresholds:', args.work.resolve())


def compare(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('The original two-DINO training comparison requires CUDA. Use reproduce.py for the completed run.')
    subprocess.run([sys.executable,str(V16/'compare_gpu.py'),'--work',str(args.work.resolve()),'--batch',str(args.batch),
                    '--base-model',str(ROOT/'weights/dinov2_base'),'--large-model',str(ROOT/'weights/dinov2_large')], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest='stage', required=True)
    g = stages.add_parser('panels', help='Train the ResNet34-UNet on original Labelme image and label pairs.')
    g.add_argument('--data',required=True,type=Path)
    g.add_argument('--groups',type=Path,default=PROJECT/'SolarDefectDataset_supplement/train_groups.csv')
    g.add_argument('--device',choices=('cpu','cuda','mps'),default='cpu')
    g.add_argument('--iters',type=int,default=3000)
    g.add_argument('--batch',type=int,default=12)
    g.add_argument('--out',type=Path,default=Path('runs/seg_full.pt'))
    h = stages.add_parser('heads',help='Fit EO and IR heads with archived flight splits and validation proposals.')
    h.add_argument('--model',choices=('resnet18','dinov2-base','dinov2-large'),required=True)
    h.add_argument('--work',required=True,type=Path)
    h.add_argument('--device',choices=('cpu','cuda','mps'),default='cpu')
    h.add_argument('--batch',type=int,default=24)
    c = stages.add_parser('compare',help='Repeat both original DINO trainings and choose against the ResNet18 reference.')
    c.add_argument('--work',type=Path,default=Path('runs/compare'))
    c.add_argument('--batch',type=int,default=32)
    cfg = p.parse_args()
    {'panels':panels,'heads':heads,'compare':compare}[cfg.stage](cfg)
