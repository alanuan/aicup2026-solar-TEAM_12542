"""Use the archived Qwen prompts, image processor, and probability-of-Yes scoring with saved weights."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
V3=ROOT/'original/aicup/model_v3'


def score(args):
    base=args.base.resolve()
    if not (base/'model.safetensors.index.json').is_file():
        raise ValueError(f'Missing original Qwen2.5-VL-7B base at {base}')
    if not args.crops.is_dir() or not args.meta.is_file() or args.batch<1 or (args.limit is not None and args.limit<1):
        raise ValueError('Check --crops, --meta, --batch and --limit.')
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    sys.path.insert(0,str(V3/'vlm'))
    import run as old
    import vlm_lib as vlm
    fold=args.mode[-1] if args.mode.startswith('fold') else None
    split='train' if fold or args.mode=='zeroshot-train' else 'test'
    data=[x for x in vlm.read_meta(args.meta) if x['split']==split and (not fold or x['group'] in old.FOLDS[fold])]
    if args.limit: data=data[:args.limit]
    if not data: raise ValueError('No selected crops.')
    adapter=None if args.mode.startswith('zeroshot') else V3/'vlm_results/results'/('lora_'+args.mode)
    if adapter and not (adapter/'adapter_model.safetensors').is_file():
        raise ValueError(f'Missing trained adapter at {adapter}')
    model,proc=vlm.load_model(str(base),lora=str(adapter) if adapter else None)
    values=vlm.score(model,proc,data,str(args.crops),args.batch)
    if len(values)!=len(data): raise ValueError('Incomplete prediction batch.')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        result=Path(temp)/'scores.jsonl'
        old.save(str(result),data,values)
        result.replace(args.out)
    print(len(data),'crop probabilities written to',args.out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('full','foldA','foldB','zeroshot-test','zeroshot-train'),default='full')
    p.add_argument('--base',type=Path,default=ROOT/'weights/qwen2_5_vl_7b')
    p.add_argument('--crops',required=True,type=Path)
    p.add_argument('--meta',type=Path,default=V3/'vlm_pack/meta.jsonl')
    p.add_argument('--out',type=Path,default=Path('qwen_scores.jsonl'))
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--limit',type=int)
    try:
        score(p.parse_args())
    except (OSError,ValueError) as e:
        raise SystemExit(str(e)) from None
