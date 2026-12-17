"""Download the three Qwen2.5-VL LoRA weight files from this repository's Releases and put them in place.
Only needed to score the module crops with Qwen again; run_all.py reads the saved scores."""
from pathlib import Path
import hashlib
import urllib.request

ROOT = Path(__file__).resolve().parent
URL = 'https://github.com/alanuan/aicup2026-solar-TEAM_12542/releases/download/v1.0/qwen_lora_{}.safetensors'
FILES = {
    'full': 'dbcbdeb9e7003178f76c440c35b33746e25f896155f8e3121a16f338e52aae30',
    'foldA': 'e230c38bea15bc7c7fecab85fb408e4b12dfd44014876e40f9c1367855a945be',
    'foldB': '5531ca1708acaac0ac6b6cafa47886511131dad72196341983f9525fa703b9aa',
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    for name, expected in FILES.items():
        target = ROOT/'original/aicup/model_v3/vlm_results/results'/f'lora_{name}'/'adapter_model.safetensors'
        if target.is_file() and sha256(target) == expected:
            print('already there:', name, flush=True)
            continue
        print('downloading', name, flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + '.part')
        urllib.request.urlretrieve(URL.format(name), partial)
        if sha256(partial) != expected:
            raise SystemExit(f'Checksum mismatch, please run again: {name}')
        partial.replace(target)
        print('saved', target.relative_to(ROOT), flush=True)


if __name__ == '__main__':
    main()
