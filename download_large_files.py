"""Download the two official DINOv2 weight files (too large for a Git repository) from Hugging Face and put them in place."""
from pathlib import Path
import hashlib
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE = 'https://huggingface.co/facebook/'
FILES = {   # fixed revisions, checked against SHA256SUMS.txt
    'weights/dinov2_base/model.safetensors': 'dinov2-base/resolve/f9e44c814b77203eaa57a6bdbbd535f21ede1415/model.safetensors',
    'weights/dinov2_large/model.safetensors': 'dinov2-large/resolve/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c/model.safetensors',
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    expected = dict(reversed(line.split('  ', 1)) for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines())
    for relative, url in FILES.items():
        target = ROOT/relative
        if target.is_file() and sha256(target) == expected[relative]:
            print('already there:', relative, flush=True)
            continue
        print('downloading', relative, flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + '.part')
        urllib.request.urlretrieve(BASE + url, partial)
        if sha256(partial) != expected[relative]:
            raise SystemExit(f'Checksum mismatch, please run again: {relative}')
        partial.replace(target)
        print('saved', relative, flush=True)


if __name__ == '__main__':
    main()
