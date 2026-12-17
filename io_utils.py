"""Image pairing and competition keys, shared by prediction and release verification."""
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / 'original' / 'aicup'
V16 = PROJECT / 'dual_defect_v16'
V3 = PROJECT / 'model_v3'
sys.path[:0] = [str(V16), str(V3)]
MODS = ('EO', 'IR')
EXTENSIONS = {'.jpg', '.jpeg', '.png'}


@dataclass(frozen=True)
class Pair:
    scene: str
    eo: Path
    ir: Path

    def path(self, mod):
        return self.eo if mod == 'EO' else self.ir

    def key(self, mod):
        return f'test/{mod}/image/{self.path(mod).name}'


def directory(path, choices):
    matches = [p for p in path.iterdir() if p.is_dir() and p.name.casefold() in choices]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one of {sorted(choices)} under {path}. Found {matches}')
    return matches[0]


def images(path, names):
    folder = directory(path, names)
    inner = [p for p in folder.iterdir() if p.is_dir() and p.name.casefold() == 'image']
    folder = inner[0] if len(inner) == 1 else folder
    result = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and not p.name.startswith('.') and p.suffix.lower() in EXTENSIONS:
            if p.stem in result:
                raise ValueError(f'Duplicate image identifier: {p.stem} in {folder}')
            result[p.stem] = p
    return result


def read_pairs(root, mapping=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Missing image folder: {root}')
    if mapping:
        with open(mapping, newline='', encoding='utf-8-sig') as source:
            reader = csv.DictReader(source)
            if not {'scene','eo','ir'}.issubset(reader.fieldnames or []):
                raise ValueError('Pair CSV requires the columns scene,eo,ir')
            pairs = []
            for row in reader:
                paths = [(root / row[key]).resolve() for key in ('eo','ir')]
                if any(not p.is_relative_to(root) or not p.is_file() or p.suffix.lower() not in EXTENSIONS for p in paths):
                    raise ValueError(f'Invalid image path for scene {row["scene"]}')
                if paths[0] == paths[1]:
                    raise ValueError(f'Both modalities refer to the same file for {row["scene"]}')
                pairs.append(Pair(row['scene'].strip(), *paths))
    else:
        if (root/'test').is_dir():
            root = root/'test'
        eo, ir = images(root, {'eo','rgb'}), images(root, {'ir','thermal'})
        if eo.keys() != ir.keys():
            raise ValueError(f'Unpaired names. EO only: {sorted(eo.keys()-ir.keys())[:5]}, IR only: {sorted(ir.keys()-eo.keys())[:5]}. Use --pairs for different filenames.')
        pairs = [Pair(f, eo[f], ir[f]) for f in sorted(eo)]
    if not pairs or any(not p.scene for p in pairs):
        raise ValueError('No paired images found, or a scene ID is blank.')
    for values in ([p.scene for p in pairs], *([p.key(m) for p in pairs] for m in MODS)):
        dup = [v for v, n in Counter(values).items() if n > 1]
        if dup:
            raise ValueError(f'Duplicate scene or output key: {dup[:3]}')
    return pairs


def digest(file):
    with Path(file).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def released_inputs(pairs):
    reference = json.loads((ROOT/'weights/official_image_hashes.json').read_text())
    incoming = {p.key(m): p.path(m) for p in pairs for m in MODS}
    if any(p.eo.stem != p.ir.stem for p in pairs) or incoming.keys() != reference.keys():
        return False
    return all(digest(path) == reference[key] for key, path in incoming.items())


def checked_write(objects, pairs, output):
    import subprocess
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        dest, listing = Path(temp)/'submission.json', Path(temp)/'files.csv'
        dest.write_text(json.dumps(objects, ensure_ascii=False, allow_nan=False, separators=(',',':')), encoding='utf-8')
        with listing.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['filename'])
            writer.writerows([p.key(m)] for p in pairs for m in MODS)
        subprocess.run([sys.executable, str(V16/'assets/make_submission.py'), '--check', str(dest), '--test-images', str(listing)], check=True)
        dest.replace(output)
