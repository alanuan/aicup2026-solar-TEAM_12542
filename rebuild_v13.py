"""Rerun the historical V13 export from saved V12 proposals/scores and the supplied EO pixels."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

from io_utils import ROOT, PROJECT, digest


def rebuild(lookup_file, output):
    # Historical modules have overlapping import names, so this stage runs in its own process.
    sys.path.insert(0, str(PROJECT/'dual_defect_v13'))
    import export as v13
    lookup = json.loads(Path(lookup_file).read_text())
    previous_path = v13.common.image_path

    def image_path(split, mod, frame):
        if split == 'test':
            return lookup[frame][mod]
        return previous_path(split, mod, frame)

    v13.common.image_path = image_path
    with tempfile.TemporaryDirectory() as folder:
        workspace = Path(folder)
        project = workspace/'aicup'
        project.mkdir()
        for name in ('dual_defect_v12', 'author-kit_1012'):
            (project/name).symlink_to(PROJECT/name, target_is_directory=True)
        (workspace/'submission_v12_dual_defect.json').symlink_to(ROOT/'original/submission_v12_dual_defect.json')
        area = project/'dual_defect_v13'
        shutil.copytree(PROJECT/'dual_defect_v13', area)
        v13.ROOT = project
        v13.HERE = area
        v13.main()
        result = workspace/'submission_v13_dual_defect.json'
        if digest(result) != digest(ROOT/'original/submission_v13_dual_defect.json'):
            raise RuntimeError('V13 reconstruction differs from the original release')
        shutil.copyfile(result, output)
        print('V13 reproduced:', digest(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lookup', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    rebuild(args.lookup, args.output)
