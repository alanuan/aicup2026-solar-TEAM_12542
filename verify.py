"""Verify every distributed file against the release SHA-256 listing, without network access."""
import argparse
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent


def verify():
    count = 0
    for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected, relative = line.split('  ', 1)
        path = ROOT/relative
        if not path.is_file():
            raise SystemExit(f'Missing file: {relative}')
        with path.open('rb') as stream:
            measured = hashlib.file_digest(stream,'sha256').hexdigest()
        if measured != expected:
            raise SystemExit(f'Checksum mismatch: {relative}')
        count += 1
    print(f'{count} files verified.')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    verify()
