import argparse
import errno
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath


DEFAULT_DATASET = Path(__file__).resolve().parents[1] / 'dataset'
DATA_SUBDIR = Path('findingMIS-main') / 'data'
ARCHIVE_NAME = 'raw_inputs.zip'
ARCHIVE_SHA256 = '2b99b65b19774ce1d1ca0691e37f9d10d316b7af8357ebb7d02c8d0886149eed'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def input_manifest():
    return json.loads((DEFAULT_DATASET / 'provenance.json').read_text(encoding='utf-8'))


def input_records():
    records = {}
    for item in input_manifest()['files']:
        name = item['path']
        path = PurePosixPath(name)
        if not path.parts or path.is_absolute() or '..' in path.parts or name != str(path) or '\\' in name:
            raise ValueError(f'Invalid dataset member: {name}')
        if name in records:
            raise ValueError(f'Duplicate dataset member: {name}')
        records[name] = item
    return records


def verify_data(data_root):
    root = Path(data_root).resolve()
    hashes = {}
    for name, item in input_records().items():
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(p)
        if p.stat().st_size != item['size_bytes'] or (actual := sha256(p)) != item['sha256']:
            raise ValueError(f'Dataset checksum mismatch: {name}')
        hashes[name] = actual
    return hashes


def prepare(dataset_root=DEFAULT_DATASET):
    root = Path(dataset_root).expanduser().resolve()
    target = root / DATA_SUBDIR
    if target.exists():
        verify_data(target)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / 'data'
        archive = root / ARCHIVE_NAME
        if archive.exists():
            if sha256(archive) != ARCHIVE_SHA256:
                raise ValueError(f'Dataset archive checksum mismatch: {archive}')
            names = input_records()
            with zipfile.ZipFile(archive) as source:
                members = source.namelist()
                if len(members) != len(names) or set(members) != set(names):
                    raise ValueError(f'Unexpected files in {archive}')
                for name in names:
                    dest = staged / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(name) as src, dest.open('wb') as out:
                        shutil.copyfileobj(src, out)
        else:
            bundled = DEFAULT_DATASET / DATA_SUBDIR
            for name in input_records():
                dest = staged / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(bundled / name, dest)
        verify_data(staged)
        try:
            staged.rename(target)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify_data(target)
    return target


def main():
    parser = argparse.ArgumentParser(description='Prepare and verify the OSIF input datasets')
    parser.add_argument('--dataset_root', default=DEFAULT_DATASET)
    print(prepare(parser.parse_args().dataset_root))


if __name__ == '__main__':
    main()
