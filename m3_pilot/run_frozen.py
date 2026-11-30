"""Run the unchanged M3 pilot in an isolated copy of its frozen source tree."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
PACKAGE_SHA256 = 'd067adf8ef8a5238e16744710e55af49676aefb658b08dc850cb17c939e5376f'


def materialize(destination):
    destination = destination.resolve()
    archive_path = ROOT / 'reproduction/M3_Colab_T4_Package_20261129.zip'
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != PACKAGE_SHA256:
        raise ValueError('Frozen source archive changed')
    with zipfile.ZipFile(archive_path) as archive:
        entries = [(destination / info.filename, archive.read(info)) for info in archive.infolist() if not info.is_dir()]
    repo = destination / 'M3_T4_20261129'
    for name in ('m3_fast100.py', 'm3_t4_attention_resume.py'):
        entries.append((repo / name, (ROOT / 'source' / name).read_bytes()))
    for path, data in entries:
        if not path.resolve().is_relative_to(destination):
            raise ValueError('Unsafe archive path')
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f'Existing source changed: {path}. Choose another --runtime directory.')
    for path, data in entries:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
    return repo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, default=ROOT / '.frozen_runtime')
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--stage', choices=('check', 'prepare', 'prefixes', 'retrieve'))
    parser.add_argument('--work-dir', type=Path)
    args = parser.parse_args()
    if not args.extract_only and (not args.stage or not args.work_dir):
        parser.error('--stage and --work-dir are required unless --extract-only is used')
    if args.work_dir and args.work_dir.resolve().is_relative_to(ROOT / 'results'):
        parser.error('Preserve the published results. Copy them to a separate work directory first.')
    repo = materialize(args.runtime)
    print('Frozen source:', repo, flush=True)
    if args.extract_only:
        return
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    env['PYTHONUNBUFFERED'] = '1'
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    command = [sys.executable, '-u', str(repo / 'm3_t4_attention_resume.py'),
               '--work-dir', str(args.work_dir.resolve()), '--stage', args.stage]
    subprocess.run(command, cwd=repo, env=env, check=True)


if __name__ == '__main__':
    main()
