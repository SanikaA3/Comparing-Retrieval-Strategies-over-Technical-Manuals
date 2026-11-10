"""Resolve a real immutable model revision once, cache it, and prepare NLTK."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'configs/baselines.json')
    p.add_argument('--lock', type=Path, default=ROOT/'configs/model_lock.json')
    p.add_argument('--revision', help='Optional exact 40-character model commit')
    p.add_argument('--tokenizer-only', action='store_true', help='For budget preflight; does not download model weights')
    args = p.parse_args()
    config = json.loads(args.config.read_text())
    from huggingface_hub import HfApi, snapshot_download
    if args.revision and not re.fullmatch(r'[0-9a-fA-F]{40}', args.revision):
        p.error('--revision must be an exact 40-character commit')
    if args.lock.exists():
        lock = json.loads(args.lock.read_text())
        if lock['model_id'] != config['model_id']:
            p.error('Model differs from existing lock. Use a new --lock and run directory.')
        if args.revision and args.revision != lock['revision']:
            p.error('Revision differs from existing lock. Use a new --lock and run directory.')
        print('Reusing pinned model revision:', lock['revision'], flush=True)
    else:
        info = HfApi().model_info(config['model_id'], revision=args.revision or 'main')
        if not re.fullmatch(r'[0-9a-fA-F]{40}', info.sha or ''):
            raise RuntimeError('Hub did not return an immutable commit')
        lock = {'model_id': config['model_id'], 'revision': info.sha,
                'tokenizer_revision': info.sha}
        args.lock.parent.mkdir(parents=True, exist_ok=True)
        args.lock.write_text(json.dumps(lock, indent=2)+'\n')
        print('Pinned model revision:', info.sha, flush=True)
    patterns = ['*.json', '*.txt', '*.model', '*.jinja', 'merges.txt', 'vocab.json']
    if not args.tokenizer_only:
        patterns += ['*.safetensors']
    path = snapshot_download(repo_id=lock['model_id'], revision=lock['revision'],
                             allow_patterns=patterns, max_workers=2)
    print('Cached model assets:', path, flush=True)
    import nltk
    for name in ('punkt', 'punkt_tab'):
        if not nltk.download(name, quiet=True):
            raise RuntimeError(f'Could not download NLTK {name}; check network/cache location')
    print('Preparation complete. Tokenizer only:' if args.tokenizer_only else 'Preparation complete.', args.tokenizer_only if args.tokenizer_only else '')


if __name__ == '__main__':
    main()
