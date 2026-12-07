"""Evaluate baseline prediction files on primary595 and common480 populations."""
import argparse
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
# Conditions scored only on the 480 full-answerable questions, because they
# have no prediction for the 115 questions outside it: B2 is fed the gold
# page, and the retrieval conditions rank only questions that have one.
COMMON_ONLY={'b2'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=ROOT/'results/baselines')
    p.add_argument('--judge',action='store_true')
    p.add_argument('--allow-incomplete',action='store_true',help='Development reports only')
    args=p.parse_args()
    run_dir=args.run_dir.resolve()
    os.chdir(ROOT)
    from evaluation.answer.cli import run_evaluate
    from run_baselines import EXPERIMENTS
    run=json.loads((run_dir/'run_manifest.json').read_text())
    config,lock=run['config'],run['model_lock']
    if run.get('smoke') and not args.allow_incomplete:
        p.error('Smoke runs require --allow-incomplete; use the full run-dir for official reporting')
    backend=None
    if args.judge:
        from evaluation.answer.judge_backends import TransformersJudgeBackend
        import torch
        if config['device']=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable. Run judging on the allocated GPU compute node.')
        if config['device']=='cuda' and config['dtype']=='bfloat16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('GPU does not support bfloat16; use an appropriate GPU or a separate float16 experiment')
        backend=TransformersJudgeBackend(model_id=lock['model_id'],revision=lock['revision'],
            tokenizer_revision=lock['tokenizer_revision'],max_new_tokens=256,
            tokenizer_kwargs={'local_files_only':True},
            model_kwargs={'device_map':{'':config['device']},'torch_dtype':getattr(torch,config['dtype']),
                          'local_files_only':True,'attn_implementation':'sdpa'})
        backend.load()
    failed=0
    for name,(method,regime) in EXPERIMENTS.items():
        path=run_dir/'predictions'/f'{name}.jsonl'
        if not path.exists() or not path.stat().st_size:
            if args.allow_incomplete:
                print(f'SKIP missing predictions: {path}',flush=True)
                continue
            raise FileNotFoundError(f'Missing {path}; complete generation first')
        first=json.loads(path.open(encoding='utf-8').readline())
        if (first['method'],first['retrieval_regime'])!=(method,regime):
            raise ValueError(f'Wrong method/regime in {path}')
        populations=[('common','full-answerable')] if name in COMMON_ONLY else [('primary','primary'),('common','full-answerable')]
        for label,population in populations:
            kwargs={}
            if args.judge:
                kwargs=dict(model_id=lock['model_id'],revision=lock['revision'],
                    tokenizer_revision=lock['tokenizer_revision'],judge_backend=backend,
                    device=config['device'],dtype=config['dtype'],
                    checkpoint_path=run_dir/'judge_checkpoints'/f'{name}.jsonl')
            result=run_evaluate(predictions_path=path,output_dir=run_dir/'evaluation'/name/label,
                population=population,allow_incomplete=args.allow_incomplete,judge=args.judge,**kwargs)
            manifest=result['manifest']
            failed+=manifest['failed_generations']
            print(f'{name}/{label}: {manifest["submitted_predictions"]}/{manifest["expected_predictions"]} rows; '
                  f'{manifest["failed_generations"]} generation failures',flush=True)
            if args.judge and not manifest.get('judge_evaluation_complete',False):
                failed+=1
    if failed and not args.allow_incomplete:
        raise RuntimeError('Reports saved but failures remain. Inspect reports/checkpoints and rerun; do not present this as complete.')


if __name__=='__main__':
    main()
