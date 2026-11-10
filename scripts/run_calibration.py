"""Run the supplied 20-case judge calibration with the same pinned model."""
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
from evaluation.answer.cli import run_smoke_judge

if __name__=='__main__':
    config=json.loads((ROOT/'configs/baselines.json').read_text())
    lock=json.loads((ROOT/'configs/model_lock.json').read_text())
    result=run_smoke_judge(calibration_path=ROOT/'evaluation/answer/judge_calibration_cases.jsonl',
        output_dir=ROOT/'results/judge_calibration',model_id=lock['model_id'],
        revision=lock['revision'],tokenizer_revision=lock['tokenizer_revision'],
        device=config['device'],dtype=config['dtype'])
    print('Calibration saved under results/judge_calibration. Inspect disagreements before interpreting judge scores.')
