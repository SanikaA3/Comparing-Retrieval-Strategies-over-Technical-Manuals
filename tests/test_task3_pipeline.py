"""Exercise generation -> evaluator -> summary with a test-only model stub."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import corpus
from run_baselines import select_questions,run_experiment,EXPERIMENTS
from evaluate_baselines import main as evaluate_main
from summarize_baselines import build_summary
from test_baseline_runner import FakeGenerator


class PipelineTests(unittest.TestCase):
    def test_prompt_refusal_is_recognized_by_existing_evaluator(self):
        from baseline_model import REFUSAL_TEXT,build_messages
        from evaluation.answer.abstention import detect_abstention
        self.assertTrue(detect_abstention(REFUSAL_TEXT)['is_abstention'])
        for mode,context in [('closed-book',None),('grounded','source text')]:
            messages=build_messages('A question?','A manual',context=context,mode=mode)
            self.assertIn(REFUSAL_TEXT,messages[0]['content'])
    def test_all_conditions_into_existing_evaluator_and_summary(self):
        root=Path(__file__).resolve().parents[1]
        old=Path.cwd()
        os.chdir(root)
        try:
            questions=select_questions(corpus.load_questions(),12)
            units=corpus.load_units(unit='page')
            names={m['doc_id']:m['name'] for m in json.loads(Path('manuals.json').read_text())}
            config=json.loads(Path('configs/baselines.json').read_text())
            config['max_context_tokens']=50000
            class FakeRetriever:
                def retrieve(self,query,*,regime,doc_id,top_k):
                    return [u for u in units if u.doc_id==doc_id][:top_k]
            with tempfile.TemporaryDirectory() as d:
                run=Path(d)
                (run/'run_manifest.json').write_text(json.dumps({'config':config,'model_lock':{},'smoke':True}))
                for name in EXPERIMENTS:
                    run_experiment(name,questions,FakeGenerator(),config,run,'test-hash',names,units,FakeRetriever())
                args=['evaluate_baselines.py','--run-dir',str(run),'--allow-incomplete']
                with patch('sys.argv',args):
                    evaluate_main()
                summary=build_summary(run,allow_incomplete=True)
                self.assertEqual(len(summary['rows']),7)
                for condition in EXPERIMENTS:
                    m=json.loads((run/'evaluation'/condition/'common/evaluation_manifest.json').read_text())
                    self.assertEqual(m['expected_predictions'],480)
                    self.assertEqual(m['submitted_predictions'],10)
                    self.assertFalse(m['official_report_ready'])
                # Stale judge reports must not be attached to a lexical-only rerun.
                stale=run/'evaluation/b0/common/judge_report.json'
                stale.write_text('{}')
                with patch('sys.argv',args):
                    evaluate_main()
                self.assertFalse(stale.exists())
        finally:
            os.chdir(old)


if __name__=='__main__':unittest.main()
