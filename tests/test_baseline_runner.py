"""Offline integration checks: no model-generated scores are claimed here."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import corpus
from run_baselines import (read_checkpoint,run_experiment,select_questions,
                           experiment_questions,export_predictions,validate_config)


class FakeGenerator:
    max_input_tokens=100000
    runtime_info={'test_backend':True}
    def __init__(self,fail_once=False):
        self.calls=0
        self.fail_once=fail_once
    def count_tokens(self,text):
        return len(text)
    def count_messages(self,messages):
        return sum(len(x['content']) for x in messages)
    def truncate_text(self,text,budget):
        return text[:budget]
    def generate(self,messages):
        self.calls+=1
        if self.fail_once:
            self.fail_once=False
            raise RuntimeError('test interruption')
        return {'text':'Test-only placeholder answer.','input_tokens':self.count_messages(messages),
                'output_tokens':4,'finish_reason':'stop','generation_latency_seconds':0}


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parents[1]
        cls.previous=Path.cwd()
        os.chdir(cls.root)
        cls.questions=corpus.load_questions()
        cls.units=corpus.load_units(unit='page')
        cls.names={x['doc_id']:x['name'] for x in json.loads(Path('manuals.json').read_text())}
        cls.config=json.loads(Path('configs/baselines.json').read_text())
    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.previous)
    def test_counts_and_shared_smoke_subset(self):
        primary=select_questions(self.questions)
        self.assertEqual(len(primary),595)
        self.assertEqual(len(experiment_questions(primary,'b2')),480)
        small=select_questions(self.questions,12)
        self.assertEqual(len(small),12)
        self.assertEqual(sum(not q['answerable'] for q in small),2)
        self.assertEqual(len(experiment_questions(small,'b2')),10)
        self.assertEqual(small,select_questions(self.questions,12))
    def test_config_validation(self):
        validate_config(self.config)
        with self.assertRaises(ValueError):
            validate_config(dict(self.config,max_context_tokens=8192))
    def test_successful_resume_skips_inference(self):
        from evaluation.answer.prediction_io import load_canonical_predictions
        subset=select_questions(self.questions,2)
        fake=FakeGenerator()
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            run_experiment('b0',subset,fake,self.config,dest,'hash',self.names,self.units)
            self.assertEqual(fake.calls,2)
            run_experiment('b0',subset,fake,self.config,dest,'hash',self.names,self.units)
            self.assertEqual(fake.calls,2)
            rows=load_canonical_predictions(dest/'predictions/b0.jsonl')
            self.assertEqual(len(rows),2)
            with self.assertRaises(ValueError):
                run_experiment('b0',subset,fake,self.config,dest,'wrong',self.names,self.units)
    def test_failed_prediction_retried_without_duplicate_export(self):
        subset=select_questions(self.questions,2)
        fake=FakeGenerator(fail_once=True)
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)
            with self.assertRaises(RuntimeError):
                run_experiment('b0',subset,fake,self.config,dest,'hash',self.names,self.units)
            run_experiment('b0',subset,fake,self.config,dest,'hash',self.names,self.units)
            rows=[json.loads(s) for s in (dest/'predictions/b0.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),2)
            self.assertTrue(all(r['generation_status']=='success' for r in rows))
            self.assertEqual(fake.calls,3)
    def test_interrupted_checkpoint_tail_recovery(self):
        prediction={'question_id':'q','method':'B0','retrieval_regime':'none',
                    'generated_answer':'a','generation_status':'success'}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'log.jsonl'
            valid=json.dumps({'run_hash':'h','prediction':prediction})+'\n'
            path.write_text(valid+'{"truncated')
            latest=read_checkpoint(path,'h',{'q'},'B0','none')
            self.assertEqual(latest['q'],prediction)
            self.assertEqual(path.read_text(),valid)
            self.assertTrue(path.with_suffix('.interrupted-tail').exists())
    def test_b1_b2_outputs_preserve_context_no_reference_leak(self):
        q=next(q for q in self.questions if q['scoring']=='full' and q['answerable'])
        unit=next(u for u in self.units if (u.doc_id,u.page_num)==(q['doc'],q['gold_page']))
        class FakeRetriever:
            def retrieve(self,*args,**kwargs):return [unit]
        config=dict(self.config,max_context_tokens=50000)
        with tempfile.TemporaryDirectory() as d:
            for name in ('b1_oracle','b1_open','b2'):
                run_experiment(name,[q],FakeGenerator(),config,Path(d),'h',self.names,self.units,FakeRetriever())
                row=json.loads((Path(d)/'predictions'/f'{name}.jsonl').read_text())
                self.assertEqual(row['generation_status'],'success')
                self.assertIn(unit.text,row['metadata']['context_text'])
                self.assertNotIn('gt_answer_snippet',row['metadata'])


if __name__=='__main__':unittest.main()
