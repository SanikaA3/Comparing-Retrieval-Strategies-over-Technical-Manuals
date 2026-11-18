"""Generate B0, both B1 regimes, and B2 with auditable resumable checkpoints."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    'b0': ('B0', 'none'),
    'b1_oracle': ('B1', 'oracle-document'),
    'b1_open': ('B1', 'open-corpus'),
    'b2': ('B2', 'oracle-context'),
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    temp.replace(path)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_fingerprint():
    paths = [ROOT/'data/TechManualQA_700.jsonl', ROOT/'manuals.json', ROOT/'corpus.py',
             ROOT/'baseline_model.py', ROOT/'run_baselines.py', ROOT/'retrievers/bm25.py']
    paths += sorted((ROOT/'data/processed').glob('*/*_pages.jsonl'))
    return digest({str(p.relative_to(ROOT)): file_digest(p) for p in paths})


def runtime_versions():
    versions={}
    for package in ('torch','transformers','tokenizers','accelerate','huggingface-hub','numpy','nltk','rank-bm25'):
        try:
            versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package]=None
    versions['python']=sys.version.split()[0]
    return versions


def validate_config(config):
    required = {'model_id','device','dtype','seed','max_input_tokens','max_context_tokens',
                'max_new_tokens','top_k','unit'}
    if set(config) != required:
        raise ValueError(f'Config fields must be exactly {sorted(required)}')
    if not isinstance(config['model_id'],str) or not config['model_id'].strip():
        raise ValueError('model_id must be a nonempty string')
    if config['device'] not in ('cuda','cpu') or config['dtype'] not in ('bfloat16','float16','float32'):
        raise ValueError('Invalid device or dtype')
    for key in ('max_input_tokens','max_context_tokens','max_new_tokens','top_k'):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if type(config['seed']) is not int or config['unit'] != 'page':
        raise ValueError('This baseline protocol requires an integer seed and unit=page')
    if config['max_context_tokens'] >= config['max_input_tokens']:
        raise ValueError('Reserve prompt space: max_context_tokens must be < max_input_tokens')


def select_questions(questions, limit=None, seed=42):
    eligible = [q for q in questions if q['scoring'] in ('full','answers_only')]
    if limit is None:
        return eligible
    if limit < 2:
        raise ValueError('--limit must be >=2, to include answerable and unanswerable questions')
    if limit >= len(eligible):
        return eligible
    # The same answerable smoke questions are used by all four conditions.
    rng = random.Random(seed)
    yes = [q for q in eligible if q['scoring']=='full' and q['answerable']]
    no = [q for q in eligible if not q['answerable']]
    n_no = min(len(no), max(1, limit//6))
    chosen = rng.sample(yes,min(limit-n_no,len(yes))) + rng.sample(no,n_no)
    ids = {q['question_id'] for q in chosen}
    if len(chosen) < limit:
        remaining = [q for q in eligible if q['question_id'] not in ids]
        chosen += rng.sample(remaining,limit-len(chosen))
    ids = {q['question_id'] for q in chosen}
    return [q for q in eligible if q['question_id'] in ids]


def experiment_questions(questions, name):
    return ([q for q in questions if q['scoring']=='full' and q['answerable']]
            if name=='b2' else list(questions))


@contextmanager
def directory_lock(directory):
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.run.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another job is writing this run directory. Use another directory or wait.') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def read_checkpoint(path, run_hash, expected_ids, method, regime):
    """Recover an interrupted final append, but reject corruption in earlier rows."""
    if not path.exists():
        return {}
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    latest, offset = {}, 0
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if i==len(lines)-1 and not line.endswith(b'\n'):
                # Preserve the damaged suffix for inspection before truncation.
                with path.with_suffix('.interrupted-tail').open('ab') as backup:
                    backup.write(line+b'\n')
                with path.open('r+b') as handle:
                    handle.truncate(offset)
                print(f'Recovered interrupted checkpoint tail: {path}', flush=True)
                break
            raise ValueError(f'Invalid checkpoint row {i+1}: {path}')
        row = record.get('prediction',{})
        qid = row.get('question_id')
        if record.get('run_hash')!=run_hash or qid not in expected_ids:
            raise ValueError('Checkpoint does not match model/data/config/question subset')
        if row.get('method')!=method or row.get('retrieval_regime')!=regime:
            raise ValueError('Checkpoint experiment identity mismatch')
        if row.get('generation_status') not in ('success','failed') or not isinstance(row.get('generated_answer'),str):
            raise ValueError('Invalid prediction in checkpoint')
        latest[qid] = row
        offset += len(line)
    if data and lines and not lines[-1].endswith(b'\n') and offset==len(data):
        with path.open('ab') as handle:
            handle.write(b'\n')
    return latest


def export_predictions(path, questions, latest):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    with temp.open('w',encoding='utf-8') as handle:
        for q in questions:
            if q['question_id'] in latest:
                handle.write(json.dumps(latest[q['question_id']],ensure_ascii=False)+'\n')
    temp.replace(path)


def run_experiment(name, questions, generator, config, run_dir, run_hash,
                   manual_names, units, retriever=None):
    from baseline_model import build_messages, pack_context
    method, regime = EXPERIMENTS[name]
    selected = experiment_questions(questions,name)
    checkpoint = run_dir/'checkpoints'/f'{name}.jsonl'
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    output = run_dir/'predictions'/f'{name}.jsonl'
    page_units = {(u.doc_id,u.page_num):u for u in units}
    latest = read_checkpoint(checkpoint,run_hash,{q['question_id'] for q in selected},method,regime)
    # All B2 evidence must fit before any result is called oracle context.
    if name=='b2':
        for q in selected:
            pack_context(generator,q['question_text'],manual_names[q['doc']],
                         [page_units[(q['doc'],q['gold_page'])]],
                         max_context_tokens=config['max_context_tokens'],top_k=1,require_full=True)
    try:
        for number,q in enumerate(selected,1):
            qid = q['question_id']
            if latest.get(qid,{}).get('generation_status')=='success':
                continue
            metadata = {'run_hash':run_hash,'target_doc_id':q['doc'],
                        'unit':config['unit'],'prompt_mode':'closed-book' if name=='b0' else 'grounded'}
            error = None
            try:
                start = time.perf_counter()
                if name=='b0':
                    messages = build_messages(q['question_text'],manual_names[q['doc']],mode='closed-book')
                    metadata.update({'context_text':'','context_tokens':0,'context_truncated':False,'selected_units':[]})
                else:
                    ranked = ([page_units[(q['doc'],q['gold_page'])]] if name=='b2'
                              else retriever.retrieve(q['question_text'],regime=regime,
                                                      doc_id=q['doc'],top_k=config['top_k']))
                    metadata['retrieval_latency_seconds'] = time.perf_counter()-start
                    metadata['retrieved_units'] = [{'unit_id':u.unit_id,'doc_id':u.doc_id,
                                                   'page_num':u.page_num,'rank':i+1}
                                                  for i,u in enumerate(ranked)]
                    messages,context_meta = pack_context(generator,q['question_text'],manual_names[q['doc']],ranked,
                            max_context_tokens=config['max_context_tokens'],top_k=len(ranked),require_full=name=='b2')
                    metadata.update(context_meta)
                metadata['prompt_sha256'] = digest(messages)
                result = generator.generate(messages)
                metadata.update({k:v for k,v in result.items() if k!='text'})
                row = {'question_id':qid,'method':method,'retrieval_regime':regime,
                       'generated_answer':result['text'],'generation_status':'success','metadata':metadata}
            except Exception as exc:
                metadata.update({'error_class':type(exc).__name__,'error_message':str(exc)})
                row = {'question_id':qid,'method':method,'retrieval_regime':regime,
                       'generated_answer':'','generation_status':'failed','metadata':metadata}
                error = exc
            with checkpoint.open('a',encoding='utf-8') as handle:
                handle.write(json.dumps({'run_hash':run_hash,'prediction':row},ensure_ascii=False)+'\n')
                handle.flush()
                os.fsync(handle.fileno())
            latest[qid] = row
            print(f'{name} {number}/{len(selected)} {qid}: {row["generation_status"]}',flush=True)
            if number%10==0 or error:
                export_predictions(output,selected,latest)
            if error:
                raise RuntimeError(f'{name}/{qid} failed; saved for retry. Fix the cause and rerun the same command: {error}') from error
    finally:
        export_predictions(output,selected,latest)
        manifest = {'experiment':name,'method':method,'retrieval_regime':regime,'run_hash':run_hash,
                    'expected':len(selected),'successful':sum(r['generation_status']=='success' for r in latest.values()),
                    'failed':sum(r['generation_status']=='failed' for r in latest.values()),
                    'missing':len(selected)-len(latest),'question_ids':[q['question_id'] for q in selected],
                    'runtime':generator.runtime_info}
        manifest['complete'] = manifest['successful']==manifest['expected']
        atomic_json(run_dir/'generation'/f'{name}.json',manifest)
    return manifest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/baselines.json')
    parser.add_argument('--lock',type=Path,default=ROOT/'configs/model_lock.json')
    parser.add_argument('--run-dir',type=Path,default=ROOT/'results/baselines')
    parser.add_argument('--method',choices=['all',*EXPERIMENTS],default='all')
    parser.add_argument('--limit',type=int,help='Smoke subset only; use a separate run-dir from full experiments')
    parser.add_argument('--plan',action='store_true',help='Show data counts without loading/downloading a model')
    parser.add_argument('--preflight',action='store_true',help='Check ALL B2 gold-page token budgets; load tokenizer only')
    args=parser.parse_args(argv)
    # Existing corpus API uses project-relative paths.
    args.config,args.lock,args.run_dir=(p.resolve() for p in (args.config,args.lock,args.run_dir))
    os.chdir(ROOT)
    import corpus
    config=json.loads(args.config.read_text())
    validate_config(config)
    all_questions=corpus.load_questions()
    questions=select_questions(all_questions,args.limit,config['seed'])
    names=list(EXPERIMENTS) if args.method=='all' else [args.method]
    print(json.dumps({'questions_per_condition':{name:len(experiment_questions(questions,name)) for name in names},
                      'scoring':'common comparisons use full-answerable480; primary answers use595',
                      'smoke':args.limit is not None},indent=2),flush=True)
    if args.plan:
        return 0
    if not args.lock.exists():
        raise ValueError('Missing model lock. Run python prepare_baselines.py first.')
    lock=json.loads(args.lock.read_text())
    import re
    if lock.get('model_id')!=config['model_id'] or not re.fullmatch('[0-9a-fA-F]{40}',lock.get('revision','')):
        raise ValueError('Invalid model lock or model mismatch')
    from baseline_model import QwenGenerator,pack_context
    generator=QwenGenerator(model_id=config['model_id'],revision=lock['revision'],
        device=config['device'],dtype=config['dtype'],max_input_tokens=config['max_input_tokens'],
        max_new_tokens=config['max_new_tokens'],seed=config['seed'],local_files_only=True)
    units=corpus.load_units(unit='page')
    manual_names={m['doc_id']:m['name'] for m in json.loads((ROOT/'manuals.json').read_text())}
    if args.preflight or 'b2' in names:
        lookup={(u.doc_id,u.page_num):u for u in units}
        lengths=[]
        for q in experiment_questions(all_questions,'b2'):
            _,meta=pack_context(generator,q['question_text'],manual_names[q['doc']],
                        [lookup[q['doc'],q['gold_page']]],max_context_tokens=config['max_context_tokens'],
                        top_k=1,require_full=True)
            lengths.append(meta['input_tokens'])
        print(f'PASS: {len(lengths)} complete gold pages fit. Largest oracle prompt: {max(lengths)} tokens.',flush=True)
        if args.preflight:
            return 0
    retriever=None
    if any(name.startswith('b1') for name in names):
        from retrievers.bm25 import BM25Retriever
        retriever=BM25Retriever(units)
    fingerprint={'config':config,'model_lock':lock,'project_sha256':project_fingerprint(),
                 'runtime_versions':runtime_versions(),
                 'question_ids':[q['question_id'] for q in questions],
                 'protocol':'task3-baselines-v1','smoke':args.limit is not None}
    run_hash=digest(fingerprint)
    with directory_lock(args.run_dir):
        manifest_path=args.run_dir/'run_manifest.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text()).get('run_hash')!=run_hash:
            raise ValueError('Run directory belongs to different code/model/config/data/subset. Use a NEW --run-dir.')
        if not manifest_path.exists():
            atomic_json(manifest_path,dict(fingerprint,run_hash=run_hash))
        for name in names:
            run_experiment(name,questions,generator,config,args.run_dir,run_hash,manual_names,units,retriever)
    print('Generation complete. Next: python evaluate_baselines.py --run-dir '+str(args.run_dir),flush=True)
    return 0


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (ValueError,RuntimeError,KeyError) as error:
        print(f'ERROR: {error}',file=sys.stderr)
        raise SystemExit(1)
