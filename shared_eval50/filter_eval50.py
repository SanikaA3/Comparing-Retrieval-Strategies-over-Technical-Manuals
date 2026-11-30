"""Filter ONE method's existing per-question JSONL to the fixed shared50 IDs."""
import argparse, gzip, json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('input', type=Path)
p.add_argument('output', type=Path)
a=p.parse_args()
if a.input.resolve()==a.output.resolve(): raise ValueError('Choose a different output file')
ids=json.loads((Path(__file__).parent/'question_ids.json').read_text(encoding='utf-8'))
opener=gzip.open if a.input.suffix=='.gz' else open
rows={}
with opener(a.input,'rt',encoding='utf-8-sig') as handle:
    for line in handle:
        if not line.strip(): continue
        row=json.loads(line)
        qid=row['question_id']
        if qid in ids:
            if qid in rows: raise ValueError('Duplicate sample ID; select one method first: '+qid)
            rows[qid]=row
missing=set(ids)-set(rows)
if missing: raise ValueError('Missing sampled IDs: '+', '.join(sorted(missing)))
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w',encoding='utf-8') as handle:
    for qid in ids: handle.write(json.dumps(rows[qid],ensure_ascii=False)+'\n')
print('Saved exactly 50 selected records:',a.output)
