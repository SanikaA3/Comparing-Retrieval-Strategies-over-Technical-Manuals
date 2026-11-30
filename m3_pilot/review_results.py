"""Audit the saved M3 pilot without model downloads; optionally plot its results."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import zipfile

ROOT = Path(__file__).resolve().parent
VARIANTS = ('original', 'matched100', 'partial_m3_100')
RANKERS = ('bm25', 'dense', 'hybrid')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def audit(results):
    snapshot = read_json(results / 'inputs/snapshot.json')
    require(snapshot['snapshot_hash'] == digest({k: v for k, v in snapshot.items() if k != 'snapshot_hash'}), 'Snapshot hash mismatch')
    for name, expected in snapshot['files'].items():
        require(sha((results / 'inputs' / name).read_bytes()) == expected, f'Input hash mismatch: {name}')
    provenance = read_json(ROOT / 'reproduction/package_provenance.json')
    archive_path = ROOT / 'reproduction/M3_Colab_T4_Package_20261129.zip'
    require(sha(archive_path.read_bytes()) == provenance['frozen_package_sha256'], 'Frozen source archive hash mismatch')
    with zipfile.ZipFile(archive_path) as archive:
        for name, expected in snapshot['source_hashes'].items():
            require(sha(archive.read('M3_T4_20261129/' + name)) == expected, f'Source hash mismatch: {name}')
    identity = read_json(results / 'run_identity.json')
    require(identity['script_sha256'] == sha((ROOT / 'source/m3_fast100.py').read_bytes()), 'Pilot script changed')
    require(identity['snapshot_hash'] == snapshot['snapshot_hash'], 'Run and snapshot differ')
    units = read_rows(results / 'inputs/units.jsonl')
    unit_index = {u['unit_id']: u for u in units}
    require(len(units) == len(unit_index) == 3040, 'Expected 3,040 unique chunks')
    grouped = defaultdict(list)
    for unit in units:
        grouped[unit['doc_id']].append(unit)
    rng = random.Random(42)
    selections = {doc: rng.sample(sorted(grouped[doc], key=lambda u: u['unit_id']), 5) for doc in sorted(grouped)}
    selected_ids = [selections[d][i]['unit_id'] for i in range(5) for d in sorted(selections)]
    selected = read_rows(results / 'selected_chunks.jsonl')
    require(selected_ids == identity['selected_ids'] == [u['unit_id'] for u in selected], 'Seed-42 selection does not reproduce')
    require(len(selections) == 20 and set(Counter(u['doc_id'] for u in selected).values()) == {5}, 'Selection is not five chunks per manual')
    status = read_json(results / 'prefixes/status.json')
    prefix_file = results / 'prefixes/prefixes.jsonl'
    require(status['complete'] and status['completed'] == status['target'] == 100, 'Descriptions incomplete')
    require(sha(prefix_file.read_bytes()) == status['file_sha256'], 'Description hash mismatch')
    descriptions = read_rows(prefix_file)
    require(len(descriptions) == 100 and {r['unit_id'] for r in descriptions} == set(selected_ids), 'Description IDs differ')
    for row in descriptions:
        require(row['source_sha256'] == digest(unit_index[row['unit_id']]['text']), 'Description source mismatch')
        require(row['run_hash'] == status['run_hash'] and bool(row['prefix'].strip()), 'Invalid description record')
    patch = read_json(results / 'attention_execution_patch.json')
    require(patch['identity']['script_sha256'] == sha((ROOT / 'source/m3_t4_attention_resume.py').read_bytes()), 'Attention wrapper changed')
    patched = sum(r.get('attention_execution_patch') == patch['identity']['patch_id'] for r in descriptions)
    budgets = read_rows(results / 'token_budget_audit.jsonl')
    require(len(budgets) == 100 and {r['unit_id'] for r in budgets} == set(selected_ids), 'Budget audit IDs differ')
    require(all(r['indexed_tokens'] <= 512 and r['prefix_tokens'] <= 64 and r['body_tokens'] <= 444 for r in budgets), 'Recorded token budget exceeded')
    questions = read_rows(results / 'inputs/questions.jsonl')
    eligible = {q['question_id'] for q in questions if q['scoring'] == 'full' and q['answerable'] and q['gold_page'] is not None}
    require(len(eligible) == 480 and eligible == set(identity['question_ids']), 'Evaluation population differs')
    metrics = read_rows(results / 'per_question_metrics.jsonl')
    groups = defaultdict(dict)
    for row in metrics:
        key = (row['variant'], row['ranker'])
        require(row['question_id'] not in groups[key], 'Duplicate per-question metric')
        groups[key][row['question_id']] = row
        require(row['status'] == 'evaluated' and row['ranking_complete'], 'Incomplete metric record')
        rank = row['first_relevant_page_rank']
        for k in (1, 5, 10):
            require(row[f'recall_at_{k}'] == float(rank is not None and rank <= k), 'Recall differs from recorded gold-page rank')
        require(math.isclose(row['reciprocal_rank'], 1 / rank if rank else 0, abs_tol=1e-12), 'MRR differs from gold-page rank')
    expected_groups = {(v, r) for v in VARIANTS for r in RANKERS}
    require(set(groups) == expected_groups and len(metrics) == 4320, 'Expected nine conditions and 4,320 metric rows')
    require(all(set(g) == eligible for g in groups.values()), 'Question IDs differ across conditions')
    summary = read_json(results / 'summary.json')
    require(len(summary) == 9 and {(s['variant'], s['ranker']) for s in summary} == expected_groups, 'Summary conditions differ')
    for row in summary:
        values = list(groups[(row['variant'], row['ranker'])].values())
        require(row['n_questions'] == len(values), 'Summary question count differs')
        for metric in ('recall_at_1', 'recall_at_5', 'recall_at_10', 'mrr'):
            field = 'reciprocal_rank' if metric == 'mrr' else metric
            require(math.isclose(row[metric], sum(v[field] for v in values) / len(values), abs_tol=1e-12), f'Summary mismatch: {metric}')
    with (results / 'summary.csv').open(encoding='utf-8-sig', newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    require(len(csv_rows) == 9, 'CSV summary row count differs')
    summary_index = {(r['variant'], r['ranker']): r for r in summary}
    for row in csv_rows:
        ref = summary_index[(row['variant'], row['ranker'])]
        for metric in ('recall_at_1', 'recall_at_5', 'recall_at_10', 'mrr'):
            require(math.isclose(float(row[metric]), ref[metric], abs_tol=1e-12), 'CSV and JSON summaries differ')
    candidates = read_rows(results / 'top50_candidates.jsonl.gz')
    seen = set()
    for row in candidates:
        variant, ranker = row['method'].rsplit('-', 1)
        key = (variant, ranker, row['question_id'])
        require(key not in seen, 'Duplicate candidate ranking')
        seen.add(key)
        ids = row['ranked_unit_ids']
        require(len(ids) == len(set(ids)) == 50 and set(ids) <= set(unit_index), 'Invalid top-50 candidate IDs')
        require(row['ranking_complete'] is False, 'Candidate excerpts mislabeled as complete rankings')
        ref = groups[(variant, ranker)][row['question_id']]
        gold = set(map(tuple, ref['gold_pages']))
        pages = [(p['doc_id'], p['page_num']) for p in row['top10_distinct_pages']]
        require(len(pages) == len(set(pages)) == 10, 'Invalid distinct-page excerpt')
        for k in (1, 5, 10):
            require(float(bool(gold.intersection(pages[:k]))) == ref[f'recall_at_{k}'], 'Saved pages disagree with retrieval metrics')
    require(seen == {(v, r, q) for v, r in expected_groups for q in eligible}, 'Missing candidate rankings')
    result = {'status': 'PASS', 'manuals': 20, 'corpus_chunks': 3040, 'descriptions': 100,
              'questions_per_condition': 480, 'conditions': 9, 'per_question_records': len(metrics),
              'top50_rankings': len(candidates), 'descriptions_before_attention_patch': 100-patched,
              'descriptions_after_attention_patch': patched, 'source_and_input_hashes_match': True,
              'summary_recomputed_from_saved_metrics': True, 'new_model_inference_performed': False,
              'scope': 'Saved artifact integrity and internal consistency; not independent regeneration of model outputs.'}
    return summary, result


def plot(summary, destination):
    os.environ['MPLBACKEND'] = 'Agg'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    index = {(r['variant'], r['ranker']): r for r in summary}
    fig, ax = plt.subplots(figsize=(9.0, 5.0), layout='constrained')
    colors = ('#68768A', '#D69224', '#127F80')
    labels = ('Original', 'Matched control', 'M3 pilot (100 chunks)')
    for j, (variant, label, color) in enumerate(zip(VARIANTS, labels, colors)):
        values = [100 * index[(variant, r)]['recall_at_5'] for r in RANKERS]
        bars = ax.bar([i + (j-1)*0.25 for i in range(3)], values, 0.24, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], fontsize=10, padding=3)
    ax.set_xticks(range(3), ('BM25', 'Dense', 'Hybrid RRF'))
    ax.set_ylim(0, 100)
    ax.set_ylabel('Page Recall@5 (%)')
    ax.set_title('M3 pilot: descriptions for 100 of 3,040 chunks', fontsize=15, pad=20)
    ax.grid(axis='y', alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', ncol=3, frameon=False, fontsize=10)
    fig.supxlabel('480 answerable questions; all 3,040 chunks searchable', fontsize=10)
    destination.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(destination / f'recall_at5.{extension}', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--plot', action='store_true', help='Requires matplotlib; saves the figure to figures/')
    parser.add_argument('--write-audit', action='store_true')
    args = parser.parse_args()
    summary, verification = audit(args.results)
    print('PASS: 100 descriptions, 9 x 480 retrieval records, source/input hashes and saved rankings verified.')
    print('Variant          Ranker       R@1      R@5      R@10       MRR')
    for row in summary:
        print(f"{row['variant']:17s}{row['ranker']:10s}{row['recall_at_1']*100:7.2f}% {row['recall_at_5']*100:7.2f}% {row['recall_at_10']*100:7.2f}% {row['mrr']:9.4f}")
    if args.write_audit:
        target = ROOT / 'validation/saved_artifact_audit.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(verification, indent=2) + '\n', encoding='utf-8')
    if args.plot:
        plot(summary, ROOT / 'figures')


if __name__ == '__main__':
    main()
