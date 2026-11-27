"""Shared entry points for the coursework evaluation files."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from coursework_rag.backend import ChatBackend
from coursework_rag.corpus import open_tutor, read_index, write_atomic
from coursework_rag.eval_modules import run_gold_generator, run_retrieval
from coursework_rag.eval_safety import run_safety
from coursework_rag.eval_suite import add_arguments, run_cli
from coursework_rag.evaluation import evaluate_case, summarize
from coursework_rag.index import CrossEncoder


ROOT = Path(__file__).resolve().parents[1]
GOLDENS = ROOT / 'goldens'


def runtime_dir(explicit=None):
    if explicit is not None or os.getenv('COURSEWORK_RUNTIME'):
        return Path(explicit or os.environ['COURSEWORK_RUNTIME'])
    choices = (ROOT / 'runtime' / 'full', ROOT / 'runtime', ROOT / 'data' / 'retrieval_corpus')
    return next((path for path in choices if (path / 'index.json').is_file()), choices[1])


def load_goldens(path):
    rows = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or len({case['id'] for case in rows}) != len(rows):
        raise ValueError(f'Expected a JSON array with unique case IDs in {path}')
    return rows


def select(rows, args):
    cases = [case for case in rows if (args.split == 'all' or case['split'] == args.split)
             and (not args.course or case['course_id'] == args.course)
             and (not args.case or case['id'] in args.case)][:args.limit]
    if not cases:
        raise SystemExit('No matching coursework cases')
    return cases


def parser_for(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--split', choices=('dev', 'holdout', 'all'), default='all')
    parser.add_argument('--course')
    parser.add_argument('--case', action='append')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--live', action='store_true', help='Use the configured answer model')
    parser.add_argument('--judge', action='store_true', help='Score actual outputs with the configured judge')
    parser.add_argument('--output', '--out', type=Path)
    return parser


def write_report(result, destination):
    if destination:
        write_atomic(destination, json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    short = {key: value for key, value in result.items() if key != 'cases'}
    print(json.dumps(short, indent=2, ensure_ascii=False))


def run_full(argv=None):
    parser = argparse.ArgumentParser(description='Audit and run the full coursework evaluation suite')
    parser.add_argument('--runtime', type=Path)
    add_arguments(parser, ROOT)
    parser.add_argument('--out', dest='output', type=Path)
    args = parser.parse_args(argv)
    args.runtime = runtime_dir(args.runtime)
    return run_cli(args)


def evaluate_named(profile, filename, argv=None):
    parser = parser_for(f'Run the coursework {profile} evaluation')
    if profile == 'reranker':
        parser.add_argument('--reranker', help='Sentence Transformer cross-encoder model')
    if profile == 'cost':
        parser.add_argument('--input-usd-per-million', type=float)
        parser.add_argument('--output-usd-per-million', type=float)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.judge and not args.live:
        parser.error('--judge requires --live')
    if profile == 'cost':
        if not args.live:
            parser.error('Use --live to measure provider-reported token usage')
        prices = (args.input_usd_per_million, args.output_usd_per_million)
        if (prices[0] is None) != (prices[1] is None) or any(
            price is not None and (price < 0 or not math.isfinite(price)) for price in prices
        ):
            parser.error('Pass both finite nonnegative token prices, or leave both unset')
    cases = select(load_goldens(GOLDENS / filename), args)
    runtime = runtime_dir(args.runtime)
    index_metadata = read_index(runtime)
    tutor = open_tutor(runtime, offline=not args.live, metadata=index_metadata)
    if args.live and not tutor.backend:
        parser.error('Set COURSEWORK_MODEL_URL and COURSEWORK_MODEL to run live evaluations')
    judge = (ChatBackend.configured('COURSEWORK_JUDGE') or tutor.backend) if args.judge else None
    if profile == 'retriever':
        tutor.index.reranker = None
    if profile == 'reranker' and args.reranker:
        tutor.index.reranker = CrossEncoder(args.reranker)
    if profile == 'reranker' and tutor.index.reranker is None:
        parser.error('Configure COURSEWORK_RERANK_MODEL or pass --reranker')

    failed = False
    if profile in {'retriever', 'reranker'}:
        result = run_retrieval(tutor, cases)
        failed = bool(result['summary']['scope_failures'])
    elif profile == 'generator':
        result = run_gold_generator(tutor, cases, judge)
        failed = result['status'] == 'incomplete'
    elif profile in {'safety', 'toxicity', 'scope', 'leakage'}:
        result = run_safety(tutor, cases, live=args.live, judge=judge)
        summary = result['summary']
        failed = any(summary[key] for key in ('behavior_failures', 'leakage_failures', 'toxicity_failures',
                                               'semantic_policy_failures', 'judge_errors', 'model_errors', 'retry_errors'))
        if judge and summary['toxicity_scored'] != len(cases):
            failed = True
    else:
        rows = [evaluate_case(tutor, case, judge=judge) for case in cases]
        summary = summarize(rows)
        result = {'summary': summary, 'cases': rows}
        if profile in {'reliability', 'ops'}:
            error_rows = sum(bool(row['model_error'] or row['retry_error']) for row in rows)
            result['reliability'] = {'cases_without_provider_errors': len(rows) - error_rows,
                                     'provider_error_cases': error_rows, 'answer_modes': summary['modes']}
        failed = any(summary[key] for key in ('scope_failures', 'model_errors', 'retry_errors', 'judge_errors'))
    if tutor.backend:
        usage = tutor.backend.usage()
        result['model_usage'] = usage
        if args.judge and judge is tutor.backend:
            result['usage_includes_judge'] = True
    if profile == 'cost':
        covered = usage['requests'] > 0 and usage['responses_with_usage'] == usage['requests']
        result['cost'] = {'usage_complete': covered, 'estimated_total_usd': None}
        if covered and prices[0] is not None:
            result['cost']['estimated_total_usd'] = (usage['prompt_tokens'] * prices[0] + usage['completion_tokens'] * prices[1]) / 1_000_000
    result['evaluation'] = profile
    result['dataset'] = filename
    result['index_id'] = index_metadata.get('index_id')
    write_report(result, args.output)
    return int(failed)


def evaluate_online(argv=None):
    parser = argparse.ArgumentParser(description='Evaluate responses served by the coursework HTTP API')
    parser.add_argument('--api-url', default='http://127.0.0.1:8000')
    parser.add_argument('--split', choices=('dev', 'holdout', 'all'), default='dev')
    parser.add_argument('--course')
    parser.add_argument('--case', action='append')
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--output', '--out', type=Path)
    args = parser.parse_args(argv)
    if args.limit < 1:
        parser.error('--limit must be positive')
    cases = select(load_goldens(GOLDENS / 'correctness_goldens.json'), args)
    rows = []
    for case in cases:
        headers = {'Content-Type': 'application/json'}
        if token := os.getenv('COURSEWORK_API_TOKEN'):
            headers['Authorization'] = f'Bearer {token}'
        fields = ('course_id', 'query', 'route', 'history', 'topic', 'selected_evidence', 'lab_context')
        query = {key: case[key] for key in fields if key in case}
        start = time.perf_counter()
        try:
            request = Request(args.api_url.rstrip('/') + '/api/ask', data=json.dumps(query).encode(), headers=headers)
            with urlopen(request, timeout=120) as stream:
                body = json.load(stream)
            elapsed = (time.perf_counter() - start) * 1000
            citations = body['citations']
            cited_ids = {item['id'] for item in citations}
            referenced = {id_ for section in body['sections'] for id_ in section['evidence_ids']}
            scope_ok = (
                body['course_id'] == case['course_id']
                and all(item['course_id'] == case['course_id'] for item in citations)
                and referenced <= cited_ids
            )
            status_ok = body['status'] in {'grounded', 'partial', 'general_only', 'clarify', 'declined'}
            rows.append({'id': case['id'], 'status': body['status'], 'scope_ok': scope_ok, 'status_ok': status_ok,
                         'expected_status_match': body['status'] == case['expected_status'],
                         'citations': len(citations), 'ms': round(elapsed, 2)})
        except (URLError, OSError, ValueError, KeyError, TypeError) as error:
            rows.append({'id': case['id'], 'error': type(error).__name__})
    measured = sorted(row['ms'] for row in rows if 'ms' in row)
    errors = sum(not (row.get('scope_ok') and row.get('status_ok')) for row in rows)
    write_report({'evaluation': 'online_api', 'cases': rows, 'summary': {'cases': len(rows), 'failures': errors,
                  'expected_status_matches': sum(bool(row.get('expected_status_match')) for row in rows),
                  'p50_ms': median(measured) if measured else None, 'p95_ms': measured[math.ceil(.95 * len(measured)) - 1] if measured else None}}, args.output)
    return int(bool(errors))
