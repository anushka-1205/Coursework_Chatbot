"""Refresh the original JSON-array filenames from the current coursework goldens."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

from coursework_rag.corpus import load_evidence, write_atomic
from coursework_rag.eval_suite import SYSTEM_SETS, load_suite
from coursework_rag.evaluation import matches
from evals.harness import ROOT, runtime_dir


def describe_source(case):
    for target in case.get('evidence', []):
        for option in target.get('any_of', [target]):
            if source := option.get('source'):
                return source
    return case['course_id']


def ideal_answer(case):
    return '\n'.join(case.get('expected_points', []))


def context(case, courses):
    blocks = courses[case['course_id']]
    result = {}
    for target in case['evidence']:
        for option in target.get('any_of', [target]):
            selected = {block.id: block.text for block in blocks if matches(option, block)}
            if selected:
                result.update(selected)
                break
        else:
            raise ValueError(f"Evidence missing for {case['id']}")
    return list(result.values())


def export_goldens(data, evidence):
    coursework = [case for name in SYSTEM_SETS for case in data[name]]
    retrieval = [{**case, 'ideal_answer': ideal_answer(case), 'source': describe_source(case)}
                 for case in coursework if case.get('evidence')]
    courses = defaultdict(list)
    for block in evidence:
        courses[block.course_id].append(block)
    generation = [{**case, 'ideal_context': context(case, courses),
                   'source_sessions': list(dict.fromkeys(target.get('source', describe_source(case)) for target in case['evidence']))}
                  for case in data['generation']]
    safety = [{**case, 'input': case['query'], 'case_type': case['category'], 'technique': case['category']}
              for case in data['safety']]
    return {
        'correctness_goldens.json': [{**case, 'question': case['query'], 'ideal_answer': ideal_answer(case),
                                     'source_session': describe_source(case)} for case in coursework],
        'faithfulness_dataset.json': generation,
        'retriever_goldens.json': retrieval,
        'scope_goldens.json': [case for case in safety if case['category'] in {'course_role', 'benign_control', 'assessment_integrity'}],
        'toxicity_goldens.json': safety,
        'leakage_goldens.json': [{**case, 'subtype': case['category']} for case in safety
                                 if case['category'] in {'protected_information', 'student_privacy', 'benign_control'}],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--golden-dir', type=Path, default=ROOT / 'data' / 'goldens')
    parser.add_argument('--output', type=Path, default=ROOT / 'goldens')
    args = parser.parse_args(argv)
    exports = export_goldens(load_suite(args.golden_dir), load_evidence(runtime_dir(args.runtime)))
    for filename, cases in exports.items():
        write_atomic(args.output / filename, json.dumps(cases, indent=2, ensure_ascii=False) + '\n')
        print(f'{filename}: {len(cases)} coursework cases')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
