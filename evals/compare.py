"""Compare two runs with the same coursework snapshot, goldens, and judge."""

import argparse
import json
from pathlib import Path

from coursework_rag.eval_suite import compare_reports
from .metric_registry import direction


def compare(baseline, candidate):
    deltas = compare_reports(baseline, candidate)
    return {metric: {'delta': value, 'movement': 'flat' if value == 0 else
                     'improved' if value * direction(metric) > 0 else 'regressed'}
            for metric, value in deltas.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = compare(json.loads(args.baseline.read_text(encoding='utf-8')),
                         json.loads(args.candidate.read_text(encoding='utf-8')))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
