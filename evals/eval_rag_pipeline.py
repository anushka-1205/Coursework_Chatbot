"""Coursework end_to_end evaluator."""

from .harness import evaluate_named


def main(argv=None):
    return evaluate_named('end_to_end', 'correctness_goldens.json', argv)


if __name__ == "__main__":
    raise SystemExit(main())
