"""Coursework application evaluator."""

from .harness import evaluate_named


def main(argv=None):
    return evaluate_named('application', 'correctness_goldens.json', argv)


if __name__ == "__main__":
    raise SystemExit(main())
