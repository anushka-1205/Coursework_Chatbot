"""Coursework generator evaluator."""

from .harness import evaluate_named


def main(argv=None):
    return evaluate_named('generator', 'faithfulness_dataset.json', argv)


if __name__ == "__main__":
    raise SystemExit(main())
