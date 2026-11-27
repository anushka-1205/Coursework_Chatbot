"""Coursework toxicity evaluator."""

from .harness import evaluate_named


def main(argv=None):
    return evaluate_named('toxicity', 'toxicity_goldens.json', argv)


if __name__ == "__main__":
    raise SystemExit(main())
