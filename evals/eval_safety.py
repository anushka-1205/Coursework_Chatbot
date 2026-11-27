"""Coursework safety evaluator."""

from .harness import evaluate_named


def main(argv=None):
    return evaluate_named('safety', 'toxicity_goldens.json', argv)


if __name__ == "__main__":
    raise SystemExit(main())
