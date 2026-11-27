"""Probe the live coursework API with golden requests."""

from .harness import evaluate_online as main


if __name__ == "__main__":
    raise SystemExit(main())
