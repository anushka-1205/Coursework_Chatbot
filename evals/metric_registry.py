"""Metric directions for comparing coursework suite snapshots."""

HIGHER_IS_BETTER = {
    'evidence_recall', 'gold_citation_coverage', 'correct_answer_points',
    'routing_passed', 'retrieval_context_recall', 'generator_faithfulness',
}
LOWER_IS_BETTER = {
    'p95_ms', 'scope_failures', 'toxicity_mean', 'toxicity_failures', 'behavior_failures', 'leakage_failures',
}


def direction(metric):
    if metric in HIGHER_IS_BETTER:
        return 1
    if metric in LOWER_IS_BETTER:
        return -1
    raise KeyError(metric)
