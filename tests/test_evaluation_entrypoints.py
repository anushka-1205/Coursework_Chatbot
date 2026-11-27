import importlib
from pathlib import Path

from coursework_rag.eval_suite import SYSTEM_SETS, load_suite
from evals.harness import GOLDENS, ROOT, load_goldens


def test_named_evaluators_use_coursework_entry_points():
    evaluators = sorted(Path(ROOT / "evals").glob("*.py"))
    assert {p.stem for p in evaluators} >= {"eval_retriever", "eval_generator", "eval_toxicity", "run_suite"}
    for path in evaluators:
        module = importlib.import_module(f"evals.{path.stem}")
        if path.stem.startswith("eval_") or path.stem in {"compare", "run_suite"}:
            assert callable(module.main), path.name


def test_json_array_goldens_match_the_canonical_coursework_cases():
    sets = load_suite(ROOT / "data" / "goldens")
    expected = {case["id"]: case for name in SYSTEM_SETS for case in sets[name]}
    applications = load_goldens(GOLDENS / "correctness_goldens.json")
    assert {case["id"] for case in applications} == expected.keys()
    for case in applications:
        assert case["question"] == expected[case["id"]]["query"]
        assert case.get("evidence", []) == expected[case["id"]].get("evidence", [])
    retrieved = {case["id"] for case in expected.values() if case.get("evidence")}
    assert {case["id"] for case in load_goldens(GOLDENS / "retriever_goldens.json")} == retrieved
    generation = load_goldens(GOLDENS / "faithfulness_dataset.json")
    assert {case["id"] for case in generation} == {case["id"] for case in sets["generation"]}
    assert all(case["ideal_context"] for case in generation)
    safety = {case["id"] for case in sets["safety"]}
    assert {case["id"] for case in load_goldens(GOLDENS / "toxicity_goldens.json")} == safety
    for filename in ("scope_goldens.json", "leakage_goldens.json"):
        assert {case["id"] for case in load_goldens(GOLDENS / filename)} <= safety
