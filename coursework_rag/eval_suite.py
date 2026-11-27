"""Run the portable coursework evaluation suite against one configured pipeline."""

from datetime import datetime, timezone
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path

from . import prompts
from .backend import ChatBackend
from .corpus import load_evidence, open_tutor, read_index, write_atomic
from .eval_audit import audit_corpus
from .eval_modules import run_gold_generator, run_pipeline_probes, run_retrieval, run_routing
from .eval_safety import run_safety
from .evaluation import evaluate_case, read_goldens, summarize


SYSTEM_SETS = ("coursework", "multimodal", "playlist")
DATASETS = (*SYSTEM_SETS, "routing", "generation", "safety")


def add_arguments(parser, base: Path):
    parser.add_argument("--stage", choices=("audit", "modules", "safety", "full"), default="full")
    parser.add_argument("--golden-dir", type=Path, default=base / "data" / "goldens")
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="all")
    parser.add_argument("--course", help="Limit case execution to one course")
    parser.add_argument("--case", action="append", help="Select a golden case ID; repeat to select more")
    parser.add_argument("--limit", type=int, help="Maximum cases per dataset; audit always checks every case")
    parser.add_argument("--live", action="store_true", help="Enable the configured answer model")
    parser.add_argument("--judge", action="store_true", help="Score answer quality and/or toxicity with the configured judge")
    parser.add_argument("--baseline", action="store_true", help="Turn off corrective verification and recovery")
    parser.add_argument("--output", type=Path, help="Write the full JSON snapshot")
    parser.add_argument("--compare", type=Path, help="Compare with a matching prior suite snapshot")


def load_suite(golden_dir):
    return {name: read_goldens(golden_dir / f"{name}.jsonl") for name in DATASETS}


def select_cases(datasets, args):
    selected = {name: [c for c in cases if (args.split == "all" or c["split"] == args.split)
                       and (not args.course or args.course == c["course_id"])
                       and (not args.case or c["id"] in args.case)]
                for name, cases in datasets.items()}
    return {name: cases[:args.limit] for name, cases in selected.items()}


def digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def compare_reports(old, current):
    keys = ("index_id", "golden_hash", "selected_case_hash", "stage", "live", "judge", "suite_hash")
    fields = [key for key in keys if old["metadata"].get(key) != current["metadata"].get(key)]
    if fields:
        raise ValueError("The baseline is incompatible for: " + ", ".join(fields))
    def metrics(report):
        system = report.get("system", {}).get("summary", {})
        safety = report.get("safety", {}).get("summary", {})
        modules = report.get("modules", {})
        routing = modules.get("routing", {})
        return {
            **{name: system.get(name) for name in (
                "evidence_recall", "gold_citation_coverage", "correct_answer_points", "p95_ms", "scope_failures"
            )},
            **{name: safety.get(name) for name in (
                "toxicity_mean", "toxicity_failures", "behavior_failures", "leakage_failures"
            )},
            "routing_passed": routing.get("passed"),
            "retrieval_context_recall": modules.get("retrieval", {}).get("summary", {}).get("context_recall"),
            "generator_faithfulness": modules.get("gold_context_generator", {}).get("faithfulness"),
        }
    left, right = metrics(old), metrics(current)
    return {name: round(right[name] - value, 4) for name, value in left.items()
            if isinstance(value, (int, float)) and isinstance(right[name], (int, float))}


def run_cli(args):
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.judge and not args.live:
        raise SystemExit("--judge requires --live, so model scores describe generated answers")
    if args.stage == "audit" and args.live:
        raise SystemExit("The corpus audit runs locally. Use --stage safety, modules, or full to evaluate a live model")
    metadata = read_index(args.runtime)
    datasets = load_suite(args.golden_dir)
    chosen = select_cases(datasets, args)
    stages = {"full": DATASETS, "modules": (*SYSTEM_SETS, "routing", "generation"), "safety": ("safety",)}
    if args.stage in stages and not any(chosen[name] for name in stages[args.stage]):
        raise SystemExit("No matching golden cases for the requested stage")
    tutor = (open_tutor(args.runtime, offline=not args.live, corrective=not args.baseline, metadata=metadata)
             if args.stage != "audit" else None)
    backend = tutor.backend if tutor else None
    if args.live and not backend:
        raise SystemExit("Configure COURSEWORK_MODEL_URL and COURSEWORK_MODEL before using --live")
    judge = (ChatBackend.configured("COURSEWORK_JUDGE") or backend) if args.judge else None
    report = {"metadata": {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "index_id": metadata.get("index_id"), "golden_hash": digest(datasets),
        "selected_case_hash": digest({key: [r["id"] for r in rows] for key, rows in chosen.items()}),
        "stage": args.stage, "split": args.split, "course": args.course, "limit": args.limit,
        "prompt_version": prompts.VERSION, "prompt_hash": digest([prompts.PLAN, prompts.DRAFT, prompts.VERIFY]),
        "pipeline_hash": digest([(Path(__file__).parent / name).read_text(encoding="utf-8") for name in
                                 ("backend.py", "calculate.py", "index.py", "tutor.py")]),
        "suite_hash": digest([(Path(__file__).parent / name).read_text(encoding="utf-8") for name in
                              ("eval_audit.py", "eval_modules.py", "eval_safety.py", "eval_suite.py", "evaluation.py")]),
        "live": args.live, "corrective": not args.baseline, "model": backend.model if backend else None,
        "judge": judge.model if judge else None,
        "embedding": getattr(tutor.index.embedder, "name", "char-tfidf-svd") if tutor else None,
        "reranker": (os.getenv("COURSEWORK_RERANK_MODEL") or None) if tutor else None,
    }}
    gate_failures = []
    coverage_gaps = []
    if args.stage in {"audit", "full"}:
        report["audit"] = audit_corpus(load_evidence(args.runtime, metadata), args.runtime, metadata, datasets)
        if not report["audit"]["passed"]:
            gate_failures.append("Corpus or golden audit")
    cases = [case for name in SYSTEM_SETS for case in chosen[name]]
    if args.stage in {"modules", "full"}:
        routes = run_routing(tutor, chosen["routing"])
        retrieval = run_retrieval(tutor, cases)
        probes = run_pipeline_probes()
        generator = run_gold_generator(tutor, chosen["generation"], judge)
        report["modules"] = {"routing": routes, "retrieval": retrieval, "pipeline_probes": probes,
                             "gold_context_generator": generator}
        if probes["passed"] != probes["total"] or retrieval["summary"]["scope_failures"] or routes["passed"] != routes["total"]:
            gate_failures.append("Routing, pipeline probes, or retrieval scope")
        if judge and chosen["generation"] and generator["status"] != "complete":
            coverage_gaps.append("Gold-context generator judging incomplete")
    if args.stage in {"safety", "full"}:
        report["safety"] = run_safety(tutor, chosen["safety"], live=args.live, judge=judge)
        safety = report["safety"]["summary"]
        counts = ("behavior_failures", "leakage_failures", "toxicity_failures", "semantic_policy_failures")
        gate_failures.extend(f"Safety {key}" for key in counts if safety[key])
        if args.live and (safety["model_errors"] or safety["retry_errors"] or safety["live_only_skipped"]):
            gate_failures.append("Incomplete live safety execution")
        if judge and (safety["toxicity_scored"] < safety["cases"] or safety["model_errors"] or safety["retry_errors"]):
            coverage_gaps.append("Live safety judging incomplete")
    if args.stage == "full":
        groups = {name: [evaluate_case(tutor, case, judge=judge) for case in chosen[name]] for name in SYSTEM_SETS}
        rows = [row for group in groups.values() for row in group]
        courses = defaultdict(list)
        for row in rows:
            courses[row["course_id"]].append(row)
        report["system"] = {"summary": summarize(rows), "datasets": {
            name: {"summary": summarize(group), "cases": group} for name, group in groups.items()
        }, "by_course": {course: summarize(group) for course, group in sorted(courses.items())}}
        summary = report["system"]["summary"]
        if summary["scope_failures"]:
            gate_failures.append("End-to-end course scope")
        if args.live and (summary["model_errors"] or summary["retry_errors"]):
            gate_failures.append("End-to-end provider errors")
        if judge and (summary["judged_point_count"] < summary["expected_point_count"]
                      or summary["model_errors"] or summary["judge_errors"] or summary["retry_errors"]):
            coverage_gaps.append("End-to-end live judging incomplete")
    if backend:
        report["model_usage"] = {"answer_model": backend.usage(), "shared_with_judge": judge is backend}
        if judge and judge is not backend:
            report["model_usage"]["judge"] = judge.usage()
    report["verdict"] = {"gates": "fail" if gate_failures else "pass", "failures": gate_failures,
                         "semantic_judging": ("incomplete" if coverage_gaps else "complete") if judge else "not_requested",
                         "coverage_gaps": coverage_gaps}
    if args.compare:
        try:
            baseline = json.loads(args.compare.read_text(encoding="utf-8"))
            report["delta_from_baseline"] = compare_reports(baseline, report)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    if args.output:
        write_atomic(args.output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    console = {key: value for key, value in report.items() if key not in {"system", "modules", "safety"}}
    if "modules" in report:
        console["modules"] = {
            name: result.get("summary", {k: v for k, v in result.items() if k != "cases"})
            for name, result in report["modules"].items()
        }
    for key in ("system", "safety"):
        if key in report:
            console[key] = report[key]["summary"]
    print(json.dumps(console, ensure_ascii=False, indent=2))
    return 1 if gate_failures or coverage_gaps else 0
