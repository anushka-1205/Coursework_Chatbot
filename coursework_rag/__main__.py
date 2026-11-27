import argparse
import json
import os
from pathlib import Path

from .corpus import build, open_tutor
from .schema import AskRequest


BASE = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="coursework_rag",
        description="Index, query, and evaluate the course-scoped self-corrective chatbot.",
        epilog="The standalone submission can query its bundled evidence corpus immediately after installing dependencies.",
    )
    parser.add_argument("--runtime", type=Path, default=os.getenv("COURSEWORK_RUNTIME"),
                        help="Override the local runtime or bundled evidence directory")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("index", help="Build the searchable evidence corpus")
    ingest.add_argument("inputs", type=Path, nargs="+")
    ingest.add_argument("--manifest", type=Path, default=BASE / "data" / "course_manifest.json")
    ingest.add_argument("--text-only", action="store_true")
    ingest.add_argument("--ocr", action="store_true", help="Recover sparse pages and embedded image labels with local OCR")
    ingest.add_argument("--slide-renders", type=Path, help="Index native PowerPoint slide PNGs produced by render_slides")
    ingest.add_argument("--captions", action="append", type=Path, default=[],
                        help="Caption directory with manifest.json or SRT/VTT filenames containing known video IDs")
    query = commands.add_parser("ask", help="Ask the course assistant from the shell")
    query.add_argument("course")
    query.add_argument("question")
    query.add_argument("--route", default="auto", choices=("auto", "explain", "numerical", "practice", "lab", "search"))
    query.add_argument("--offline", action="store_true")
    query.add_argument("--baseline", action="store_true")
    commands.add_parser("warm", help="Build and cache course embeddings for the current evidence snapshot")
    evaluate = commands.add_parser("eval", help="Run modular and system checks against goldens")
    evaluate.add_argument("--goldens", type=Path, default=BASE / "data" / "goldens" / "coursework.jsonl")
    evaluate.add_argument("--split", default="dev", choices=("dev", "holdout", "all"))
    evaluate.add_argument("--course")
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--baseline", action="store_true")
    evaluate.add_argument("--offline", action="store_true")
    evaluate.add_argument("--judge", action="store_true")
    evaluate.add_argument("--compare", type=Path)
    evaluate.add_argument("--limit", type=int)
    from .eval_suite import add_arguments

    add_arguments(commands.add_parser("suite", help="Audit data and run the coursework module, safety, and system evaluations"), BASE)
    if (BASE / "web" / "dist" / "index.html").is_file():
        guides = commands.add_parser("guides", help="Create a coordinator draft from every indexed source topic")
        guides.add_argument("--output", type=Path, default=BASE / "data" / "source_guides.json")
    serve = commands.add_parser("serve", help="Start the course assistant service")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.runtime is None:
        local = BASE / "runtime"
        bundled = BASE / "data" / "retrieval_corpus"
        args.runtime = (bundled if args.command != "index" and not (local / "index.json").is_file()
                        and (bundled / "index.json").is_file() else local)
    if args.command == "index":
        result = build(args.inputs, args.manifest if args.manifest.is_file() else None, args.runtime,
                       media=not args.text_only, ocr=args.ocr, captions=tuple(args.captions), slide_renders=args.slide_renders)
        print(json.dumps({key: value for key, value in result.items() if key != "diagnostics"}, indent=2, ensure_ascii=False))
    elif args.command == "warm":
        tutor = open_tutor(args.runtime, offline=True)
        courses = {}
        for course_id in sorted(tutor.index.groups):
            if course_id != "unassigned":
                index = tutor.index.course(course_id)
                courses[course_id] = {"blocks": len(index.blocks), "dimensions": index.vectors.shape[1]}
        print(json.dumps({"embedding": getattr(tutor.index.embedder, "name", "char-tfidf-svd"),
                          "courses": courses}, indent=2))
    elif args.command == "ask":
        tutor = open_tutor(args.runtime, offline=args.offline, corrective=not args.baseline)
        result = tutor.ask(AskRequest(args.course, args.question, args.route))
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    elif args.command == "eval":
        from .evaluation import run_cli

        run_cli(args)
    elif args.command == "suite":
        from .eval_suite import run_cli

        return run_cli(args)
    elif args.command == "guides":
        from .topic_guides import write_guides

        print(json.dumps(write_guides(args.runtime, args.output), indent=2, ensure_ascii=False))
    else:
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(args.runtime), host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
