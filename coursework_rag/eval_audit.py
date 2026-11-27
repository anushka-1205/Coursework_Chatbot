"""Audit the frozen coursework evidence, images, and golden case locators."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .evaluation import score_group
from .ingest_common import safe_member


def audit_corpus(blocks, runtime: Path, metadata: dict, datasets: dict[str, list[dict]]) -> dict:
    assets = set()
    groups = defaultdict(list)
    evidence_ids = Counter()
    invalid_paths = []
    for block in blocks:
        groups[block.course_id].append(block)
        evidence_ids[block.id] += 1
        for asset in block.assets:
            path = asset.get("path")
            if path:
                if safe_member(path):
                    assets.add(path)
                else:
                    invalid_paths.append(block.id)
    asset_root = (runtime / "assets").resolve()
    missing_assets = sorted(path for path in assets if not (asset_root / path).resolve().is_relative_to(asset_root)
                            or not (asset_root / path).is_file())
    sources = (runtime / metadata.get("evidence_file", "evidence.jsonl")).resolve()
    digest = sha256(sources.read_bytes()).hexdigest()
    case_ids = Counter(case["id"] for cases in datasets.values() for case in cases)
    errors = []
    summaries = {}
    for name, cases in datasets.items():
        refs = found = 0
        for case in cases:
            course = case["course_id"]
            if course not in groups:
                errors.append({"id": case["id"], "reason": "Unknown course"})
            if not case.get("query") or case["split"] not in {"dev", "holdout"}:
                errors.append({"id": case["id"], "reason": "Missing query or invalid split"})
            targets = case.get("evidence", [])
            matched = score_group(targets, groups.get(course, []))
            refs += len(matched)
            found += sum(matched)
            for i, ok in enumerate(matched):
                if not ok:
                    errors.append({"id": case["id"], "reason": "Evidence locator unresolved", "target": targets[i]})
        summaries[name] = {"cases": len(cases), "splits": dict(Counter(c["split"] for c in cases)),
                           "required_locators": refs, "resolved_locators": found}
    duplicate_ids = sorted(id_ for id_, count in case_ids.items() if count > 1)
    duplicate_evidence_ids = sorted(id_ for id_, count in evidence_ids.items() if count > 1)
    course_counts = {course: len(items) for course, items in sorted(groups.items())}
    fingerprint_ok = metadata.get("index_id") in (None, digest)
    count_ok = metadata.get("blocks") in (None, len(blocks)) and metadata.get("courses") in (None, course_counts)
    return {
        "passed": not (errors or missing_assets or invalid_paths or duplicate_ids or duplicate_evidence_ids)
        and fingerprint_ok and count_ok,
        "snapshot_hash_matches": fingerprint_ok, "evidence_count_matches": count_ok, "blocks": len(blocks),
        "courses": course_counts,
        "formats": dict(Counter(item.locator.get("kind", "unknown") for item in blocks)),
        "asset_references": len(assets), "missing_assets": missing_assets, "invalid_asset_paths": invalid_paths,
        "duplicate_evidence_ids": duplicate_evidence_ids, "duplicate_case_ids": duplicate_ids,
        "dataset_errors": errors, "datasets": summaries,
    }
