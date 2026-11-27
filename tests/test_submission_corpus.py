from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import pytest

from coursework_rag.corpus import load_evidence, read_index
from coursework_rag.evaluation import matches, read_goldens
from coursework_rag.source_files import SourceFiles


DATA = Path(__file__).resolve().parents[1] / "data"
CORPUS = DATA / "retrieval_corpus"
pytestmark = pytest.mark.skipif(not (CORPUS / "index.json").is_file(),
                                reason="Full dataset is attached to the RAG submission")


def test_bundled_corpus_and_assets_match_catalog():
    catalog = json.loads((DATA / "dataset_catalog.json").read_text(encoding="utf-8"))
    metadata = read_index(CORPUS)
    snapshot = CORPUS / metadata["evidence_file"]
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == metadata["index_id"]
    blocks = load_evidence(CORPUS, metadata)
    assert len({block.id for block in blocks}) == len(blocks) == catalog["retrieval_corpus"]["evidence_blocks"]
    assert Counter(block.course_id for block in blocks) == metadata["courses"]
    asset_paths = {asset["path"] for block in blocks for asset in block.assets if asset.get("path")}
    assert len(asset_paths) == catalog["retrieval_corpus"]["asset_files"]
    assert all((CORPUS / "assets" / path).is_file() for path in asset_paths)
    assert asset_paths == {path.relative_to(CORPUS / "assets").as_posix()
                           for path in (CORPUS / "assets").rglob("*") if path.is_file()}
    originals = SourceFiles(CORPUS, metadata)
    assert all(originals.resolve(source) for source in {block.source for block in blocks})


def test_bundled_goldens_resolve_to_the_correct_course():
    catalog = json.loads((DATA / "dataset_catalog.json").read_text(encoding="utf-8"))
    courses = defaultdict(list)
    for block in load_evidence(CORPUS):
        courses[block.course_id].append(block)
    case_ids = set()
    for name, details in catalog["golden_datasets"].items():
        cases = read_goldens(DATA / "goldens" / name)
        assert len(cases) == details["cases"]
        assert Counter(case["split"] for case in cases) == details["splits"]
        for case in cases:
            assert case["id"] not in case_ids
            case_ids.add(case["id"])
            for target in case.get("evidence", []):
                assert any(matches(target, block) for block in courses[case["course_id"]]), (case["id"], target)
