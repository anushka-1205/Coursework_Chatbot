import hashlib
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .schema import Evidence


WORD = r"[\w\u0900-\u0963\u0972-\u097f]+"
TOKEN = re.compile(rf"{WORD}(?:[.+/#-]{WORD})*|[=<>+*/%]", flags=re.UNICODE)


def tokens(text: str) -> list[str]:
    values = TOKEN.findall(text.casefold())
    parts = [part for value in values if re.search(r"[_.+/#-]", value) for part in re.findall(r"[^\W_]+", value)]
    return values + parts


@dataclass(frozen=True)
class Hit:
    evidence: Evidence
    score: float


class CourseIndex:
    """Index one course so every candidate and expanded parent stays in scope."""

    def __init__(self, evidence: list[Evidence], embedder=None, cache: Path | None = None):
        self.blocks = evidence
        self.embedder = embedder
        self.metadata = {}
        self.parents = defaultdict(list)
        self.positions = defaultdict(dict)
        self.transcripts = defaultdict(list)
        self.transcript_positions = {}
        self.labels = []
        for item, block in enumerate(evidence):
            self.metadata[block.id] = item
            if block.parent_id:
                self.parents[block.parent_id].append(item)
            locator = block.locator
            if locator.get("kind") == "transcript" and "start_seconds" in locator:
                self.transcripts[block.source].append(item)
            for field in ("page", "slide", "cell_index"):
                if isinstance(locator.get(field), int):
                    self.positions[(block.source, field)].setdefault(locator[field], item)
                    break
            self.labels.append(set(tokens(f"{Path(block.source).stem} {block.title} {block.topic}")))
        for rows in self.transcripts.values():
            rows.sort(key=lambda row: self.blocks[row].locator["start_seconds"])
            self.transcript_positions.update({row: position for position, row in enumerate(rows)})

        texts = [f"{b.title} {b.topic} {b.locator.get('item', '')} {b.text[:3500]}" for b in evidence]
        terms = [Counter(tokens(text)) for text in texts]
        self.lengths = np.asarray([sum(counts.values()) for counts in terms])
        self.average_length = max(float(np.mean(self.lengths)), 1.0)
        self.postings = defaultdict(list)
        for row, counts in enumerate(terms):
            for term, count in counts.items():
                self.postings[term].append((row, count))

        self.vectorizer = None
        self.projection = None
        if embedder is not None:
            self.vectors = self._embeddings(texts, cache)
        else:
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=40_000)
            matrix = self.vectorizer.fit_transform(texts)
            dimensions = min(96, matrix.shape[0] - 1, matrix.shape[1] - 1)
            if dimensions >= 2:
                self.projection = TruncatedSVD(n_components=dimensions, n_iter=5, random_state=37)
                with threadpool_limits(limits=1):
                    self.vectors = normalize(self.projection.fit_transform(matrix))
            else:
                self.vectors = matrix

    def _embeddings(self, texts: list[str], cache: Path | None) -> np.ndarray:
        key = hashlib.sha256((self.embedder.name + "\0" + "\0".join(texts)).encode()).hexdigest()
        path = cache / f"{key}.npy" if cache else None
        if path and path.is_file():
            try:
                saved = np.load(path, allow_pickle=False)
                if saved.ndim == 2 and len(saved) == len(texts):
                    return saved
            except (OSError, ValueError):
                pass
        vectors = self.embedder.encode_documents(texts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as stream:
                staging = Path(stream.name)
                try:
                    np.save(stream, vectors, allow_pickle=False)
                except BaseException:
                    stream.close()
                    staging.unlink(missing_ok=True)
                    raise
            try:
                os.replace(staging, path)
            finally:
                staging.unlink(missing_ok=True)
        return vectors

    def sparse_scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.blocks))
        for term in set(tokens(query)):
            matches = self.postings.get(term, ())
            idf = math.log1p((len(self.blocks) - len(matches) + 0.5) / (len(matches) + 0.5))
            for row, count in matches:
                length_penalty = 1.5 * (0.25 + 0.75 * self.lengths[row] / self.average_length)
                scores[row] += idf * count * 2.5 / (count + length_penalty)
        return scores

    def dense_scores(self, query: str) -> np.ndarray:
        if self.embedder is not None:
            return np.asarray(self.vectors @ self.embedder.encode_query(query)).ravel()
        query_vector = self.vectorizer.transform([query])
        if self.projection is not None:
            return np.asarray(self.vectors @ normalize(self.projection.transform(query_vector))[0]).ravel()
        return (self.vectors @ query_vector.T).toarray().ravel()

    def named_transcript(self, question: str) -> str:
        def words(text):
            return " ".join(re.findall(r"[^\W_]+", text.casefold()))

        phrase = f" {words(question)} "
        query_words = set(phrase.split())
        candidates = []
        for source, rows in self.transcripts.items():
            title = self.blocks[rows[0]].title
            names = [words(part) for part in re.split(r"\s*\|\s*|,\s*|\s+-\s+", title)]
            longest = max((len(name.split()) for name in names if len(name.split()) >= 3 and f" {name} " in phrase), default=0)
            if longest:
                candidates.append((longest, len(query_words & set(words(title).split())), source))
        candidates.sort(reverse=True)
        if candidates and (len(candidates) == 1 or candidates[0][:2] > candidates[1][:2]):
            return candidates[0][2]
        return ""

    def search(self, query: str, *, candidates: int, top_k: int, reranker=None, route="explain", topic="",
               exclude=(), kind="", source="") -> list[Hit]:
        sparse = self.sparse_scores(query)
        dense = self.dense_scores(query)
        terms = set(tokens(query))
        labels = [len(terms & label) for label in self.labels]
        fused = defaultdict(float)
        omitted = {self.metadata[id_] for id_ in exclude if id_ in self.metadata}
        for scores in (sparse + np.asarray(labels) * 1.4, dense):
            ordered = sorted((i for i in np.flatnonzero(scores > 0.01)
                              if i not in omitted and (not kind or self.blocks[i].locator.get("kind") == kind)
                              and (not source or self.blocks[i].source == source)),
                             key=lambda i: (-scores[i], i))[:candidates]
            for rank, row in enumerate(ordered, 1):
                fused[row] += 1 / (60 + rank)

        rows = sorted(fused, key=lambda row: (-fused[row], row))[:candidates]
        preferred_roles = {
            "lab": {"lab"}, "practice": {"pyq", "solution"},
            "numerical": {"slide", "handout", "solution", "textbook"},
            "explain": {"slide", "handout", "textbook", "paper"},
        }.get(route, set())
        if reranker and rows:
            scores = reranker.score(query, [f"{self.blocks[r].title}\n{self.blocks[r].text[:3000]}" for r in rows])
            order = sorted(zip(rows, scores), key=lambda pair: -pair[1])
            ranks = {row: 1 / (60 + rank) for rank, (row, _) in enumerate(order, 1)}
        else:
            ranks = {}

        def score(row):
            block = self.blocks[row]
            topic_bonus = 0.003 if topic and topic.casefold() in block.topic.casefold() else 0
            role_bonus = 0.002 if block.role in preferred_roles else 0
            label_bonus = min(labels[row], 5) * 0.0012
            return fused[row] + ranks.get(row, 0) + topic_bonus + role_bonus + label_bonus

        return [Hit(self.blocks[row], score(row)) for row in sorted(rows, key=lambda r: (-score(r), r))[:top_k]]

    def related(self, block: Evidence, limit: int = 2) -> list[Evidence]:
        index = self.metadata[block.id]
        nearby = []
        if index in self.transcript_positions:
            rows = self.transcripts[block.source]
            position = self.transcript_positions[index]
            for neighbor in (position + 1, position - 1):
                if 0 <= neighbor < len(rows):
                    other = self.blocks[rows[neighbor]]
                    a, b = sorted((block.locator, other.locator), key=lambda loc: loc["start_seconds"])
                    if b["start_seconds"] - a["end_seconds"] <= 10:
                        nearby.append(rows[neighbor])
        for field in ("page", "slide", "cell_index"):
            value = block.locator.get(field)
            if isinstance(value, int):
                positions = self.positions[(block.source, field)]
                nearby.extend(positions[i] for i in (value + 1, value - 1) if i in positions)
                break
        if block.parent_id:
            rows = self.parents[block.parent_id]
            nearby.extend(sorted((i for i in rows if i != index), key=lambda i: (abs(i - index), i)))
        nearby = list(dict.fromkeys(nearby))[:limit]
        return [self.blocks[i] for i in nearby]


class HybridIndex:
    def __init__(self, evidence: list[Evidence], *, embedder=None, reranker=None, cache: Path | None = None):
        self.by_id = {block.id: block for block in evidence}
        self.groups = defaultdict(list)
        for block in self.by_id.values():
            if block.text.strip() or block.assets:
                self.groups[block.course_id].append(block)
        self.courses = {}
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache
        self.initialization = Lock()

    def course(self, course_id: str) -> CourseIndex | None:
        if course_id in self.groups and course_id not in self.courses:
            with self.initialization:
                if course_id not in self.courses:
                    self.courses[course_id] = CourseIndex(self.groups[course_id], self.embedder, self.cache)
        return self.courses.get(course_id)


class SentenceEncoder:
    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device="cpu")
        revision = getattr(self.model[0].auto_model.config, "_commit_hash", None)
        self.name = f"{model}:{revision or 'local'}:documents-v1"

    def _encode(self, method, texts: list[str]) -> np.ndarray:
        return method(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=24)

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(self.model.encode_document, texts)

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode(self.model.encode_query, [query])[0]


class CrossEncoder:
    def __init__(self, model: str):
        from sentence_transformers import CrossEncoder as Transformer

        self.model = Transformer(model, device="cpu")

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        return self.model.predict([(query, text) for text in texts], show_progress_bar=False)
