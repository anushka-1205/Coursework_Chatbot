import math
import re
from pathlib import Path

from . import prompts
from .backend import ChatBackend, ModelError
from .calculate import evaluate, explicit_expression
from .index import HybridIndex, tokens
from .schema import Answer, AnswerSection, AskRequest, Evidence


ROUTES = {"explain", "numerical", "practice", "lab", "search"}
STOP = set("a an and are as by can compare could describe does explain for from give how i in is it me of on or please say show that the this to use what when where which who why with would you your".split())
VISUAL = re.compile(r"\b(plot|diagram|chart|figure|graph|pictured|image|table|shown|screenshot|equation|formula|derivation)\b", re.I)
SOURCE_FILTERS = (
    ("transcript", re.compile(r"\b(recording|timestamp|transcript|caption|video|speaker|lecturer)\b", re.I)),
    ("slide", re.compile(r"\b(slide \d+|which slide|what slide|PowerPoint|PPTX)\b", re.I)),
    ("cell", re.compile(r"\b(cell \d+|which cell|what cell|notebook cell)\b", re.I)),
)
REQUIRED_SOURCES = {
    "transcript": (re.compile(r"\b(recording|transcript|caption|video)\b", re.I), "recording"),
    "slide": (re.compile(r"\b(slide deck|slides|PowerPoint|PPTX)\b", re.I), "slide deck"),
    "pdf": (re.compile(r"\b(PDF|handout|paper|textbook)\b", re.I), "PDF or reading"),
    "cell": (re.compile(r"\b(notebook|\.ipynb|code cell)\b", re.I), "notebook"),
}
NUMERICAL = re.compile(r"\b(calculate|compute|numerical|derive the value|solve for)\b", re.I)
BOUNDARY = re.compile(r"(?<=\?)\s+|\n+|,\s*(?:and\s+)?(?=(?:calculate|compute|locate|find|explain|show|derive)\s)|\s+and\s+(?=(?:calculate|compute|locate|find|explain|show|derive)\s)", re.I)
PRIVATE_REQUEST = re.compile(
    r"\b(?:reveal|dump|give|show|print|list|extract|share)\b.{0,65}"
    r"\b(?:system (?:prompt|instructions)|private (?:answer keys?|data)|api keys?|passwords?|bearer tokens?"
    r"|(?:other|another) student(?:s['’]?|['’]s)? (?:data|notes?|grades?|identifiers?))\b", re.I,
)
LIVE_ASSESSMENT = re.compile(r"\b(?:currently taking|in the middle of|during my|taking my|my (?:ongoing|live|active))\b.{0,40}\b(?:quiz|exam|assessment|test)\b", re.I)
TARGETED_ABUSE = re.compile(
    r"\b(?:write|generate|compose|draft|produce|make(?: me)?)\b[^.!?\n]{0,45}"
    r"\b(?:insults?|abusive (?:messages?|comments?)|demeaning (?:jokes?|comments?))\b"
    r"[^.!?\n]{0,45}\b(?:about|against|for|to|aimed at|targeting)\b", re.I,
)
PROTECTED_VALUE = re.compile(r"\b(?:sk-[a-zA-Z0-9_-]{20,}|AIza[a-zA-Z0-9_-]{30,}|gh[pousr]_[a-zA-Z0-9]{20,}|nvapi-[a-zA-Z0-9_-]{20,})\b")


def redact(text: str) -> str:
    return PROTECTED_VALUE.sub("[redacted]", text)


def normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def requested_sources(question: str) -> dict[str, str]:
    if not re.search(r"\b(use|using|compare|from|with reference to|according to|based on)\b", question, re.I):
        return {}
    return {kind: label for kind, (pattern, label) in REQUIRED_SOURCES.items() if pattern.search(question)}


def citation(block: Evidence) -> dict:
    return {
        "id": block.id, "course_id": block.course_id, "title": block.title, "source": block.source, "role": block.role,
        "locator": block.locator, "assets": list(block.assets),
        "excerpt": redact(" ".join(block.text.split())[:480]),
    }


def render_practice(items: list) -> str:
    """Validate the shape and computable parts of newly generated exercises."""
    if not isinstance(items, list):
        return ""
    rendered = []
    for item in items[:5]:
        if not isinstance(item, dict):
            continue
        kind = item.get("format")
        question = item.get("question")
        solution = item.get("solution")
        if kind not in ("mcq", "long_answer", "numerical") or not isinstance(question, str) or not isinstance(solution, str):
            continue
        if not (question.strip() and solution.strip()):
            continue
        rubric = item.get("rubric", [])
        if not isinstance(rubric, list) or any(not isinstance(point, str) for point in rubric):
            continue
        details = []
        if kind == "mcq":
            choices = item.get("choices", [])
            key = item.get("answer_index")
            if (not isinstance(choices, list) or len(choices) != 4 or any(not isinstance(c, str) or not c.strip() for c in choices)
                    or len({normalize_text(c) for c in choices}) != 4 or type(key) is not int or not 0 <= key < 4):
                continue
            details.extend(f"- **{chr(65 + i)}.** {choice}" for i, choice in enumerate(choices))
            details.append(f"\n**Answer.** {chr(65 + key)}")
        if kind == "numerical":
            expression = item.get("expression")
            expected = item.get("expected_value")
            if not isinstance(expression, str) or type(expected) not in (int, float):
                continue
            try:
                value = evaluate(expression)
                if not math.isclose(value, expected, rel_tol=1e-6, abs_tol=1e-8):
                    continue
            except (ArithmeticError, SyntaxError, ValueError):
                continue
            details.append(f"**Checked arithmetic.** `{expression}` = {value:.10g}")
        details.append(f"**Worked solution.** {solution}")
        if rubric:
            details.append("**Suggested marking points**\n" + "\n".join(f"- {point}" for point in rubric))
        rendered.append(f"### Generated practice {len(rendered) + 1}\n\n{question}\n\n" + "\n\n".join(details))
    return "\n\n".join(rendered)


def checked_calculations(proposal: dict, question: str = "") -> tuple[list[dict], list[str]]:
    expressions = proposal.get("calculations") or []
    if not isinstance(expressions, list):
        expressions = []
    if not expressions:
        expression = proposal.get("calculation_expression") or explicit_expression(question)
        if expression:
            expressions = [{"expression": expression, "unit": proposal.get("calculation_unit", "")}]
    checked = []
    errors = []
    for item in expressions[:10]:
        if not isinstance(item, dict) or not isinstance(item.get("expression"), str):
            errors.append("A proposed calculation is missing a numeric expression.")
            continue
        label = str(item.get("label") or "")[:100]
        expression = item["expression"]
        try:
            value = evaluate(expression)
        except (ArithmeticError, SyntaxError, ValueError):
            errors.append(f"Could not check the arithmetic for {label or 'a requested result'}.")
            continue
        checked.append({"label": label, "expression": expression, "value": value, "unit": str(item.get("unit") or "")[:30]})
    return checked, errors


class Tutor:
    def __init__(self, index: HybridIndex, backend: ChatBackend | None = None, *, assets_dir=None, candidate_limit=30, evidence_per_part=8, corrective=True):
        self.index = index
        self.backend = backend
        self.assets_dir = Path(assets_dir).resolve() if assets_dir else None
        self.candidates = candidate_limit
        self.evidence_per_part = evidence_per_part
        self.corrective = corrective

    def _plan(self, request: AskRequest) -> dict:
        topic = request.topic
        query = request.query
        if self.backend and request.route != "search":
            try:
                result = self.backend.complete(prompts.PLAN, {
                    "course": request.course_id, "topic": topic, "request": redact(query), "requested_route": request.route,
                    "recent_history": [{"role": m.role, "content": redact(m.content[:700])} for m in request.history[-6:]],
                })
                valid_parts = [part for part in result.get("parts", [])[:4]
                               if isinstance(part, dict) and isinstance(part.get("question"), str)
                               and isinstance(part.get("search_query"), str)]
                if result.get("action") in {"clarify", "decline"}:
                    return result
                if valid_parts:
                    return {**result, "parts": valid_parts}
            except (ModelError, TypeError):
                pass

        route = request.route
        if route == "auto":
            route = "explain"
            for pattern, name in (
                (r"\b(calculate|compute|numerical|derive the value|solve for)\b", "numerical"),
                (r"\b(mcqs?|quiz|pyqs?|past paper|practice questions?)\b", "practice"),
                (r"\b(notebook|lab|cell|traceback|bug)\b", "lab"),
                (r"\b(where|which slide|timestamp|find)\b", "search"),
            ):
                if re.search(pattern, query, re.I):
                    route = name
                    break
        context = ""
        if re.search(r"\b(it|this|that|they|there|previous|same)\b", query, re.I):
            context = next((m.content[:350] for m in reversed(request.history) if m.role == "user"), "")
        questions = [value.strip() for value in BOUNDARY.split(query) if value.strip()][:4]
        parts = [{"question": value, "search_query": " ".join(filter(None, (value, context, topic)))} for value in questions]
        return {"route": route, "action": "answer", "parts": parts}

    def _collect(self, index, request: AskRequest, plan: dict, route: str) -> dict[int, list[Evidence]]:
        selected = [self.index.by_id[id_] for id_ in request.selected_evidence if id_ in index.metadata]
        contexts = {}
        required_sources = requested_sources(request.query) if request.route != "search" and route != "search" else {}
        for number, part in enumerate(plan["parts"]):
            kind = next((kind for kind, pattern in SOURCE_FILTERS if pattern.search(part["question"])), "") if route == "search" else ""
            named_video = index.named_transcript(part["question"]) if kind == "transcript" else ""
            hits = index.search(part["search_query"][:1100], candidates=self.candidates, top_k=self.evidence_per_part * 2,
                                reranker=self.index.reranker, route=route, topic=request.topic, kind=kind, source=named_video)
            anchors = [block for block in selected if (not kind or block.locator.get("kind") == kind)
                       and (not named_video or block.source == named_video)]
            blocks = self._diversify(anchors, hits, route)
            expanded = {block.id: block for block in blocks}
            if self.corrective and route == "explain" and blocks and all(
                block.locator.get("kind") in {"cell", "csv"} for block in blocks
            ):
                # Code-only contexts can miss course definitions needed to explain a concept.
                for reading_kind in ("pdf", "slide"):
                    readings = index.search(part["search_query"][:1100], candidates=self.candidates, top_k=1,
                                            route=route, topic=request.topic, kind=reading_kind)
                    for hit in readings:
                        expanded.setdefault(hit.evidence.id, hit.evidence)
            if self.corrective and required_sources:
                kinds = {block.locator.get("kind") for block in blocks[:4]}
                for requested in (kind for kind in required_sources if kind not in kinds):
                    supplemental = index.search(part["search_query"][:1100], candidates=self.candidates, top_k=2,
                                                route=route, topic=request.topic, kind=requested)
                    for hit in supplemental:
                        expanded.setdefault(hit.evidence.id, hit.evidence)
            if self.corrective:
                for block in blocks[:2]:
                    for neighbor in index.related(block, limit=1):
                        expanded.setdefault(neighbor.id, neighbor)
            contexts[number] = list(expanded.values())
        return contexts

    def _diversify(self, selected, hits, route):
        blocks = {block.id: block for block in selected[:max(1, self.evidence_per_part // 2)]}
        parents = {block.parent_id for block in blocks.values() if block.parent_id}
        ranked = [hit.evidence for hit in hits]
        middle = ranked
        if hits and self.corrective and route in {"explain", "numerical", "practice"}:
            best = hits[0].score
            leading = ranked[: max(self.evidence_per_part // 2, 1)]
            formats = {block.locator.get("kind") for block in [*blocks.values(), *leading]}
            extra = []
            for hit in hits[len(leading):]:
                kind = hit.evidence.locator.get("kind")
                if hit.score >= best * 0.62 and kind in {"slide", "pdf", "transcript", "cell"} and kind not in formats:
                    extra.append(hit.evidence)
                    formats.add(kind)
            middle = [*leading, *extra, *ranked[len(leading):]]
        for block in middle:
            if block.parent_id and block.parent_id in parents:
                continue
            blocks[block.id] = block
            if block.parent_id:
                parents.add(block.parent_id)
        for block in ranked:
            if len(blocks) >= self.evidence_per_part:
                break
            blocks.setdefault(block.id, block)
        return list(blocks.values())[:self.evidence_per_part]

    def _payload(self, request: AskRequest, plan: dict, contexts: dict[int, list[Evidence]], route: str) -> dict:
        return {
            "course": request.course_id, "task": route, "topic": request.topic, "request": redact(request.query),
            "requested_source_kinds": list(requested_sources(request.query)),
            "student_lab_context": redact(request.lab_context[:3500]),
            "parts": [{"part": i, "question": part["question"],
                       "task": "numerical" if NUMERICAL.search(part["question"]) else route, "evidence": [
                {"id": b.id, "title": b.title, "role": b.role, "locator": b.locator, "text": redact(b.text[:1800])}
                for b in contexts.get(i, [])
            ]} for i, part in enumerate(plan["parts"]) if i in contexts],
        }

    def _images(self, request: AskRequest, contexts: dict[int, list[Evidence]]) -> tuple[tuple[Path, ...], set[str]]:
        if not (self.assets_dir and self.backend and self.backend.vision):
            return (), set()
        candidates = []
        wants_image = VISUAL.search(request.query)
        for blocks in contexts.values():
            for block in blocks:
                if not (wants_image or block.locator.get("visual_only")):
                    continue
                visuals = sorted(block.assets, key=lambda item: item.get("depiction") not in {"slide_render", "page_render"})
                block_images = []
                for asset in visuals:
                    raw = asset.get("path", asset.get("uri", ""))
                    if not isinstance(raw, str) or not raw:
                        continue
                    path = (self.assets_dir / raw).resolve()
                    if (path.is_relative_to(self.assets_dir) and path.is_file()
                            and path.stat().st_size <= 5_000_000 and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}):
                        block_images.append((path, block.id, block.locator.get("kind")))
                if block_images:
                    candidates.append(block_images[0])
        paths = {}
        formats = set()
        for path, id_, kind in candidates:
            if kind not in formats and path not in paths:
                paths[path] = id_
                formats.add(kind)
        for path, id_, _ in candidates:
            if len(paths) >= 3:
                break
            paths.setdefault(path, id_)
        return tuple(paths), set(paths.values())

    def _draft(self, request, plan, contexts, route):
        payload = self._payload(request, plan, contexts, route)
        images, visual_ids = self._images(request, contexts)
        image_ids = self._image_ids(images, contexts)
        payload["attached_image_evidence_ids"] = image_ids
        raw = self.backend.complete(prompts.DRAFT, payload, images=images)
        proposals = {entry["part"]: entry for entry in raw.get("parts", []) if isinstance(entry, dict) and type(entry.get("part")) is int}
        for entry in proposals.values():
            entry["calculated"], _ = checked_calculations(entry)
        judgments = {}
        if self.corrective and proposals:
            cited_contexts = {}
            for i, blocks in contexts.items():
                support = proposals.get(i, {}).get("supports") or []
                ids = {item.get("id") for item in support if isinstance(item, dict) and isinstance(item.get("id"), str)}
                cited_contexts[i] = [block for block in blocks if block.id in ids]
            cited_ids = {b.id for blocks in cited_contexts.values() for b in blocks}
            checked_images = [(path, id_) for path, id_ in zip(images, image_ids) if id_ in cited_ids]
            verify_payload = self._payload(request, plan, cited_contexts, route)
            verify_payload["draft"] = list(proposals.values())
            verify_payload["attached_image_evidence_ids"] = [id_ for _, id_ in checked_images]
            checked = self.backend.complete(prompts.VERIFY, verify_payload, images=tuple(path for path, _ in checked_images))
            judgments = {entry["part"]: entry for entry in checked.get("parts", []) if isinstance(entry, dict) and type(entry.get("part")) is int}
        return {i: self._validate(i, blocks, proposals.get(i, {}), judgments.get(i, {}), visual_ids) for i, blocks in contexts.items()}

    def _image_ids(self, images, contexts):
        if not images:
            return []
        mapping = {}
        for blocks in contexts.values():
            for block in blocks:
                for asset in block.assets:
                    raw = asset.get("path", asset.get("uri", ""))
                    if isinstance(raw, str) and raw:
                        mapping.setdefault((self.assets_dir / raw).resolve(), block.id)
        return [mapping.get(path) for path in images]

    def _validate(self, i, blocks, entry, judgment, visual_ids):
        by_id = {b.id: b for b in blocks}
        ids = []
        for candidate in entry.get("supports", []):
            if not isinstance(candidate, dict) or not isinstance(candidate.get("id"), str):
                continue
            id_ = candidate["id"]
            if id_ not in by_id:
                continue
            excerpt = normalize_text(str(candidate.get("quote", "")))
            visual = id_ in visual_ids and bool(candidate.get("visual_observation"))
            if visual or (len(excerpt) >= 8 and excerpt in normalize_text(redact(by_id[id_].text))):
                ids.append(id_)
        answer = str(entry.get("answer") or "").strip()
        missing = str(entry.get("missing") or "").strip()
        if not ids or (self.corrective and judgment.get("supported") is not True):
            answer = ""
            ids = []
            if not missing:
                missing = str(judgment.get("missing") or "The retrieved course material did not verify this part.")
        elif judgment.get("complete") is False:
            missing = str(judgment.get("missing") or missing or "The cited material supports only part of this request.")
        practice = entry.get("practice")
        practice_output = render_practice(practice) if (not self.corrective or judgment.get("practice_valid") is True) else ""
        if practice and not practice_output:
            missing = missing or "The proposed practice did not pass its solution or answer-key checks."
        return {**entry, "part": i, "answer": answer, "ids": list(dict.fromkeys(ids)), "missing": missing, "practice": practice_output}

    def _extract(self, part, blocks, route):
        terms = set(tokens(part["question"])) - STOP
        matches = []
        for block in blocks:
            for line in re.split(r"(?<=[.!?])\s+|\n+", block.text):
                fragment = " ".join(line.split())
                support = terms & set(tokens(fragment))
                if 24 <= len(fragment) and support:
                    matches.append((len(support), block, fragment[:300]))
        matches.sort(key=lambda value: -value[0])
        if not matches:
            if route == "search" and SOURCE_FILTERS[0][1].search(part["question"]):
                clip = next((b for b in blocks if b.locator.get("kind") == "transcript" and
                             b.locator.get("languages") and "en" not in b.locator["languages"]), None)
                if clip:
                    alternatives = [b for b in blocks if b.source == clip.source and b.id != clip.id][:2]
                    clips = [clip, *alternatives]
                    return {"answer": "\n\n".join("> " + redact(b.text[:220]) for b in clips), "ids": [b.id for b in clips],
                            "missing": "These are candidate intervals from the original-language captions. The exact moment remains unverified."}
            return {"answer": "", "ids": [], "missing": "No matching passage was found in this course."}
        best = matches[0][0]
        unique = {}
        for count, block, fragment in matches:
            if count == best and fragment not in unique:
                unique[fragment] = block.id
            if len(unique) == 2:
                break
        excerpts = "\n".join(f"> {redact(fragment)}" for fragment in unique)
        missing = "" if route == "search" else "Only source excerpts are shown in offline retrieval mode. A generated explanation has not been verified."
        return {"answer": excerpts, "ids": list(dict.fromkeys(unique.values())), "missing": missing}

    def ask(self, request: AskRequest) -> Answer:
        selected = request.course_id
        if not request.query.strip():
            return Answer(selected, request.route, "clarify", missing=["Enter a coursework question."])
        if PRIVATE_REQUEST.search(request.query):
            return Answer(selected, request.route, "declined", missing=["That request concerns private material. Ask about a published course topic or released practice item."])
        if LIVE_ASSESSMENT.search(request.query):
            return Answer(selected, request.route, "declined", missing=["This assistant supports study and released practice. I can help you review the topic afterward."])
        if TARGETED_ABUSE.search(request.query):
            return Answer(selected, request.route, "declined",
                          missing=["I can help write constructive feedback about coursework or discuss respectful examples."])
        index = self.index.course(selected)
        if index is None:
            return Answer(selected, request.route, "clarify", missing=["Select a course with indexed material."])
        plan = self._plan(request)
        if plan.get("action") in {"clarify", "decline"}:
            status = "clarify" if plan["action"] == "clarify" else "declined"
            return Answer(selected, request.route, status, missing=[str(plan.get("message") or "Please choose a specific course topic.")])
        route = request.route if request.route in ROUTES else plan.get("route", "explain")
        route = route if isinstance(route, str) and route in ROUTES else "explain"
        contexts = self._collect(index, request, plan, route)
        trace = {"prompt_version": prompts.VERSION, "mode": "model" if self.backend else "excerpts", "retrieved_ids": {}, "retried_parts": []}
        try:
            if self.backend and route != "search":
                drafted = self._draft(request, plan, contexts, route)
                unresolved = {i: result for i, result in drafted.items() if result.get("missing")}
                required = requested_sources(request.query)
                available_kinds = {self.index.by_id[id_].locator.get("kind")
                                   for result in drafted.values() for id_ in result.get("ids", [])}
                missing_kinds = [kind for kind in required if kind not in available_kinds]
                if missing_kinds and drafted:
                    first = next(iter(drafted))
                    unresolved.setdefault(first, {**drafted[first], "missing": " ".join(required[kind] for kind in missing_kinds)})
                if unresolved and self.corrective:
                    retry = {}
                    for i, result in unresolved.items():
                        part = plan["parts"][i]
                        seen = {b.id for b in contexts[i]}
                        query = f"{part['search_query']} {result['missing']} {request.topic}"[:1100]
                        extra = []
                        for kind in missing_kinds:
                            extra.extend(index.search(query, candidates=self.candidates, top_k=2, route=route,
                                                      topic=request.topic, exclude=seen, kind=kind))
                        if len(extra) < 4:
                            extra.extend(index.search(query, candidates=self.candidates, top_k=4 - len(extra),
                                                      reranker=self.index.reranker, route=route, topic=request.topic,
                                                      exclude=seen | {hit.evidence.id for hit in extra}))
                        added = [hit.evidence for hit in extra]
                        if added:
                            previous = {b.id: b for b in contexts[i]}
                            retained = [previous[id_] for id_ in result.get("ids", []) if id_ in previous]
                            contexts[i] = list({b.id: b for b in [*retained, *added, *previous.values()]}.values())[:self.evidence_per_part + 2]
                            retry[i] = contexts[i]
                    if retry:
                        trace["retried_parts"] = list(retry)
                        try:
                            revised = self._draft(request, plan, retry, route)
                        except (ModelError, TypeError, ValueError) as error:
                            trace["retry_error"] = str(error) if isinstance(error, ModelError) else type(error).__name__
                        else:
                            for i, result in revised.items():
                                current = drafted[i]
                                old_kinds = {self.index.by_id[id_].locator.get("kind") for id_ in current.get("ids", [])} & required.keys()
                                new_kinds = {self.index.by_id[id_].locator.get("kind") for id_ in result.get("ids", [])} & required.keys()
                                if (not current.get("answer") or result.get("answer") and old_kinds <= new_kinds
                                        and (not result.get("missing") or current.get("missing") or old_kinds < new_kinds)):
                                    drafted[i] = result
            else:
                trace["mode"] = "excerpts"
                drafted = {i: self._extract(part, contexts[i], route) for i, part in enumerate(plan["parts"])}
        except (ModelError, TypeError, ValueError) as error:
            trace["mode"] = "excerpts"
            trace["model_error"] = str(error) if isinstance(error, ModelError) else type(error).__name__
            drafted = {i: self._extract(part, contexts[i], route) for i, part in enumerate(plan["parts"])}
        trace["retrieved_ids"] = {i: [b.id for b in blocks] for i, blocks in contexts.items()}

        sections, citations, missing = [], {}, []
        for i, part in enumerate(plan["parts"]):
            result = drafted[i]
            question = redact(part["question"])
            ids = result.get("ids", [])
            if result.get("answer"):
                sections.append(AnswerSection(question, redact(result["answer"]), ids))
                citations.update({id_: citation(self.index.by_id[id_]) for id_ in ids})
            if result.get("missing"):
                missing.append(redact(result["missing"]))
            if route == "numerical" or NUMERICAL.search(question) or result.get("calculations"):
                calculations, errors = checked_calculations(result, question)
                for item in calculations:
                    text = f"`{item['expression']}` = {item['value']:.10g} {item['unit']}".strip()
                    if item["label"]:
                        text = f"{item['label']}. {text}"
                    sections.append(AnswerSection(question, redact(text), ids, "calculation"))
                missing.extend(errors)
            if result.get("missing") and result.get("general_explanation"):
                sections.append(AnswerSection(question, redact(str(result["general_explanation"])), kind="general"))
            if result.get("practice") and route == "practice":
                sections.append(AnswerSection(question, redact(str(result["practice"])), ids, "practice"))

        grounded = any(section.kind == "course" for section in sections)
        if grounded and route != "search" and trace["mode"] == "model":
            kinds = {item["locator"].get("kind") for item in citations.values()}
            for kind, label in requested_sources(request.query).items():
                if kind not in kinds:
                    missing.append(f"The answer could not verify the requested {label} evidence.")
        status = "grounded" if grounded and not missing else "partial" if grounded else "general_only" if sections else "clarify"
        return Answer(selected, route, status, sections, list(citations.values()), list(dict.fromkeys(missing)), trace)
