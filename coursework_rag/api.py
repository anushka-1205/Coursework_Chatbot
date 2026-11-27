import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .corpus import open_tutor, read_index
from .schema import AskRequest, Message, Route
from .source_files import SourceFiles
from .tutor import Tutor, citation


class TurnBody(BaseModel):
    role: str
    content: str = Field(min_length=1, max_length=5000)


class AskBody(BaseModel):
    course_id: str = Field(min_length=1, max_length=100)
    query: str = Field(min_length=1, max_length=5000)
    route: Route = "auto"
    history: list[TurnBody] = Field(default_factory=list, max_length=12)
    topic: str = Field(default="", max_length=200)
    selected_evidence: list[str] = Field(default_factory=list, max_length=8)
    lab_context: str = Field(default="", max_length=10_000)


def create_app(runtime: Path, tutor: Tutor | None = None, *, study_workspace: bool | None = None) -> FastAPI:
    web = Path(__file__).resolve().parents[1] / "web" / "dist"
    if study_workspace is None:
        study_workspace = (web / "index.html").is_file()
    if study_workspace:
        from .studio import COOKIE, install_studio

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if study_workspace:
                app.state.lab.close()

    app = FastAPI(title="Thapar Coursework Assistant", version="1.0.0", lifespan=lifespan)
    metadata = read_index(runtime)
    engine = tutor or open_tutor(runtime, metadata=metadata)
    originals = SourceFiles(runtime, metadata)
    token = os.getenv("COURSEWORK_API_TOKEN", "")

    def authorize(request: Request, authorization: Annotated[str | None, Header()] = None):
        actual = (authorization or "").encode()
        if token and not secrets.compare_digest(actual, f"Bearer {token}".encode()):
            if not study_workspace or not app.state.workspace.user(request.cookies.get(COOKIE)):
                raise HTTPException(401, "Authentication required")

    @app.get("/api/health")
    def health():
        return {"ready": bool(engine.index.groups), "answer_mode": "model" if engine.backend else "excerpts",
                "embedding": getattr(engine.index.embedder, "name", "char-tfidf-svd"),
                "reranking": engine.index.reranker is not None,
                "demo_lessons": os.getenv("COURSEWORK_DEMO_LESSONS") == "1"}

    @app.get("/api/courses", dependencies=[Depends(authorize)])
    def courses():
        return [{"id": id_, "blocks": len(blocks), "topics": sorted({b.topic for b in blocks if b.topic})}
                for id_, blocks in sorted(engine.index.groups.items()) if id_ != "unassigned"]

    @app.post("/api/ask", dependencies=[Depends(authorize)])
    def ask(body: AskBody, response: Response):
        if body.course_id not in engine.index.groups or body.course_id == "unassigned":
            raise HTTPException(404, "Unknown course")
        if any(turn.role not in {"user", "assistant"} for turn in body.history):
            raise HTTPException(422, "History roles must be user or assistant")
        request = AskRequest(body.course_id, body.query, body.route,
                             tuple(Message(turn.role, turn.content) for turn in body.history),
                             body.topic, tuple(body.selected_evidence), body.lab_context)
        result = engine.ask(request).to_dict()
        result["trace"] = {key: value for key, value in result["trace"].items() if key in {"mode", "prompt_version"}}
        response.headers["Cache-Control"] = "no-store"
        return result

    def block_for(course_id, evidence_id):
        block = engine.index.by_id.get(evidence_id)
        if course_id == "unassigned" or block is None or block.course_id != course_id:
            raise HTTPException(404, "Course source not found")
        return block

    @app.get("/api/courses/{course_id}/evidence/{evidence_id}", dependencies=[Depends(authorize)])
    def preview(course_id: str, evidence_id: str):
        return citation(block_for(course_id, evidence_id))

    @app.get("/api/courses/{course_id}/evidence/{evidence_id}/original", dependencies=[Depends(authorize)])
    def original(course_id: str, evidence_id: str):
        block = block_for(course_id, evidence_id)
        member = block.locator.get("video_path") or block.source
        path = originals.resolve(member)
        if path is None and member != block.source:
            member = block.source
            path = originals.resolve(member)
        if path is None:
            raise HTTPException(404, "Original source unavailable")
        disposition = "inline" if path.suffix.lower() in {".pdf", ".mp4"} else "attachment"
        return FileResponse(path, filename=Path(member).name, content_disposition_type=disposition,
                            headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private"})

    @app.get("/api/courses/{course_id}/evidence/{evidence_id}/assets/{asset_index}", dependencies=[Depends(authorize)])
    def asset(course_id: str, evidence_id: str, asset_index: int):
        block = block_for(course_id, evidence_id)
        if not engine.assets_dir or not 0 <= asset_index < len(block.assets):
            raise HTTPException(404, "Source preview unavailable")
        name = block.assets[asset_index].get("path")
        if not name:
            raise HTTPException(404, "Source preview unavailable")
        path = (engine.assets_dir / name).resolve()
        if not path.is_relative_to(engine.assets_dir) or not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
            raise HTTPException(404, "Source preview unavailable")
        return FileResponse(path, headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private"})

    if study_workspace:
        install_studio(app, runtime, engine, originals, authorize)
        if (web / "index.html").is_file():
            app.mount("/", StaticFiles(directory=web, html=True), name="student-workspace")
    return app
