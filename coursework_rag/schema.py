from dataclasses import asdict, dataclass, field
from typing import Literal


Route = Literal["auto", "explain", "numerical", "practice", "lab", "search"]
Status = Literal["grounded", "partial", "general_only", "clarify", "declined"]


@dataclass(frozen=True)
class Evidence:
    id: str
    course_id: str
    source: str
    role: str
    title: str
    text: str
    locator: dict
    topic: str = ""
    parent_id: str = ""
    assets: tuple[dict, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Evidence":
        return cls(**{**data, "assets": tuple(data.get("assets", ()))})


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class AskRequest:
    course_id: str
    query: str
    route: Route = "auto"
    history: tuple[Message, ...] = ()
    topic: str = ""
    selected_evidence: tuple[str, ...] = ()
    lab_context: str = ""


@dataclass
class AnswerSection:
    question: str
    text: str
    evidence_ids: list[str] = field(default_factory=list)
    kind: Literal["course", "general", "calculation", "gap", "practice"] = "course"


@dataclass
class Answer:
    course_id: str
    route: Route
    status: Status
    sections: list[AnswerSection] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

