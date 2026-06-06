"""Structured research plan.

Replaces free-text plan output with a machine-readable format that
the researcher can execute step-by-step.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PlanItem:
    """A single item in the research plan."""

    question: str
    search_queries: list[str] = field(default_factory=list)
    source_types: list[str] = field(default_factory=list)
    status: str = "pending"  # pending | in_progress | done | blocked
    sources_found: list[str] = field(default_factory=list)
    findings: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlanItem:
        return cls(
            question=str(data.get("question", "")),
            search_queries=list(data.get("search_queries", [])),
            source_types=list(data.get("source_types", [])),
            status=str(data.get("status", "pending")),
            sources_found=list(data.get("sources_found", [])),
            findings=str(data.get("findings", "")),
        )


@dataclass
class ResearchPlan:
    """Complete research plan."""

    core_question: str
    items: list[PlanItem]
    expected_output: str = ""

    @property
    def pending_items(self) -> list[PlanItem]:
        return [i for i in self.items if i.status == "pending"]

    @property
    def done_items(self) -> list[PlanItem]:
        return [i for i in self.items if i.status == "done"]

    @property
    def progress(self) -> float:
        if not self.items:
            return 1.0
        return len(self.done_items) / len(self.items)

    def mark_done(self, question: str, findings: str = "") -> None:
        for item in self.items:
            if item.question == question:
                item.status = "done"
                item.findings = findings
                return

    def to_dict(self) -> dict[str, Any]:
        return {
            "core_question": self.core_question,
            "items": [i.to_dict() for i in self.items],
            "expected_output": self.expected_output,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ResearchPlan:
        return cls(
            core_question=str(data.get("core_question", "")),
            items=[PlanItem.from_dict(i) for i in data.get("items", [])],
            expected_output=str(data.get("expected_output", "")),
        )
