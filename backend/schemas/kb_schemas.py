"""Structured outputs for the knowledge-base compiler (``backend.kb_compiler``).

The compiler is a deterministic, code-orchestrated pipeline (not a tool-calling agent): each phase is
a single LLM call that returns one of these Pydantic models via ``Agent(output_type=...)``. Mirrors
OpenKB's compile pipeline (summary -> plan -> per-page generation -> summary rewrite), adapted to our
title-based ``[[wikilinks]]`` and ArcadeDB graph.
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

# OpenKB's entity vocabulary (openkb config `entity_types`); the page's entity kind must be one of these.
_ENTITY_TYPES = ("person", "organization", "place", "product", "work", "event", "other")


class SummaryDraft(BaseModel):
    """A per-source summary page (phase 1) or its rewrite (phase 4)."""

    description: str = Field(description="One sentence (< 100 chars) describing the document.")
    content: str = Field(description="The summary body in Markdown, with [[Title]] wikilinks.")


class KbConceptOut(BaseModel):
    """One concept page emitted by the single master-synthesis call."""

    title: str = Field(description="The concept's page title.")
    description: str = Field(default="", description="One sentence (< 100 chars) defining it.")
    content: str = Field(default="", description="Markdown body, with [[Title]] wikilinks.")
    sources: list[str] = Field(
        default_factory=list, description="Titles of the source documents this concept draws from."
    )


class KbEntityOut(BaseModel):
    """One entity page emitted by the master-synthesis call (concept + a validated type)."""

    title: str
    type: str = "other"
    description: str = ""
    content: str = ""
    sources: list[str] = Field(default_factory=list)

    @field_validator("type")
    @classmethod
    def _check_type(cls, v: str) -> str:
        v = (v or "other").strip().lower()
        return v if v in _ENTITY_TYPES else "other"


class KbSynthesis(BaseModel):
    """The single master-synthesis output: the concept + entity 'learnings' across all summaries."""

    concepts: list[KbConceptOut] = Field(default_factory=list)
    entities: list[KbEntityOut] = Field(default_factory=list)
