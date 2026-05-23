from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class EdgeType(str, Enum):
    SEQUENTIAL = "sequential"
    SEMANTIC = "semantic"
    HIERARCHICAL = "hierarchical"
    REFERENCE = "reference"


@dataclass(slots=True)
class Document:
    document_id: str
    source: Path | str
    title: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Node:
    node_id: str
    document_id: str
    text: str
    kind: str = "chunk"
    index: int = 0
    section_title: str | None = None
    page_number: int | None = None
    parent_id: str | None = None
    prev_node_id: str | None = None
    next_node_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Edge:
    source_id: str
    target_id: str
    edge_type: EdgeType
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Candidate:
    node_id: str
    score: float
    source: str
    details: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class QueryPlan:
    query: str
    intent: str
    seed_limit: int
    max_hops: int
    token_budget: int
    relevance_threshold: float
    topic_drift_threshold: float


@dataclass(slots=True)
class TraversalHit:
    node_id: str
    score: float
    hop: int
    path: tuple[str, ...]
    reasons: tuple[str, ...] = ()


@dataclass(slots=True)
class ContextBundle:
    query: str
    nodes: list[Node]
    hits: list[TraversalHit]
    text: str
    token_count: int


@dataclass(slots=True)
class QueryResponse:
    query: str
    answer: str
    context: ContextBundle
    citations: list[str]
