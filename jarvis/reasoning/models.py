"""Data structures, approved relation mappings, and config for symbolic reasoning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..models import Triple, utc_now

DEFAULT_IS_A_RELATIONS: frozenset[str] = frozenset(
    {
        "is_a",
        "is_type_of",
        "classified_as",
        "type_of",
        "is_subclass_of",
        "is_form_of",
    }
)

DEFAULT_PART_OF_RELATIONS: frozenset[str] = frozenset(
    {
        "part_of",
        "is_part_of",
        "component_of",
        "is_core_part_of",
    }
)

DEFAULT_HAS_PROPERTY_RELATIONS: frozenset[str] = frozenset(
    {
        "has",
        "has_advantage",
        "has_architecture",
        "has_block_length",
        "has_capability",
        "has_clock_rate",
        "has_code_rate",
        "has_complexity",
        "has_cost",
        "has_data_bit",
        "has_distance",
        "has_generator_matrix",
        "has_goal",
        "has_hamming_distance",
        "has_integer_range",
        "has_length",
        "has_message_length",
        "has_minimum_distance",
        "has_network_topology",
        "has_objective",
        "has_output",
        "has_parameter",
        "has_parity_bit",
        "has_parity_check_matrix",
        "has_physical_topology",
        "has_practical_performance_gain_of",
        "has_property",
        "has_rate",
        "has_reach",
        "has_running_time",
        "has_size",
        "has_space_requirement",
        "has_speed",
        "has_time_requirement",
        "has_transmission_speed",
    }
)

DEFAULT_SYMMETRIC_RELATIONS: frozenset[str] = frozenset(
    {
        "alternative_to",
        "connected_to",
        "contrasts_with",
        "differs_from",
        "distinct_from",
        "equivalent_to",
        "interacts_with",
        "interconnected_with",
        "opposite_of",
        "synonymous_with",
    }
)

DEFAULT_NEGATIVE_PREFIXES: tuple[str, ...] = ("not_", "cannot_", "lacks_")

DEFAULT_REASONING_ANTONYMS: dict[str, frozenset[str]] = {
    "is_a": frozenset({"is_not_a", "not_is_a"}),
    "is_not_a": frozenset({"is_a"}),
    "part_of": frozenset({"not_part_of"}),
    "not_part_of": frozenset({"part_of"}),
    "has": frozenset({"lacks"}),
    "has_property": frozenset({"lacks"}),
    "lacks": frozenset({"has", "has_property", "contains"}),
    "equivalent_to": frozenset({"distinct_from", "differs_from", "opposite_of"}),
    "distinct_from": frozenset({"equivalent_to", "synonymous_with"}),
    "differs_from": frozenset({"equivalent_to", "synonymous_with"}),
    "synonymous_with": frozenset({"opposite_of", "distinct_from", "differs_from"}),
    "opposite_of": frozenset({"equivalent_to", "synonymous_with"}),
}

RULE_IS_A = "is_a_transitivity"
RULE_PART_OF = "part_of_transitivity"
RULE_HAS_PROPERTY = "has_property_inheritance"
RULE_SYMMETRIC = "symmetric"


@dataclass
class ReasoningConfig:
    """Configuration controlling symbolic forward chaining and relation mappings."""

    enabled: bool = True
    enable_is_a_transitivity: bool = True
    enable_part_of_transitivity: bool = True
    enable_has_property_inheritance: bool = True
    enable_symmetric: bool = True
    max_depth: int = 3
    max_derived_facts: int | None = 5000
    confidence_decay: float = 0.85
    is_a_relations: frozenset[str] = DEFAULT_IS_A_RELATIONS
    part_of_relations: frozenset[str] = DEFAULT_PART_OF_RELATIONS
    has_property_relations: frozenset[str] = DEFAULT_HAS_PROPERTY_RELATIONS
    symmetric_relations: frozenset[str] = DEFAULT_SYMMETRIC_RELATIONS
    functional_relations: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        if self.max_derived_facts is not None and self.max_derived_facts < 0:
            raise ValueError("max_derived_facts must be non-negative or None")
        if not (0.0 < self.confidence_decay <= 1.0):
            raise ValueError("confidence_decay must be in (0.0, 1.0]")
        self.is_a_relations = frozenset(self.is_a_relations)
        self.part_of_relations = frozenset(self.part_of_relations)
        self.has_property_relations = frozenset(self.has_property_relations)
        self.symmetric_relations = frozenset(self.symmetric_relations)
        self.functional_relations = frozenset(self.functional_relations)

    def to_dict(self) -> dict[str, Any]:
        """Serialize reasoning configuration without any secrets."""
        return {
            "enabled": bool(self.enabled),
            "enable_is_a_transitivity": bool(self.enable_is_a_transitivity),
            "enable_part_of_transitivity": bool(self.enable_part_of_transitivity),
            "enable_has_property_inheritance": bool(self.enable_has_property_inheritance),
            "enable_symmetric": bool(self.enable_symmetric),
            "max_depth": int(self.max_depth),
            "max_derived_facts": (
                int(self.max_derived_facts)
                if self.max_derived_facts is not None
                else None
            ),
            "confidence_decay": float(self.confidence_decay),
            "is_a_relations": sorted(self.is_a_relations),
            "part_of_relations": sorted(self.part_of_relations),
            "has_property_relations": sorted(self.has_property_relations),
            "symmetric_relations": sorted(self.symmetric_relations),
            "functional_relations": sorted(self.functional_relations),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ReasoningConfig:
        """Reconstruct ReasoningConfig from deserialized metadata."""
        if not data:
            return cls()
        max_df = data.get("max_derived_facts", 5000)
        return cls(
            enabled=bool(data.get("enabled", True)),
            enable_is_a_transitivity=bool(data.get("enable_is_a_transitivity", True)),
            enable_part_of_transitivity=bool(data.get("enable_part_of_transitivity", True)),
            enable_has_property_inheritance=bool(
                data.get("enable_has_property_inheritance", True)
            ),
            enable_symmetric=bool(data.get("enable_symmetric", True)),
            max_depth=int(data.get("max_depth", 3)),
            max_derived_facts=int(max_df) if max_df is not None else None,
            confidence_decay=float(data.get("confidence_decay", 0.85)),
            is_a_relations=(
                frozenset(data["is_a_relations"])
                if "is_a_relations" in data
                else DEFAULT_IS_A_RELATIONS
            ),
            part_of_relations=(
                frozenset(data["part_of_relations"])
                if "part_of_relations" in data
                else DEFAULT_PART_OF_RELATIONS
            ),
            has_property_relations=(
                frozenset(data["has_property_relations"])
                if "has_property_relations" in data
                else DEFAULT_HAS_PROPERTY_RELATIONS
            ),
            symmetric_relations=(
                frozenset(data["symmetric_relations"])
                if "symmetric_relations" in data
                else DEFAULT_SYMMETRIC_RELATIONS
            ),
            functional_relations=frozenset(data.get("functional_relations", ())),
        )


@dataclass
class DerivedFact:
    """A derived conclusion stored separately from explicit graph edges."""

    subject: str
    relation: str
    object: str
    confidence: float
    rule: str
    depth: int
    parent_keys: tuple[tuple[str, str, str], ...]
    source_edge_keys: tuple[tuple[str, str, str], ...]
    created_at: float = field(default_factory=utc_now)
    updated_at: float = field(default_factory=utc_now)

    @property
    def key(self) -> tuple[str, str, str]:
        """Canonical (subject, relation, object) identifier for this derived fact."""
        return (self.subject, self.relation, self.object)

    def to_triple(
        self,
        *,
        subject_label: str | None = None,
        object_label: str | None = None,
    ) -> Triple:
        """Convert this derived fact to a Triple for downstream presentation."""
        return Triple(
            subject=subject_label or self.subject,
            relation=self.relation,
            object=object_label or self.object,
            confidence=self.confidence,
            source_text=f"derived:{self.rule}(depth={self.depth})",
        )


@dataclass
class InferenceConflict:
    """Record of an override or conflict encountered during symbolic reasoning."""

    subject: str
    relation: str
    object: str
    reason: str
    resolution: str
    conflicting_facts: list[dict[str, Any]] = field(default_factory=list)
    timestamp: float = field(default_factory=utc_now)


@dataclass
class ExplanationStep:
    """Recursive node in an explanation tree tracing a fact to stored premises."""

    fact_key: tuple[str, str, str]
    subject_label: str
    relation: str
    object_label: str
    status: str  # "stored" | "derived"
    rule: str | None = None
    depth: int = 0
    confidence: float = 1.0
    source_texts: list[str] = field(default_factory=list)
    premises: list[ExplanationStep] = field(default_factory=list)


@dataclass
class FactExplanation:
    """Full derivation explanation for a stored or derived fact."""

    fact_key: tuple[str, str, str]
    subject_label: str
    relation: str
    object_label: str
    status: str  # "stored" | "derived" | "not_found"
    rule: str | None = None
    depth: int = 0
    confidence: float = 0.0
    root: ExplanationStep | None = None
    source_edges: list[tuple[str, str, str]] = field(default_factory=list)
    source_sentences: list[dict[str, Any]] = field(default_factory=list)
    formatted: str = ""


@dataclass(frozen=True)
class ReasoningRunResult:
    """Telemetry returned by a symbolic forward-chaining execution."""

    derived_count: int
    counts_by_rule: dict[str, int]
    conflict_count: int
    override_count: int
    elapsed_seconds: float
    truncated: bool = False
