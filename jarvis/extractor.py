"""Triple extraction using an LLM with deterministic regex fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from .llm import CallableLLMClient, LLMClient, LLMDailyQuotaError
from .models import Triple, clamp_unit, normalize_relation

_EXTRACTION_SYSTEM_PROMPT = (
    "You extract atomic knowledge-graph triples from text. "
    "Use short noun phrases in singular form for every subject and object "
    '(e.g., "tree" instead of "Nodes in a tree" or "Trees", "binary tree" instead of "Binary trees"). '
    "Keep the exact term or abbreviation used in the text; do NOT substitute synonyms or expand abbreviations "
    '(e.g., keep "RAM" or "ADT" if the text uses them). '
    "Respond ONLY with a JSON array of objects, each having keys: "
    '"subject" (string), "relation" (concise snake_case string), "object" (string), '
    '"confidence" (float in 0..1), and "negated" (boolean).'
)

_LEADING_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n;]+|,\s+and\s+")

_VERB_CANONICAL: dict[str, str] = {
    "build": "built",
    "builds": "built",
    "built": "built",
    "cause": "causes",
    "caused": "causes",
    "causes": "causes",
    "contain": "contains",
    "contained": "contains",
    "contains": "contains",
    "create": "created",
    "created": "created",
    "creates": "created",
    "design": "designed",
    "designed": "designed",
    "designs": "designed",
    "develop": "developed",
    "developed": "developed",
    "develops": "developed",
    "dislike": "dislikes",
    "disliked": "dislikes",
    "dislikes": "dislikes",
    "distrust": "distrusts",
    "distrusted": "distrusts",
    "distrusts": "distrusts",
    "found": "founded",
    "founded": "founded",
    "founds": "founded",
    "hate": "hates",
    "hated": "hates",
    "hates": "hates",
    "invent": "invented",
    "invented": "invented",
    "invents": "invented",
    "know": "knows",
    "knew": "knows",
    "knows": "knows",
    "lack": "lacks",
    "lacked": "lacks",
    "lacks": "lacks",
    "lead": "leads",
    "leads": "leads",
    "led": "leads",
    "like": "likes",
    "liked": "likes",
    "likes": "likes",
    "love": "loves",
    "loved": "loves",
    "loves": "loves",
    "manage": "manages",
    "managed": "manages",
    "manages": "manages",
    "oppose": "opposes",
    "opposed": "opposes",
    "opposes": "opposes",
    "own": "owns",
    "owned": "owns",
    "owns": "owns",
    "power": "powers",
    "powered": "powers",
    "powers": "powers",
    "prefer": "prefers",
    "preferred": "prefers",
    "prefers": "prefers",
    "prevent": "prevents",
    "prevented": "prevents",
    "prevents": "prevents",
    "study": "studies",
    "studied": "studies",
    "studies": "studies",
    "support": "supports",
    "supported": "supports",
    "supports": "supports",
    "teach": "teaches",
    "taught": "teaches",
    "teaches": "teaches",
    "treat": "treats",
    "treated": "treats",
    "treats": "treats",
    "trust": "trusts",
    "trusted": "trusts",
    "trusts": "trusts",
    "use": "uses",
    "used": "uses",
    "uses": "uses",
    "write": "wrote",
    "writes": "wrote",
    "wrote": "wrote",
    "author": "authored",
    "authored": "authored",
    "authors": "authored",
}

_KNOWN_VERBS_PATTERN = "|".join(sorted(_VERB_CANONICAL.keys(), key=len, reverse=True))


@dataclass(frozen=True)
class _RegexRule:
    pattern: re.Pattern[str]
    relation_builder: Callable[[re.Match[str]], str]
    negated: bool = False


def _clean_entity(raw: str) -> str:
    cleaned = " ".join(raw.strip().split()).strip(".,;:!?\"'`")
    cleaned = _LEADING_ARTICLE_RE.sub("", cleaned).strip()
    return cleaned


def _compile_regex_rules() -> list[_RegexRule]:
    flags = re.IGNORECASE
    return [
        # Negated forms first
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+not\s+(?:located|situated|based)\s+in\s+(?P<o>.+)$", flags),
            lambda _m: "located_in",
            negated=True,
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+not\s+in\s+(?P<o>.+)$", flags),
            lambda _m: "located_in",
            negated=True,
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+not\s+(?:a|an|the)?\s*(?P<o>.+)$", flags),
            lambda _m: "is_a",
            negated=True,
        ),
        _RegexRule(
            re.compile(
                r"^(?P<s>.+?)\s+(?:does\s+not|doesn't|did\s+not|didn't|do\s+not|don't)\s+(?:live|reside)\s+in\s+(?P<o>.+)$",
                flags,
            ),
            lambda _m: "lives_in",
            negated=True,
        ),
        _RegexRule(
            re.compile(
                r"^(?P<s>.+?)\s+(?:does\s+not|doesn't|did\s+not|didn't|do\s+not|don't)\s+work\s+(?:at|for)\s+(?P<o>.+)$",
                flags,
            ),
            lambda _m: "works_at",
            negated=True,
        ),
        _RegexRule(
            re.compile(
                rf"^(?P<s>.+?)\s+(?:does\s+not|doesn't|did\s+not|didn't|do\s+not|don't)\s+(?P<v>{_KNOWN_VERBS_PATTERN})\s+(?P<o>.+)$",
                flags,
            ),
            lambda m: _VERB_CANONICAL.get(m.group("v").lower(), normalize_relation(m.group("v"))),
            negated=True,
        ),
        # Specific positive patterns
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:was|were)\s+born\s+in\s+(?P<o>.+)$", flags),
            lambda _m: "born_in",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+(?:located|situated|based)\s+in\s+(?P<o>.+)$", flags),
            lambda _m: "located_in",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+headquartered\s+in\s+(?P<o>.+)$", flags),
            lambda _m: "headquartered_in",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+married\s+to\s+(?P<o>.+)$", flags),
            lambda _m: "married_to",
        ),
        _RegexRule(
            re.compile(
                r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+(?:the\s+)?(?P<role>capital|ceo|founder|co-founder|creator|author|president|director|leader|head|parent|child)\s+of\s+(?P<o>.+)$",
                flags,
            ),
            lambda m: f"{normalize_relation(m.group('role'))}_of",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:works|worked|work)\s+(?:at|for)\s+(?P<o>.+)$", flags),
            lambda _m: "works_at",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:lives|lived|live|resides|resided|reside)\s+in\s+(?P<o>.+)$", flags),
            lambda _m: "lives_in",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:depends|depended|depend)\s+on\s+(?P<o>.+)$", flags),
            lambda _m: "depends_on",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:runs|ran|run)\s+on\s+(?P<o>.+)$", flags),
            lambda _m: "runs_on",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:belongs|belonged|belong)\s+to\s+(?P<o>.+)$", flags),
            lambda _m: "belongs_to",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:connects|connected|connect)\s+to\s+(?P<o>.+)$", flags),
            lambda _m: "connects_to",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+(?:a|an)\s+(?P<o>.+)$", flags),
            lambda _m: "is_a",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+in\s+(?P<o>.+)$", flags),
            lambda _m: "located_in",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:is|are|was|were)\s+(?P<o>.+)$", flags),
            lambda _m: "is",
        ),
        _RegexRule(
            re.compile(r"^(?P<s>.+?)\s+(?:has|have|had)\s+(?P<o>.+)$", flags),
            lambda _m: "has",
        ),
        _RegexRule(
            re.compile(rf"^(?P<s>.+?)\s+(?P<v>{_KNOWN_VERBS_PATTERN})\s+(?P<o>.+)$", flags),
            lambda m: _VERB_CANONICAL.get(m.group("v").lower(), normalize_relation(m.group("v"))),
        ),
    ]


_REGEX_RULES = _compile_regex_rules()


@dataclass
class ExtractionResult:
    """Result returned by TripleExtractor including extraction provenance."""

    triples: list[Triple] = field(default_factory=list)
    method: str = "regex"
    used_fallback: bool = False
    error: str | None = None


class TripleExtractor:
    """Extracts knowledge triples via an LLM, falling back to regex patterns unless strict."""

    def __init__(
        self,
        llm_client: LLMClient | Callable[..., str] | None = None,
        regex_confidence: float = 0.75,
        llm_default_confidence: float = 0.9,
        strict: bool = False,
    ) -> None:
        if llm_client is not None and not isinstance(llm_client, LLMClient):
            llm_client = CallableLLMClient(llm_client)
        self.llm_client: LLMClient | None = llm_client
        self.regex_confidence = clamp_unit(regex_confidence)
        self.llm_default_confidence = clamp_unit(llm_default_confidence)
        self.strict = bool(strict)
        self.llm_calls: int = 0
        self.llm_successes: int = 0
        self.fallback_count: int = 0

    def reset_stats(self) -> None:
        """Reset cumulative extraction counters."""
        self.llm_calls = 0
        self.llm_successes = 0
        self.fallback_count = 0

    def stats(self) -> dict[str, int]:
        """Return cumulative LLM call, success, and fallback counts."""
        return {
            "llm_calls": self.llm_calls,
            "llm_successes": self.llm_successes,
            "fallback_count": self.fallback_count,
        }

    def extract(self, text: str, strict: bool | None = None) -> list[Triple]:
        """Extract triples from text using LLM first and regex fallback unless strict."""
        return self.extract_with_metadata(text, strict=strict).triples

    def extract_with_metadata(
        self, text: str, strict: bool | None = None
    ) -> ExtractionResult:
        """Extract triples along with which extractor path succeeded."""
        cleaned = text.strip()
        if not cleaned:
            return ExtractionResult(triples=[], method="none", used_fallback=False)

        use_strict = self.strict if strict is None else bool(strict)

        if self.llm_client is None:
            if use_strict:
                raise RuntimeError("Strict LLM mode enabled, but no LLMClient is configured")
            self.fallback_count += 1
            return ExtractionResult(
                triples=self.extract_regex(cleaned),
                method="regex",
                used_fallback=True,
                error=None,
            )

        self.llm_calls += 1
        try:
            raw_response = self.llm_client.complete(
                f"Extract all factual triples from the following text:\n\n{cleaned}",
                system_prompt=_EXTRACTION_SYSTEM_PROMPT,
            )
            parsed, valid_parse = self._parse_llm_response(raw_response, source_text=cleaned)
            if valid_parse:
                self.llm_successes += 1
                return ExtractionResult(
                    triples=parsed,
                    method="llm",
                    used_fallback=False,
                    error=None,
                )
            fallback_reason = "LLM returned unparseable or empty output"
        except LLMDailyQuotaError:
            raise
        except Exception as exc:  # noqa: BLE001 - intentional fallback/strict boundary
            fallback_reason = str(exc)

        if use_strict:
            raise RuntimeError(f"LLM extraction failed in strict mode: {fallback_reason}")

        self.fallback_count += 1
        return ExtractionResult(
            triples=self.extract_regex(cleaned),
            method="regex",
            used_fallback=True,
            error=fallback_reason,
        )

    def _parse_llm_response(
        self, raw: str, source_text: str
    ) -> tuple[list[Triple], bool]:
        text = raw.strip()
        if not text:
            return [], False

        fence_match = _CODE_FENCE_RE.search(text)
        if fence_match:
            text = fence_match.group(1).strip()

        # Attempt JSON extraction even if wrapped in prose
        json_candidate = text
        if not (text.startswith("[") or text.startswith("{")):
            start = text.find("[")
            end = text.rfind("]")
            if start != -1 and end > start:
                json_candidate = text[start : end + 1]

        items: list[dict] | None = None
        try:
            loaded = json.loads(json_candidate)
            if isinstance(loaded, dict):
                items = loaded.get("triples") if isinstance(loaded.get("triples"), list) else [loaded]
            elif isinstance(loaded, list):
                items = [x for x in loaded if isinstance(x, dict)]
        except json.JSONDecodeError:
            items = None

        triples: list[Triple] = []
        if items is not None:
            for item in items:
                subj = str(item.get("subject", "")).strip()
                rel = str(item.get("relation", "")).strip()
                obj = str(item.get("object", "")).strip()
                if not subj or not rel or not obj:
                    continue
                conf_val = item.get("confidence", self.llm_default_confidence)
                try:
                    conf = clamp_unit(float(conf_val))
                except (TypeError, ValueError):
                    conf = self.llm_default_confidence
                negated = bool(item.get("negated", False))
                triples.append(
                    Triple(
                        subject=subj,
                        relation=normalize_relation(rel),
                        object=obj,
                        confidence=conf,
                        source_text=str(item.get("source_text", source_text)),
                        negated=negated,
                    ).normalized()
                )
            return self._dedupe_triples(triples), True

        # Secondary line-based parsing e.g. "(Alice, works_at, Acme)" or "Alice | works_at | Acme"
        for line in text.splitlines():
            stripped = line.strip().lstrip("-*• ").strip("()")
            if not stripped:
                continue
            parts = [p.strip() for p in re.split(r"\s*\|\s*|\s*,\s*", stripped)]
            if len(parts) >= 3 and all(parts[:3]):
                triples.append(
                    Triple(
                        subject=parts[0],
                        relation=normalize_relation(parts[1]),
                        object=parts[2],
                        confidence=self.llm_default_confidence,
                        source_text=source_text,
                    ).normalized()
                )
        deduped = self._dedupe_triples(triples)
        return deduped, bool(deduped)

    def extract_regex(self, text: str) -> list[Triple]:
        """Deterministically extract triples using ordered regex sentence rules."""
        triples: list[Triple] = []
        for raw_sentence in _SENTENCE_SPLIT_RE.split(text):
            sentence = " ".join(raw_sentence.strip().split())
            if not sentence:
                continue
            for rule in _REGEX_RULES:
                match = rule.pattern.match(sentence)
                if match is None:
                    continue
                subj = _clean_entity(match.group("s"))
                obj = _clean_entity(match.group("o"))
                rel = normalize_relation(rule.relation_builder(match))
                if subj and rel and obj:
                    triples.append(
                        Triple(
                            subject=subj,
                            relation=rel,
                            object=obj,
                            confidence=self.regex_confidence,
                            source_text=sentence,
                            negated=rule.negated,
                        ).normalized()
                    )
                break
        return self._dedupe_triples(triples)

    @staticmethod
    def _dedupe_triples(triples: list[Triple]) -> list[Triple]:
        seen: set[tuple[str, str, str, bool]] = set()
        unique: list[Triple] = []
        for triple in triples:
            key = (*triple.key(), triple.negated)
            if key not in seen:
                seen.add(key)
                unique.append(triple)
        return unique
