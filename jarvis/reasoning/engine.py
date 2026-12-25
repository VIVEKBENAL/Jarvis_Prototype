"""Indexed semi-naive symbolic forward-chaining engine for JARVIS."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from ..graph import KnowledgeGraph
from ..models import KnowledgeEdge, Triple, normalize_relation, utc_now
from .models import (
    DerivedFact,
    ExplanationStep,
    FactExplanation,
    InferenceConflict,
    RULE_HAS_PROPERTY,
    RULE_IS_A,
    RULE_PART_OF,
    RULE_SYMMETRIC,
    ReasoningConfig,
    ReasoningRunResult,
)
from .rules import (
    CandidateConclusion,
    all_functional_relations,
    antonym_relations_for,
    is_edge_blocked_or_negated,
    is_explicitly_negated,
)


class ReasoningEngine:
    """Symbolic forward-chaining engine operating over stored positive edges."""

    def __init__(
        self,
        graph: KnowledgeGraph,
        config: ReasoningConfig | None = None,
    ) -> None:
        self.graph = graph
        if config is not None:
            self.config = config
            self.graph.reasoning_config = config
        elif self.graph.reasoning_config is not None:
            self.config = self.graph.reasoning_config
        else:
            self.config = ReasoningConfig()
            self.graph.reasoning_config = self.config
        self._chunk_sentence_cache: dict[str, dict[str, list[str]]] = {}

    def run(self, config: ReasoningConfig | None = None) -> ReasoningRunResult:
        """Compute all derived facts cleanly using indexed semi-naive evaluation."""
        started = time.perf_counter()
        if config is not None:
            self.config = config
            self.graph.reasoning_config = config

        cfg = self.config
        empty_counts = {
            RULE_IS_A: 0,
            RULE_PART_OF: 0,
            RULE_HAS_PROPERTY: 0,
            RULE_SYMMETRIC: 0,
        }
        if not cfg.enabled or cfg.max_depth == 0:
            self.graph.set_reasoning_results({}, [])
            return ReasoningRunResult(
                derived_count=0,
                counts_by_rule=empty_counts,
                conflict_count=0,
                override_count=0,
                elapsed_seconds=time.perf_counter() - started,
                truncated=False,
            )

        graph = self.graph
        functional_rels = all_functional_relations(graph, cfg)

        stored_positive_edges: list[KnowledgeEdge] = []
        stored_edge_conf: dict[tuple[str, str, str], float] = {}
        stored_by_sub_rel: dict[tuple[str, str], set[str]] = {}

        isa_all: dict[tuple[str, str], CandidateConclusion] = {}
        isa_by_sub: dict[str, dict[str, CandidateConclusion]] = {}
        isa_by_obj: dict[str, dict[str, CandidateConclusion]] = {}

        part_all: dict[tuple[str, str], CandidateConclusion] = {}
        part_by_sub: dict[str, dict[str, CandidateConclusion]] = {}
        part_by_obj: dict[str, dict[str, CandidateConclusion]] = {}

        stored_isa_by_obj: dict[str, list[CandidateConclusion]] = {}
        prop_by_sub: dict[str, dict[tuple[str, str], CandidateConclusion]] = {}
        delta_prop: dict[str, dict[tuple[str, str], CandidateConclusion]] = {}

        conflicts: list[InferenceConflict] = []
        seen_conflict_sigs: set[tuple[Any, ...]] = set()
        override_count = 0

        def _record_conflict(conflict: InferenceConflict) -> None:
            sig = (
                conflict.subject,
                conflict.relation,
                conflict.object,
                conflict.reason,
                conflict.resolution,
            )
            if sig not in seen_conflict_sigs:
                seen_conflict_sigs.add(sig)
                conflicts.append(conflict)

        relevant_rels = (
            cfg.is_a_relations
            | cfg.part_of_relations
            | cfg.has_property_relations
            | cfg.symmetric_relations
        )

        for edge in sorted(graph.edges.values(), key=lambda e: e.key):
            stored_by_sub_rel.setdefault((edge.source, edge.relation), set()).add(edge.target)
            if is_edge_blocked_or_negated(edge, graph):
                if edge.relation in relevant_rels:
                    for ant in sorted(antonym_relations_for(edge.relation, graph)):
                        ant_edge = graph.edges.get((edge.source, ant, edge.target))
                        if ant_edge is not None and edge.relation < ant:
                            _record_conflict(
                                InferenceConflict(
                                    subject=edge.source,
                                    relation=f"{edge.relation}/{ant}",
                                    object=edge.target,
                                    reason="stored_antonym_conflict",
                                    resolution="derived_neither",
                                    conflicting_facts=[
                                        {
                                            "type": "stored",
                                            "triple": list(edge.key),
                                            "confidence": edge.confidence,
                                        },
                                        {
                                            "type": "stored",
                                            "triple": list(ant_edge.key),
                                            "confidence": ant_edge.confidence,
                                        },
                                    ],
                                )
                            )
                continue
            stored_positive_edges.append(edge)
            stored_edge_conf[edge.key] = edge.confidence

            if edge.source == edge.target:
                continue

            if edge.relation in cfg.is_a_relations:
                base = CandidateConclusion(
                    subject=edge.source,
                    relation=edge.relation,
                    object=edge.target,
                    confidence=edge.confidence,
                    rule="stored",
                    depth=0,
                    parent_keys=(edge.key,),
                    source_edge_keys=(edge.key,),
                )
                pair = (edge.source, edge.target)
                prev = isa_all.get(pair)
                if prev is None or base.confidence > prev.confidence:
                    isa_all[pair] = base
                    isa_by_sub.setdefault(edge.source, {})[edge.target] = base
                    isa_by_obj.setdefault(edge.target, {})[edge.source] = base
                stored_isa_by_obj.setdefault(edge.target, []).append(base)

            if edge.relation in cfg.part_of_relations:
                base_p = CandidateConclusion(
                    subject=edge.source,
                    relation=edge.relation,
                    object=edge.target,
                    confidence=edge.confidence,
                    rule="stored",
                    depth=0,
                    parent_keys=(edge.key,),
                    source_edge_keys=(edge.key,),
                )
                pair = (edge.source, edge.target)
                prev = part_all.get(pair)
                if prev is None or base_p.confidence > prev.confidence:
                    part_all[pair] = base_p
                    part_by_sub.setdefault(edge.source, {})[edge.target] = base_p
                    part_by_obj.setdefault(edge.target, {})[edge.source] = base_p

            if edge.relation in cfg.has_property_relations:
                base_h = CandidateConclusion(
                    subject=edge.source,
                    relation=edge.relation,
                    object=edge.target,
                    confidence=edge.confidence,
                    rule="stored",
                    depth=0,
                    parent_keys=(edge.key,),
                    source_edge_keys=(edge.key,),
                )
                prop_by_sub.setdefault(edge.source, {})[(edge.relation, edge.target)] = base_h
                delta_prop.setdefault(edge.source, {})[(edge.relation, edge.target)] = base_h

        stored_isa_pairs = set(isa_all.keys())
        stored_part_pairs = set(part_all.keys())

        def _combine_confidence(
            sources1: tuple[tuple[str, str, str], ...],
            sources2: tuple[tuple[str, str, str], ...],
            depth: int,
        ) -> tuple[float, tuple[tuple[str, str, str], ...]]:
            merged_sources = tuple(sorted(set(sources1) | set(sources2)))
            min_src = min(stored_edge_conf[k] for k in merged_sources)
            return min_src * (cfg.confidence_decay**depth), merged_sources

        def _validate_candidate(
            cand: CandidateConclusion,
            *,
            category_relations: frozenset[str] | None = None,
        ) -> bool:
            nonlocal override_count
            if cand.subject == cand.object:
                return False
            if cand.key in graph.edges:
                return False
            if category_relations is not None:
                for rel in category_relations:
                    if (cand.subject, rel, cand.object) in graph.edges:
                        return False

            negated, neg_evidence = is_explicitly_negated(
                cand.subject,
                cand.relation,
                cand.object,
                graph,
                category_relations=category_relations,
            )
            if negated:
                override_count += 1
                _record_conflict(
                    InferenceConflict(
                        subject=cand.subject,
                        relation=cand.relation,
                        object=cand.object,
                        reason="stored_negation_override",
                        resolution="blocked_by_negation",
                        conflicting_facts=[
                            {"type": "stored_negation", "evidence": neg_evidence},
                            {
                                "type": "derived_candidate",
                                "rule": cand.rule,
                                "triple": list(cand.key),
                                "confidence": cand.confidence,
                                "depth": cand.depth,
                            },
                        ],
                    )
                )
                return False

            if cand.relation in functional_rels:
                existing_targets = stored_by_sub_rel.get((cand.subject, cand.relation), set())
                other_targets = sorted(t for t in existing_targets if t != cand.object)
                if other_targets:
                    override_count += 1
                    _record_conflict(
                        InferenceConflict(
                            subject=cand.subject,
                            relation=cand.relation,
                            object=cand.object,
                            reason="stored_fact_override",
                            resolution="kept_stored_override",
                            conflicting_facts=[
                                {
                                    "type": "stored",
                                    "triple": [cand.subject, cand.relation, t],
                                }
                                for t in other_targets
                            ]
                            + [
                                {
                                    "type": "derived_candidate",
                                    "rule": cand.rule,
                                    "triple": list(cand.key),
                                    "confidence": cand.confidence,
                                    "depth": cand.depth,
                                }
                            ],
                        )
                    )
                    return False
            return True

        def _propagate_transitive(
            *,
            depth: int,
            canonical_rel: str,
            rule_name: str,
            category_relations: frozenset[str],
            stored_pairs: set[tuple[str, str]],
            all_pairs: dict[tuple[str, str], CandidateConclusion],
            by_sub: dict[str, dict[str, CandidateConclusion]],
            by_obj: dict[str, dict[str, CandidateConclusion]],
            delta_pairs: dict[tuple[str, str], CandidateConclusion],
        ) -> dict[tuple[str, str], CandidateConclusion]:
            produced: dict[tuple[str, str], CandidateConclusion] = {}

            def _try_join(ab: CandidateConclusion, bc: CandidateConclusion) -> None:
                a, c = ab.subject, bc.object
                if a == c or max(ab.depth, bc.depth) + 1 != depth:
                    return
                if (a, c) in stored_pairs:
                    return
                # Guard against premise self-dependency
                if set(ab.source_edge_keys) == set(bc.source_edge_keys):
                    return
                conf, sources = _combine_confidence(
                    ab.source_edge_keys, bc.source_edge_keys, depth
                )
                cand = CandidateConclusion(
                    subject=a,
                    relation=canonical_rel,
                    object=c,
                    confidence=conf,
                    rule=rule_name,
                    depth=depth,
                    parent_keys=(ab.key, bc.key),
                    source_edge_keys=sources,
                )
                if not _validate_candidate(cand, category_relations=category_relations):
                    return
                prev_best = all_pairs.get((a, c))
                if prev_best is not None and (
                    prev_best.depth < depth or prev_best.confidence >= conf
                ):
                    return
                prev_new = produced.get((a, c))
                if prev_new is None or conf > prev_new.confidence:
                    produced[(a, c)] = cand

            for (_, b), ab in delta_pairs.items():
                for bc in by_sub.get(b, {}).values():
                    _try_join(ab, bc)
            for (b, _), bc in delta_pairs.items():
                for ab in by_obj.get(b, {}).values():
                    _try_join(ab, bc)
            return produced

        derived_candidates: dict[tuple[str, str, str], CandidateConclusion] = {}
        retracted_keys: set[tuple[str, str, str]] = set()

        # Rule 4: SYMMETRIC (depth 1) from positive stored edges
        if cfg.enable_symmetric and cfg.max_depth >= 1 and cfg.symmetric_relations:
            for edge in stored_positive_edges:
                if edge.relation not in cfg.symmetric_relations:
                    continue
                if edge.source == edge.target:
                    continue
                cand = CandidateConclusion(
                    subject=edge.target,
                    relation=edge.relation,
                    object=edge.source,
                    confidence=edge.confidence * cfg.confidence_decay,
                    rule=RULE_SYMMETRIC,
                    depth=1,
                    parent_keys=(edge.key,),
                    source_edge_keys=(edge.key,),
                )
                if not _validate_candidate(cand):
                    continue
                prev = derived_candidates.get(cand.key)
                if prev is None or cand.confidence > prev.confidence:
                    derived_candidates[cand.key] = cand

        # Semi-naive frontiers for Rules 1, 2, 3 across depths 1..max_depth
        delta_isa = dict(isa_all)
        delta_part = dict(part_all)

        for depth in range(1, cfg.max_depth + 1):
            round_candidates: dict[tuple[str, str, str], CandidateConclusion] = {}

            new_isa: dict[tuple[str, str], CandidateConclusion] = {}
            if cfg.enable_is_a_transitivity and cfg.is_a_relations and delta_isa:
                new_isa = _propagate_transitive(
                    depth=depth,
                    canonical_rel="is_a",
                    rule_name=RULE_IS_A,
                    category_relations=cfg.is_a_relations,
                    stored_pairs=stored_isa_pairs,
                    all_pairs=isa_all,
                    by_sub=isa_by_sub,
                    by_obj=isa_by_obj,
                    delta_pairs=delta_isa,
                )

            new_part: dict[tuple[str, str], CandidateConclusion] = {}
            if cfg.enable_part_of_transitivity and cfg.part_of_relations and delta_part:
                new_part = _propagate_transitive(
                    depth=depth,
                    canonical_rel="part_of",
                    rule_name=RULE_PART_OF,
                    category_relations=cfg.part_of_relations,
                    stored_pairs=stored_part_pairs,
                    all_pairs=part_all,
                    by_sub=part_by_sub,
                    by_obj=part_by_obj,
                    delta_pairs=delta_part,
                )

            # Rule 3: IS_A_stored(a, b) + active HAS_PROPERTY(b, p_rel, p) => (a, p_rel, p)
            new_prop: dict[str, dict[tuple[str, str], CandidateConclusion]] = {}
            if cfg.enable_has_property_inheritance and cfg.has_property_relations and delta_prop:
                for b, props in delta_prop.items():
                    sub_edges = stored_isa_by_obj.get(b, ())
                    if not sub_edges:
                        continue
                    for ab in sub_edges:
                        a = ab.subject
                        for (p_rel, p), bp in props.items():
                            if a == p or bp.depth + 1 != depth:
                                continue
                            if ab.source_edge_keys[0] in bp.source_edge_keys:
                                continue
                            conf, sources = _combine_confidence(
                                ab.source_edge_keys, bp.source_edge_keys, depth
                            )
                            cand = CandidateConclusion(
                                subject=a,
                                relation=p_rel,
                                object=p,
                                confidence=conf,
                                rule=RULE_HAS_PROPERTY,
                                depth=depth,
                                parent_keys=(ab.key, bp.key),
                                source_edge_keys=sources,
                            )
                            if not _validate_candidate(cand):
                                continue
                            prev_best = prop_by_sub.get(a, {}).get((p_rel, p))
                            if prev_best is not None and (
                                prev_best.depth < depth or prev_best.confidence >= conf
                            ):
                                continue
                            prev_new = new_prop.get(a, {}).get((p_rel, p))
                            if prev_new is None or conf > prev_new.confidence:
                                new_prop.setdefault(a, {})[(p_rel, p)] = cand

            # Detect functional property inheritance conflicts before promoting new_prop
            if new_prop:
                for a in list(new_prop):
                    by_rel: dict[str, list[CandidateConclusion]] = {}
                    for (p_rel, _), cand in new_prop[a].items():
                        if p_rel in functional_rels:
                            by_rel.setdefault(p_rel, []).append(cand)
                    for p_rel, group in by_rel.items():
                        existing_targets = {
                            t
                            for (rel_k, t) in prop_by_sub.get(a, {})
                            if rel_k == p_rel and prop_by_sub[a][(rel_k, t)].depth > 0
                        }
                        all_targets = existing_targets | {c.object for c in group}
                        if len(all_targets) > 1:
                            conflicting_payload = [
                                {
                                    "type": "derived_candidate",
                                    "rule": c.rule,
                                    "triple": list(c.key),
                                    "confidence": c.confidence,
                                    "depth": c.depth,
                                }
                                for c in sorted(group, key=lambda item: item.key)
                            ]
                            for t in sorted(existing_targets):
                                prev_c = prop_by_sub[a][(p_rel, t)]
                                conflicting_payload.append(
                                    {
                                        "type": "derived_candidate",
                                        "rule": prev_c.rule,
                                        "triple": list(prev_c.key),
                                        "confidence": prev_c.confidence,
                                        "depth": prev_c.depth,
                                    }
                                )
                                prop_by_sub[a].pop((p_rel, t), None)
                                derived_candidates.pop(prev_c.key, None)
                                retracted_keys.add(prev_c.key)
                            for c in group:
                                new_prop[a].pop((p_rel, c.object), None)
                                retracted_keys.add(c.key)
                            _record_conflict(
                                InferenceConflict(
                                    subject=a,
                                    relation=p_rel,
                                    object=",".join(sorted(all_targets)),
                                    reason="functional_inheritance_conflict",
                                    resolution="derived_neither",
                                    conflicting_facts=conflicting_payload,
                                )
                            )
                    if not new_prop[a]:
                        new_prop.pop(a, None)

            delta_isa = {}
            for pair, cand in new_isa.items():
                isa_all[pair] = cand
                isa_by_sub.setdefault(cand.subject, {})[cand.object] = cand
                isa_by_obj.setdefault(cand.object, {})[cand.subject] = cand
                delta_isa[pair] = cand
                round_candidates[cand.key] = cand

            delta_part = {}
            for pair, cand in new_part.items():
                part_all[pair] = cand
                part_by_sub.setdefault(cand.subject, {})[cand.object] = cand
                part_by_obj.setdefault(cand.object, {})[cand.subject] = cand
                delta_part[pair] = cand
                round_candidates[cand.key] = cand

            delta_prop = {}
            for a, props in new_prop.items():
                for pair, cand in props.items():
                    prop_by_sub.setdefault(a, {})[pair] = cand
                    delta_prop.setdefault(a, {})[pair] = cand
                    round_candidates[cand.key] = cand

            for key, cand in round_candidates.items():
                prev_derived = derived_candidates.get(key)
                if prev_derived is None or cand.confidence > prev_derived.confidence:
                    derived_candidates[key] = cand

            if not delta_isa and not delta_part and not delta_prop:
                break

        # Cross-candidate contradiction check: report both and derive neither
        to_remove_keys: set[tuple[str, str, str]] = set(retracted_keys)
        for key, cand in list(derived_candidates.items()):
            for ant in antonym_relations_for(cand.relation, graph):
                ant_key = (cand.subject, ant, cand.object)
                if (
                    ant_key in derived_candidates
                    and key not in to_remove_keys
                    and ant_key not in to_remove_keys
                ):
                    other = derived_candidates[ant_key]
                    to_remove_keys.add(key)
                    to_remove_keys.add(ant_key)
                    _record_conflict(
                        InferenceConflict(
                            subject=cand.subject,
                            relation=cand.relation,
                            object=cand.object,
                            reason="derived_antonym_conflict",
                            resolution="derived_neither",
                            conflicting_facts=[
                                {
                                    "type": "derived_candidate",
                                    "rule": cand.rule,
                                    "triple": list(cand.key),
                                    "confidence": cand.confidence,
                                    "depth": cand.depth,
                                },
                                {
                                    "type": "derived_candidate",
                                    "rule": other.rule,
                                    "triple": list(other.key),
                                    "confidence": other.confidence,
                                    "depth": other.depth,
                                },
                            ],
                        )
                    )

        # Functional conflict check across remaining derived candidates
        by_sub_func_rel: dict[tuple[str, str], list[CandidateConclusion]] = {}
        for cand in derived_candidates.values():
            if cand.key in to_remove_keys:
                continue
            if cand.relation in functional_rels:
                by_sub_func_rel.setdefault((cand.subject, cand.relation), []).append(cand)
        for (sub, rel), group in by_sub_func_rel.items():
            if len(group) > 1:
                for cand in group:
                    to_remove_keys.add(cand.key)
                _record_conflict(
                    InferenceConflict(
                        subject=sub,
                        relation=rel,
                        object=",".join(sorted(c.object for c in group)),
                        reason="functional_conflict",
                        resolution="derived_neither",
                        conflicting_facts=[
                            {
                                "type": "derived_candidate",
                                "rule": c.rule,
                                "triple": list(c.key),
                                "confidence": c.confidence,
                                "depth": c.depth,
                            }
                            for c in sorted(group, key=lambda item: item.key)
                        ],
                    )
                )

        # Cascade retract any derived fact depending on a conflicted parent fact
        changed_cascade = True
        while changed_cascade and to_remove_keys:
            changed_cascade = False
            for key, cand in derived_candidates.items():
                if key not in to_remove_keys and any(p in to_remove_keys for p in cand.parent_keys):
                    to_remove_keys.add(key)
                    changed_cascade = True

        surviving = [
            cand for key, cand in derived_candidates.items() if key not in to_remove_keys
        ]
        surviving.sort(key=lambda c: (c.depth, -c.confidence, c.subject, c.relation, c.object))

        truncated = False
        if cfg.max_derived_facts is not None and len(surviving) > cfg.max_derived_facts:
            surviving = surviving[: cfg.max_derived_facts]
            truncated = True

        now_ts = utc_now()
        final_derived: dict[tuple[str, str, str], DerivedFact] = {}
        counts_by_rule: dict[str, int] = dict(empty_counts)
        for cand in surviving:
            fact = DerivedFact(
                subject=cand.subject,
                relation=cand.relation,
                object=cand.object,
                confidence=cand.confidence,
                rule=cand.rule,
                depth=cand.depth,
                parent_keys=cand.parent_keys,
                source_edge_keys=cand.source_edge_keys,
                created_at=now_ts,
                updated_at=now_ts,
            )
            final_derived[fact.key] = fact
            counts_by_rule[cand.rule] = counts_by_rule.get(cand.rule, 0) + 1

        graph.set_reasoning_results(final_derived, conflicts)
        elapsed = time.perf_counter() - started
        return ReasoningRunResult(
            derived_count=len(final_derived),
            counts_by_rule=counts_by_rule,
            conflict_count=len(conflicts),
            override_count=override_count,
            elapsed_seconds=elapsed,
            truncated=truncated,
        )

    def _resolve_fact_key(
        self,
        fact: DerivedFact | KnowledgeEdge | Triple | tuple[str, str, str],
    ) -> tuple[str, str, str]:
        if isinstance(fact, DerivedFact):
            return fact.key
        if isinstance(fact, KnowledgeEdge):
            return fact.key
        if isinstance(fact, Triple):
            s, r, o = fact.subject, fact.relation, fact.object
        else:
            s, r, o = fact
        return (
            self.graph._resolve_node_id(s),
            normalize_relation(r),
            self.graph._resolve_node_id(o),
        )

    def _node_label(self, node_id: str) -> str:
        node = self.graph.nodes.get(node_id)
        return node.label if node is not None else node_id

    def _get_chunk_sentences(self, corpus_dir: str | Path) -> dict[str, list[str]]:
        from ..merging import chunk_text_paragraphs, split_sentences

        resolved = str(Path(corpus_dir).resolve())
        cached = self._chunk_sentence_cache.get(resolved)
        if cached is not None:
            return cached

        cdir = Path(corpus_dir)
        chunk_sents: dict[str, list[str]] = {}
        if cdir.exists():
            files = sorted(
                p for p in cdir.glob("*.txt") if p.name.upper() != "SOURCES.TXT"
            )
            for file_path in files:
                raw_chunks = chunk_text_paragraphs(
                    file_path.read_text(encoding="utf-8"),
                    max_chars=5000,
                    max_paragraphs=8,
                )
                for idx, chunk_text in enumerate(raw_chunks):
                    cid = f"{file_path.name}::chunk_{idx}"
                    chunk_sents[cid] = split_sentences(chunk_text)
        self._chunk_sentence_cache[resolved] = chunk_sents
        return chunk_sents

    def _resolve_edge_sources(
        self,
        edge: KnowledgeEdge,
        chunk_sents: dict[str, list[str]] | None,
    ) -> list[str]:
        if not edge.source_texts:
            return []
        if not chunk_sents:
            return list(edge.source_texts)

        src_node = self.graph.nodes.get(edge.source)
        obj_node = self.graph.nodes.get(edge.target)
        s_terms = (
            {edge.source} | {a.lower() for a in src_node.aliases}
            if src_node is not None
            else {edge.source}
        )
        o_terms = (
            {edge.target} | {a.lower() for a in obj_node.aliases}
            if obj_node is not None
            else {edge.target}
        )

        resolved: list[str] = []
        for entry in edge.source_texts:
            sents = chunk_sents.get(entry)
            if not sents:
                resolved.append(entry)
                continue
            best_sent = sents[0]
            best_score = -1
            for sent in sents:
                low = sent.lower()
                hit_s = any(t and t in low for t in s_terms)
                hit_o = any(t and t in low for t in o_terms)
                score = (2 if hit_s else 0) + (2 if hit_o else 0) + (1 if len(sent) >= 25 else 0)
                if score > best_score:
                    best_score = score
                    best_sent = sent
            resolved.append(f"{entry} | {best_sent}")
        return resolved

    def explain(
        self,
        fact: DerivedFact | KnowledgeEdge | Triple | tuple[str, str, str],
        *,
        corpus_dir: str | Path | None = None,
    ) -> FactExplanation:
        """Return full derivation chain down to stored edges and their source sentences."""
        key = self._resolve_fact_key(fact)
        seen_edges: dict[tuple[str, str, str], KnowledgeEdge] = {}
        chunk_sents = (
            self._get_chunk_sentences(corpus_dir) if corpus_dir is not None else None
        )

        def _build_step(
            step_key: tuple[str, str, str], visited: set[tuple[str, str, str]]
        ) -> ExplanationStep:
            s_lbl = self._node_label(step_key[0])
            o_lbl = self._node_label(step_key[2])

            edge = self.graph.edges.get(step_key)
            if edge is not None:
                seen_edges[step_key] = edge
                return ExplanationStep(
                    fact_key=step_key,
                    subject_label=s_lbl,
                    relation=step_key[1],
                    object_label=o_lbl,
                    status="stored",
                    rule="stored",
                    depth=0,
                    confidence=edge.confidence,
                    source_texts=self._resolve_edge_sources(edge, chunk_sents),
                    premises=[],
                )

            derived = self.graph.derived_facts.get(step_key)
            if derived is not None and step_key not in visited:
                next_visited = visited | {step_key}
                child_steps = [
                    _build_step(parent_k, next_visited)
                    for parent_k in derived.parent_keys
                ]
                return ExplanationStep(
                    fact_key=step_key,
                    subject_label=s_lbl,
                    relation=derived.relation,
                    object_label=o_lbl,
                    status="derived",
                    rule=derived.rule,
                    depth=derived.depth,
                    confidence=derived.confidence,
                    source_texts=[],
                    premises=child_steps,
                )

            return ExplanationStep(
                fact_key=step_key,
                subject_label=s_lbl,
                relation=step_key[1],
                object_label=o_lbl,
                status="not_found",
                rule=None,
                depth=0,
                confidence=0.0,
            )

        root = _build_step(key, set())
        if root.status == "not_found":
            return FactExplanation(
                fact_key=key,
                subject_label=self._node_label(key[0]),
                relation=key[1],
                object_label=self._node_label(key[2]),
                status="not_found",
                formatted=(
                    f"Fact not found: ({self._node_label(key[0])}, {key[1]}, "
                    f"{self._node_label(key[2])})"
                ),
            )

        source_sentences = [
            {
                "edge_key": ek,
                "subject_label": self._node_label(ek[0]),
                "relation": ek[1],
                "object_label": self._node_label(ek[2]),
                "source_texts": self._resolve_edge_sources(edge, chunk_sents),
                "confidence": edge.confidence,
                "weight": edge.weight,
            }
            for ek, edge in seen_edges.items()
        ]
        return FactExplanation(
            fact_key=key,
            subject_label=root.subject_label,
            relation=root.relation,
            object_label=root.object_label,
            status=root.status,
            rule=root.rule,
            depth=root.depth,
            confidence=root.confidence,
            root=root,
            source_edges=list(seen_edges.keys()),
            source_sentences=source_sentences,
            formatted=self._format_explanation(root),
        )

    @staticmethod
    def _format_explanation(root: ExplanationStep) -> str:
        lines: list[str] = []

        def _walk(node: ExplanationStep, indent: int) -> None:
            pad = "  " * indent
            if node.status == "stored":
                src_note = (
                    f" | src: {node.source_texts[0]!r}"
                    if node.source_texts
                    else ""
                )
                lines.append(
                    f"{pad}[stored] ({node.subject_label}, {node.relation}, {node.object_label}) "
                    f"[conf={node.confidence:.3f}]{src_note}"
                )
            elif node.status == "derived":
                lines.append(
                    f"{pad}[derived: {node.rule}, d={node.depth}, conf={node.confidence:.3f}] "
                    f"({node.subject_label}, {node.relation}, {node.object_label})"
                )
                for prem in node.premises:
                    _walk(prem, indent + 1)
            else:
                lines.append(
                    f"{pad}[missing] ({node.subject_label}, {node.relation}, {node.object_label})"
                )

        _walk(root, 0)
        return "\n".join(lines)

    def facts_for(self, node_or_label: str) -> list[DerivedFact]:
        """Return all derived facts mentioning `node_or_label` as subject or object."""
        nid = self.graph._resolve_node_id(node_or_label)
        matches = [
            f
            for f in self.graph.derived_facts.values()
            if f.subject == nid or f.object == nid
        ]
        matches.sort(key=lambda f: (f.depth, -f.confidence, f.subject, f.relation, f.object))
        return matches

    def all_derived_triples(self) -> list[Triple]:
        """Return all derived facts sorted deterministically as display-label Triples."""
        facts = sorted(
            self.graph.derived_facts.values(),
            key=lambda f: (f.depth, -f.confidence, f.subject, f.relation, f.object),
        )
        return [
            f.to_triple(
                subject_label=self._node_label(f.subject),
                object_label=self._node_label(f.object),
            )
            for f in facts
        ]
