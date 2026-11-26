"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф."""
    graph = nx.DiGraph()
    node_sources: dict[str, set[str]] = {}
    edge_sources: dict[tuple[str, str], set[str]] = {}
    edge_types: dict[tuple[str, str], str] = {}

    for res in results:
        for entity in res.entities:
            nid = entity.node_id
            if not graph.has_node(nid):
                graph.add_node(nid, type=entity.type, name=entity.name, sources=[])
            node_sources.setdefault(nid, set()).add(res.chunk_id)

        for rel in res.relations:
            if not rel.matches_schema():
                continue
            for end in (rel.subject, rel.object):
                nid = end.node_id
                if not graph.has_node(nid):
                    graph.add_node(nid, type=end.type, name=end.name, sources=[])
                node_sources.setdefault(nid, set()).add(res.chunk_id)

            key = (rel.subject.node_id, rel.object.node_id)
            edge_types[key] = rel.type
            edge_sources.setdefault(key, set()).add(res.chunk_id)

    for nid, sources in node_sources.items():
        graph.nodes[nid]["sources"] = sorted(sources)

    for (u, v), sources in edge_sources.items():
        graph.add_edge(u, v, type=edge_types[(u, v)], weight=len(sources), sources=sorted(sources))

    # Разбор встречных замен REPLACED_BY
    conflicts = 0
    seen_pairs: set[tuple[str, str]] = set()
    to_remove: list[tuple[str, str]] = []

    for u, v, data in list(graph.edges(data=True)):
        if data.get("type") != "REPLACED_BY":
            continue
        pair = (min(u, v), max(u, v))
        if pair in seen_pairs:
            continue
        if graph.has_edge(v, u) and graph.edges[v, u].get("type") == "REPLACED_BY":
            seen_pairs.add(pair)
            conflicts += 1
            w_uv = data["weight"]
            w_vu = graph.edges[v, u]["weight"]
            if w_uv > w_vu:
                to_remove.append((v, u))
            elif w_vu > w_uv:
                to_remove.append((u, v))
            else:
                to_remove.extend([(u, v), (v, u)])

    graph.remove_edges_from(to_remove)
    graph.graph["conflicts"] = conflicts
    return graph
