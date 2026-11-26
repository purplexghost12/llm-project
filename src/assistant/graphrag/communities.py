"""Сообщества графа и их сводки. Требование FR-3."""

from collections import defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным seed."""
    if graph.number_of_nodes() == 0:
        return []

    undirected = nx.Graph()
    for node, data in graph.nodes(data=True):
        undirected.add_node(node, **data)
    for u, v, data in graph.edges(data=True):
        w = data.get("weight", 1)
        if undirected.has_edge(u, v):
            undirected[u][v]["weight"] += w
        else:
            undirected.add_edge(u, v, weight=w)

    raw_communities = nx.community.louvain_communities(undirected, weight="weight", seed=42)
    sorted_groups = sorted((sorted(group) for group in raw_communities), key=lambda g: g[0])
    return [Community(community_id=idx, nodes=nodes) for idx, nodes in enumerate(sorted_groups)]


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов с готовыми подсчётами по весам рёбер."""
    sub = graph.subgraph(community.nodes)

    by_type: dict[str, list[str]] = defaultdict(list)
    for nid, data in sub.nodes(data=True):
        by_type[data.get("type", "Unknown")].append(data.get("name", nid))

    edge_lines: list[str] = []
    failed_by_component: dict[str, int] = defaultdict(int)

    for u, v, data in sorted(sub.edges(data=True), key=lambda item: item[2].get("weight", 1), reverse=True):
        u_name = sub.nodes[u].get("name", u)
        v_name = sub.nodes[v].get("name", v)
        rel_type = data.get("type", "")
        weight = data.get("weight", 1)
        edge_lines.append(f"- {u_name} -{rel_type}-> {v_name} (вес: {weight})")
        if rel_type == "FAILED":
            failed_by_component[v_name] += weight

    stats_lines = [
        f"- {comp}: {count} отказов"
        for comp, count in sorted(failed_by_component.items(), key=lambda x: x[1], reverse=True)
    ]

    entities_text = "\n".join(f"- {etype}: {', '.join(sorted(names))}" for etype, names in sorted(by_type.items()))
    prompt_body = (
        f"Сущности сообщества #{community.community_id}:\n{entities_text}\n\n"
        "Связи и их частоты:\n" + ("\n".join(edge_lines[:80]) or "нет") + "\n\n"
        "Сводка по отказам узлов (подсчитано по весам рёбер):\n" + ("\n".join(stats_lines) or "нет")
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Напиши краткую информативную сводку сообщества графа знаний на русском языке "
                "длиной не более 150 слов. Опирайся только на переданные факты и готовые числа."
            ),
        },
        {"role": "user", "content": prompt_body},
    ]

    response = llm.chat(messages)
    words = response.content.strip().split()
    return " ".join(words[:150])