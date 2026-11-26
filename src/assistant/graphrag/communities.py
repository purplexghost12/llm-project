"""Сообщества графа и их сводки. Требование FR-3."""

from collections import defaultdict

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

SEED = 42
MAX_WORDS = 150
MAX_EDGE_LINES = 80


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным seed."""
    if graph.number_of_nodes() == 0:
        return []

    undirected = nx.Graph()
    undirected.add_nodes_from(sorted(graph.nodes))
    for u, v, data in sorted(graph.edges(data=True), key=lambda edge: (edge[0], edge[1])):
        weight = data.get("weight", 1)
        if undirected.has_edge(u, v):
            undirected[u][v]["weight"] += weight
        else:
            undirected.add_edge(u, v, weight=weight)

    groups = nx.community.louvain_communities(undirected, weight="weight", seed=SEED)
    ordered = sorted((sorted(group) for group in groups), key=lambda nodes: nodes[0])
    return [Community(community_id=index, nodes=nodes) for index, nodes in enumerate(ordered)]


def _name(graph: nx.DiGraph, node: str) -> str:
    return graph.nodes[node].get("name", node)


def _lines_of(graph: nx.DiGraph, model: str) -> list[str]:
    """Линейки модели по связям BELONGS_TO во всём графе, а не только в сообществе."""
    return sorted(
        _name(graph, target)
        for target in graph.successors(model)
        if graph.edges[model, target].get("type") == "BELONGS_TO"
    )


def _limit_words(text: str, limit: int = MAX_WORDS) -> str:
    """Не больше `limit` слов. Если пришлось резать, режет по концу последнего целого предложения."""
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    cut = " ".join(words[:limit])
    end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    return cut[: end + 1] if end > len(cut) // 2 else cut


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов с готовыми подсчётами по весам рёбер."""
    nodes = sorted(community.nodes)
    sub = graph.subgraph(nodes)

    by_type: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        by_type[graph.nodes[node].get("type", "Unknown")].append(_name(graph, node))

    # Порядок рёбер задаётся явно: вес по убыванию, затем идентификаторы концов.
    # Обход subgraph идёт через множество узлов и зависит от PYTHONHASHSEED; без явного порядка
    # текст запроса менялся от запуска к запуску, и ответ модели не находился в кеше.
    edges = sorted(sub.edges(data=True), key=lambda edge: (-edge[2].get("weight", 1), edge[0], edge[1]))

    edge_lines: list[str] = []
    failed_by_component: dict[str, int] = defaultdict(int)
    failed_by_line: dict[tuple[str, str], int] = defaultdict(int)
    for u, v, data in edges:
        rel_type = data.get("type", "")
        weight = data.get("weight", 1)
        edge_lines.append(f"- {_name(graph, u)} -{rel_type}-> {_name(graph, v)} (вес {weight})")
        if rel_type == "FAILED":
            failed_by_component[_name(graph, v)] += weight
            for line in _lines_of(graph, u):
                failed_by_line[(line, _name(graph, v))] += weight

    component_stats = [
        f"- {component}: {count} отказов"
        for component, count in sorted(failed_by_component.items(), key=lambda item: (-item[1], item[0]))
    ]
    line_stats = [
        f"- линейка «{line}», узел «{component}»: {count} отказов"
        for (line, component), count in sorted(failed_by_line.items(), key=lambda item: (-item[1], item[0]))
    ]
    entities_text = "\n".join(f"- {etype}: {', '.join(sorted(names))}" for etype, names in sorted(by_type.items()))

    prompt = (
        f"Сущности сообщества #{community.community_id}:\n{entities_text}\n\n"
        "Связи и их веса (число фрагментов, где связь найдена):\n"
        + ("\n".join(edge_lines[:MAX_EDGE_LINES]) or "нет")
        + "\n\nОтказы по узлам (подсчитано кодом по весам рёбер FAILED):\n"
        + ("\n".join(component_stats) or "нет")
        + "\n\nОтказы по линейкам (подсчитано кодом):\n"
        + ("\n".join(line_stats) or "нет")
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Напиши сводку сообщества графа знаний на русском языке, не длиннее 150 слов. "
                "Назови модели и линейки, к которым они относятся, детали и их замены, коды ошибок и регламенты. "
                "Используй только переданные факты и готовые числа, ничего не пересчитывай."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    response = llm.chat(messages)
    return _limit_words(response.content.strip())
