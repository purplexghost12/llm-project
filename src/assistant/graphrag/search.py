"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
from collections import deque

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL_TEXT = "В базе знаний не найдено."
MAX_FACTS_CHARS = 8000


def _doc_ids(chunk_sources: list[str]) -> set[str]:
    return {src.split("#")[0] for src in chunk_sources if src}


def _collect_replacement_chains(graph: nx.DiGraph, start_nodes: set[str]) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    queue = deque(n for n in start_nodes if graph.nodes[n].get("type") == "Part")
    visited = set(queue)
    while queue:
        curr = queue.popleft()
        for nxt in graph.successors(curr):
            if graph.edges[curr, nxt].get("type") == "REPLACED_BY":
                edges.add((curr, nxt))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return edges


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа."""
    graph = kb.graph
    codes = find_codes(question)
    names = find_names(question, kb.vocabulary)

    anchors: list[str] = []
    for code in codes:
        ctype = code_type(code)
        nid = f"{ctype}:{code}"
        if not graph.has_node(nid):
            return Answer(text=REFUSAL_TEXT, refused=True)
        if nid not in anchors:
            anchors.append(nid)

    for etype, name in names:
        nid = f"{etype}:{name}"
        if graph.has_node(nid) and nid not in anchors:
            anchors.append(nid)

    if not anchors:
        return Answer(text=REFUSAL_TEXT, refused=True)

    undirected = graph.to_undirected()
    selected_edges: set[tuple[str, str]] = set()
    path_nodes: set[str] = set(anchors)

    if len(anchors) >= 2:
        for i, src in enumerate(anchors):
            for dst in anchors[i + 1 :]:
                for path in nx.all_simple_paths(undirected, src, dst, cutoff=3):
                    path_nodes.update(path)
                    for a, b in zip(path, path[1:], strict=False):
                        if graph.has_edge(a, b):
                            selected_edges.add((a, b))
                        if graph.has_edge(b, a):
                            selected_edges.add((b, a))
        selected_edges.update(_collect_replacement_chains(graph, path_nodes))
    else:
        anchor = anchors[0]
        dist = nx.single_source_shortest_path_length(undirected, anchor, cutoff=2)
        for u, v in graph.edges():
            if u in dist and v in dist and (dist[u] <= 1 or dist[v] <= 1):
                selected_edges.add((u, v))

    if not selected_edges:
        return Answer(text=REFUSAL_TEXT, refused=True)

    facts: list[str] = []
    sources: set[str] = set()
    total_chars = 0

    for idx, (u, v) in enumerate(sorted(selected_edges), start=1):
        data = graph.edges[u, v]
        u_name = graph.nodes[u].get("name", u)
        v_name = graph.nodes[v].get("name", v)
        line = f"{idx}. {u_name} -{data.get('type', '')}-> {v_name}"
        if total_chars + len(line) + 1 > MAX_FACTS_CHARS:
            break
        facts.append(line)
        total_chars += len(line) + 1
        sources.update(_doc_ids(data.get("sources", [])))

    messages = [
        {
            "role": "system",
            "content": (
                "Ответь на вопрос диспетчера строго по приведённым фактам из графа знаний. "
                "Если в фактах есть цепочка замен REPLACED_BY, обязательно назови последнюю актуальную деталь."
            ),
        },
        {
            "role": "user",
            "content": f"Вопрос: {question}\n\nФакты:\n" + "\n".join(facts),
        },
    ]

    response = llm.chat(messages)
    return Answer(text=response.content.strip(), sources=sorted(sources), facts=facts, refused=False)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага (map -> reduce)."""
    partials: list[tuple[int, str, list[str]]] = []

    for community in kb.communities:
        messages = [
            {
                "role": "system",
                "content": (
                    "Оцени, помогает ли сводка ответить на вопрос. Верни JSON с полями "
                    "`answer` (частичный ответ по сводке) и `score` (целое число 0..10, где 0 — нет данных)."
                ),
            },
            {
                "role": "user",
                "content": f"Вопрос: {question}\n\nСводка сообщества:\n{community.summary}",
            },
        ]
        response = llm.chat(messages, json_schema=MAP_SCHEMA)
        try:
            parsed = json.loads(response.content)
            score = int(parsed["score"])
            ans = str(parsed["answer"]).strip()
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue

        if score > 0 and ans:
            partials.append((score, ans, community.nodes))

    if not partials:
        return Answer(text=REFUSAL_TEXT, refused=True)

    partials.sort(key=lambda item: item[0], reverse=True)
    sources: set[str] = set()
    for _, _, nodes in partials:
        for nid in nodes:
            if kb.graph.has_node(nid):
                sources.update(_doc_ids(kb.graph.nodes[nid].get("sources", [])))

    combined = "\n".join(f"- (оценка {score}) {ans}" for score, ans, _ in partials)
    reduce_messages = [
        {
            "role": "system",
            "content": "Объедини частичные ответы в один чёткий и точный ответ на вопрос пользователя.",
        },
        {
            "role": "user",
            "content": f"Вопрос: {question}\n\nЧастичные ответы:\n{combined}",
        },
    ]
    final = llm.chat(reduce_messages)
    return Answer(text=final.content.strip(), sources=sorted(sources), refused=False)