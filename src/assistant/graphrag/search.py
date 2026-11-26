"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json
import re
from collections import deque

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

REFUSAL_TEXT = "В базе знаний не найдено."
REFUSAL_RE = re.compile(r"в\s+базе\s+знаний\s+не\s+найден", re.IGNORECASE)
MAX_FACTS_CHARS = 8000
PATH_CUTOFF = 3
NEIGHBOURHOOD_DEPTH = 2

LOCAL_SYSTEM_PROMPT = (
    "Ответь на вопрос диспетчера строго по пронумерованным фактам из графа знаний. "
    "Связь A -REPLACED_BY-> B значит, что деталь A снята с производства и заменена деталью B: "
    "если в фактах есть цепочка замен, назови последнюю деталь цепочки. "
    "Не придумывай коды, которых нет в фактах. "
    "Если ответа в фактах нет, ответь ровно: «В базе знаний не найдено.»"
)


def _doc_ids(chunk_sources: list[str]) -> set[str]:
    return {source.split("#")[0] for source in chunk_sources if source}


def _replacement_chains(graph: nx.DiGraph, start_nodes: set[str]) -> set[tuple[str, str]]:
    """Рёбра REPLACED_BY от деталей из start_nodes до конца каждой цепочки замен."""
    edges: set[tuple[str, str]] = set()
    queue = deque(sorted(node for node in start_nodes if graph.nodes[node].get("type") == "Part"))
    visited = set(queue)
    while queue:
        current = queue.popleft()
        for nxt in graph.successors(current):
            if graph.edges[current, nxt].get("type") == "REPLACED_BY":
                edges.add((current, nxt))
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
    return edges


def _neighbourhood_edges(graph: nx.DiGraph, undirected: nx.Graph, anchor: str, depth: int) -> set[tuple[str, str]]:
    """Рёбра в пределах `depth` связей от опорной сущности, направление не учитывается."""
    distance = nx.single_source_shortest_path_length(undirected, anchor, cutoff=depth)
    return {
        (u, v) for u, v in graph.edges() if u in distance and v in distance and min(distance[u], distance[v]) < depth
    }


def _anchors(question: str, kb: KnowledgeBase) -> tuple[list[str], bool]:
    """Опорные сущности вопроса и признак того, что в вопросе есть код, которого нет в графе."""
    anchors: list[str] = []
    for code in find_codes(question):
        node = f"{code_type(code)}:{code}"
        if not kb.graph.has_node(node):
            return [], True
        if node not in anchors:
            anchors.append(node)
    for etype, name in find_names(question, kb.vocabulary):
        node = f"{etype}:{name}"
        if kb.graph.has_node(node) and node not in anchors:
            anchors.append(node)
    return anchors, False


def _select_edges(graph: nx.DiGraph, anchors: list[str]) -> set[tuple[str, str]]:
    undirected = graph.to_undirected()
    if len(anchors) == 1:
        return _neighbourhood_edges(graph, undirected, anchors[0], NEIGHBOURHOOD_DEPTH)

    selected: set[tuple[str, str]] = set()
    path_nodes: set[str] = set(anchors)
    for i, source in enumerate(anchors):
        for target in anchors[i + 1 :]:
            for path in nx.all_simple_paths(undirected, source, target, cutoff=PATH_CUTOFF):
                path_nodes.update(path)
                for a, b in zip(path, path[1:], strict=False):
                    if graph.has_edge(a, b):
                        selected.add((a, b))
                    if graph.has_edge(b, a):
                        selected.add((b, a))
    if not selected:
        # Путей между опорными сущностями нет: берём ближайшие связи каждой из них.
        for anchor in anchors:
            selected |= _neighbourhood_edges(graph, undirected, anchor, 1)
            path_nodes.update(node for edge in selected for node in edge)
    return selected | _replacement_chains(graph, path_nodes)


def _fact_order(graph: nx.DiGraph, anchors: set[str]):
    """Сначала замены, потом связи опорных сущностей, потом остальное: при обрезке теряется наименее важное."""

    def key(edge: tuple[str, str]) -> tuple[int, str, str]:
        u, v = edge
        if graph.edges[u, v].get("type") == "REPLACED_BY":
            rank = 0
        elif u in anchors or v in anchors:
            rank = 1
        else:
            rank = 2
        return rank, u, v

    return key


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа."""
    graph = kb.graph
    anchors, unknown_code = _anchors(question, kb)
    if unknown_code or not anchors:
        return Answer(text=REFUSAL_TEXT, refused=True)

    selected = _select_edges(graph, anchors)
    if not selected:
        return Answer(text=REFUSAL_TEXT, refused=True)

    facts: list[str] = []
    sources: set[str] = set()
    total_chars = 0
    for u, v in sorted(selected, key=_fact_order(graph, set(anchors))):
        data = graph.edges[u, v]
        subject, obj = graph.nodes[u].get("name", u), graph.nodes[v].get("name", v)
        line = f"{len(facts) + 1}. {subject} -{data.get('type', '')}-> {obj}"
        if total_chars + len(line) + 1 > MAX_FACTS_CHARS:
            break
        facts.append(line)
        total_chars += len(line) + 1
        sources.update(_doc_ids(data.get("sources", [])))

    messages = [
        {"role": "system", "content": LOCAL_SYSTEM_PROMPT},
        {"role": "user", "content": f"Вопрос: {question}\n\nФакты:\n" + "\n".join(facts)},
    ]
    text = llm.chat(messages).content.strip()
    refused = not text or REFUSAL_RE.search(text) is not None
    return Answer(text=text or REFUSAL_TEXT, sources=sorted(sources), facts=facts, refused=refused)


def _parse_partial(raw: str) -> tuple[int, str] | None:
    try:
        parsed = json.loads(raw)
        score = int(parsed["score"])
        answer = str(parsed["answer"]).strip()
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    return max(0, min(10, score)), answer


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага (map -> reduce)."""
    partials: list[tuple[int, str, list[str]]] = []

    for community in kb.communities:
        messages = [
            {
                "role": "system",
                "content": (
                    "Оцени, помогает ли сводка ответить на вопрос. Верни JSON с полями "
                    "`answer` (частичный ответ только по этой сводке) и `score` (целое число от 0 до 10, "
                    "0 – в сводке нет данных для ответа). Если вопрос о конкретной линейке или модели, "
                    "а в сводке её нет, ставь 0."
                ),
            },
            {"role": "user", "content": f"Вопрос: {question}\n\nСводка сообщества:\n{community.summary}"},
        ]
        parsed = _parse_partial(llm.chat(messages, json_schema=MAP_SCHEMA).content)
        if parsed is None:
            continue
        score, answer = parsed
        if score > 0 and answer:
            partials.append((score, answer, community.nodes))

    if not partials:
        return Answer(text=REFUSAL_TEXT, refused=True)

    partials.sort(key=lambda item: item[0], reverse=True)
    sources: set[str] = set()
    for _, _, nodes in partials:
        for node in nodes:
            if kb.graph.has_node(node):
                sources.update(_doc_ids(kb.graph.nodes[node].get("sources", [])))

    combined = "\n".join(f"- (оценка {score}) {answer}" for score, answer, _ in partials)
    reduce_messages = [
        {
            "role": "system",
            "content": (
                "Объедини частичные ответы в один точный ответ на вопрос. Опирайся в первую очередь на ответы "
                "с высокой оценкой и не смешивай данные разных линеек и моделей."
            ),
        },
        {"role": "user", "content": f"Вопрос: {question}\n\nЧастичные ответы:\n{combined}"},
    ]
    text = llm.chat(reduce_messages).content.strip()
    refused = not text or REFUSAL_RE.search(text) is not None
    return Answer(text=text or REFUSAL_TEXT, sources=sorted(sources), refused=refused)
