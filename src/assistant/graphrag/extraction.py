"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import canonical_name, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

CODE_TYPES = {"Model", "Part", "ErrorCode", "Procedure"}

# Ответ по разделу «Состав узлов» занимает больше 1024 токенов (лимит LLMClient.chat по умолчанию).
# С этим лимитом JSON обрезался и не разбирался: так терялись все связи HAS_PART.
MAX_TOKENS = 4096

# Повтор отправляется с этой подсказкой. Без неё запрос совпал бы с первым,
# и LLMClient вернул бы из кеша тот же неразборчивый ответ.
RETRY_HINT = (
    "Предыдущий ответ не разобран как JSON по схеме: возможно, он обрезан. "
    "Верни один компактный JSON-объект в одну строку, без отступов и пояснений."
)

SYSTEM_PROMPT = """Ты извлекаешь сущности и связи из технических документов сервисной службы.
Верни строго JSON по заданной схеме. Пиши его компактно: в одну строку, без отступов и пояснений.

Типы сущностей:
- ProductLine – линейка оборудования, например «Арктика»
- Model – код модели, например AR-210
- Component – название узла строчными буквами, например «пусковое реле»
- Part – номер детали, например P-1042 или P-1042B
- ErrorCode – код ошибки, например E-17
- Procedure – номер регламента, например SP-104
- Supplier – поставщик, например «ХолодКомплект»

Связи и их направление (subject_type -> object_type):
- BELONGS_TO: Model -> ProductLine (модель входит в линейку)
- HAS_PART: Model -> Part (в модели установлена деталь)
- IS_A: Part -> Component (деталь является узлом этого вида)
- INDICATES: ErrorCode -> Component (ошибка указывает на отказ узла)
- FIXED_BY: ErrorCode -> Procedure (ошибка устраняется по регламенту)
- REPLACED_BY: Part -> Part (старая деталь -> новая деталь)
- SUPPLIED_BY: Part -> Supplier (деталь поставляет поставщик)
- FAILED: Model -> Component (в отчёте зафиксирован отказ узла модели)

Пример 1. Текст: «Деталь P-1042 (пусковое реле) снята с производства и заменена на P-1042B. \
Поставщик P-1042B – «ХолодКомплект».»
Ответ: {"entities":[{"type":"Part","name":"P-1042"},{"type":"Part","name":"P-1042B"},\
{"type":"Component","name":"пусковое реле"},{"type":"Supplier","name":"ХолодКомплект"}],\
"relations":[{"subject_type":"Part","subject":"P-1042","type":"REPLACED_BY","object_type":"Part","object":"P-1042B"},\
{"subject_type":"Part","subject":"P-1042","type":"IS_A","object_type":"Component","object":"пусковое реле"},\
{"subject_type":"Part","subject":"P-1042B","type":"SUPPLIED_BY","object_type":"Supplier","object":"ХолодКомплект"}]}

Пример 2. Текст: «Регламент SP-104 применяется при ошибке E-17. Ошибка E-17 указывает на отказ узла «пусковое реле».»
Ответ: {"entities":[{"type":"Procedure","name":"SP-104"},{"type":"ErrorCode","name":"E-17"},\
{"type":"Component","name":"пусковое реле"}],\
"relations":[{"subject_type":"ErrorCode","subject":"E-17","type":"FIXED_BY","object_type":"Procedure","object":"SP-104"},\
{"subject_type":"ErrorCode","subject":"E-17","type":"INDICATES","object_type":"Component","object":"пусковое реле"}]}

Пример 3. Текст: «Витрина AR-210 входит в линейку «Арктика». Состав узлов: \
- компрессор – деталь P-1010, поставщик «КомпрессорМаш»»
Ответ: {"entities":[{"type":"Model","name":"AR-210"},{"type":"ProductLine","name":"Арктика"},\
{"type":"Part","name":"P-1010"},{"type":"Component","name":"компрессор"},{"type":"Supplier","name":"КомпрессорМаш"}],\
"relations":[{"subject_type":"Model","subject":"AR-210","type":"BELONGS_TO","object_type":"ProductLine","object":"Арктика"},\
{"subject_type":"Model","subject":"AR-210","type":"HAS_PART","object_type":"Part","object":"P-1010"},\
{"subject_type":"Part","subject":"P-1010","type":"IS_A","object_type":"Component","object":"компрессор"},\
{"subject_type":"Part","subject":"P-1010","type":"SUPPLIED_BY","object_type":"Supplier","object":"КомпрессорМаш"}]}"""


def _parse_payload(raw_text: str) -> dict | None:
    try:
        data = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    entities = data.get("entities")
    relations = data.get("relations")
    if not isinstance(entities, list) or not isinstance(relations, list):
        return None
    for item in entities:
        if not isinstance(item, dict) or not isinstance(item.get("type"), str) or not isinstance(item.get("name"), str):
            return None
    required = ("subject_type", "subject", "type", "object_type", "object")
    for item in relations:
        if not isinstance(item, dict) or any(not isinstance(item.get(key), str) for key in required):
            return None
    return data


def _validate_entity(etype: str, raw_name: str, chunk_codes: set[str], vocab: dict[str, list[str]]) -> Entity | None:
    """Каноническая сущность или None, если её нельзя подтвердить текстом чанка или словарём."""
    if etype not in ENTITY_TYPES:
        return None
    # Для кодов canonical_name проверяет и вид кода, и его тип: «Model: P-1042» не пройдёт.
    name = canonical_name(etype, raw_name, vocab)
    if name is None:
        return None
    if etype in CODE_TYPES and name not in chunk_codes:
        return None
    return Entity(type=etype, name=name)


def _orient(subject: Entity, rel_type: str, obj: Entity) -> Relation:
    """Разворачивает связь, если модель перепутала направление.

    Разворот однозначен, только когда типы концов разные: например, «пусковое реле INDICATES E-17»
    может означать лишь «E-17 INDICATES пусковое реле». Связи REPLACED_BY (Part -> Part) не трогаются.
    """
    expected = RELATION_SIGNATURES.get(rel_type)
    if expected and subject.type != obj.type and (obj.type, subject.type) == expected:
        return Relation(subject=obj, type=rel_type, object=subject)
    return Relation(subject=subject, type=rel_type, object=obj)


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Извлеки сущности и связи из текста:\n\n{chunk.text}"},
    ]

    payload = None
    for _ in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=MAX_TOKENS)
        payload = _parse_payload(response.content)
        if payload is not None:
            break
        messages = [*messages, {"role": "user", "content": RETRY_HINT}]

    if payload is None:
        return ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)

    vocab = vocabulary()
    chunk_codes = set(find_codes(chunk.text))

    entities: dict[str, Entity] = {}
    relations: dict[tuple[str, str, str], Relation] = {}
    dropped = 0

    for item in payload["entities"]:
        entity = _validate_entity(item["type"], item["name"], chunk_codes, vocab)
        if entity is None:
            dropped += 1
        else:
            entities[entity.node_id] = entity

    for item in payload["relations"]:
        subject = _validate_entity(item["subject_type"], item["subject"], chunk_codes, vocab)
        obj = _validate_entity(item["object_type"], item["object"], chunk_codes, vocab)
        if subject is None or obj is None or item["type"] not in RELATION_SIGNATURES:
            dropped += 1
            continue
        relation = _orient(subject, item["type"], obj)
        if not relation.matches_schema():
            dropped += 1
            continue
        entities.setdefault(relation.subject.node_id, relation.subject)
        entities.setdefault(relation.object.node_id, relation.object)
        relations[(relation.subject.node_id, relation.type, relation.object.node_id)] = relation

    return ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=list(entities.values()),
        relations=list(relations.values()),
        dropped=dropped,
    )
