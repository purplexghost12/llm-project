"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import canonical_name, find_codes, normalize_code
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
NAME_TYPES = {"ProductLine", "Component", "Supplier"}

SYSTEM_PROMPT = """Ты извлекаешь сущности и связи из технических документов сервисной службы.
Верни строго JSON по заданной схеме.

Типы сущностей:
- ProductLine (линейка оборудования, например «Арктика»)
- Model (код модели, например AR-210)
- Component (название узла из словаря, например «пусковое реле»)
- Part (код детали, например P-1042, P-1042B)
- ErrorCode (код ошибки, например E-17)
- Procedure (код регламента, например SP-104)
- Supplier (поставщик, например «ХолодКомплект»)

Направления связей (subject_type -> object_type):
- BELONGS_TO: Model -> ProductLine
- HAS_PART: Model -> Part
- IS_A: Part -> Component
- INDICATES: ErrorCode -> Component
- FIXED_BY: ErrorCode -> Procedure
- REPLACED_BY: Part -> Part (старая деталь -> новая деталь)
- SUPPLIED_BY: Part -> Supplier
- FAILED: Model -> Component

Пример.
Текст: «Деталь P-1042 (пусковое реле) снята с производства и заменена на P-1042B. Поставщик P-1042B — ХолодКомплект.»
Ответ:
{
  "entities": [
    {"type": "Part", "name": "P-1042"},
    {"type": "Part", "name": "P-1042B"},
    {"type": "Component", "name": "пусковое реле"},
    {"type": "Supplier", "name": "ХолодКомплект"}
  ],
  "relations": [
    {
      "subject_type": "Part", "subject": "P-1042", "type": "REPLACED_BY",
      "object_type": "Part", "object": "P-1042B"
    },
    {
      "subject_type": "Part", "subject": "P-1042", "type": "IS_A",
      "object_type": "Component", "object": "пусковое реле"
    },
    {
      "subject_type": "Part", "subject": "P-1042B", "type": "SUPPLIED_BY",
      "object_type": "Supplier", "object": "ХолодКомплект"
    }
    ]
}"""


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
    for item in relations:
        req = ("subject_type", "subject", "type", "object_type", "object")
        if not isinstance(item, dict) or any(not isinstance(item.get(k), str) for k in req):
            return None
    return data


def _validate_entity(etype: str, raw_name: str, chunk_codes: set[str], vocab: dict[str, list[str]]) -> Entity | None:
    if etype not in ENTITY_TYPES:
        return None
    if etype in CODE_TYPES:
        code = normalize_code(raw_name)
        if code and code in chunk_codes:
            return Entity(type=etype, name=code)
        return None
    if etype in NAME_TYPES:
        canon = canonical_name(etype, raw_name, vocab)
        if canon:
            return Entity(type=etype, name=canon)
        return None
    return None


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Извлеки сущности и связи из текста:\n\n{chunk.text}"},
    ]

    payload = None
    for _ in range(2):
        response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA)
        payload = _parse_payload(response.content)
        if payload is not None:
            break

    if payload is None:
        return ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)

    vocab = vocabulary()
    chunk_codes = set(find_codes(chunk.text))

    valid_entities: dict[str, Entity] = {}
    valid_relations: list[Relation] = []
    dropped = 0

    for item in payload["entities"]:
        entity = _validate_entity(item["type"], item["name"], chunk_codes, vocab)
        if entity is None:
            dropped += 1
        else:
            valid_entities[entity.node_id] = entity

    for item in payload["relations"]:
        rel_type = item["type"]
        subj = _validate_entity(item["subject_type"], item["subject"], chunk_codes, vocab)
        obj = _validate_entity(item["object_type"], item["object"], chunk_codes, vocab)
        if subj is None or obj is None or rel_type not in RELATION_SIGNATURES:
            dropped += 1
            continue
        rel = Relation(subject=subj, type=rel_type, object=obj)
        if not rel.matches_schema():
            dropped += 1
            continue
        valid_entities.setdefault(subj.node_id, subj)
        valid_entities.setdefault(obj.node_id, obj)
        valid_relations.append(rel)

    return ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=list(valid_entities.values()),
        relations=valid_relations,
        dropped=dropped,
    )