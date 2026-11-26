"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
PART_RE = re.compile(r"^P-\d{4}[A-Z]?$")

# Поле outcome делает исходы различимыми для кода, а не только по тексту ошибки (FR-8).
NOT_FOUND = "not_found"
REJECTED = "rejected"
INVALID_ARGS = "invalid_args"

# В описаниях нет настоящих номеров деталей: модель копировала пример «P-1042» в аргументы.
PART_FORMAT = "Номер детали в формате P-NNNN или P-NNNNX. Бери его только из вопроса или ответа search_knowledge"

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Поиск фактов в графе знаний: какой узел отказал при коде ошибки, какая деталь стоит в модели, "
                "чем заменена снятая с производства деталь, кто поставщик, какой регламент. "
                "В вопросе называй модель, код ошибки, узел или номер детали."
            ),
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Вопрос к базе знаний"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": (
                "Обзорный ответ по всему корпусу документов: что чаще всего отказывает в линейке, "
                "какие детали сняты с производства и т. п."
            ),
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Обзорный вопрос"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": (
                "Остаток детали на складе по данным ERP и признак discontinued. "
                "discontinued=true значит, что деталь снята с производства: найди замену через search_knowledge."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": PART_FORMAT},
                    "warehouse": {"type": "string", "enum": WAREHOUSES, "description": "Склад"},
                },
                "required": ["part_id", "warehouse"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Цена детали в рублях по данным ERP и признак discontinued (снята с производства).",
            "parameters": {
                "type": "object",
                "properties": {"part_id": {"type": "string", "description": PART_FORMAT}},
                "required": ["part_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": (
                "Создать заказ детали в ERP. Вызывай, только если пользователь просит оформить заказ "
                "и сам назвал количество. Заказ создаётся после подтверждения человеком."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": PART_FORMAT},
                    "warehouse": {"type": "string", "enum": WAREHOUSES, "description": "Склад"},
                    "qty": {"type": "integer", "description": "Количество штук, названное пользователем"},
                    "model": {"type": "string", "description": "Код модели оборудования из вопроса"},
                },
                "required": ["part_id", "warehouse", "qty", "model"],
            },
        },
    },
]


def _error(message: str, outcome: str) -> dict:
    return {"error": message, "outcome": outcome}


def _check_part_id(part_id: object) -> str | None:
    if not isinstance(part_id, str):
        return None
    code = normalize_code(part_id)
    return code if code and PART_RE.match(code) else None


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Аргументы проверяются до обращения к ERP. ErpNotFound и ErpRejected превращаются в словарь
    с ключом error и разным outcome. ErpUnavailable передаётся дальше: повторы делает агент (FR-8).
    """

    def search_knowledge(question: str = "") -> dict:
        if not isinstance(question, str) or not question.strip():
            return _error("Параметр question должен быть непустой строкой.", INVALID_ARGS)
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str = "") -> dict:
        if not isinstance(question, str) or not question.strip():
            return _error("Параметр question должен быть непустой строкой.", INVALID_ARGS)
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str = "", warehouse: str = "") -> dict:
        part = _check_part_id(part_id)
        if not part:
            return _error(f"Некорректный номер детали: {part_id!r}. Ожидается формат P-NNNN или P-NNNNX.", INVALID_ARGS)
        if warehouse not in WAREHOUSES:
            return _error(
                f"Неизвестный склад: {warehouse!r}. Допустимые склады: {', '.join(WAREHOUSES)}.", INVALID_ARGS
            )
        try:
            return erp.get_stock(part, warehouse)
        except ErpNotFound as exc:
            return _error(f"Данных нет: деталь {part} не заведена в ERP ({exc}).", NOT_FOUND)
        except ErpRejected as exc:
            return _error(f"ERP отклонила запрос остатка {part}: {exc}", REJECTED)

    def get_price(part_id: str = "") -> dict:
        part = _check_part_id(part_id)
        if not part:
            return _error(f"Некорректный номер детали: {part_id!r}. Ожидается формат P-NNNN или P-NNNNX.", INVALID_ARGS)
        try:
            return erp.get_price(part)
        except ErpNotFound as exc:
            return _error(f"Данных нет: деталь {part} не заведена в ERP ({exc}).", NOT_FOUND)
        except ErpRejected as exc:
            return _error(f"ERP отклонила запрос цены {part}: {exc}", REJECTED)

    def create_service_order(part_id: str = "", warehouse: str = "", qty: int = 0, model: str = "") -> dict:
        part = _check_part_id(part_id)
        if not part:
            return _error(f"Некорректный номер детали: {part_id!r}.", INVALID_ARGS)
        if warehouse not in WAREHOUSES:
            return _error(f"Неизвестный склад: {warehouse!r}.", INVALID_ARGS)
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return _error("Количество qty должно быть целым числом больше 0.", INVALID_ARGS)
        if not isinstance(model, str) or not model.strip():
            return _error("Нужно указать код модели оборудования.", INVALID_ARGS)
        try:
            return erp.create_order(part, warehouse, qty, normalize_code(model) or model)
        except ErpNotFound as exc:
            return _error(f"Заказ не создан: данных нет в ERP ({exc}).", NOT_FOUND)
        except ErpRejected as exc:
            return _error(f"Заказ отклонён ERP: {exc}", REJECTED)

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
