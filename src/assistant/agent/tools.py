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

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Поиск точных фактов о моделях, ошибках, деталях и их заменах в графе знаний.",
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
            "description": "Ответ на обзорный вопрос по сводкам сообществ графа знаний.",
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
            "description": "Проверить остаток детали на складе и признак снятия с производства в ERP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Код детали вида P-1042 или P-1042B"},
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
            "description": "Узнать цену детали в рублях и признак снятия с производства в ERP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Код детали вида P-1042 или P-1042B"},
                },
                "required": ["part_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": "Создать заказ детали в ERP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string", "description": "Код детали"},
                    "warehouse": {"type": "string", "enum": WAREHOUSES, "description": "Склад"},
                    "qty": {"type": "integer", "description": "Количество штук (больше 0)"},
                    "model": {"type": "string", "description": "Код модели оборудования"},
                },
                "required": ["part_id", "warehouse", "qty", "model"],
            },
        },
    },
]


def _check_part_id(part_id: object) -> str | None:
    if not isinstance(part_id, str):
        return None
    norm = normalize_code(part_id)
    return norm if norm and PART_RE.match(norm) else None


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь."""

    def search_knowledge(question: str = "") -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Параметр question должен быть непустой строкой."}
        ans = local_search(question, kb, llm)
        return {"answer": ans.text, "facts": ans.facts, "sources": ans.sources, "refused": ans.refused}

    def summarize_topic(question: str = "") -> dict:
        if not isinstance(question, str) or not question.strip():
            return {"error": "Параметр question должен быть непустой строкой."}
        ans = global_search(question, kb, llm)
        return {"answer": ans.text, "sources": ans.sources, "refused": ans.refused}

    def check_stock(part_id: str = "", warehouse: str = "") -> dict:
        norm_part = _check_part_id(part_id)
        if not norm_part:
            return {"error": f"Некорректный номер детали: {part_id!r}. Ожидается формат P-1042 или P-1042B."}
        if warehouse not in WAREHOUSES:
            return {"error": f"Неизвестный склад: {warehouse!r}. Допустимые склады: {', '.join(WAREHOUSES)}."}
        try:
            return erp.get_stock(norm_part, warehouse)
        except ErpNotFound as exc:
            return {"error": f"Деталь {norm_part} не найдена в ERP: {exc}"}
        except ErpRejected as exc:
            return {"error": f"Запрос по детали {norm_part} отклонён ERP: {exc}"}

    def get_price(part_id: str = "") -> dict:
        norm_part = _check_part_id(part_id)
        if not norm_part:
            return {"error": f"Некорректный номер детали: {part_id!r}. Ожидается формат P-1042 или P-1042B."}
        try:
            return erp.get_price(norm_part)
        except ErpNotFound as exc:
            return {"error": f"Цена для детали {norm_part} не найдена в ERP: {exc}"}
        except ErpRejected as exc:
            return {"error": f"Запрос цены для {norm_part} отклонён ERP: {exc}"}

    def create_service_order(part_id: str = "", warehouse: str = "", qty: int = 0, model: str = "") -> dict:
        norm_part = _check_part_id(part_id)
        if not norm_part:
            return {"error": f"Некорректный номер детали: {part_id!r}."}
        if warehouse not in WAREHOUSES:
            return {"error": f"Неизвестный склад: {warehouse!r}."}
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return {"error": "Количество qty должно быть целым числом больше 0."}
        if not isinstance(model, str) or not model.strip():
            return {"error": "Необходимо указать модель оборудования."}
        try:
            return erp.create_order(norm_part, warehouse, qty, normalize_code(model) or model)
        except ErpNotFound as exc:
            return {"error": f"Не удалось создать заказ — данные не найдены в ERP: {exc}"}
        except ErpRejected as exc:
            return {"error": f"Заказ отклонён ERP (возможно, деталь снята с производства): {exc}"}

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }