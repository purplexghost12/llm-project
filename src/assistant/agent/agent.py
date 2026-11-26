"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import NOT_FOUND, TOOL_SCHEMAS, WAREHOUSES
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, ToolCall, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

REFUSAL_TEXT = "В базе знаний не найдено."
REFUSAL_RE = re.compile(r"в\s+базе\s+знаний\s+не\s+найден", re.IGNORECASE)
ERP_ATTEMPTS = 3  # первая попытка и два повтора при ErpUnavailable (FR-8)
KNOWLEDGE_TOOLS = {"search_knowledge", "summarize_topic"}
ORDER_TOOL = "create_service_order"

# Число как у оценщика: «2630», «2 630» и «2 630» – одно и то же число.
NUMBER_RE = re.compile(r"\d+(?:[   ]\d{3})*")
# Номер пункта списка в начале строки («1.», «2)») – не факт, его не сверяем.
LIST_MARKER_RE = re.compile(r"(?m)^\s*\d+[.)]\s")
_LETTER = "A-Za-zА-Яа-яЁё"
# Кандидаты в коды, как в grounding.find_codes: «AR-210», «ar 210», «Е-17».
CODE_LIKE_RE = re.compile(rf"(?<![0-9{_LETTER}])[{_LETTER}]{{1,2}}[- ]?\d{{2,4}}[{_LETTER}]?(?![0-9{_LETTER}])")

AGENT_SYSTEM_PROMPT = """Ты помощник диспетчера сервисной службы «ПолярТех».
Порядок работы:
1. Номер детали узнавай через search_knowledge: спрашивай про модель и код ошибки или узел из вопроса.
2. Если в фактах есть цепочка REPLACED_BY, проверять и заказывать нужно последнюю деталь цепочки.
3. Остаток проверяй через check_stock, цену – через get_price. Если ERP вернула discontinued=true, деталь снята \
с производства: найди замену через search_knowledge и проверь уже её.
4. Обзорные вопросы по всему корпусу – через summarize_topic.
5. create_service_order вызывай, только если пользователь просит оформить заказ; количество бери из вопроса.
6. Не выдумывай номера деталей, цены и остатки: бери их только из вопроса и ответов инструментов.
7. Различай ответы ERP: остаток 0 – деталь заведена, но на складе закончилась; «данных нет» – ERP не знает \
деталь; «ERP недоступна» – система не ответила.
8. Если нужных данных нет, ответь ровно: «В базе знаний не найдено.»"""


def _numbers(text: str) -> set[str]:
    return {re.sub(r"\D", "", match) for match in NUMBER_RE.findall(LIST_MARKER_RE.sub(" ", text))}


def _ungrounded(answer: str, evidence: str) -> list[str]:
    """Коды и числа ответа, которых нет ни в вопросе, ни в результатах инструментов (FR-10)."""
    allowed_codes = set(find_codes(evidence))
    bad = [code for code in find_codes(answer) if code not in allowed_codes]
    allowed_numbers = _numbers(evidence)
    bad += sorted(number for number in _numbers(answer) if number not in allowed_numbers)
    return bad


def _named_quantities(question: str) -> set[int]:
    """Числа, которые пользователь назвал сам. Цифры из кодов («210» в «AR-210») не считаются."""
    without_codes = CODE_LIKE_RE.sub(lambda m: " " if normalize_code(m.group(0)) else m.group(0), question)
    return {int(number) for number in _numbers(without_codes)}


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _code_of(value: object, kind: str) -> str | None:
    code = normalize_code(value) if isinstance(value, str) else None
    return code if code and code_type(code) == kind else None


def _order_args(args: dict) -> tuple[dict | None, str | None]:
    """Проверенные и приведённые к каноническому виду аргументы заказа или текст ошибки."""
    part = _code_of(args.get("part_id"), "Part")
    if part is None:
        return None, f"Некорректный номер детали: {args.get('part_id')!r}."
    warehouse = args.get("warehouse")
    if not isinstance(warehouse, str) or warehouse not in WAREHOUSES:
        return None, f"Неизвестный склад: {warehouse!r}. Допустимые склады: {', '.join(WAREHOUSES)}."
    qty = _as_int(args.get("qty"))
    if qty is None or qty <= 0:
        return None, "Количество должно быть целым числом больше 0."
    model = _code_of(args.get("model"), "Model")
    if model is None:
        return None, f"Некорректный код модели: {args.get('model')!r}."
    return {"part_id": part, "warehouse": warehouse, "qty": qty, "model": model}, None


def _code_evidence(tool: str, result: dict) -> str:
    """Откуда можно брать номера деталей для следующих вызовов.

    У search_knowledge – только факты графа: текст ответа пишет модель, и код в нём может быть выдуман.
    """
    if tool == "search_knowledge" and isinstance(result.get("facts"), list):
        return "\n".join(str(fact) for fact in result["facts"])
    return json.dumps(result, ensure_ascii=False)


def _learned(steps: list[ToolStep]) -> str:
    """Что агент успел узнать: текст для ответа при исчерпанном лимите шагов."""
    lines: list[str] = []
    for step in steps:
        result = step.result
        if step.error or not isinstance(result, dict) or result.get("refused"):
            continue
        mark = " (снята с производства)" if result.get("discontinued") else ""
        if step.tool == "check_stock":
            lines.append(f"- {result.get('part_id')}, склад {result.get('warehouse')}: {result.get('qty')} шт.{mark}")
        elif step.tool == "get_price":
            lines.append(f"- {result.get('part_id')}: {result.get('price_rub')} руб.{mark}")
        elif step.tool == ORDER_TOOL:
            lines.append(f"- создан заказ {result.get('order_id')}")
        elif step.tool in KNOWLEDGE_TOOLS:
            lines.append(f"- {' '.join(str(result.get('answer', '')).split())[:300]}")
    return "Удалось узнать:\n" + "\n".join(lines) if lines else "Получить нужные данные не удалось."


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS`. Каждый вызов записывается в `steps`. Агент сам проверяет номер детали
    (он должен встречаться в вопросе или в результатах прошлых инструментов), количество в заказе
    (его должен назвать пользователь) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе возвращаются `needs_confirmation` и `pending_action`.
    Перед выдачей ответа коды, цены и остатки сверяются с вопросом и результатами инструментов.
    """
    messages: list[dict] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    sources: set[str] = set()
    evidence: list[str] = [question]  # всё, с чем сверяется итоговый ответ
    known_codes: set[str] = set(find_codes(question))  # номера, которые можно передавать в инструменты
    named_quantities = _named_quantities(question)
    cache: dict[str, dict] = {}
    discontinued: set[str] = set()
    created_orders: list[str] = []
    erp_down = False

    def finish(answer: str, **extra) -> AgentResult:
        return AgentResult(answer=answer, steps=steps, sources=sorted(sources), **extra)

    def no_data_found() -> bool:
        """База знаний отказала или ERP не знает деталь, а других данных нет: верный ответ – отказ."""
        results = [step.result for step in steps if isinstance(step.result, dict)]
        missing = any(r.get("refused") is True or r.get("outcome") == NOT_FOUND for r in results)
        useful = any(not r.get("error") and not r.get("refused") for r in results)
        return missing and not useful and not erp_down

    def final_answer(text: str) -> AgentResult:
        if no_data_found():
            return finish(REFUSAL_TEXT, refused=True)
        answer = text.strip()
        allowed = "\n".join(evidence)
        problems = _ungrounded(answer, allowed)
        if not answer or problems:
            hint = (
                f"В ответе есть данные, которых нет в вопросе и результатах инструментов: {', '.join(problems)}. "
                if problems
                else "Ответ пустой. "
            )
            messages.append({"role": "assistant", "content": answer})
            messages.append({"role": "user", "content": hint + "Дай исправленный ответ только по этим данным."})
            retry = llm.chat(messages)  # без инструментов: нужен только текст ответа
            answer = retry.content.strip()
            if retry.tool_calls or not answer or _ungrounded(answer, allowed):
                return finish(REFUSAL_TEXT, refused=True)
        if erp_down and "erp" not in answer.lower():
            answer += "\nДанные ERP получить не удалось: система недоступна."
        missing_orders = [order for order in created_orders if order not in answer]
        if missing_orders:
            answer += f"\nНомер заказа: {', '.join(missing_orders)}."
        return finish(answer, refused=REFUSAL_RE.search(answer) is not None)

    def stop_on_limit() -> AgentResult:
        note = "Лимит вызовов инструментов исчерпан. Ответь по уже полученным данным, без новых вызовов."
        response = llm.chat([*messages, {"role": "user", "content": note}])
        text = response.content.strip()
        if response.tool_calls or not text or _ungrounded(text, "\n".join(evidence)):
            text = _learned(steps)
        return finish(f"{text}\nРабота прервана: исчерпан лимит шагов ({max_steps}).")

    def reject(call: ToolCall, name: str, args: dict, error: str) -> None:
        steps.append(ToolStep(tool=name, args=args, error=error))
        messages.append(tool_message(call, {"error": error}))

    def reply(call: ToolCall, result: dict) -> None:
        part = result.get("part_id")
        if result.get("discontinued") is True and part:
            note = (
                f"Деталь {part} снята с производства, заказать её нельзя. "
                f"Найди замену: вызови search_knowledge с вопросом «Чем заменена деталь {part}?»."
            )
            result = {**result, "note": note}
        messages.append(tool_message(call, result))

    def execute(call: ToolCall, name: str, args: dict) -> None:
        nonlocal erp_down
        key = json.dumps([name, args], sort_keys=True, ensure_ascii=False)
        if key in cache:  # повторный вызов получает прежний результат (FR-7)
            result = cache[key]
            steps.append(ToolStep(tool=name, args=args, result=result, error=result.get("error")))
            reply(call, result)
            return

        result, error, unavailable = None, None, False
        for attempt in range(1, ERP_ATTEMPTS + 1):
            try:
                result, error, unavailable = tools[name](**args), None, False
                break
            except ErpUnavailable as exc:
                error, unavailable = f"ERP недоступна (попытка {attempt} из {ERP_ATTEMPTS}): {exc}", True
            except TypeError as exc:
                error = f"Некорректные аргументы для {name}: {exc}"
                break
        if error is None and not isinstance(result, dict):
            error = f"Инструмент {name} вернул не словарь."
        if error is not None:
            erp_down = erp_down or unavailable
            reject(call, name, args, error)
            return

        cache[key] = result
        steps.append(ToolStep(tool=name, args=args, result=result, error=result.get("error")))
        if isinstance(result.get("sources"), list):
            sources.update(str(source) for source in result["sources"])
        evidence.append(json.dumps(result, ensure_ascii=False))
        known_codes.update(find_codes(_code_evidence(name, result)))
        if result.get("discontinued") is True and _code_of(result.get("part_id"), "Part"):
            discontinued.add(_code_of(result.get("part_id"), "Part"))
        if name == ORDER_TOOL and result.get("order_id"):
            created_orders.append(str(result["order_id"]))
        reply(call, result)

    def handle(call: ToolCall) -> AgentResult | None:
        """Проверяет и выполняет один вызов. Возвращает AgentResult, если агент должен остановиться."""
        name, args = call.name, call.arguments
        if not isinstance(args, dict) or "_raw" in args:
            reject(call, name, {}, "Нечитаемые аргументы инструмента: ожидается JSON-объект.")
            return None
        if name not in tools:
            reject(call, name, args, f"Неизвестный инструмент: {name}.")
            return None

        part = _code_of(args.get("part_id"), "Part")
        if part is not None:
            if part not in known_codes:
                reject(
                    call,
                    name,
                    args,
                    f"Деталь {part} не встречалась ни в вопросе, ни в результатах инструментов. "
                    "Сначала вызови search_knowledge, чтобы узнать номер детали.",
                )
                return None
            args = {**args, "part_id": part}

        if name == ORDER_TOOL:
            if _as_int(args.get("qty")) not in named_quantities:
                return finish("Уточните, пожалуйста, сколько штук нужно заказать.")
            order, problem = _order_args(args)
            if problem is not None:
                reject(call, name, args, problem)
                return None
            if order["part_id"] in discontinued:
                reject(
                    call,
                    name,
                    args,
                    f"Деталь {order['part_id']} снята с производства, ERP не примет заказ. "
                    "Найди замену через search_knowledge.",
                )
                return None
            if not confirm:
                summary = (
                    f"Подготовлен заказ: деталь {order['part_id']}, {order['qty']} шт., склад {order['warehouse']}, "
                    f"модель {order['model']}. Подтвердите создание заказа."
                )
                return finish(summary, needs_confirmation=True, pending_action={"tool": ORDER_TOOL, "args": order})
            args = order

        execute(call, name, args)
        return None

    while True:
        if len(steps) >= max_steps:
            return stop_on_limit()
        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        if not response.tool_calls:
            return final_answer(response.content)
        messages.append(response.as_message())
        for call in response.tool_calls:
            if len(steps) >= max_steps:
                # у каждого вызова в истории должен быть ответ, даже если его не выполнили
                messages.append(tool_message(call, {"error": "Лимит вызовов инструментов исчерпан."}))
                continue
            stop = handle(call)
            if stop is not None:
                return stop
