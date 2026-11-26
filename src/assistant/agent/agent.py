"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

REFUSAL_TEXT = "В базе знаний не найдено."
NUMBER_RE = re.compile(r"\b\d+\b")

AGENT_SYSTEM_PROMPT = """Ты ассистент диспетчера сервисной службы «ПолярТех».
Используй инструменты для поиска в базе знаний и проверки остатков/цен в ERP.
Не выдумывай коды деталей, цены и остатки — бери их только из вопроса и ответов инструментов.
Различай ситуации: «остаток 0», «деталь не найдена/снята с производства» и «ERP недоступна»."""


def _extract_numbers(text: str) -> set[str]:
    return set(NUMBER_RE.findall(text))


def _ungrounded_tokens(answer: str, allowed_text: str) -> list[str]:
    bad: list[str] = []
    allowed_codes = set(find_codes(allowed_text))
    for code in find_codes(answer):
        if code not in allowed_codes:
            bad.append(code)
    allowed_nums = _extract_numbers(allowed_text)
    for num in _extract_numbers(answer):
        if num not in allowed_nums:
            bad.append(num)
    return bad


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение»."""
    messages: list[dict] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    sources: set[str] = set()
    cache: dict[tuple[str, str], dict] = {}
    evidence_texts: list[str] = [question]
    question_numbers = _extract_numbers(question)
    erp_failed = False

    for _ in range(max_steps + 1):
        response = llm.chat(messages, tools=TOOL_SCHEMAS)

        if not response.tool_calls:
            answer_text = response.content.strip()
            allowed_blob = "\n".join(evidence_texts)
            bad = _ungrounded_tokens(answer_text, allowed_blob)
            if bad:
                messages.append({"role": "assistant", "content": answer_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"В ответе есть неподтверждённые данные ({', '.join(bad)}). "
                            "Исправь ответ, используя только факты из вопроса и инструментов."
                        ),
                    }
                )
                retry = llm.chat(messages, tools=TOOL_SCHEMAS)
                answer_text = retry.content.strip()
                if _ungrounded_tokens(answer_text, allowed_blob):
                    return AgentResult(answer=REFUSAL_TEXT, steps=steps, sources=sorted(sources), refused=True)

            if erp_failed and "erp" not in answer_text.lower() and "не удалось" not in answer_text.lower():
                answer_text += "\nДанные ERP получить не удалось из-за недоступности системы."

            refused = REFUSAL_TEXT.lower() in answer_text.lower()
            return AgentResult(answer=answer_text, steps=steps, sources=sorted(sources), refused=refused)

        if len(steps) >= max_steps:
            partial = response.content.strip() or "Удалось выполнить только часть проверок."
            return AgentResult(
                answer=f"{partial}\nРабота прервана: исчерпан лимит шагов ({max_steps}).",
                steps=steps,
                sources=sorted(sources),
            )

        messages.append(response.as_message())

        for call in response.tool_calls:
            if len(steps) >= max_steps:
                break

            name = call.name
            args = call.arguments
            if not isinstance(args, dict) or "_raw" in args:
                err = "Нечитаемые аргументы инструмента: ожидается JSON-объект."
                steps.append(ToolStep(tool=name, args={}, error=err))
                messages.append(tool_message(call, {"error": err}))
                continue

            if name not in tools:
                err = f"Неизвестный инструмент: {name}."
                steps.append(ToolStep(tool=name, args=args, error=err))
                messages.append(tool_message(call, {"error": err}))
                continue

            # Проверка номера детали (FR-7)
            if "part_id" in args and isinstance(args["part_id"], str):
                norm_part = normalize_code(args["part_id"])
                known_codes = set(find_codes("\n".join(evidence_texts)))
                if norm_part and norm_part not in known_codes:
                    err = (
                        f"Деталь {norm_part} не встречалась в вопросе или предыдущих результатах. "
                        "Сначала вызови search_knowledge, чтобы найти правильный код детали."
                    )
                    steps.append(ToolStep(tool=name, args=args, error=err))
                    messages.append(tool_message(call, {"error": err}))
                    continue

            # Проверки для создания заказа (FR-7 и FR-9)
            if name == "create_service_order":
                qty = args.get("qty")
                if str(qty) not in question_numbers:
                    return AgentResult(
                        answer="Уточните, пожалуйста, какое количество деталей нужно заказать?",
                        steps=steps,
                        sources=sorted(sources),
                    )
                if not confirm:
                    return AgentResult(
                        answer="Подтвердите создание заказа на деталь.",
                        steps=steps,
                        sources=sorted(sources),
                        needs_confirmation=True,
                        pending_action={"tool": "create_service_order", "args": args},
                    )

            # Кеш повторных вызовов (FR-7)
            cache_key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if cache_key in cache:
                cached = cache[cache_key]
                steps.append(ToolStep(tool=name, args=args, result=cached))
                messages.append(tool_message(call, cached))
                continue

            # Выполнение с повторами при ErpUnavailable (FR-8)
            result: dict | None = None
            error: str | None = None
            for attempt in range(3):
                try:
                    result = tools[name](**args)
                    error = None
                    break
                except ErpUnavailable as exc:
                    error = f"ERP недоступна (попытка {attempt + 1}/3): {exc}"
                except TypeError as exc:
                    error = f"Некорректные аргументы для {name}: {exc}"
                    break

            if error is not None:
                erp_failed = True
                steps.append(ToolStep(tool=name, args=args, error=error))
                messages.append(tool_message(call, {"error": error}))
            else:
                assert result is not None
                cache[cache_key] = result
                if isinstance(result.get("sources"), list):
                    sources.update(result["sources"])
                evidence_texts.append(json.dumps(result, ensure_ascii=False))
                steps.append(ToolStep(tool=name, args=args, result=result, error=result.get("error")))
                messages.append(tool_message(call, result))

    return AgentResult(
        answer=f"Работа прервана: исчерпан лимит шагов ({max_steps}).",
        steps=steps,
        sources=sorted(sources),
    )