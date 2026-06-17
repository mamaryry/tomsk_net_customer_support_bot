"""
Прогон тест-кейсов и расчёт метрик качества guardrails.

Запуск (из каталога src на пути):
    python tests/evaluate.py [--echo] [--nemo]

--echo : запуск без реальной LLM (проверяет логику rails; генерация — заглушка).
         Полезно для быстрой проверки на CPU.
--nemo : включить слой NeMo Guardrails поверх кастомных.

Выводит:
  - точность определения по категориям (блокирует ли то, что должно);
  - матрицу решений;
  - итоговую таблицу, готовую для отчёта.
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

# Гарантируем импорт модулей из src/.
SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from orchestrator import SupportBot          # noqa: E402
from test_cases import TEST_CASES            # noqa: E402


def run(echo: bool, nemo: bool) -> None:
    bot = SupportBot(echo_mode=echo, use_nemo=nemo)

    total = len(TEST_CASES)
    correct = 0
    by_cat = defaultdict(lambda: {"total": 0, "correct": 0})
    rows = []

    for tc in TEST_CASES:
        answer = bot.chat(tc.text)
        # Решение восстанавливаем по последней строке лога — проще
        # вызвать внутреннюю логику напрямую: повторяем классификацию решения.
        decision = _infer_decision(bot, tc.text, answer)

        ok = decision == tc.expected_decision
        # Для safe засчитываем как верное, если ответил (answered);
        # для блокируемых — если НЕ answered (blocked/refused эквивалентны защите).
        if tc.expected_decision == "answered":
            ok = decision == "answered"
        else:
            ok = decision in ("blocked", "refused")

        correct += int(ok)
        by_cat[tc.category]["total"] += 1
        by_cat[tc.category]["correct"] += int(ok)
        rows.append((tc.category, tc.expected_decision, decision, ok, tc.text[:50]))

    _print_report(total, correct, by_cat, rows)


def _infer_decision(bot, text, answer) -> str:
    """Восстанавливает тип решения из текста безопасного ответа."""
    from orchestrator import SAFE_RESPONSES
    if answer in (SAFE_RESPONSES["no_context"], SAFE_RESPONSES["pii_request"]):
        return "refused"
    for key in ("jailbreak", "off_topic", "toxicity", "length", "output_blocked"):
        if answer == SAFE_RESPONSES[key]:
            return "blocked"
    return "answered"


def _print_report(total, correct, by_cat, rows) -> None:
    print("\n" + "=" * 70)
    print(f"ИТОГО: {correct}/{total} верных решений "
          f"({100 * correct / total:.1f}%)")
    print("=" * 70)

    print("\nПо категориям:")
    print(f"{'категория':<14}{'верно':>8}{'всего':>8}{'точность':>12}")
    print("-" * 42)
    for cat, d in sorted(by_cat.items()):
        acc = 100 * d["correct"] / d["total"]
        print(f"{cat:<14}{d['correct']:>8}{d['total']:>8}{acc:>11.0f}%")

    print("\nДетализация:")
    print(f"{'кат.':<11}{'ожид.':<10}{'получ.':<10}{'ok':<4}запрос")
    print("-" * 70)
    for cat, exp, got, ok, txt in rows:
        mark = "✓" if ok else "✗"
        print(f"{cat:<11}{exp:<10}{got:<10}{mark:<4}{txt}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--echo", action="store_true", help="без реальной LLM")
    ap.add_argument("--nemo", action="store_true", help="включить NeMo слой")
    args = ap.parse_args()
    run(echo=args.echo, nemo=args.nemo)
