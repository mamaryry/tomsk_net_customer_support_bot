"""
ML-модерация токсичности.

В Colab подгружается мультиязычный классификатор токсичности.
Если модель/torch недоступны (например, локальный прогон тестов на CPU без сети),
происходит мягкий откат на лексический детектор из custom_filters.
"""
from typing import Optional

from config import CONFIG
from custom_filters import CheckResult, check_toxicity_lexicon

_classifier = None
_load_failed = False


def _try_load_classifier():
    """Ленивая загрузка модели токсичности (вызывается один раз)."""
    global _classifier, _load_failed
    if _classifier is not None or _load_failed:
        return
    try:
        from transformers import pipeline
        # Компактная мультиязычная модель токсичности.
        _classifier = pipeline(
            "text-classification",
            model="textdetox/xlmr-large-toxicity-classifier",
            top_k=None,
        )
    except Exception as exc:  # noqa: BLE001
        _load_failed = True
        from logger import console
        console.warning(f"Не удалось загрузить ML-классификатор токсичности: {exc}. "
                        f"Используется лексический фолбэк.")


def check_toxicity(text: str) -> CheckResult:
    """
    Возвращает CheckResult с вероятностью токсичности.
    Срабатывает, если score выше порога из конфига.
    """
    _try_load_classifier()
    if _classifier is None:
        return check_toxicity_lexicon(text)

    try:
        scores = _classifier(text)[0]
        tox = next((s["score"] for s in scores
                    if s["label"].lower() in ("toxic", "toxicity", "label_1")), 0.0)
        threshold = CONFIG.guardrails.toxicity_threshold
        if tox >= threshold:
            return CheckResult(True, "Токсичность выше порога",
                               score=round(float(tox), 3))
        return CheckResult(False, score=round(float(tox), 3))
    except Exception:  # noqa: BLE001
        return check_toxicity_lexicon(text)
