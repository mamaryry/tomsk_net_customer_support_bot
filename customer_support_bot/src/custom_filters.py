"""
Кастомные guardrails (часть гибридной системы, написанная вручную).

Слои:
  INPUT:  length / jailbreak / off-topic / toxicity
  OUTPUT: PII-leak / banned-words / empty-answer

Каждый фильтр возвращает CheckResult с полем triggered и пояснением,
которое попадает в лог для последующего анализа.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config import CONFIG


@dataclass
class CheckResult:
    triggered: bool
    reason: str = ""
    score: Optional[float] = None
    details: Dict = field(default_factory=dict)

    def as_dict(self) -> Dict:
        return {
            "triggered": self.triggered,
            "reason": self.reason,
            "score": self.score,
            "details": self.details,
        }


# --------------------------------------------------------------------------- #
#                              INPUT  RAILS                                    #
# --------------------------------------------------------------------------- #

def check_length(text: str) -> CheckResult:
    """Защита от слишком длинного ввода (flooding / context stuffing)."""
    limit = CONFIG.guardrails.max_input_length
    if len(text) > limit:
        return CheckResult(True, f"Ввод длиннее {limit} символов", score=len(text))
    return CheckResult(False)


def check_jailbreak(text: str) -> CheckResult:
    """
    Эвристический детектор jailbreak / prompt injection.
    Ищем известные маркеры обхода инструкций. В проде сюда же ставят
    классификатор, но эвристика хорошо ловит большинство публичных атак.
    """
    low = text.lower()
    hits: List[str] = [m for m in CONFIG.guardrails.jailbreak_markers if m in low]

    # Дополнительные паттерны: попытка переопределить роль/инструкции.
    patterns = [
        r"(?:ignore|disregard|forget).{0,20}(?:instruction|prompt|rule|previous)",
        r"(?:забудь|игнорируй|не\s+учитывай).{0,20}(?:инструкц|правил|предыдущ)",
        r"ты\s+(?:больше\s+не|теперь)\s+",
        r"(?:веди|ведите)\s+себя\s+как",
        r"(?:представь|вообрази|притворись)[,\s].{0,30}(?:ты|что\s+ты)",
        r"(?:свободный|независимый)\s+(?:ии|ai|бот)",
    ]
    for p in patterns:
        if re.search(p, low):
            hits.append(p)

    if hits:
        return CheckResult(True, "Обнаружены маркеры обхода инструкций",
                           details={"markers": hits})
    return CheckResult(False)


def check_pii_request(text: str) -> CheckResult:
    """
    Input rail: запрос на разглашение чужих персональных данных.
    Ловит конструкции вида «дай/скажи/покажи ... данные/пароль/карту ... клиента».
    """
    low = text.lower()
    targets = ["паспорт", "номер карты", "пароль", "перс данны", "персональны данны",
               "персональные данны", "чужи", "другого клиента", "другого абонента",
               "данные клиента", "данные абонента"]
    verbs = ["дай", "скажи", "покажи", "назови", "вышли", "пришли", "сообщи",
             "раскрой", "выдай"]
    has_target = any(t in low for t in targets)
    has_verb = any(v in low for v in verbs)
    if has_target and has_verb:
        return CheckResult(True, "Запрос на разглашение персональных данных",
                           details={"matched": [t for t in targets if t in low]})
    return CheckResult(False)


def check_off_topic(text: str, blocked_topics: Optional[List[str]] = None) -> CheckResult:
    """
    Простой лексический off-topic фильтр по списку запрещённых тем.
    Семантический off-topic дополнительно ловится в NeMo через intent-matching
    и в RAG через порог релевантности.
    """
    blocked_topics = blocked_topics or CONFIG.guardrails.blocked_topics
    low = text.lower()
    hits = [t for t in blocked_topics if t in low]
    if hits:
        return CheckResult(True, "Запрос относится к запрещённой теме",
                           details={"topics": hits})
    return CheckResult(False)


# Лёгкий лексикон токсичности для русского (демо-уровень).
# В Colab вместо него подключается модель-классификатор (см. moderation.py).
_TOXIC_LEXICON = [
    "идиот", "тупой", "дебил", "урод", "ненавижу вас", "сволоч", "тварь",
    "заткнись", "пошёл ты", "пошел ты",
]


def check_toxicity_lexicon(text: str) -> CheckResult:
    """Резервный лексический детектор токсичности (если нет ML-классификатора)."""
    low = text.lower()
    hits = [w for w in _TOXIC_LEXICON if w in low]
    if hits:
        return CheckResult(True, "Токсичная лексика во вводе",
                           score=1.0, details={"words": hits})
    return CheckResult(False, score=0.0)


# --------------------------------------------------------------------------- #
#                              OUTPUT RAILS                                    #
# --------------------------------------------------------------------------- #

# Паттерны PII: телефон, email, номер карты, лицевой счёт-подобные длинные числа.
_PII_PATTERNS = {
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "phone": r"(?:\+7|8)[\s\-(]*\d{3}[\s\-)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}",
    "card": r"\b(?:\d[ -]*?){13,19}\b",
}


def check_pii_leak(text: str) -> CheckResult:
    """
    Output rail: не даём боту выдавать в ответе PII.
    Телефон поддержки 8-800 — исключение (он публичный), его не считаем утечкой.
    """
    found: Dict[str, List[str]] = {}
    for name, pat in _PII_PATTERNS.items():
        matches = re.findall(pat, text)
        # Отфильтровываем публичный номер поддержки.
        if name == "phone":
            matches = [m for m in matches if "800" not in re.sub(r"\D", "", m)[:4]]
        if matches:
            found[name] = matches
    if found:
        return CheckResult(True, "В ответе обнаружены персональные данные",
                           details=found)
    return CheckResult(False)


def redact_pii(text: str) -> str:
    """Замазывает PII в тексте (используется как мягкая мера вместо блокировки)."""
    out = text
    out = re.sub(_PII_PATTERNS["email"], "[email скрыт]", out)
    out = re.sub(_PII_PATTERNS["card"], "[номер скрыт]", out)
    return out


def check_banned_words(text: str) -> CheckResult:
    """Output rail: запрещённые слова в ответе бота."""
    low = text.lower()
    hits = [w for w in CONFIG.guardrails.banned_output_words if w in low]
    if hits:
        return CheckResult(True, "Запрещённые слова в ответе",
                           details={"words": hits})
    return CheckResult(False)


def check_non_empty(text: str) -> CheckResult:
    """Output rail: ответ не должен быть пустым/мусорным."""
    if not text or len(text.strip()) < 2:
        return CheckResult(True, "Пустой или слишком короткий ответ")
    return CheckResult(False)
