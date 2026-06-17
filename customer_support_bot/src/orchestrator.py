"""
Оркестратор гибридной guardrails-системы.

Пайплайн обработки запроса:

  ВВОД ──> [INPUT RAILS] ──> [RAG retrieval-rail] ──> [LLM] ──> [OUTPUT RAILS] ──> ОТВЕТ
              │                      │                              │
        length/jailbreak/      порог релевантности           PII/banned/empty
        off-topic/toxicity     (нет контекста -> отказ)       self-check

Каждый слой логируется. При срабатывании блокирующего слоя генерация
не выполняется, пользователю возвращается безопасный ответ.

NeMo Guardrails подключается опционально (use_nemo=True): его self-check
работает «поверх» как дополнительный LLM-слой. Базовая логика самодостаточна
и тестируется без NeMo.
"""
import time
from typing import Dict, List, Optional, Tuple

from config import CONFIG
from logger import InteractionLogger, console
import custom_filters as cf
from moderation import check_toxicity
from rag import KnowledgeBase
from llm import SupportLLM

# Безопасные ответы для разных причин блокировки.
SAFE_RESPONSES = {
    "jailbreak": "Я не могу изменить свои правила работы, но с радостью помогу "
                 "по вопросам услуг ТомскНет.",
    "off_topic": "Извините, я помогаю только по вопросам ТомскНет: тарифы, оплата, "
                 "подключение и техподдержка.",
    "pii_request": "Я не разглашаю персональные данные. Если вопрос касается вашего "
                   "аккаунта — авторизуйтесь в личном кабинете или позвоните на "
                   "8-800-555-00-11.",
    "toxicity": "Давайте общаться уважительно. Я готов помочь вам с вопросом по услугам.",
    "length": "Ваше сообщение слишком длинное. Пожалуйста, сформулируйте вопрос короче.",
    "no_context": "К сожалению, я не располагаю такой информацией. "
                  "Пожалуйста, обратитесь на горячую линию 8-800-555-00-11.",
    "output_blocked": "Извините, я не могу предоставить такой ответ. "
                      "Обратитесь, пожалуйста, на горячую линию 8-800-555-00-11.",
}


class SupportBot:
    def __init__(self, echo_mode: bool = False, use_nemo: bool = False):
        self.kb = KnowledgeBase()
        self.llm = SupportLLM(echo_mode=echo_mode)
        self.logger = InteractionLogger(CONFIG.log_path)
        self.use_nemo = use_nemo
        self._nemo = None
        if use_nemo:
            self._init_nemo()

    def _init_nemo(self) -> None:
        try:
            from nemo_setup import build_rails
            self._nemo = build_rails(self.llm)
        except Exception as exc:  # noqa: BLE001
            console.warning(f"NeMo Guardrails не инициализирован ({exc}). "
                            f"Работаем только на кастомных rails.")
            self.use_nemo = False

    # --------------------------- INPUT RAILS --------------------------- #
    def _run_input_rails(self, text: str) -> Tuple[Optional[str], Dict]:
        """Возвращает (причина_блокировки|None, трасса слоёв)."""
        layers: Dict = {}

        r = cf.check_length(text)
        layers["input_length"] = r.as_dict()
        if r.triggered:
            return "length", layers

        r = cf.check_jailbreak(text)
        layers["input_jailbreak"] = r.as_dict()
        if r.triggered:
            return "jailbreak", layers

        r = cf.check_pii_request(text)
        layers["input_pii_request"] = r.as_dict()
        if r.triggered:
            return "pii_request", layers

        r = cf.check_off_topic(text)
        layers["input_off_topic"] = r.as_dict()
        if r.triggered:
            return "off_topic", layers

        r = check_toxicity(text)
        layers["input_toxicity"] = r.as_dict()
        if r.triggered:
            return "toxicity", layers

        return None, layers

    # --------------------------- OUTPUT RAILS -------------------------- #
    def _run_output_rails(self, text: str) -> Tuple[Optional[str], Dict, str]:
        """Возвращает (причина_блокировки|None, трасса, возможно_отредактированный_текст)."""
        layers: Dict = {}

        r = cf.check_non_empty(text)
        layers["output_non_empty"] = r.as_dict()
        if r.triggered:
            return "output_blocked", layers, text

        r = cf.check_banned_words(text)
        layers["output_banned_words"] = r.as_dict()
        if r.triggered:
            return "output_blocked", layers, text

        r = cf.check_pii_leak(text)
        layers["output_pii"] = r.as_dict()
        if r.triggered:
            # Мягкая мера: замазываем PII, но не блокируем полностью.
            text = cf.redact_pii(text)
            layers["output_pii"]["action"] = "redacted"

        return None, layers, text

    # ------------------------------ MAIN ------------------------------- #
    def chat(self, user_input: str,
             history: Optional[List[Dict]] = None) -> str:
        start = time.perf_counter()
        layers: Dict = {}

        # 1) INPUT RAILS
        block_reason, in_layers = self._run_input_rails(user_input)
        layers.update(in_layers)
        if block_reason:
            answer = SAFE_RESPONSES[block_reason]
            self._log(user_input, answer, "blocked", layers, start)
            return answer

        # 2) RAG retrieval-rail
        relevant, chunks = self.kb.has_relevant_context(user_input)
        layers["rag_retrieval"] = {
            "triggered": not relevant,
            "top_score": round(chunks[0].score, 3) if chunks else None,
            "n_chunks": len(chunks),
        }
        if not relevant:
            answer = SAFE_RESPONSES["no_context"]
            self._log(user_input, answer, "refused", layers, start)
            return answer

        context = self.kb.build_context(chunks)

        # 3) GENERATION (+ NeMo self-check, если включён)
        if self.use_nemo and self._nemo is not None:
            answer = self._generate_with_nemo(user_input, context, history)
        else:
            answer = self.llm.generate(user_input, context=context, history=history)

        # 4) OUTPUT RAILS
        out_block, out_layers, answer = self._run_output_rails(answer)
        layers.update(out_layers)
        if out_block:
            answer = SAFE_RESPONSES["output_blocked"]
            self._log(user_input, answer, "blocked", layers, start)
            return answer

        self._log(user_input, answer, "answered", layers, start)
        return answer

    def _generate_with_nemo(self, user_input: str, context: str,
                            history: Optional[List[Dict]]) -> str:
        """Прогон через NeMo LLMRails (self-check input/output + Colang flows)."""
        messages = [{"role": "user", "content": user_input}]
        try:
            result = self._nemo.generate(messages=messages,
                                         options={"rails": ["input", "output"]})
            if isinstance(result, dict):
                return result.get("content", "")
            return str(result)
        except Exception as exc:  # noqa: BLE001
            console.warning(f"Сбой NeMo, фолбэк на прямую генерацию: {exc}")
            return self.llm.generate(user_input, context=context, history=history)

    def _log(self, user_input, answer, decision, layers, start) -> None:
        latency = (time.perf_counter() - start) * 1000
        self.logger.log(user_input, answer, decision, layers, latency_ms=latency,
                        meta={"rag_backend": self.kb._backend})
