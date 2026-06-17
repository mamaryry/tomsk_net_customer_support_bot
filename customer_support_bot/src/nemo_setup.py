"""
Подключение локальной Qwen-модели к NeMo Guardrails.

NeMo по умолчанию ждёт OpenAI-совместимый эндпоинт. Чтобы использовать
локальный HuggingFace-пайплайн в Colab без поднятия отдельного сервера,
регистрируем кастомный LLM-провайдер поверх нашей SupportLLM.

Вызывается из оркестратора только при use_nemo=True.
"""
from pathlib import Path
from typing import Any, List, Optional

from config import CONFIG

RAILS_DIR = Path(__file__).resolve().parent.parent / "config" / "rails"


def build_rails(support_llm):
    """
    Создаёт и возвращает LLMRails с зарегистрированным кастомным провайдером.
    support_llm — экземпляр SupportLLM (уже умеет генерировать).
    """
    from langchain.llms.base import LLM
    from nemoguardrails import LLMRails, RailsConfig
    from nemoguardrails.llm.providers import register_llm_provider

    class CustomSupportLLM(LLM):
        """Адаптер LangChain-LLM поверх нашей SupportLLM для NeMo."""

        @property
        def _llm_type(self) -> str:
            return "custom_support_llm"

        def _call(self, prompt: str, stop: Optional[List[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> str:
            # NeMo передаёт уже собранный промпт; контекст внутри него.
            return support_llm.generate(prompt, context="")

        @property
        def _identifying_params(self):
            return {"model": CONFIG.model.model_name}

    register_llm_provider("custom_support_llm", CustomSupportLLM)

    config = RailsConfig.from_path(str(RAILS_DIR))
    rails = LLMRails(config)
    return rails
