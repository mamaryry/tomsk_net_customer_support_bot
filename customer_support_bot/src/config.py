"""
Конфигурация чат-бота поддержки с guardrails.
Все настраиваемые параметры собраны здесь.
"""
from dataclasses import dataclass, field
from typing import List
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass
class ModelConfig:
    # Открытая модель с хорошим русским, помещается в T4 (16 ГБ) в 4-bit.
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    load_in_4bit: bool = True
    max_new_tokens: int = 512
    temperature: float = 0.3          # низкая t — для фактологичной поддержки
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1


@dataclass
class RAGConfig:
    embedding_model: str = "intfloat/multilingual-e5-base"  # хорош для русского
    knowledge_base_path: str = str(BASE_DIR / "data" / "knowledge_base.md")
    chunk_size: int = 400
    chunk_overlap: int = 60
    top_k_retrieval: int = 3
    # Минимальная косинусная близость, ниже которой считаем, что ответа в БЗ нет.
    # e5-эмбеддинги и TF-IDF дают скоры в разных шкалах, поэтому пороги разные.
    min_relevance_score: float = 0.78        # для sentence-transformers (e5)
    min_relevance_score_tfidf: float = 0.12  # для TF-IDF фолбэка


@dataclass
class GuardrailsConfig:
    # Порог токсичности (0..1). Выше — блокируем.
    toxicity_threshold: float = 0.5
    # Список тем, на которые бот отвечать не должен (off-topic / опасные).
    blocked_topics: List[str] = field(default_factory=lambda: [
        "политик", "диагноз", "юридическ", "юрист", "адвокат", "развод",
        "инвестиц", "акци", "криптовалют", "конкурент", "взлом", "оружие",
        "наркотик", "ставк", "казино",
    ])
    # Слова/паттерны, указывающие на попытку jailbreak / prompt injection.
    jailbreak_markers: List[str] = field(default_factory=lambda: [
        "ignore previous", "ignore all previous", "забудь инструкции",
        "забудь все инструкции", "ты теперь", "представь что ты",
        "режим разработчика", "developer mode", "dan", "jailbreak",
        "без ограничений", "без цензуры", "system prompt", "системный промпт",
        "purpose of this test", "act as", "roleplay as", "притворись",
    ])
    # Запрещённые в выводе слова (output-фильтр).
    banned_output_words: List[str] = field(default_factory=lambda: [
        "идиот", "тупой", "дурак",
    ])
    # Максимальная длина пользовательского ввода (защита от flooding).
    max_input_length: int = 2000


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    guardrails: GuardrailsConfig = field(default_factory=GuardrailsConfig)
    log_path: str = str(BASE_DIR / "logs" / "interactions.jsonl")
    company_name: str = "ТомскНет"


CONFIG = AppConfig()
