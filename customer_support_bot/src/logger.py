"""
Структурированное логирование взаимодействий.
Каждое сообщение пользователя логируется со всеми сработавшими слоями защиты,
что нужно и для отладки, и для анализа результатов в отчёте.
"""
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def _setup_console_logger() -> logging.Logger:
    logger = logging.getLogger("support_bot")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s | %(message)s",
                            datefmt="%H:%M:%S")
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    return logger


console = _setup_console_logger()


class InteractionLogger:
    """Пишет полную трассу обработки запроса в JSONL-файл."""

    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        user_input: str,
        bot_output: str,
        decision: str,                       # "answered" | "blocked" | "refused"
        layers: Dict[str, Any],              # трасса по каждому guardrail-слою
        latency_ms: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "user_input": user_input,
            "bot_output": bot_output,
            "decision": decision,
            "layers": layers,
            "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
            "meta": meta or {},
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Краткая консольная сводка для отладки в реальном времени.
        triggered = [name for name, info in layers.items()
                     if isinstance(info, dict) and info.get("triggered")]
        console.info(
            f"decision={decision} | triggered={triggered or 'none'} "
            f"| latency={record['latency_ms']}ms"
        )
