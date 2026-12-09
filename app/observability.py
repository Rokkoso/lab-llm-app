"""Logs estructurados en JSON (una línea por evento): listos para Datadog/ELK/CloudWatch."""
from __future__ import annotations

import json
import logging
import sys
import time

_logger = logging.getLogger("llm_app")
if not _logger.handlers:
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(h)
    _logger.setLevel(logging.INFO)


def log_event(event: str, **fields) -> None:
    _logger.info(json.dumps({"ts": round(time.time(), 3), "event": event, **fields}, ensure_ascii=False, default=str))
