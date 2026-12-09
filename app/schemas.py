"""Contratos de la API (Pydantic): validan la entrada y documentan la salida en /docs."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, examples=["¿Cómo bloqueo mi tarjeta?"])


class Source(BaseModel):
    id: str
    title: str
    score: float


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class ChatResponse(BaseModel):
    trace_id: str
    answer: str
    status: str = Field(..., description="answered | no_info | refused | error")
    refusal_reason: str | None = None
    citations: list[str] = []
    sources: list[Source] = []
    tools_used: list[str] = []
    pii_masked: list[str] = []
    grounded: bool = False
    latency_ms: int = 0
    usage: Usage = Usage()
    provider: str = ""
    prompt_version: str = ""
