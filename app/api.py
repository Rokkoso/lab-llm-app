"""Módulo 6 — API REST (FastAPI). Documentación interactiva en http://localhost:8000/docs"""
from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI

from .agent import Assistant
from .config import get_settings
from .llm import build_llm
from .prompts import PROMPT_VERSION
from .retrieval import BM25Index
from .schemas import ChatRequest, ChatResponse

app = FastAPI(title="Lab LLM — Asistente Banco Andino", version="1.0.0")


@lru_cache
def get_assistant() -> Assistant:
    s = get_settings()
    return Assistant(s, build_llm(s), BM25Index.from_dir(s.docs_dir))


@app.get("/health")
def health(assistant: Assistant = Depends(get_assistant)) -> dict:
    return {"status": "ok", "provider": assistant.llm.name, "chunks_indexed": len(assistant.index.chunks),
            "prompt_version": PROMPT_VERSION}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, assistant: Assistant = Depends(get_assistant)) -> ChatResponse:
    # endpoint síncrono: FastAPI lo corre en un threadpool, no bloquea el event loop
    return assistant.ask(req.question)
