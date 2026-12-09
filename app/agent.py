"""Módulo 5 — Orquestación (el "cerebro" de la app).

Pipeline por cada pregunta:
  guardrail entrada -> retrieval -> loop LLM <-> tools -> guardrail salida -> respuesta + traza
"""
from __future__ import annotations

import json
import time
import uuid

from .config import Settings
from .guardrails import check_input, check_output
from .llm import LLMClient
from .observability import log_event
from .prompts import NO_INFO_ANSWER, PROMPT_VERSION, REFUSAL_ANSWERS, SYSTEM_PROMPT, build_user_message
from .retrieval import BM25Index
from .schemas import ChatResponse, Source, Usage
from .tools import TOOL_SPECS, execute_tool


class Assistant:
    def __init__(self, settings: Settings, llm: LLMClient, index: BM25Index):
        self.s, self.llm, self.index = settings, llm, index

    def _cost(self, tin: int, tout: int) -> float:
        return round(tin / 1e6 * self.s.price_in_per_mtok + tout / 1e6 * self.s.price_out_per_mtok, 6)

    def ask(self, question: str) -> ChatResponse:
        trace_id = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        base = dict(trace_id=trace_id, provider=self.llm.name, prompt_version=PROMPT_VERSION)

        def done(resp: ChatResponse) -> ChatResponse:
            resp.latency_ms = int((time.perf_counter() - t0) * 1000)
            log_event("chat_completed", trace_id=trace_id, status=resp.status, reason=resp.refusal_reason,
                      tools=resp.tools_used, citations=resp.citations, grounded=resp.grounded,
                      latency_ms=resp.latency_ms, **resp.usage.model_dump(), provider=resp.provider,
                      prompt_version=resp.prompt_version)
            return resp

        # 1. Guardrail de entrada
        chk = check_input(question, self.s.max_input_chars)
        if not chk.allowed:
            return done(ChatResponse(**base, answer=REFUSAL_ANSWERS[chk.reason], status="refused",
                                     refusal_reason=chk.reason))

        # 2. Retrieval
        hits = self.index.search(chk.text, self.s.top_k, self.s.min_retrieval_score)
        sources = [Source(id=h.chunk.id, title=h.chunk.title, score=h.score) for h in hits]
        log_event("retrieval", trace_id=trace_id, hits=[(h.chunk.id, h.score) for h in hits])

        # 3. Loop agente: el LLM puede pedir tools hasta N veces (evita loops infinitos y costos sin techo)
        messages = [{"role": "user", "content": build_user_message(chk.text, hits)}]
        tin = tout = 0
        tools_used: list[str] = []
        answer = ""
        try:
            for _ in range(self.s.max_tool_iterations + 1):
                r = self.llm.complete(SYSTEM_PROMPT, messages, TOOL_SPECS)
                tin += r.input_tokens
                tout += r.output_tokens
                if not r.tool_calls:
                    answer = r.text
                    break
                messages.append({"role": "assistant", "content": r.content_blocks})
                results = []
                for call in r.tool_calls:
                    output, is_error = execute_tool(call.name, call.input)
                    tools_used.append(call.name)
                    log_event("tool_call", trace_id=trace_id, tool=call.name, args=call.input, error=is_error)
                    results.append({"type": "tool_result", "tool_use_id": call.id,
                                    "content": json.dumps(output, ensure_ascii=False), "is_error": is_error})
                messages.append({"role": "user", "content": results})
            else:
                log_event("max_iterations_reached", trace_id=trace_id)
        except Exception as e:  # noqa: BLE001 — el usuario nunca ve un stacktrace
            log_event("llm_error", trace_id=trace_id, error_type=type(e).__name__, error=str(e)[:300])
            return done(ChatResponse(**base, answer="Tuvimos un problema técnico. Intenta nuevamente en unos minutos.",
                                     status="error", sources=sources, pii_masked=chk.pii,
                                     usage=Usage(input_tokens=tin, output_tokens=tout, cost_usd=self._cost(tin, tout))))

        # 4. Guardrail de salida (groundedness + PII)
        out = check_output(answer, {h.chunk.id for h in hits}, bool(tools_used))
        usage = Usage(input_tokens=tin, output_tokens=tout, cost_usd=self._cost(tin, tout))
        if out.invalid_citations:
            log_event("invalid_citations", trace_id=trace_id, ids=out.invalid_citations)

        if not answer or "no tengo información suficiente" in answer.lower() or not out.grounded:
            return done(ChatResponse(**base, answer=NO_INFO_ANSWER, status="no_info", sources=sources,
                                     tools_used=tools_used, pii_masked=chk.pii, usage=usage))

        return done(ChatResponse(**base, answer=out.text, status="answered", citations=out.citations,
                                 sources=sources, tools_used=tools_used, pii_masked=chk.pii,
                                 grounded=out.grounded, usage=usage))
