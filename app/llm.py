"""Módulo 4 — Abstracción del proveedor de LLM.

El resto de la app depende de la interfaz `LLMClient`, no de un SDK concreto.
Así se puede: (a) testear sin red con `FakeLLM`, (b) cambiar de proveedor
(Ejercicio: agregar OpenAI/Ollama/Bedrock implementando `complete`).

Formato de mensajes: el de la Messages API de Anthropic (bloques text/tool_use/tool_result).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    content_blocks: list[dict[str, Any]]  # para re-inyectar en el historial
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = "end_turn"


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse: ...


# --------------------------------------------------------------------------- #
# Proveedor real: Anthropic (Claude)
# --------------------------------------------------------------------------- #
@dataclass
class AnthropicLLM:
    model: str
    max_tokens: int = 800
    timeout_s: float = 30
    max_retries: int = 2
    name: str = "anthropic"
    _client: Any = field(default=None, repr=False)

    def __post_init__(self):
        import anthropic  # import diferido: el modo fake no requiere el SDK

        # El SDK ya implementa reintentos con backoff exponencial para 429/5xx/timeouts.
        self._client = anthropic.Anthropic(timeout=self.timeout_s, max_retries=self.max_retries)

    def complete(self, system, messages, tools) -> LLMResponse:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=0,          # respuestas reproducibles para soporte/evals
            system=system,
            messages=messages,
            tools=tools,
        )
        blocks, texts, calls = [], [], []
        for b in resp.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
                texts.append(b.text)
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
                calls.append(ToolCall(b.id, b.name, dict(b.input)))
        return LLMResponse(
            text="\n".join(texts).strip(),
            tool_calls=calls,
            content_blocks=blocks,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            stop_reason=resp.stop_reason or "end_turn",
        )


# --------------------------------------------------------------------------- #
# Proveedor simulado: determinista, sin red, sin costo. Para tests, evals y CI.
# Imita lo justo de un LLM: decide si llamar una tool, y si no, responde
# citando el primer documento del contexto.
# --------------------------------------------------------------------------- #
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _parse_number(s: str) -> float:
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(\.\d{3})+", s):  # 5.000.000 -> miles con punto
        return float(s.replace(".", ""))
    return float(s.replace(",", "."))


@dataclass
class FakeLLM:
    name: str = "fake"
    _counter: int = 0

    def complete(self, system, messages, tools) -> LLMResponse:
        last = messages[-1]
        # 1) Si venimos de ejecutar una tool, redactar respuesta con su resultado
        if isinstance(last["content"], list) and last["content"] and last["content"][0].get("type") == "tool_result":
            result = json.loads(last["content"][0]["content"])
            return self._text(self._format_tool_result(result))

        user_text: str = last["content"]
        question = re.search(r"<pregunta>(.*)</pregunta>", user_text, re.S)
        q = (question.group(1) if question else user_text).lower()

        # 2) ¿Corresponde usar una tool?
        if m := re.search(r"r-\d{4,}", q):
            return self._tool("consultar_reclamo", {"numero": m.group().upper()})
        if any(w in q for w in ("simula", "cuota", "calcula")):
            args = self._credit_args(q)
            if args:
                return self._tool("simular_credito", args)

        # 3) Responder con el contexto recuperado (RAG)
        docs = re.findall(r'<doc id="([^"]+)" titulo="[^"]*">(.*?)</doc>', user_text, re.S)
        if not docs:
            return self._text("No tengo información suficiente para responder eso.")
        doc_id, text = docs[0]
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return self._text(f"{' '.join(sentences[:2])} [{doc_id}]")

    # helpers ---------------------------------------------------------------
    def _credit_args(self, q: str) -> dict[str, Any] | None:
        meses = re.search(r"(\d+)\s*mes", q)
        tasa = re.search(r"(\d+(?:[.,]\d+)?)\s*%", q)
        montos = [n for n in _NUM_RE.findall(q) if _parse_number(n) >= 100_000]
        if not (meses and montos):
            return None
        args: dict[str, Any] = {"monto": _parse_number(montos[0]), "meses": int(meses.group(1))}
        if tasa:
            args["tasa_mensual_pct"] = _parse_number(tasa.group(1))
        return args

    @staticmethod
    def _format_tool_result(r: dict[str, Any]) -> str:
        if "error" in r:
            return f"No pude completar la operación: {r['error']}."
        if "cuota_mensual" in r:
            clp = lambda n: f"${n:,}".replace(",", ".")  # noqa: E731 — formato chileno: $1.234.567
            return (f"Para un crédito de {clp(r['monto'])} a {r['meses']} meses con tasa "
                    f"{str(r['tasa_mensual_pct']).replace('.', ',')}% mensual, la cuota es {clp(r['cuota_mensual'])}, "
                    f"el total a pagar {clp(r['total_a_pagar'])} e intereses por {clp(r['intereses_totales'])}.")
        if r.get("encontrado"):
            return f"El reclamo {r['numero']} está: {r['estado']} (área {r['area']}, ingresado el {r['fecha_ingreso']})."
        return f"No encontré el reclamo {r.get('numero')}. Verifica el número."

    def _tool(self, name: str, args: dict[str, Any]) -> LLMResponse:
        self._counter += 1
        call = ToolCall(f"fake_tool_{self._counter}", name, args)
        return LLMResponse("", [call], [{"type": "tool_use", "id": call.id, "name": name, "input": args}],
                           input_tokens=200, output_tokens=30, stop_reason="tool_use")

    @staticmethod
    def _text(text: str) -> LLMResponse:
        return LLMResponse(text, [], [{"type": "text", "text": text}], input_tokens=300, output_tokens=60)


def build_llm(settings) -> LLMClient:
    if settings.llm_provider == "anthropic":
        return AnthropicLLM(settings.llm_model, settings.llm_max_tokens, settings.llm_timeout_s, settings.llm_max_retries)
    if settings.llm_provider == "fake":
        return FakeLLM()
    raise ValueError(f"LLM_PROVIDER no soportado: {settings.llm_provider}")
