"""Ejecuta UNA pregunta contra el asistente y publica el resultado.

Pensado para el workflow "Pregúntale al bot" (.github/workflows/ask.yml), pero corre igual en local:
    QUESTION="¿Cómo bloqueo mi tarjeta?" python -m scripts.ask

- Lee la pregunta de la variable de entorno QUESTION (nunca interpolada en el shell del workflow).
- Escribe un resumen en Markdown en $GITHUB_STEP_SUMMARY (si existe) o en la consola.
- Guarda la respuesta completa en response.json (el workflow la sube como artefacto).
- Termina con código 1 si el asistente tuvo un error técnico.
"""
from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

from app.api import get_assistant

STATUS_LABEL = {
    "answered": "✅ Respondida",
    "no_info": "🤷 Sin información suficiente",
    "refused": "🛡️ Rechazada por guardrail",
    "error": "❌ Error técnico",
}


def render(question: str, r) -> str:
    q = html.escape(question)  # la pregunta es input externo: se muestra como texto, nunca como Markdown/HTML
    sources = "\n".join(f"| `{s.id}` | {html.escape(s.title)} | {s.score} |" for s in r.sources) or "| — | — | — |"
    return f"""## 🤖 Pregúntale al bot

**Pregunta**
> {q}

**Respuesta**
> {html.escape(r.answer)}

| Campo | Valor |
|---|---|
| Estado | {STATUS_LABEL.get(r.status, r.status)}{f" (`{r.refusal_reason}`)" if r.refusal_reason else ""} |
| Modelo | `{r.provider}` · prompt `{r.prompt_version}` |
| Citas | {", ".join(f"`{c}`" for c in r.citations) or "—"} |
| Tools usadas | {", ".join(f"`{t}`" for t in r.tools_used) or "—"} |
| PII enmascarada | {", ".join(r.pii_masked) or "—"} |
| Tokens (entrada / salida) | {r.usage.input_tokens} / {r.usage.output_tokens} |
| Costo estimado | ${r.usage.cost_usd:.5f} USD |
| Latencia | {r.latency_ms} ms |
| trace_id | `{r.trace_id}` |

<details><summary>Documentos recuperados</summary>

| id | Sección | Score BM25 |
|---|---|---|
{sources}

</details>
"""


def main() -> int:
    question = os.getenv("QUESTION", "").strip()
    if not question:
        print("Falta la variable de entorno QUESTION", file=sys.stderr)
        return 2

    r = get_assistant().ask(question)
    Path("response.json").write_text(r.model_dump_json(indent=2), encoding="utf-8")

    md = render(question, r)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md)
    print(md)
    return 1 if r.status == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
