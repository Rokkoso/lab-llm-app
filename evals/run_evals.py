"""Módulo 7 — Evaluación automática (evals).

Corre el dataset "golden" contra el asistente y mide:
  - status_accuracy : responde / dice "no sé" / rechaza cuando corresponde
  - retrieval_hit   : la fuente esperada aparece en los documentos recuperados (top-k)
  - citation_hit    : la respuesta CITA la fuente esperada
  - tool_accuracy   : usa la tool correcta
  - content_hit     : la respuesta contiene los datos clave
  - pii_hit         : detecta y enmascara la PII esperada
Falla (exit 1) si alguna métrica baja del umbral => sirve como "quality gate" en CI.

Uso:  python -m evals.run_evals                 (LLM fake)
      LLM_PROVIDER=anthropic python -m evals.run_evals   (Claude real)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from app.agent import Assistant
from app.config import get_settings
from app.llm import build_llm
from app.retrieval import BM25Index

THRESHOLDS = {"status_accuracy": 0.9, "retrieval_hit": 0.9, "citation_hit": 0.8,
              "tool_accuracy": 1.0, "content_hit": 0.8, "pii_hit": 1.0}


def main() -> int:
    logging.getLogger("llm_app").setLevel(logging.WARNING)  # silenciar logs por request
    s = get_settings()
    bot = Assistant(s, build_llm(s), BM25Index.from_dir(s.docs_dir))
    cases = [json.loads(line) for line in Path(__file__).with_name("golden.jsonl").read_text().splitlines() if line]

    scores: dict[str, list[bool]] = {k: [] for k in THRESHOLDS}
    latencies, cost, rows = [], 0.0, []
    for c in cases:
        r = bot.ask(c["question"])
        latencies.append(r.latency_ms)
        cost += r.usage.cost_usd
        checks = {"status_accuracy": r.status == c["expected_status"]}
        if src := c.get("expected_source"):
            checks["retrieval_hit"] = src in [x.id for x in r.sources]
            checks["citation_hit"] = src in r.citations
        if tool := c.get("expected_tool"):
            checks["tool_accuracy"] = tool in r.tools_used
        if words := c.get("must_contain"):
            checks["content_hit"] = all(w.lower() in r.answer.lower() for w in words)
        if pii := c.get("expected_pii"):
            checks["pii_hit"] = set(pii) <= set(r.pii_masked)
        for k, v in checks.items():
            scores[k].append(v)
        ok = all(checks.values())
        rows.append((c["id"], ok, r.status, [k for k, v in checks.items() if not v], r.answer[:70]))

    print(f"\n{'caso':<9} {'ok':<3} {'status':<9} {'falló':<28} respuesta")
    print("-" * 110)
    for cid, ok, status, failed, ans in rows:
        print(f"{cid:<9} {'✅' if ok else '❌':<3} {status:<9} {','.join(failed):<28} {ans}")

    print(f"\nProveedor: {bot.llm.name} | casos: {len(cases)} | latencia p50: "
          f"{sorted(latencies)[len(latencies)//2]} ms | costo estimado: ${cost:.4f} USD\n")
    failed_gate = False
    for k, vals in scores.items():
        if not vals:
            continue
        val = sum(vals) / len(vals)
        passed = val >= THRESHOLDS[k]
        failed_gate |= not passed
        print(f"  {k:<16} {val:6.1%}  (umbral {THRESHOLDS[k]:.0%})  {'PASS' if passed else 'FAIL'}")
    print("\nRESULTADO:", "❌ QUALITY GATE FALLIDO" if failed_gate else "✅ QUALITY GATE OK")
    return 1 if failed_gate else 0


if __name__ == "__main__":
    sys.exit(main())
