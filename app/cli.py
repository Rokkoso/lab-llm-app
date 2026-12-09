"""Uso: python -m app.cli "¿Cómo bloqueo mi tarjeta?"   (sin argumento: modo interactivo)"""
from __future__ import annotations

import sys

from .api import get_assistant


def show(question: str) -> None:
    r = get_assistant().ask(question)
    print(f"\n🤖 {r.answer}")
    print(f"   status={r.status} citas={r.citations} tools={r.tools_used} "
          f"pii={r.pii_masked} {r.latency_ms}ms tokens={r.usage.input_tokens}/{r.usage.output_tokens}\n")


def main() -> None:
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
        return
    print("Asistente Banco Andino (Ctrl+C para salir)")
    try:
        while True:
            q = input("👤 ").strip()
            if q:
                show(q)
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
