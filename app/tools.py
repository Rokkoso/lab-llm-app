"""Módulo 2 — Tools (function calling).

Regla de oro: el LLM decide QUÉ herramienta usar; el cálculo y los datos los pone
código determinista. Los LLM no son calculadoras ni bases de datos.
Cada tool tiene: función Python + JSON Schema (contrato que ve el modelo).
"""
from __future__ import annotations

from typing import Any, Callable

# "Base de datos" simulada de reclamos
_RECLAMOS = {
    "R-100200": {"estado": "En revisión", "fecha_ingreso": "2026-11-28", "area": "Tarjetas"},
    "R-100201": {"estado": "Resuelto a favor del cliente", "fecha_ingreso": "2026-11-15", "area": "Transferencias"},
}


class ToolError(Exception):
    """Error de validación de argumentos: se devuelve al LLM para que se corrija."""


def simular_credito(monto: float, meses: int, tasa_mensual_pct: float = 1.1) -> dict[str, Any]:
    """Cuota fija (sistema francés)."""
    if not 500_000 <= monto <= 30_000_000:
        raise ToolError("El monto debe estar entre 500.000 y 30.000.000 de pesos")
    if not 6 <= meses <= 60:
        raise ToolError("El plazo debe estar entre 6 y 60 meses")
    if not 0 < tasa_mensual_pct < 5:
        raise ToolError("La tasa mensual debe estar entre 0 y 5%")
    i = tasa_mensual_pct / 100
    cuota = monto * i / (1 - (1 + i) ** -meses)
    total = cuota * meses
    return {
        "monto": round(monto),
        "meses": meses,
        "tasa_mensual_pct": tasa_mensual_pct,
        "cuota_mensual": round(cuota),
        "total_a_pagar": round(total),
        "intereses_totales": round(total - monto),
    }


def consultar_reclamo(numero: str) -> dict[str, Any]:
    numero = numero.strip().upper()
    if not numero.startswith("R-"):
        raise ToolError("El número de reclamo debe tener formato R-123456")
    reclamo = _RECLAMOS.get(numero)
    if reclamo is None:
        return {"numero": numero, "encontrado": False}
    return {"numero": numero, "encontrado": True, **reclamo}


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "simular_credito",
        "description": "Calcula la cuota mensual, total a pagar e intereses de un crédito de consumo. "
                       "Úsala siempre que el usuario pida simular o calcular una cuota.",
        "input_schema": {
            "type": "object",
            "properties": {
                "monto": {"type": "number", "description": "Monto solicitado en pesos chilenos"},
                "meses": {"type": "integer", "description": "Plazo en meses (6 a 60)"},
                "tasa_mensual_pct": {"type": "number", "description": "Tasa mensual en %. Por defecto 1.1"},
            },
            "required": ["monto", "meses"],
        },
    },
    {
        "name": "consultar_reclamo",
        "description": "Consulta el estado de un reclamo a partir de su número de seguimiento (formato R-123456).",
        "input_schema": {
            "type": "object",
            "properties": {"numero": {"type": "string", "description": "Número de reclamo, ej: R-100200"}},
            "required": ["numero"],
        },
    },
]

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "simular_credito": simular_credito,
    "consultar_reclamo": consultar_reclamo,
}


def execute_tool(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Ejecuta una tool de forma segura. Retorna (resultado, es_error). Nunca lanza."""
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return {"error": f"Herramienta desconocida: {name}"}, True
    try:
        return fn(**args), False
    except ToolError as e:
        return {"error": str(e)}, True
    except TypeError as e:  # argumentos faltantes o sobrantes
        return {"error": f"Argumentos inválidos: {e}"}, True
