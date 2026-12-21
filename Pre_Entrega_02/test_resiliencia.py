"""Prueba de la lógica de reintentos SIN API key: reemplaza el LLM por uno falso.

El modelo falso devuelve primero un JSON incompleto, después uno inválido y recién
al tercer intento uno correcto. Correr:  python test_resiliencia.py
"""

import asyncio
import logging

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from chain import build_chain, process_text

logging.basicConfig(level=logging.INFO, format="%(levelname)-7s | %(name)s | %(message)s")

RESPUESTA_OK = {
    "tecnologias": ["FastAPI", "Redis", "PostgreSQL"],
    "nivel_de_criticidad": "alta",
    "resumen_tecnico": "API con caché en Redis y persistencia en PostgreSQL; cuello de botella en conexiones.",
}


def fake_llm(respuestas: list[dict]) -> RunnableLambda:
    """Simula model.with_structured_output(..., include_raw=True): devuelve una respuesta por llamada."""
    cola = iter(respuestas)
    return RunnableLambda(lambda _prompt: next(cola))


def respuesta(finish: str, parsed=None, error=None) -> dict:
    raw = AIMessage(content="...", response_metadata={"finish_reason": finish})
    return {"raw": raw, "parsed": parsed, "parsing_error": error}


async def main() -> None:
    print("\n=== Caso 1: falla 2 veces y se recupera al 3er intento ===")
    llm = fake_llm([
        respuesta("length"),  # cortado por tokens
        respuesta("stop", error=OutputParserException("Invalid json output: {\"tecnologias\": [")),
        respuesta("stop", parsed=RESPUESTA_OK),
    ])
    resultado = await process_text("texto de prueba", chain=build_chain(structured_llm=llm))
    assert resultado is not None and resultado.nivel_de_criticidad.value == "alta"
    print("OK ->", resultado.model_dump(mode="json"))

    print("\n=== Caso 2: el validador de Pydantic rechaza una lista de tecnologías vacía ===")
    invalida = {**RESPUESTA_OK, "tecnologias": ["  ", ""]}
    llm = fake_llm([respuesta("stop", parsed=invalida)] * 2 + [respuesta("stop", parsed=RESPUESTA_OK)])
    resultado = await process_text("texto de prueba", chain=build_chain(structured_llm=llm))
    assert resultado is not None
    print("OK -> se recuperó tras rechazar la salida inválida")

    print("\n=== Caso 3: falla siempre -> error controlado, sin crash ===")
    llm = fake_llm([respuesta("length")] * 3)
    resultado = await process_text("texto de prueba", chain=build_chain(structured_llm=llm))
    assert resultado is None
    print("OK -> devolvió None después de agotar los reintentos")

    print("\nTodas las pruebas pasaron.")


if __name__ == "__main__":
    asyncio.run(main())
