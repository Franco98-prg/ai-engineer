"""Mini-script de prueba asíncrono: corre el pipeline sobre varios textos con el LLM real.

Correr:  python main.py
"""

import asyncio
import json
import logging

from chain import build_chain, process_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                    datefmt="%H:%M:%S")
# Silenciamos los logs HTTP de los SDK para ver solo los del pipeline.
for ruidoso in ("httpx", "openai", "anthropic"):
    logging.getLogger(ruidoso).setLevel(logging.WARNING)

TEXTOS = {
    "Descripción de arquitectura": (
        "Nuestra API está hecha con FastAPI y corre en contenedores Docker sobre Kubernetes. Usamos Redis "
        "como caché de sesiones y PostgreSQL para persistencia. En horas pico el pool de conexiones a la base "
        "se agota y las respuestas pasan de 80 ms a más de 4 segundos."
    ),
    "Log de error": (
        "2026-12-20 03:14:07 ERROR [payment-worker] celery.worker: Task charge_card[af31] raised "
        "psycopg2.OperationalError: could not connect to server: Connection refused. Is the server running "
        "on host 'db-primary' and accepting TCP/IP connections on port 5432? Retries exhausted (5/5). "
        "Stripe webhook queue backlog: 12,483 messages."
    ),
    "Prueba de estrés (texto ambiguo)": (
        "Desde ayer algo anda raro con el sistema, a veces tarda y otras veces no. El equipo de infra dice "
        "que no tocó nada, pero después del último deploy los usuarios se quejan."
    ),
}


async def main() -> None:
    # 1) Textos normales y ambiguo
    for titulo, texto in TEXTOS.items():
        print(f"\n{'=' * 20} {titulo} {'=' * 20}")
        resultado = await process_text(texto)
        if resultado:
            print(json.dumps(resultado.model_dump(mode="json"), indent=2, ensure_ascii=False))
        else:
            print("No se pudo obtener un objeto válido (ver logs).")

    # 2) Respuesta cortada a propósito: max_tokens muy bajo -> finish_reason="length"/"max_tokens".
    #    El pipeline lo detecta, reintenta y termina con un error controlado (sin crash).
    print(f"\n{'=' * 20} Prueba de truncamiento (max_tokens=15) {'=' * 20}")
    resultado = await process_text(TEXTOS["Log de error"], chain=build_chain(max_tokens=15))
    print(resultado or "Resultado: None (respuesta incompleta detectada, el programa sigue).")


if __name__ == "__main__":
    asyncio.run(main())
