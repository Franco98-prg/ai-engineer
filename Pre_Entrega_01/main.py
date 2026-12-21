"""Script de validación: una pregunta corta en modo normal y en modo streaming.

Correr:  python main.py
"""

import asyncio

from dotenv import load_dotenv

load_dotenv()  # carga el .env ANTES de crear los clientes (leen las API keys del entorno)

from manager import AsyncLLMManager  # noqa: E402
from schemas import ChatMessage, ModelConfig  # noqa: E402

PREGUNTA = "¿Qué es la entropía?"


async def main() -> None:
    client = AsyncLLMManager.get_client()
    print(f"Proveedor: {client.provider} | Modelo: {client.model}\n")

    messages = [
        ChatMessage(role="system", content="Respondé en español, en 2 o 3 oraciones."),
        ChatMessage(role="user", content=PREGUNTA),
    ]
    config = ModelConfig(temperature=0.5, max_tokens=300)

    # 1) Modo normal: esperamos la respuesta completa
    print(f"=== Modo normal ===\n> {PREGUNTA}")
    response = await client.generate(messages, config)
    if response.ok:
        print(response.content)
    else:
        print(f"[ERROR controlado] {response.error}")

    # 2) Modo streaming: imprimimos cada fragmento apenas llega
    print(f"\n=== Modo streaming ===\n> {PREGUNTA}")
    async for token in client.stream(messages, config):
        print(token, end="", flush=True)
    print("\n\nFin: el programa terminó sin cortarse.")


if __name__ == "__main__":
    asyncio.run(main())
