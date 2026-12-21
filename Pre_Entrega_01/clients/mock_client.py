"""Cliente simulado: permite probar todo sin API key y sin costo."""

import asyncio
from collections.abc import AsyncIterator

from clients.base import BaseLLMClient
from schemas import ChatMessage, LLMResponse, ModelConfig

RESPUESTA = (
    "La entropía es una medida del desorden de un sistema o, en teoría de la "
    "información, de la incertidumbre promedio de una fuente de datos."
)


class MockClient(BaseLLMClient):
    provider = "mock"
    default_model = "mock-1"

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig | None = None
    ) -> LLMResponse:
        await asyncio.sleep(0.5)  # simula la latencia de red sin bloquear
        return LLMResponse(provider=self.provider, model=self.model, content=RESPUESTA)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig | None = None
    ) -> AsyncIterator[str]:
        for palabra in RESPUESTA.split(" "):
            await asyncio.sleep(0.05)
            yield palabra + " "
