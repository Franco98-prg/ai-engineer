"""Cliente de OpenAI usando el SDK oficial asíncrono (AsyncOpenAI)."""

import os
from collections.abc import AsyncIterator

import openai
from openai import AsyncOpenAI

from clients.base import BaseLLMClient
from schemas import ChatMessage, LLMResponse, ModelConfig


def _error_message(e: Exception) -> str:
    """Traduce las excepciones del SDK a un mensaje controlado."""
    match e:
        case openai.RateLimitError():
            return "Límite de tasa o de cuota alcanzado (429). Probá de nuevo más tarde."
        case openai.AuthenticationError():
            return "API key de OpenAI inválida o ausente (401). Revisá OPENAI_API_KEY."
        case openai.APITimeoutError():
            return "La solicitud a OpenAI superó el tiempo de espera."
        case openai.APIConnectionError():
            return "Error de red: no se pudo conectar con OpenAI."
        case openai.APIStatusError():
            return f"Error de la API de OpenAI ({e.status_code}): {e.message}"
        case _:
            return f"Error inesperado: {e}"


class OpenAIClient(BaseLLMClient):
    provider = "openai"
    default_model = "gpt-4o-mini"

    def __init__(self, model: str | None = None, max_retries: int = 3, timeout: float = 60.0):
        super().__init__(model or os.getenv("OPENAI_MODEL"))
        # max_retries: el SDK reintenta solo (con backoff exponencial) ante 429, 5xx y errores de red.
        self.client = AsyncOpenAI(max_retries=max_retries, timeout=timeout)

    def _params(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        return {
            "model": self._resolve_model(config),
            "messages": [m.model_dump() for m in messages],  # Pydantic -> dict
            "temperature": config.temperature,
            "max_completion_tokens": config.max_tokens,
        }

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig | None = None
    ) -> LLMResponse:
        config = config or ModelConfig()
        model = self._resolve_model(config)
        try:
            # await: la llamada NO bloquea el event loop mientras el modelo "piensa".
            response = await self.client.chat.completions.create(**self._params(messages, config))
            return LLMResponse(
                provider=self.provider,
                model=response.model,
                content=response.choices[0].message.content or "",
            )
        except Exception as e:  # noqa: BLE001 - la traducimos a un error controlado
            return LLMResponse(provider=self.provider, model=model, error=_error_message(e))

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig | None = None
    ) -> AsyncIterator[str]:
        config = config or ModelConfig()
        try:
            response = await self.client.chat.completions.create(
                **self._params(messages, config), stream=True
            )
            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:  # noqa: BLE001
            yield f"\n[ERROR] {_error_message(e)}"
