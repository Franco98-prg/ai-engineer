"""Cliente de Anthropic (Claude) usando el SDK oficial asíncrono (AsyncAnthropic)."""

import os
from collections.abc import AsyncIterator

import anthropic
import httpx2
from anthropic import AsyncAnthropic

from clients.base import BaseLLMClient
from schemas import ChatMessage, LLMResponse, ModelConfig


def _error_message(e: Exception) -> str:
    """Traduce las excepciones del SDK a un mensaje controlado."""
    match e:
        case anthropic.RateLimitError():
            return "Límite de tasa o de cuota alcanzado (429). Probá de nuevo más tarde."
        case anthropic.AuthenticationError():
            return "API key de Anthropic inválida o ausente (401). Revisá ANTHROPIC_API_KEY."
        case anthropic.APITimeoutError():
            return "La solicitud a Anthropic superó el tiempo de espera."
        case anthropic.APIConnectionError():
            return "Error de red: no se pudo conectar con Anthropic."
        case anthropic.APIStatusError():
            return f"Error de la API de Anthropic ({e.status_code}): {e.message}"
        case _:
            return f"Error inesperado: {e}"


class AnthropicClient(BaseLLMClient):
    provider = "anthropic"
    default_model = "claude-opus-5-5"

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 3,
        timeout: float = 60.0,
        http_client: httpx2.AsyncClient | None = None,  # permite inyectar un mock en los tests
        api_key: str | None = None,
    ):
        super().__init__(model or os.getenv("ANTHROPIC_MODEL"))
        # max_retries: el SDK reintenta solo (con backoff exponencial) ante 429, 5xx y errores de red.
        self.client = AsyncAnthropic(
            api_key=api_key, max_retries=max_retries, timeout=timeout, http_client=http_client
        )

    def _params(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        # Diferencia con OpenAI: en Anthropic el "system" va en un parámetro aparte,
        # no dentro de la lista de mensajes.
        system = "\n".join(m.content for m in messages if m.role == "system")
        params = {
            "model": self._resolve_model(config),
            "max_tokens": config.max_tokens,
            "messages": [m.model_dump() for m in messages if m.role != "system"],
            # Si Claude rechaza la solicitud por seguridad, el servidor la reintenta
            # automáticamente con un modelo de respaldo.
            "betas": ["server-side-fallback-2026-07-01"],
            "fallbacks": "default",
        }
        if system:
            params["system"] = system
        # Nota: la temperatura se valida en ModelConfig pero NO se envía. Los modelos
        # actuales de Claude ya no aceptan temperature/top_p/top_k (responden 400).
        return params

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig | None = None
    ) -> LLMResponse:
        config = config or ModelConfig()
        model = self._resolve_model(config)
        try:
            response = await self.client.beta.messages.create(**self._params(messages, config))
            if response.stop_reason == "refusal":
                return LLMResponse(
                    provider=self.provider, model=model, error="El modelo rechazó la solicitud."
                )
            # response.content es una lista de bloques; nos quedamos con los de texto.
            text = "".join(b.text for b in response.content if b.type == "text")
            return LLMResponse(provider=self.provider, model=response.model, content=text)
        except Exception as e:  # noqa: BLE001 - la traducimos a un error controlado
            return LLMResponse(provider=self.provider, model=model, error=_error_message(e))

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig | None = None
    ) -> AsyncIterator[str]:
        config = config or ModelConfig()
        try:
            async with self.client.beta.messages.stream(**self._params(messages, config)) as s:
                async for text in s.text_stream:
                    yield text
        except Exception as e:  # noqa: BLE001
            yield f"\n[ERROR] {_error_message(e)}"
