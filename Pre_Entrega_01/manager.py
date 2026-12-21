"""AsyncLLMManager: elige qué cliente instanciar según LLM_PROVIDER (versión ampliada del LLMFactory)."""

import os

from clients import AnthropicClient, BaseLLMClient, MockClient, OpenAIClient


class AsyncLLMManager:
    PROVIDERS: dict[str, type[BaseLLMClient]] = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
        "mock": MockClient,
    }

    @classmethod
    def get_client(cls, provider: str | None = None) -> BaseLLMClient:
        """Devuelve el cliente del proveedor pedido o, si no se pasa, el de LLM_PROVIDER."""
        name = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()
        try:
            client_cls = cls.PROVIDERS[name]
        except KeyError:
            opciones = ", ".join(cls.PROVIDERS)
            raise ValueError(f"LLM_PROVIDER='{name}' no es válido. Opciones: {opciones}") from None
        return client_cls()
