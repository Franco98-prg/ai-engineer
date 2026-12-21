"""Interfaz común para todos los proveedores de LLM."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, LLMResponse, ModelConfig


class BaseLLMClient(ABC):
    """Clase base abstracta: todo proveedor debe implementar generate() y stream().

    Gracias a esto, main.py no sabe (ni le importa) si habla con OpenAI o Anthropic.
    """

    provider: str = "base"
    default_model: str = ""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or self.default_model

    def _resolve_model(self, config: ModelConfig) -> str:
        return config.model or self.model

    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig | None = None
    ) -> LLMResponse:
        """Devuelve la respuesta completa (o un LLMResponse con error)."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], config: ModelConfig | None = None
    ) -> AsyncIterator[str]:
        """Generador asíncrono: devuelve los fragmentos de texto a medida que llegan."""
