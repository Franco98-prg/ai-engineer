"""Modelos de Pydantic: la "forma" de los datos que entran y salen del cliente.

Definir esto primero evita trabajar con diccionarios anidados sueltos
({"role": ..., "content": ...}) que se rompen con un typo y nadie lo valida.
"""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Configuración de la llamada al modelo."""

    model: str | None = None  # None = usar el modelo por defecto del proveedor
    temperature: float = Field(default=0.7, ge=0, le=2)  # entre 0 y 2
    max_tokens: int = Field(default=1024, gt=0)  # mayor que 0


class LLMResponse(BaseModel):
    """Respuesta estructurada de generate(): nunca una excepción suelta."""

    provider: str
    model: str
    content: str = ""
    error: str | None = None  # si hubo un error controlado, viene acá

    @property
    def ok(self) -> bool:
        return self.error is None
