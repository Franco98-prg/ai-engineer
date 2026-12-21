"""Contrato de salida del pipeline: lo que el LLM DEBE devolver."""

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class NivelCriticidad(str, Enum):
    BAJA = "baja"
    MEDIA = "media"
    ALTA = "alta"


class EntidadesTecnicas(BaseModel):
    """Entidades técnicas extraídas de un texto (log de error, descripción de arquitectura, etc.)."""

    tecnologias: list[str] = Field(
        description="Tecnologías, lenguajes, frameworks, bases de datos o servicios mencionados en el texto.",
    )
    nivel_de_criticidad: NivelCriticidad = Field(
        description="Gravedad del problema o riesgo descrito: baja, media o alta.",
    )
    resumen_tecnico: str = Field(
        description="Resumen técnico breve (1 o 2 oraciones) del texto, en español.",
    )

    # Las restricciones van en validadores (y no como min_length en Field) porque las APIs de
    # salida estructurada de OpenAI/Anthropic no aceptan todas las keywords de JSON Schema.
    # Si el LLM las incumple, Pydantic lanza ValidationError y la cadena reintenta.

    @field_validator("tecnologias")
    @classmethod
    def validar_tecnologias(cls, v: list[str]) -> list[str]:
        """Quita espacios, vacíos y duplicados (sin importar mayúsculas), manteniendo el orden."""
        vistas: set[str] = set()
        limpias: list[str] = []
        for t in (x.strip() for x in v):
            if t and t.lower() not in vistas:
                vistas.add(t.lower())
                limpias.append(t)
        if not limpias:
            raise ValueError("La lista de tecnologías no puede estar vacía.")
        return limpias

    @field_validator("resumen_tecnico")
    @classmethod
    def validar_resumen(cls, v: str) -> str:
        v = v.strip()
        if not 20 <= len(v) <= 500:
            raise ValueError(f"El resumen debe tener entre 20 y 500 caracteres (tiene {len(v)}).")
        return v
