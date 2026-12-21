"""Pipeline LCEL de extracción de entidades técnicas.

    prompt | model.with_structured_output(EntidadesTecnicas) | validar_salida   (+ .with_retry())
"""

import logging
import os

from dotenv import load_dotenv
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import ValidationError

from schemas import EntidadesTecnicas

load_dotenv()

logger = logging.getLogger("pipeline")


class OutputIncompletoError(Exception):
    """El LLM cortó la respuesta (sin tokens) o no devolvió un objeto: el JSON está incompleto."""


# Errores que justifican volver a llamar al modelo: JSON mal formado, incompleto o inválido.
ERRORES_REINTENTABLES = (OutputIncompletoError, OutputParserException, ValidationError)
MAX_INTENTOS = 3


# ---------- 1) Modelo: misma lógica que el Módulo 1 (LLM_PROVIDER en el .env) ----------
def build_model(max_tokens: int = 1024) -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,  # extracción: queremos respuestas deterministas
            max_tokens=max_tokens,
            max_retries=2,  # reintentos de red / rate limit (los hace el SDK)
            timeout=60,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        # Sin temperature: los modelos actuales de Claude no la aceptan (responden 400).
        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5"),
            max_tokens=max_tokens,
            max_retries=2,
            timeout=60,
        )
    raise ValueError(f"LLM_PROVIDER='{provider}' no es válido. Opciones: openai, anthropic")


# ---------- 2) Prompt template modular (sin f-strings) ----------
SYSTEM_PROMPT = (
    "Sos un ingeniero de software senior especializado en análisis de incidentes y arquitectura. "
    "Tu tarea es extraer información técnica estructurada del texto que te pasa el usuario."
)

INSTRUCCIONES_FORMATO = """\
Devolvé un objeto con estos campos:
- tecnologias: lista con TODAS las tecnologías mencionadas (lenguajes, frameworks, bases de datos, \
servicios cloud, herramientas). Usá su nombre canónico (ej. "PostgreSQL", no "postgres"). Nunca vacía: \
si no se nombra ninguna explícitamente, inferí la más probable a partir del contexto.
- nivel_de_criticidad:
    * "alta": caída del servicio, pérdida de datos, seguridad comprometida o impacto directo en usuarios.
    * "media": degradación de rendimiento, errores intermitentes o riesgo a futuro.
    * "baja": descripción informativa, mejora o problema sin impacto visible.
- resumen_tecnico: 1 o 2 oraciones en español (entre 20 y 500 caracteres) que resuman el problema o la \
arquitectura y, si existe, el cuello de botella."""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{format_instructions}\n\nTexto a analizar:\n<texto>\n{texto}\n</texto>"),
    ]
).partial(format_instructions=INSTRUCCIONES_FORMATO)


# ---------- 3) Validación de la salida (finish_reason + parseo) ----------
def validar_salida(resultado: dict) -> EntidadesTecnicas:
    """Recibe {"raw", "parsed", "parsing_error"} de with_structured_output(include_raw=True).

    Lanza una excepción reintentable si la respuesta está cortada, mal formada o es inválida.
    """
    raw = resultado["raw"]
    meta = getattr(raw, "response_metadata", {}) or {}
    # OpenAI lo llama finish_reason; Anthropic, stop_reason.
    fin = meta.get("finish_reason") or meta.get("stop_reason")
    logger.debug("Respuesta recibida (finish_reason=%s)", fin)

    # Primero miramos POR QUÉ terminó el modelo, antes de intentar usar el objeto.
    if fin in ("length", "max_tokens"):
        logger.warning("Respuesta cortada por límite de tokens (finish_reason=%s) -> intento fallido", fin)
        raise OutputIncompletoError(f"El modelo cortó la respuesta (finish_reason={fin}).")

    if resultado.get("parsing_error") is not None:
        error = resultado["parsing_error"]
        logger.warning("JSON mal formado o inválido: %s -> intento fallido", str(error).splitlines()[0])
        raise error

    parsed = resultado.get("parsed")
    if parsed is None:
        logger.warning("El modelo no devolvió ningún objeto estructurado -> intento fallido")
        raise OutputIncompletoError("El modelo no devolvió un objeto estructurado.")

    # Validamos siempre con Pydantic (aunque ya venga como objeto) para aplicar los validadores.
    try:
        datos = parsed.model_dump() if isinstance(parsed, EntidadesTecnicas) else parsed
        entidades = EntidadesTecnicas.model_validate(datos)
    except ValidationError as e:
        errores = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        logger.warning("El objeto no cumple el esquema (%s) -> intento fallido", errores)
        raise
    logger.info("Validación OK: %d tecnologías, criticidad=%s", len(entidades.tecnologias),
                entidades.nivel_de_criticidad.value)
    return entidades


# ---------- 4) Cadena LCEL + resiliencia ----------
def build_chain(structured_llm: Runnable | None = None, max_tokens: int = 1024) -> Runnable:
    """Arma la cadena. `structured_llm` permite inyectar un modelo falso en las pruebas."""
    if structured_llm is None:
        structured_llm = build_model(max_tokens).with_structured_output(
            EntidadesTecnicas,
            method="json_schema",  # salida estructurada nativa (OpenAI y Anthropic)
            include_raw=True,  # necesitamos la respuesta cruda para leer el finish_reason
        )

    chain = prompt | structured_llm | RunnableLambda(validar_salida)

    # Si falla la validación, se re-ejecuta la cadena completa (hasta MAX_INTENTOS veces).
    return chain.with_retry(
        retry_if_exception_type=ERRORES_REINTENTABLES,
        stop_after_attempt=MAX_INTENTOS,
        wait_exponential_jitter=True,
    )


async def process_text(text: str, chain: Runnable | None = None) -> EntidadesTecnicas | None:
    """Ejecuta el pipeline de forma asíncrona. Devuelve el objeto validado o None si falló."""
    chain = chain or build_chain()
    logger.info("Procesando texto (%d caracteres)...", len(text))
    try:
        resultado = await chain.ainvoke({"texto": text})
    except ERRORES_REINTENTABLES as e:
        logger.error("Falló la validación después de %d intentos: %s", MAX_INTENTOS, e)
        return None
    except Exception as e:  # noqa: BLE001 - red, API key, rate limit agotado, etc.
        logger.error("Error al llamar al LLM (%s): %s", type(e).__name__, e)
        return None
    logger.info("Pipeline completado")
    return resultado
