# Pre-entrega 2 · Pipeline de extracción de entidades técnicas

Pipeline con **LangChain (LCEL)** que recibe un texto sin procesar (un log de error, una descripción de arquitectura, etc.) y devuelve un objeto **validado con Pydantic**:

```
prompt | model.with_structured_output(EntidadesTecnicas) | validar_salida      .with_retry(3 intentos)
```

## Ejemplo de salida

Entrada:

> Nuestra API está hecha con FastAPI y corre en contenedores Docker sobre Kubernetes. Usamos Redis como caché de sesiones y PostgreSQL para persistencia. En horas pico el pool de conexiones a la base se agota y las respuestas pasan de 80 ms a más de 4 segundos.

Salida:

```json
{
  "tecnologias": ["FastAPI", "Docker", "Kubernetes", "Redis", "PostgreSQL"],
  "nivel_de_criticidad": "alta",
  "resumen_tecnico": "API FastAPI en Kubernetes con caché en Redis y persistencia en PostgreSQL; el pool de conexiones se agota en horas pico y la latencia sube de 80 ms a más de 4 s."
}
```

## Estructura

```
├── schemas.py            # Contrato Pydantic: EntidadesTecnicas + enum NivelCriticidad
├── chain.py              # Modelo, ChatPromptTemplate, cadena LCEL, reintentos y process_text()
├── main.py               # Mini-script de prueba asíncrono (usa el LLM real)
├── test_resiliencia.py   # Prueba de los reintentos con un LLM falso (sin API key)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Cómo funciona

1. **Contrato (`schemas.py`):** `EntidadesTecnicas` tiene tres campos:
   - `tecnologias`: lista de strings. Se limpian los vacíos y los duplicados, y no puede quedar vacía.
   - `nivel_de_criticidad`: enum `baja | media | alta`.
   - `resumen_tecnico`: string de entre 20 y 500 caracteres.
2. **Prompt template (`chain.py`):** es un `ChatPromptTemplate` con dos variables, `{texto}` y `{format_instructions}`. Las instrucciones de formato se inyectan con `.partial()`, así que se pueden cambiar sin tocar la cadena. No se usan f-strings.
3. **Modelo:** `ChatOpenAI` o `ChatAnthropic`, según `LLM_PROVIDER` en el `.env` (la misma lógica que en el Módulo 1). Se usa `with_structured_output(..., method="json_schema", include_raw=True)`, que activa la salida estructurada nativa de cada proveedor.
4. **Detección de respuestas incompletas:** `validar_salida` mira **primero el `finish_reason`** (`stop_reason` en Anthropic). Si el modelo cortó por falta de tokens (`length` / `max_tokens`), lanza `OutputIncompletoError` antes de intentar usar el objeto. También lanza una excepción si el JSON vino mal formado o si Pydantic rechaza los datos.
5. **Resiliencia:** con `.with_retry(retry_if_exception_type=..., stop_after_attempt=3, wait_exponential_jitter=True)`, la cadena completa se vuelve a ejecutar ante un JSON mal formado, incompleto o inválido. Los errores de red y de rate limit los reintenta el SDK por su cuenta (`max_retries=2`).
6. **`process_text(text)`:** es la función asíncrona que ejecuta la cadena con `.ainvoke()`. Devuelve el objeto validado, o `None` con un log de error si se agotaron los reintentos. El programa nunca se corta.

## Instalación

Requiere **Python 3.12**.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # Linux/Mac: cp .env.example .env
```

Después completá tu API key en el `.env`.

| Variable            | Obligatoria                    | Descripción             |
|---------------------|--------------------------------|-------------------------|
| `LLM_PROVIDER`      | Sí                             | `openai` o `anthropic`  |
| `OPENAI_API_KEY`    | Si `LLM_PROVIDER=openai`       | API key de OpenAI       |
| `OPENAI_MODEL`      | No (default `gpt-4o-mini`)     | Modelo de OpenAI        |
| `ANTHROPIC_API_KEY` | Si `LLM_PROVIDER=anthropic`    | API key de Anthropic    |
| `ANTHROPIC_MODEL`   | No (default `claude-opus-5-5`) | Modelo de Claude        |

## Ejecución

**Con el LLM real** (necesita API key):

```powershell
python main.py
```

Procesa una descripción de arquitectura, un log de error y un **texto ambiguo** (la prueba de estrés). Al final corre una **prueba de truncamiento** con `max_tokens=15`: el pipeline detecta el `finish_reason`, reintenta y termina con un error controlado.

**Sin API key** (prueba de los reintentos con un LLM falso):

```powershell
python test_resiliencia.py
```

Logs de ejemplo:

```
INFO    | pipeline | Procesando texto (15 caracteres)...
WARNING | pipeline | Respuesta cortada por límite de tokens (finish_reason=length) -> intento fallido
WARNING | pipeline | JSON mal formado o inválido: Invalid json output: {"tecnologias": [ -> intento fallido
INFO    | pipeline | Validación OK: 3 tecnologías, criticidad=alta
INFO    | pipeline | Pipeline completado
```

## Notas

- En Anthropic no se envía `temperature`, porque los modelos actuales de Claude ya no la aceptan.
- Las restricciones del esquema (lista no vacía, largo del resumen) están en `field_validator` y no como `min_length` en `Field`. Las APIs de salida estructurada no aceptan todas las palabras clave de JSON Schema, y así el control queda del lado de Pydantic, que dispara el reintento.
