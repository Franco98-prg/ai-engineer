# Pre-entrega 1 · Unified Async LLM Client

Cliente de LLM **asíncrono**, **intercambiable** (OpenAI / Anthropic) y **robusto**, en Python 3.12.

- **Intercambiabilidad:** `OpenAIClient` y `AnthropicClient` heredan de la misma clase abstracta `BaseLLMClient`. Para cambiar de proveedor alcanza con cambiar `LLM_PROVIDER` en el `.env`.
- **Asincronía:** se usan los SDK oficiales async (`AsyncOpenAI`, `AsyncAnthropic`) con `await`, así que las llamadas no bloquean el event loop.
- **Streaming:** `stream()` es un generador asíncrono que hace `yield` de cada fragmento de texto apenas llega.
- **Validación:** los mensajes (`ChatMessage`) y la configuración (`ModelConfig`) son modelos de Pydantic.
- **Errores controlados:** los errores de red, de rate limit (429), de API key inválida, etc. se capturan y se devuelven como un mensaje, sin que el programa se corte. Además, el SDK reintenta solo con backoff exponencial (`max_retries=3`).

## Estructura

```
├── main.py                  # Script de validación: modo normal + streaming
├── manager.py               # AsyncLLMManager: lee LLM_PROVIDER y devuelve el cliente
├── schemas.py               # Pydantic: ChatMessage, ModelConfig, LLMResponse
├── clients/
│   ├── base.py              # BaseLLMClient (ABC): generate() y stream()
│   ├── openai_client.py     # OpenAIClient (AsyncOpenAI)
│   ├── anthropic_client.py  # AnthropicClient (AsyncAnthropic)
│   └── mock_client.py       # MockClient: para probar sin API key ni costo
├── test_anthropic_mock.py   # Valida la llamada a Anthropic contra el SDK (mock HTTP)
├── requirements.txt
├── .env.example
└── .gitignore
```

## Instalación

Requiere **Python 3.12**.

```bash
# 1. Crear y activar el entorno virtual
py -3.12 -m venv .venv          # Windows  (Linux/Mac: python3.12 -m venv .venv)
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)

# 2. Instalar dependencias (openai, anthropic, pydantic, python-dotenv)
pip install -r requirements.txt

# 3. Crear tu .env a partir del ejemplo y completar tus API keys
copy .env.example .env          # Windows  (Linux/Mac: cp .env.example .env)
```

## Variables de entorno

| Variable            | Obligatoria                    | Descripción                    |
|---------------------|--------------------------------|--------------------------------|
| `LLM_PROVIDER`      | Sí                             | `openai`, `anthropic` o `mock` |
| `OPENAI_API_KEY`    | Si `LLM_PROVIDER=openai`       | API key de OpenAI              |
| `OPENAI_MODEL`      | No (default `gpt-4o-mini`)     | Modelo de OpenAI               |
| `ANTHROPIC_API_KEY` | Si `LLM_PROVIDER=anthropic`    | API key de Anthropic           |
| `ANTHROPIC_MODEL`   | No (default `claude-opus-5-5`) | Modelo de Claude               |

> ⚠️ Nunca subas el `.env` al repo: ya está en `.gitignore`.

## Ejecución

```bash
python main.py
```

`main.py` carga el `.env`, pide el cliente a `AsyncLLMManager` y pregunta **"¿Qué es la entropía?"** dos veces: una en modo normal y otra en streaming.

Salida de ejemplo (`LLM_PROVIDER=mock`):

```
Proveedor: mock | Modelo: mock-1

=== Modo normal ===
> ¿Qué es la entropía?
La entropía es una medida del desorden de un sistema o, en teoría de la información, de la incertidumbre promedio de una fuente de datos.

=== Modo streaming ===
> ¿Qué es la entropía?
La entropía es una medida del desorden de un sistema ...

Fin: el programa terminó sin cortarse.
```

Con una API key inválida o sin conexión, el programa **no se rompe**:

```
=== Modo normal ===
> ¿Qué es la entropía?
[ERROR controlado] API key de OpenAI inválida o ausente (401). Revisá OPENAI_API_KEY.

=== Modo streaming ===
> ¿Qué es la entropía?
[ERROR] Error de red: no se pudo conectar con OpenAI.
```

## Validación de la llamada a Anthropic (sin API key)

`test_anthropic_mock.py` comprueba la llamada exacta a Anthropic contra el **SDK instalado**. Usa un mock HTTP (`httpx2.MockTransport`): el SDK oficial arma y envía el request de verdad, pero el mock lo intercepta en lugar de que llegue a la API. El test verifica que:

- el SDK acepta el modelo `claude-opus-5-5` y los parámetros `betas` y `fallbacks` (si alguno no existiera, el SDK lanzaría un `TypeError`);
- el request va a `POST /v1/messages` con el body esperado: `system` aparte, sin `temperature`, con `fallbacks: "default"` y el header `anthropic-beta`;
- `generate()` y `stream()` parsean bien la respuesta, incluido el stream de eventos SSE;
- un error 429 (rate limit) se convierte en un error controlado.

```powershell
python test_anthropic_mock.py
```

```
OK generate(): La entropía mide el desorden.
   body enviado: {"max_tokens":300,"messages":[{"role":"user","content":"¿Qué es la entropía?"}],"model":"claude-opus-5-5","fallbacks":"default","system":"Respondé en español."}
OK stream():   ['La entropía ', 'mide el desorden.']
OK rate limit: Límite de tasa o de cuota alcanzado (429). Probá de nuevo más tarde.

La llamada a Anthropic es válida para el SDK instalado.
```

> El modelo y los parámetros requieren `anthropic>=2.22.0`, que es la versión mínima fijada en `requirements.txt`. Con una versión anterior del SDK, `fallbacks` no existe.

## Uso desde código

```python
from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

client = AsyncLLMManager.get_client()  # o get_client("anthropic")
messages = [ChatMessage(role="user", content="Hola")]
config = ModelConfig(temperature=0.5, max_tokens=200)

response = await client.generate(messages, config)   # LLMResponse
print(response.content if response.ok else response.error)

async for token in client.stream(messages, config):  # generador asíncrono
    print(token, end="", flush=True)
```

## Decisiones de diseño

- **`generate()` devuelve un `LLMResponse`** (Pydantic) con `content` o `error`, nunca una excepción suelta. Si `stream()` encuentra un error, hace `yield` de un mensaje `[ERROR] ...` y termina.
- **Mensajes `system`:** OpenAI los recibe dentro de la lista de mensajes y Anthropic en el parámetro aparte `system`. Cada cliente hace esa traducción, así que la interfaz es la misma.
- **`ModelConfig` valida** `temperature` (0 a 2) y `max_tokens` (> 0). Pydantic rechaza los valores inválidos antes de llamar a la API.
- **Temperatura en Anthropic:** los modelos actuales de Claude ya no aceptan `temperature` (responden 400), por eso `AnthropicClient` la valida pero no la envía.
- **Fallback en Anthropic:** si Claude rechaza una solicitud por políticas de seguridad, el servidor la reintenta automáticamente con un modelo de respaldo (`fallbacks="default"`).
- **Proveedor `mock`:** permite correr y corregir el proyecto sin API keys y sin costo.
