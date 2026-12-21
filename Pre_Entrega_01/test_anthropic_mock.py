"""Valida la llamada real a Anthropic contra el SDK instalado, SIN API key.

Usa un mock HTTP (httpx.MockTransport): el SDK oficial arma y envía el request de verdad,
y el mock lo captura. Así verificamos que:
  1. el SDK acepta el modelo y todos los parámetros que usa AnthropicClient,
  2. el request que llega a la API tiene la forma correcta (endpoint, headers, body),
  3. generate() y stream() parsean bien la respuesta,
  4. un 429 (rate limit) se convierte en un error controlado.

Correr:  python test_anthropic_mock.py
"""

import asyncio
import json

import httpx2 as httpx  # el SDK de Anthropic usa httpx2

from clients.anthropic_client import AnthropicClient
from schemas import ChatMessage, ModelConfig

MENSAJES = [
    ChatMessage(role="system", content="Respondé en español."),
    ChatMessage(role="user", content="¿Qué es la entropía?"),
]
CONFIG = ModelConfig(temperature=0.5, max_tokens=300)

MENSAJE_API = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-5-5",
    "content": [{"type": "text", "text": "La entropía mide el desorden."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 8},
}


def sse(eventos: list[dict]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in eventos).encode()


EVENTOS_STREAM = [
    {"type": "message_start", "message": {**MENSAJE_API, "content": [], "stop_reason": None}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "La entropía "}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "mide el desorden."}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
     "usage": {"output_tokens": 8}},
    {"type": "message_stop"},
]

capturados: list[httpx.Request] = []


def handler(request: httpx.Request) -> httpx.Response:
    capturados.append(request)
    body = json.loads(request.content)
    if body.get("stream"):
        return httpx.Response(200, content=sse(EVENTOS_STREAM), headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=MENSAJE_API)


def verificar_request(req: httpx.Request, stream: bool) -> None:
    body = json.loads(req.content)
    assert req.method == "POST" and req.url.path == "/v1/messages", req.url
    # Según la versión, el SDK manda la key como x-api-key o como Authorization: Bearer.
    assert "sk-ant-test" in (req.headers.get("x-api-key", "") + req.headers.get("authorization", ""))
    assert "anthropic-version" in req.headers
    assert "server-side-fallback-2026-07-01" in req.headers["anthropic-beta"]
    assert body["model"] == "claude-opus-5-5"
    assert body["max_tokens"] == 300
    assert body["system"] == "Respondé en español."  # el system va aparte, no en messages
    assert body["messages"] == [{"role": "user", "content": "¿Qué es la entropía?"}]
    assert body["fallbacks"] == "default"
    assert "temperature" not in body  # los modelos actuales de Claude no la aceptan
    assert bool(body.get("stream")) == stream


async def main() -> None:
    mock = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = AnthropicClient(model="claude-opus-5-5", api_key="sk-ant-test", http_client=mock)

    # 1) generate()
    r = await client.generate(MENSAJES, CONFIG)
    assert r.ok, r.error
    assert r.content == "La entropía mide el desorden."
    verificar_request(capturados[-1], stream=False)
    print("OK generate():", r.content)
    print("   body enviado:", capturados[-1].content.decode())

    # 2) stream()
    tokens = [t async for t in client.stream(MENSAJES, CONFIG)]
    assert tokens == ["La entropía ", "mide el desorden."], tokens
    verificar_request(capturados[-1], stream=True)
    print("OK stream():  ", tokens)

    # 3) 429 rate limit -> error controlado (max_retries=0 para no esperar los reintentos)
    def rate_limit(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"type": "error", "error": {"type": "rate_limit_error",
                                                                     "message": "Too many requests"}})

    mock_429 = httpx.AsyncClient(transport=httpx.MockTransport(rate_limit))
    client_429 = AnthropicClient(api_key="sk-ant-test", http_client=mock_429, max_retries=0)
    r = await client_429.generate(MENSAJES, CONFIG)
    assert not r.ok and "429" in r.error, r.error
    print("OK rate limit:", r.error)

    print("\nLa llamada a Anthropic es válida para el SDK instalado.")


if __name__ == "__main__":
    asyncio.run(main())
