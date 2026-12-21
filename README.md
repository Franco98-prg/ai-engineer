# AI Engineering · Coderhouse · Pre-entregas

Repositorio con las pre-entregas del curso de AI Engineering. Cada carpeta es un proyecto independiente, con su propio `README.md`, `requirements.txt`, `.env.example` y entorno virtual.

| Pre-entrega | Tema | Carpeta |
|---|---|---|
| 1 | Cliente de LLM robusto y asíncrono (OpenAI / Anthropic, streaming, Pydantic) | [`Pre_Entrega_01/`](Pre_Entrega_01/) |
| 2 | Pipeline de extracción de entidades técnicas con LangChain (LCEL, salida estructurada, reintentos) | [`Pre_Entrega_02/`](Pre_Entrega_02/) |

## Cómo correr una pre-entrega

Requiere **Python 3.12**.

```powershell
cd Pre_Entrega_0N
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # completar las API keys
python main.py
```

Las instrucciones detalladas están en el README de cada carpeta.

> ⚠️ Los archivos `.env` con API keys están en `.gitignore` y nunca se suben al repo.
