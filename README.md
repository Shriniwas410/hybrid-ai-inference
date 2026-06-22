# Hybrid AI Inference Platform

Cost-efficient custom routing layer that balances queries across local (Ollama) and cloud (OpenAI, Gemini, Bedrock) models based on complexity, cost, and latency constraints.

## Overview

Reduces LLM inference costs by 40-60% by routing simple queries to local models and complex ones to cloud APIs — with automatic fallback and cost tracking.

**Routing signals used:**
- Token count estimate
- Query complexity classifier (fast local model)
- Per-token cost budget
- P95 latency SLA per endpoint
- Model health / availability

## Architecture

```
Query → Complexity Classifier → Router
                                  ├── Simple  → Local (Ollama: gemma3/qwen3)
                                  ├── Medium  → Cloud lite (Gemini Flash / GPT-4o-mini)
                                  └── Complex → Cloud full (Gemini Pro / GPT-4o)
                                        ↓
                                Cost Tracker + Fallback Handler
```

## Quick Start

```bash
pip install -r requirements.txt

# Copy and configure
cp .env.example .env

# Start inference server
uvicorn haip.server:app --port 8090
```

## Configuration (`.env`)

```bash
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=AIza...
OLLAMA_BASE_URL=http://localhost:11434
LOCAL_MODEL=gemma3:4b
LITE_CLOUD_MODEL=gemini-2.0-flash
FULL_CLOUD_MODEL=gemini-2.5-pro
COST_BUDGET_USD_PER_1K_TOKENS=0.01
COMPLEXITY_THRESHOLD_SIMPLE=0.3
COMPLEXITY_THRESHOLD_MEDIUM=0.7
```

## Usage

```python
from haip import InferenceRouter

router = InferenceRouter.from_env()
response = await router.complete("Summarize this in one sentence: ...")
print(response.text, response.model_used, response.cost_usd)
```

## Cost Dashboard

```http
GET /costs/summary
→ {
    "total_usd": 4.21,
    "local_pct": 68,
    "by_model": {"gemma3:4b": 0.00, "gemini-2.0-flash": 1.83, "gemini-2.5-pro": 2.38},
    "estimated_savings_usd": 9.14
  }
```

## Routing Logic

| Complexity Score | Token Count | Route |
|---|---|---|
| < 0.3 | any | Local (Ollama) |
| 0.3–0.7 | < 2000 | Cloud lite |
| 0.3–0.7 | ≥ 2000 | Cloud full |
| > 0.7 | any | Cloud full |

## Tech Stack

Python · FastAPI · Ollama · LangChain · OpenAI SDK · Gemini SDK · Redis (cost tracking)
