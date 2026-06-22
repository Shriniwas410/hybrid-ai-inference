from pydantic import BaseModel
from enum import Enum


class RouteDecision(str, Enum):
    LOCAL = "local"
    CLOUD_LITE = "cloud_lite"
    CLOUD_FULL = "cloud_full"


class InferenceRequest(BaseModel):
    prompt: str
    max_tokens: int = 1024
    temperature: float = 0.1
    force_route: RouteDecision | None = None


class InferenceResponse(BaseModel):
    text: str
    model_used: str
    route: RouteDecision
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
