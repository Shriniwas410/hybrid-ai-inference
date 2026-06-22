import os
import time
import httpx
from .models import InferenceRequest, InferenceResponse, RouteDecision
from .classifier import estimate_complexity
from .cost_tracker import CostTracker

COST_PER_1K = {
    "local": 0.0,
    "gemini-2.0-flash": 0.00015,
    "gemini-2.5-pro": 0.00125,
}


class InferenceRouter:
    def __init__(
        self,
        ollama_url: str,
        local_model: str,
        lite_model: str,
        full_model: str,
        gemini_api_key: str,
        simple_threshold: float = 0.3,
        medium_threshold: float = 0.7,
    ):
        self.ollama_url = ollama_url
        self.local_model = local_model
        self.lite_model = lite_model
        self.full_model = full_model
        self.gemini_key = gemini_api_key
        self.simple_t = simple_threshold
        self.medium_t = medium_threshold
        self.costs = CostTracker()

    @classmethod
    def from_env(cls) -> "InferenceRouter":
        return cls(
            ollama_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            local_model=os.getenv("LOCAL_MODEL", "gemma3:4b"),
            lite_model=os.getenv("LITE_CLOUD_MODEL", "gemini-2.0-flash"),
            full_model=os.getenv("FULL_CLOUD_MODEL", "gemini-2.5-pro"),
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            simple_threshold=float(os.getenv("COMPLEXITY_THRESHOLD_SIMPLE", "0.3")),
            medium_threshold=float(os.getenv("COMPLEXITY_THRESHOLD_MEDIUM", "0.7")),
        )

    def _decide_route(self, request: InferenceRequest) -> RouteDecision:
        if request.force_route:
            return request.force_route
        complexity = estimate_complexity(request.prompt)
        token_count = len(request.prompt.split())
        if complexity < self.simple_t:
            return RouteDecision.LOCAL
        if complexity < self.medium_t and token_count < 2000:
            return RouteDecision.CLOUD_LITE
        return RouteDecision.CLOUD_FULL

    async def complete(self, prompt: str, **kwargs) -> InferenceResponse:
        return await self._complete(InferenceRequest(prompt=prompt, **kwargs))

    async def _complete(self, request: InferenceRequest) -> InferenceResponse:
        route = self._decide_route(request)
        start = time.perf_counter()

        if route == RouteDecision.LOCAL:
            text, model, in_tok, out_tok = await self._call_ollama(request)
            cost = 0.0
        else:
            model = self.lite_model if route == RouteDecision.CLOUD_LITE else self.full_model
            text, in_tok, out_tok = await self._call_gemini(request, model)
            cost = (in_tok + out_tok) / 1000 * COST_PER_1K.get(model, 0.001)

        latency_ms = (time.perf_counter() - start) * 1000
        self.costs.record(model, cost)

        return InferenceResponse(
            text=text,
            model_used=model,
            route=route,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=round(cost, 6),
            latency_ms=round(latency_ms, 2),
        )

    async def _call_ollama(self, request: InferenceRequest) -> tuple[str, str, int, int]:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.ollama_url}/api/generate",
                json={"model": self.local_model, "prompt": request.prompt, "stream": False},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["response"], self.local_model, data.get("prompt_eval_count", 0), data.get("eval_count", 0)

    async def _call_gemini(self, request: InferenceRequest, model: str) -> tuple[str, int, int]:
        import google.generativeai as genai
        genai.configure(api_key=self.gemini_key)
        m = genai.GenerativeModel(model)
        response = m.generate_content(request.prompt)
        text = response.text
        in_tok = response.usage_metadata.prompt_token_count if response.usage_metadata else len(request.prompt.split())
        out_tok = response.usage_metadata.candidates_token_count if response.usage_metadata else len(text.split())
        return text, in_tok, out_tok
