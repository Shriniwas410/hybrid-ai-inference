from fastapi import FastAPI, HTTPException
from .router import InferenceRouter
from .models import InferenceRequest

app = FastAPI(title="Hybrid AI Inference Platform", version="0.1.0")
router = InferenceRouter.from_env()


@app.post("/complete")
async def complete(request: InferenceRequest) -> dict:
    try:
        response = await router._complete(request)
        return response.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/costs/summary")
def cost_summary():
    return router.costs.summary()


@app.get("/health")
def health():
    return {"status": "ok"}
