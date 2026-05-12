import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

try:
    from schemas import ClaimRequest, DeepDiveRequest
    from services.fact_checker import deep_dive_claim, verify_claim
except ImportError:
    from .schemas import ClaimRequest, DeepDiveRequest
    from .services.fact_checker import deep_dive_claim, verify_claim


app = FastAPI(title="Fact Check Explorer API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def health_check():
    return {"status": "ok", "service": "fact-check-explorer-backend"}


@app.get("/domains")
async def get_domains():
    """Return each domain's current default minimum trust floor.
    The frontend uses this to pre-populate trust-threshold sliders."""
    try:
        from services.fact_checker import DOMAIN_SOURCE_REGISTRY
    except ImportError:
        from .services.fact_checker import DOMAIN_SOURCE_REGISTRY
    return {
        domain: {"min_trust": entry["min_trust"]}
        for domain, entry in DOMAIN_SOURCE_REGISTRY.items()
    }


@app.post("/verify")
async def verify(request: ClaimRequest):
    return await verify_claim(request)


@app.post("/deep-dive")
async def deep_dive(request: DeepDiveRequest):
    return await deep_dive_claim(request)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
