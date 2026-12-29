"""FastAPI application entrypoint for ASCLEPIA v1.0."""

from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes.endpoints import router
from api.routes.platform_routes import router as platform_router

app = FastAPI(
    title="ASCLEPIA Research API",
    description=(
        "Adaptive System for Cellular & Life-scale Engineering and Intelligent Analysis. "
        "All computational outputs are in-silico research predictions, not clinical diagnoses."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def optional_api_key_auth(request: Request, call_next):
    configured_key = os.getenv("ASCLEPIA_API_KEY", "").strip()
    if configured_key and request.url.path.startswith("/api/") and request.url.path != "/api/health":
        supplied = request.headers.get("X-API-Key", "")
        if supplied != configured_key:
            return JSONResponse(status_code=401, content={"detail": "Invalid or missing X-API-Key header."})
    return await call_next(request)


app.include_router(router)
app.include_router(platform_router)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "ASCLEPIA",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/health",
    }
