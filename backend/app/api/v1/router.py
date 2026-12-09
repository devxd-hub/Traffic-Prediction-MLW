"""Aggregated FastAPI v1 Router Registry (`/api/v1`) (C3, C16–C29)."""

from fastapi import APIRouter

from .routes.admin import router as admin_router
from .routes.ai import router as ai_router
from .routes.auth import router as auth_router
from .routes.health import router as health_router
from .routes.risk import router as risk_router
from .routes.scenarios_reports import router as scenarios_reports_router
from .routes.traffic import router as traffic_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router)
api_v1_router.include_router(auth_router)
api_v1_router.include_router(admin_router)
api_v1_router.include_router(traffic_router)
api_v1_router.include_router(risk_router)
api_v1_router.include_router(ai_router)
api_v1_router.include_router(scenarios_reports_router)
