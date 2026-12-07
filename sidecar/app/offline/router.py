"""FastAPI router for P04-C offline AI status, mode switching, and admission checks."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from .guardrails import check_offline_admission
from .mode_manager import ModeManager, OperatingMode

router = APIRouter(prefix="/api/offline", tags=["offline"])
_mode_manager = ModeManager()


class ModeRequest(BaseModel):
    mode: OperatingMode


@router.get("/status")
async def offline_status() -> dict[str, object]:
    return _mode_manager.status()


@router.post("/mode")
async def set_operating_mode(req: ModeRequest) -> dict[str, object]:
    return _mode_manager.set_mode(req.mode)


@router.get("/admit")
async def check_admission(stt_model: str = "tiny", llm_model: str = "qwen2.5:0.5b") -> dict[str, object]:
    res = check_offline_admission(stt_model=stt_model, llm_model=llm_model)
    return {
        "admitted": res.admitted,
        "available_ram_mb": res.available_ram_mb,
        "required_ram_mb": res.required_ram_mb,
        "reason": res.reason,
        "degradation_actions": res.degradation_actions,
    }
