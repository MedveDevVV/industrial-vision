from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.api.state import RuntimeState


class ThresholdsPayload(BaseModel):
    person_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    ppe_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    smoke_fire_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class ZonesPayload(BaseModel):
    enabled: bool | None = None
    points: list[list[float]] | None = None


def create_app(state: RuntimeState) -> FastAPI:
    api = FastAPI(title="Industrial Vision API")

    @api.get("/health")
    def health():
        return {"status": "ok"}

    @api.get("/status")
    def status():
        return state.get_status()

    @api.get("/events")
    def events():
        return state.get_events()

    @api.get("/events/{event_id}")
    def event_by_id(event_id: str):
        event = state.get_event_by_id(event_id)
        if event is None:
            raise HTTPException(status_code=404, detail="Event not found")
        return event

    @api.get("/cameras")
    def cameras():
        return state.get_cameras()

    @api.post("/config/thresholds")
    def update_thresholds(payload: ThresholdsPayload):
        data = payload.model_dump(exclude_none=True)
        if not data:
            raise HTTPException(
                status_code=400,
                detail="Не передан ни один параметр порога"
            )
        updated = state.apply_thresholds(data)
        return {"updated": updated}

    @api.post("/config/zones")
    def update_zones(payload: ZonesPayload):
        if payload.points is not None:
            if len(payload.points) < 3:
                raise HTTPException(
                    status_code=400,
                    detail="Полигон ROI должен содержать минимум 3 точки"
                )
            for point in payload.points:
                if len(point) != 2 or not (0.0 <= point[0] <= 1.0 and 0.0 <= point[1] <= 1.0):
                    raise HTTPException(
                        status_code=400,
                        detail="Координаты точек должны быть в диапазоне [0.0, 1.0]"
                    )

        updated = state.apply_zones(payload.enabled, payload.points)
        return {"updated": updated}

    return api


# Экземпляр по умолчанию для автономного запуска: uvicorn src.api.app:app
app = create_app(RuntimeState())