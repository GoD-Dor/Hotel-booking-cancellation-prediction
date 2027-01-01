import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response

from app.metrics import PREDICTION_COUNT, REQUEST_COUNT, REQUEST_LATENCY, render_metrics
from app.model_loader import ModelService
from app.schemas import BookingRequest, PredictionResponse

model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load()
    yield


app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start_time
    endpoint = request.url.path
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=endpoint,
        status_code=str(response.status_code),
    ).inc()
    REQUEST_LATENCY.labels(method=request.method, endpoint=endpoint).observe(duration)
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if not model_service.is_ready:
        raise HTTPException(
            status_code=503, detail=f"Model not ready: {model_service.load_error}"
        )
    return {"status": "ready", "model_version": model_service.model_version}


@app.post("/predict", response_model=PredictionResponse)
def predict(booking: BookingRequest):
    if not model_service.is_ready:
        raise HTTPException(status_code=503, detail="Model not loaded")
    result = model_service.predict(booking.model_dump())
    PREDICTION_COUNT.labels(
        predicted_class=str(result["predicted_class"]),
        model_version=result["model_version"],
    ).inc()
    return result


@app.get("/metrics")
def metrics():
    data, content_type = render_metrics()
    return Response(content=data, media_type=content_type)
