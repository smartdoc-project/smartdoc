import base64
import io
import os
import time

from fastapi import FastAPI, HTTPException
import numpy as np
from PIL import Image

from inference import Restorer
from schemas import PredictRequest, PredictResponse

from azure.monitor.opentelemetry import configure_azure_monitor
from opentelemetry import metrics

if os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING"):   
    configure_azure_monitor()

meter = metrics.get_meter("smartdoc.api")
inferences = meter.create_counter("smartdoc.inferences", unit="1")
model_latency = meter.create_histogram("smartdoc.model_latency_ms", unit="ms")

app = FastAPI(title = "SmartDoc API")

API_VERSION = os.getenv("APP_VERSION", "0.1.0") 
GIT_SHA = os.getenv("GIT_SHA", "local")  
MODEL_PATH = os.getenv("MODEL_PATH", "models/smartdoc_ae.onnx")
t_chargement = time.perf_counter()
if os.path.exists(MODEL_PATH):
    restorer = Restorer(MODEL_PATH, threads=int(os.getenv("ORT_THREADS", "1")))  # 1 thread : 0,25 vCPU sur Azure
    MODEL_VERSION = restorer.version
else:
    restorer = None   
    MODEL_VERSION = "mock"
CHARGEMENT_MS = round((time.perf_counter() - t_chargement) * 1000, 2)
MAX_COTE = 2048 #pixels a ajuster 
stats = {"appels": 0, "temps_total_ms": 0.0}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": restorer is not None, "model_load_ms": CHARGEMENT_MS}

@app.get("/version")
def version():
    return {"api_version": API_VERSION, "commit": GIT_SHA, "models": {"ae": MODEL_VERSION}}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    debut = time.perf_counter()   
    try:
        image = Image.open(io.BytesIO(base64.b64decode(req.image_base64, validate=True)))
        image.load()
    except (ValueError, OSError):
        inferences.add(1, {"model": req.model, "model_version": MODEL_VERSION, "status": "error"})
        raise HTTPException(status_code=422, detail="image invalide")

    if image.format not in ("PNG", "JPEG") or max(image.size) > MAX_COTE:
        inferences.add(1, {"model": req.model, "model_version": MODEL_VERSION, "status": "error"})
        raise HTTPException(status_code=422, detail="PNG ou JPEG de 2048 px maximum")
    image = image.convert("L")   

    t0 = time.perf_counter()
    if restorer is not None:
        restauree = Image.fromarray(restorer.restore(np.array(image)))
    else:
        restauree = image
    inference_ms = (time.perf_counter() - t0) * 1000
    attrs = {"model": req.model, "model_version": MODEL_VERSION}
    inferences.add(1, {**attrs, "status": "ok"})
    model_latency.record(inference_ms, attrs)

    buffer = io.BytesIO()
    restauree.save(buffer, format="PNG")
    resultat = base64.b64encode(buffer.getvalue()).decode()
    total_ms = (time.perf_counter() - debut) * 1000
    stats["appels"] += 1
    stats["temps_total_ms"] += total_ms

    return PredictResponse(
        request_id=req.request_id,
        model=req.model,
        model_version=MODEL_VERSION,
        restored_image_base64=resultat,  
        inference_ms=round(inference_ms, 2),
        processing_ms=round(total_ms, 2),
    )

@app.get("/metrics")
def metrics():
    n = stats["appels"]
    moyenne = stats["temps_total_ms"] / n if n else 0.0
    return {"calls": n, "avg_latency_ms": round(moyenne, 2)}
