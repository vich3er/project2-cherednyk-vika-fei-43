"""FastAPI app. Start from the project root:  uvicorn api.main:app --port 8000"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api import config
from api.data import load_data
from api.schemas import (BatchPredictRequest, BatchPredictResponse, DataInfo, DeleteResponse, EvaluationResponse,
                         ForecastRequest, ForecastResponse, HealthResponse, ModelList, ModelMeta, PredictRequest,
                         PredictResponse, TrainRequest)
from api.service import (InvalidInputError, ModelNotFoundError, ModelService, NoTrainedModelError,
                         TrainingBusyError)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Allow tests to inject a service instead of loading the real data
    if getattr(app.state, "service", None) is None:
        log.info("Loading data from %s, models from %s", config.DATA_DIR, config.MODELS_DIR)
        service = ModelService(load_data(), config.MODELS_DIR, config.DATA_DIR, config.TRAIN_IN_SUBPROCESS)
        service.load_saved_models()
        app.state.service = service
    yield


app = FastAPI(title="Rossmann sales forecasting service", version="1.0.0", lifespan=lifespan)


def svc(request: Request) -> ModelService:
    return request.app.state.service


# ---- error mapping: service exceptions -> HTTP status codes with readable messages
def _err(status: int):
    async def handler(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=status, content={"detail": str(exc.args[0] if exc.args else exc)})
    return handler


app.add_exception_handler(ModelNotFoundError, _err(404))
app.add_exception_handler(NoTrainedModelError, _err(409))
app.add_exception_handler(TrainingBusyError, _err(409))
app.add_exception_handler(InvalidInputError, _err(422))


# NOTE: endpoints are plain `def` (not `async def`) so FastAPI runs them in a worker thread.
# That is why /health still answers while a (synchronous) /train request is busy.
@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    return svc(request).health()


@app.get("/data/info", response_model=DataInfo)
def data_info(request: Request):
    return svc(request).info()


@app.post("/train", response_model=ModelMeta)
def train(req: TrainRequest, request: Request):
    return svc(request).train(req.model_type, req.features, req.params, req.name)


@app.get("/models", response_model=ModelList)
def list_models(request: Request):
    return {"models": svc(request).list_models()}


@app.get("/models/{name}", response_model=ModelMeta)
def get_model(name: str, request: Request):
    return svc(request).get(name).meta


@app.get("/models/{name}/evaluation", response_model=EvaluationResponse)
def get_evaluation(name: str, request: Request):
    return svc(request).evaluation(name)


@app.delete("/models/{name}", response_model=DeleteResponse)
def delete_model(name: str, request: Request):
    svc(request).delete(name)
    return {"deleted": name}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request):
    item = req.model_dump(exclude={"model"})
    return {"model": req.model, "prediction": svc(request).predict(req.model, [item])[0]}


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, request: Request):
    return {"model": req.model, "predictions": svc(request).predict(req.model, [i.model_dump() for i in req.items])}


@app.post("/forecast", response_model=ForecastResponse)
def forecast(req: ForecastRequest, request: Request):
    scenario = req.scenario.model_dump() if req.scenario else None
    return svc(request).forecast(req.model, req.stores, req.start_date, req.end_date, scenario)
