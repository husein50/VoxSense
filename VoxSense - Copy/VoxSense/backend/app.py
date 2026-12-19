from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name('.env'))

from audio_processing import prepare_features
from model import load_model_bundle

MODEL_REPO_ID = os.getenv("HF_MODEL_REPO", "husseinNaem1/ser_model_artifacts")
HF_TOKEN = os.getenv("HF_TOKEN")
HF_REVISION = os.getenv("HF_REVISION", "main")
HF_CACHE_DIR = os.getenv("HF_CACHE_DIR", str(Path.home() / ".cache" / "huggingface"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "30"))
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500").split(",")
    if origin.strip()
]

runtime: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # The Hub snapshot is cached by huggingface_hub. This executes once per process,
    # not once per prediction.
    models, config, device = load_model_bundle(
        repo_id=MODEL_REPO_ID,
        cache_dir=HF_CACHE_DIR,
        token=HF_TOKEN,
        revision=HF_REVISION,
    )
    runtime.update(models=models, config=config, device=device)
    yield
    runtime.clear()


app = FastAPI(
    title="VoxSense API",
    description="Speech emotion recognition using the notebook-trained CNN + BiLSTM ensemble.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if not runtime.get("models"):
        raise HTTPException(status_code=503, detail="Model bundle is not loaded.")
    return {
        "status": "ready",
        "model": MODEL_REPO_ID,
        "ensemble_members": len(runtime["models"]),
        "device": str(runtime["device"]),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not runtime.get("models"):
        raise HTTPException(status_code=503, detail="Model is not ready.")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio format. Accepted: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"Audio exceeds the {MAX_UPLOAD_MB} MB upload limit.",
        )

    temp_path = None
    try:
        # The temporary file is removed in finally; uploads are not retained.
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp.write(content)
            temp_path = temp.name

        features = prepare_features(temp_path, runtime["config"]).to(runtime["device"])
        with torch.inference_mode():
            member_scores = [
                torch.softmax(model(features), dim=1)[0]
                for model in runtime["models"]
            ]
            scores_tensor = torch.stack(member_scores).mean(dim=0).cpu()

        class_names = runtime["config"]["class_names"]
        scores = {
            class_names[index]: float(scores_tensor[index].item())
            for index in range(len(class_names))
        }
        winner_index = int(scores_tensor.argmax().item())
        return {
            "emotion": class_names[winner_index],
            "score": scores[class_names[winner_index]],
            "scores": scores,
            "score_note": (
                "Scores are averaged softmax outputs from the selected ensemble. "
                "They are model scores, not calibrated probabilities of correctness."
            ),
        }
    except HTTPException:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        # Keep internal paths and stack traces out of the public API response.
        raise HTTPException(
            status_code=500,
            detail="Audio analysis failed. Check that the file is a valid, supported audio recording.",
        ) from exc
    finally:
        await file.close()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
