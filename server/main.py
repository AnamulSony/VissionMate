"""
VisionMate ML backend — serves the small on-server vision-language model over HTTP
so the Android app can get scene descriptions, text reading, navigation hints, and
follow-up Q&A without a paid cloud API.

Run: uvicorn main:app --host 0.0.0.0 --port 8000
"""

import io
import logging

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from model import MODEL_ID, VisionModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("visionmate")

app = FastAPI(title="VisionMate ML Backend")
vision_model = VisionModel()
logger.info("Loaded model %s on startup", MODEL_ID)


def _load_image(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}


@app.post("/describe")
async def describe(image: UploadFile = File(...)):
    img = _load_image(await image.read())
    return {"text": vision_model.describe(img)}


@app.post("/read-text")
async def read_text(image: UploadFile = File(...)):
    img = _load_image(await image.read())
    return {"text": vision_model.read_text(img)}


@app.post("/navigate")
async def navigate(image: UploadFile = File(...)):
    img = _load_image(await image.read())
    return {"text": vision_model.navigate(img)}


@app.post("/ask")
async def ask(image: UploadFile = File(...), question: str = Form(...)):
    img = _load_image(await image.read())
    return {"text": vision_model.ask(img, question)}


@app.exception_handler(Exception)
async def on_error(request, exc: Exception):
    logger.exception("Request failed")
    return JSONResponse(status_code=500, content={"text": "The image could not be processed. Please try again."})
