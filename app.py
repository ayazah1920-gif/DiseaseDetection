from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io

from model import predict

app = FastAPI(
    title="Plant Disease Detection API",
    version="1.0"
)


@app.get("/")
def home():
    return {
        "message": "Plant Disease Detection API is running."
    }


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    image_bytes = await file.read()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    result = predict(image)

    return result