from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch

MODEL_NAME = "Diginsa/Plant-Disease-Detection-Project"

# Load processor and model
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    device_map="auto"
)

model.eval()


def predict(image: Image.Image):
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    predicted_class = outputs.logits.argmax(-1).item()
    label = model.config.id2label[predicted_class]

    return {
        "class_id": predicted_class,
        "label": label
    }