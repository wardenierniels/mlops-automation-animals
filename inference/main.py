import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Animal Classifier API")

# Sta alle CORS-verzoeken toe (zoals gevraagd op pagina 3)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exacte labelvolgorde zoals gebruikt tijdens training in utils.py!
ANIMALS = ["Panda", "Cat", "Dog"]

# Pad relatief ten opzichte van main.py (in de map inference/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "animal-cnn-cli-model", "model_output", "animal_cnn_model.keras")
model = keras.models.load_model(model_path)

@app.get("/")
def health_check():
    return {"status": "ok", "model_loaded": True}

@app.post("/upload/image")
async def upload_image(img: UploadFile = File(...)):
    original_image = Image.open(img.file).convert("RGB")
    resized_image = original_image.resize((64, 64))
    img_array = np.array(resized_image, dtype=np.float32) / 255.0
    images_to_predict = np.expand_dims(img_array, axis=0)

    predictions = model.predict(images_to_predict)
    predicted_index = int(predictions.argmax(axis=-1)[0])
    predicted_animal = ANIMALS[predicted_index]
    confidence = float(predictions[0][predicted_index])

    return {
        "prediction": predicted_animal,
        "confidence": round(confidence, 4),
        "probabilities": {
            ANIMALS[i]: round(float(predictions[0][i]), 4) for i in range(len(ANIMALS))
        }
    }
