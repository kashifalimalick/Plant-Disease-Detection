"""Flask web app: upload a leaf photo -> predicted plant + disease.

Run:  python app.py      then open http://127.0.0.1:5000
Uses models/model_10_epoch_gpu.pt (falls back to models/model_3_epoch_cpu.pt).
Override with:  MODEL_PATH=path/to/model.pt python app.py
"""
import base64
import io
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from predictor import Predictor

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "models"
CANDIDATES = [MODELS_DIR / "model_10_epoch_gpu.pt", MODELS_DIR / "model_3_epoch_cpu.pt"]
LOW_CONFIDENCE = 0.5   # below this, warn that the photo may not be a supported plant

model_path = os.environ.get("MODEL_PATH") or next((str(p) for p in CANDIDATES if p.exists()), None)
if model_path is None:
    raise SystemExit(f"No trained model found in {MODELS_DIR}. Run the notebook first.")
predictor = Predictor(model_path)
print(f"Loaded {predictor.info['file']} (trained on {predictor.info['trained_on']}), running on {predictor.info['device']}")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024   # 10 MB upload limit


def load_image(file_storage):
    image = Image.open(io.BytesIO(file_storage.read()))
    image.load()
    return image.convert("RGB")


def to_data_url(image):
    preview = image.copy()
    preview.thumbnail((640, 640))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = image_url = None
    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            error = "Please choose an image first."
        else:
            try:
                image = load_image(file)
                result = predictor.predict(image)
                result["low_confidence"] = result["disease_confidence"] < LOW_CONFIDENCE
                image_url = to_data_url(image)
            except (UnidentifiedImageError, OSError):
                error = "That file is not a readable image. Please upload a JPG or PNG photo."
    return render_template("index.html", result=result, error=error, image_url=image_url,
                           info=predictor.info, plants=predictor.plants)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify(error="send an image file in the 'image' form field"), 400
    try:
        return jsonify(predictor.predict(load_image(file)))
    except (UnidentifiedImageError, OSError):
        return jsonify(error="not a readable image"), 400


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", result=None, image_url=None, info=predictor.info,
                           plants=predictor.plants, error="Image is too large (max 10 MB)."), 413


if __name__ == "__main__":
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)), debug=False)
