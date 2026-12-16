
import os
import json
import time
import uuid
import numpy as np
import tensorflow as tf

from PIL import Image, UnidentifiedImageError
from flask import Flask, request, render_template_string, send_from_directory
from werkzeug.utils import secure_filename
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "final_recycling_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
IMAGE_SIZE = (224, 224)

# --------------------------------------------------
# Load model and class names
# --------------------------------------------------

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

if model.output_shape[-1] != len(class_names):
    raise ValueError(
        "Model output count does not match the number of classes."
    )

# --------------------------------------------------
# Flask application
# --------------------------------------------------

app = Flask(__name__)

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Smart Recycling Sorter</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 700px;
            margin: 40px auto;
            padding: 20px;
            background: #f4f7f4;
            color: #222;
        }
        .container {
            background: white;
            padding: 25px;
            border-radius: 12px;
        }
        button {
            background: #238636;
            color: white;
            border: none;
            padding: 10px 18px;
            cursor: pointer;
            border-radius: 5px;
        }
        img {
            max-width: 300px;
            margin-top: 15px;
            border-radius: 8px;
        }
        .error {
            color: #c62828;
        }
    </style>
</head>
<body>
<div class="container">
    <h1>Smart Recycling Sorter</h1>
    <p>Upload a household waste image to identify its category.</p>

    <form method="POST" enctype="multipart/form-data">
        <input type="file" name="image"
               accept=".png,.jpg,.jpeg,.webp" required>
        <button type="submit">Classify Waste</button>
    </form>

    {% if error %}
        <p class="error">{{ error }}</p>
    {% endif %}

    {% if prediction %}
        <h2>Predicted Category: {{ prediction }}</h2>
        <p><strong>Confidence:</strong> {{ confidence }}%</p>
        <p><strong>CPU Processing Time:</strong> {{ elapsed }} seconds</p>

        <img src="{{ image_url }}" alt="Uploaded waste image">

        <h3>Class Probabilities</h3>
        <ul>
        {% for name, value in probabilities %}
            <li>{{ name }}: {{ value }}%</li>
        {% endfor %}
        </ul>
    {% endif %}
</div>
</body>
</html>
"""

# --------------------------------------------------
# Image preprocessing
# --------------------------------------------------

def prepare_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(image, dtype=np.float32)

    # Match MobileNetV2 training preprocessing
    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(image_array, axis=0)

    return image_array


# --------------------------------------------------
# Home route and prediction
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        if "image" not in request.files:
            return render_template_string(
                HTML, error="Please select an image."
            )

        file = request.files["image"]

        if not file.filename:
            return render_template_string(
                HTML, error="No image selected."
            )

        filename = secure_filename(file.filename)

        if (
            "." not in filename
            or filename.rsplit(".", 1)[1].lower()
            not in ALLOWED_EXTENSIONS
        ):
            return render_template_string(
                HTML, error="Unsupported image format."
            )

        # Use unique filenames to avoid overwriting uploads
        extension = filename.rsplit(".", 1)[1].lower()
        unique_filename = f"{uuid.uuid4().hex}.{extension}"
        image_path = os.path.join(UPLOAD_DIR, unique_filename)

        try:
            file.save(image_path)

            # Validate image before prediction
            with Image.open(image_path) as check_image:
                check_image.verify()

            # CPU inference timing
            start_time = time.perf_counter()

            array = prepare_image(image_path)
            scores = model.predict(array, verbose=0)[0]

            elapsed = time.perf_counter() - start_time

            # Ensure outputs are valid probabilities
            if not np.all(np.isfinite(scores)):
                raise ValueError("Invalid model prediction.")

            if np.any(scores < 0) or np.any(scores > 1):
                raise ValueError(
                    "Model output is not a probability distribution."
                )

            if not np.isclose(np.sum(scores), 1.0, atol=1e-3):
                raise ValueError(
                    "Model output does not sum to one."
                )

            index = int(np.argmax(scores))

            probabilities = sorted(
                [
                    (
                        class_names[i],
                        round(float(scores[i]) * 100, 2)
                    )
                    for i in range(len(class_names))
                ],
                key=lambda x: x[1],
                reverse=True
            )

            return render_template_string(
                HTML,
                prediction=class_names[index],
                confidence=round(float(scores[index]) * 100, 2),
                elapsed=round(elapsed, 4),
                probabilities=probabilities,
                image_url="/uploads/" + unique_filename
            )

        except (
            UnidentifiedImageError,
            OSError,
            ValueError
        ):
            if os.path.exists(image_path):
                os.remove(image_path)

            return render_template_string(
                HTML,
                error="Invalid or unreadable image. Please upload a valid image."
            )

    return render_template_string(HTML)


# --------------------------------------------------
# Display uploaded image
# --------------------------------------------------

@app.route("/uploads/<filename>")
def uploaded_image(filename):
    return send_from_directory(UPLOAD_DIR, filename)


# --------------------------------------------------
# File size error handling
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return render_template_string(
        HTML,
        error="File is too large. Maximum upload size is 10 MB."
    ), 413


# --------------------------------------------------
# Run application
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
