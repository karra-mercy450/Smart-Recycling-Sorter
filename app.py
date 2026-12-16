
import os
import json
import time
import numpy as np
import tensorflow as tf

from PIL import Image, UnidentifiedImageError
from flask import Flask, request, render_template_string, send_from_directory
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "final_recycling_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

app = Flask(__name__)
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

HTML = """<h1>Smart Recycling Sorter</h1>
<form method="POST" enctype="multipart/form-data">
<input type="file" name="image" accept=".png,.jpg,.jpeg,.webp" required>
<button type="submit">Classify Waste</button>
</form>
{% if error %}<p>{{ error }}</p>{% endif %}
{% if prediction %}
<h2>Prediction: {{ prediction }}</h2>
<p>Confidence: {{ confidence }}%</p>
<p>Processing time: {{ elapsed }} seconds</p>
<img src="{{ image_url }}" width="300">
<h3>Class probabilities</h3>
<ul>{% for name, value in probabilities %}
<li>{{ name }}: {{ value }}%</li>
{% endfor %}</ul>
{% endif %}
"""

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        if "image" not in request.files:
            return render_template_string(HTML, error="Select an image.")

        file = request.files["image"]
        if not file.filename:
            return render_template_string(HTML, error="No image selected.")

        if "." not in file.filename or file.filename.rsplit(".", 1)[1].lower() not in {"png","jpg","jpeg","webp"}:
            return render_template_string(HTML, error="Unsupported image format.")

        filename = secure_filename(file.filename)
        path = os.path.join(UPLOAD_DIR, filename)
        file.save(path)

        try:
            start = time.time()
            image = Image.open(path).convert("RGB").resize((224, 224))
            array = np.asarray(image, dtype=np.float32)[None, ...]
            scores = model.predict(array, verbose=0)[0]
            elapsed = time.time() - start

            index = int(np.argmax(scores))
            probabilities = sorted(
                [(class_names[i], round(float(scores[i])*100, 2))
                 for i in range(len(class_names))],
                key=lambda x: x[1],
                reverse=True
            )

            return render_template_string(
                HTML,
                prediction=class_names[index],
                confidence=round(float(scores[index])*100, 2),
                elapsed=round(elapsed, 4),
                probabilities=probabilities,
                image_url="/uploads/" + filename
            )
        except (UnidentifiedImageError, OSError, ValueError):
            return render_template_string(
                HTML, error="Invalid or unreadable image."
            )

    return render_template_string(HTML)

@app.route("/uploads/<filename>")
def uploaded_image(filename):
    return send_from_directory(UPLOAD_DIR, filename)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
