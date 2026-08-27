import os
import sys

import subprocess

subprocess.run(
    [
        sys.executable,
        os.path.join(
            os.path.dirname(__file__),
            "download_weights.py"
        )
    ],
    check=True
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from inference.pipeline import Pipeline
from inference.io_utils import read_uploaded_ir, save_output_image

print("✅ Pipeline imported successfully!")

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import uuid

app = Flask(__name__)
CORS(app, origins=[os.environ.get("FRONTEND_URL", "*")])  # allows frontend to call this backend

UPLOAD_FOLDER = os.path.join(PROJECT_ROOT, "uploads")
OUTPUT_FOLDER = os.path.join(PROJECT_ROOT, "outputs")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("Initializing AI Pipeline...")
pipeline = Pipeline()
print("AI Pipeline ready!")

@app.route("/")
def home():
    return jsonify({"message": "Backend is running!"})

@app.route("/outputs/<filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)

@app.route("/upload", methods=["POST"])
def upload():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    filename = f"{uuid.uuid4()}_{secure_filename(file.filename)}"
    upload_path = os.path.join(UPLOAD_FOLDER, filename)

    file.save(upload_path)

    print("Image uploaded:", filename)

    # Read the uploaded image into a NumPy array
    with open(upload_path, "rb") as f:
        raw_array = read_uploaded_ir(f.read())

    print("Image successfully read.")

    print("Running AI pipeline...")

    enhanced_ir, colorized_rgb = pipeline.process_image(raw_array)

    original_name = f"{uuid.uuid4()}_original.png"
    enhanced_name = f"{uuid.uuid4()}_enhanced.png"
    rgb_name = f"{uuid.uuid4()}_rgb.png"

    original_path = os.path.join(OUTPUT_FOLDER, original_name)
    enhanced_path = os.path.join(OUTPUT_FOLDER, enhanced_name)
    rgb_path = os.path.join(OUTPUT_FOLDER, rgb_name)

    # Save images
    save_output_image(raw_array / raw_array.max(), original_path)
    save_output_image(enhanced_ir, enhanced_path)
    save_output_image(colorized_rgb, rgb_path)

    print("Images saved successfully.")

    print("AI pipeline completed.")

    return jsonify({
    "original": f"/outputs/{original_name}",
    "enhanced": f"/outputs/{enhanced_name}",
    "rgb": f"/outputs/{rgb_name}"
    })

if __name__ == "__main__":
    if __name__ == "__main__":

        port = int(
        os.environ.get(
            "PORT",
            5000
        )
        )

        app.run(
        host="0.0.0.0",
        port=port
        )