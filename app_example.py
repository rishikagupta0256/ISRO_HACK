"""
REFERENCE IMPLEMENTATION for the backend teammate.
This matches the contract expected by the existing frontend (script.js),
which POSTs a file to /upload under the field name "image" and expects
back JSON with image URLs.

This is a STARTING POINT, not necessarily final backend code — the backend
teammate should review, adapt error handling, and integrate with the rest
of their Flask app structure as needed.
"""
import sys
sys.path.append(".")

import os
import uuid
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from inference.pipeline import Pipeline
from inference.io_utils import read_uploaded_ir, save_output_image

app = Flask(__name__)
CORS(app)  # allows the frontend (running on a different port) to call this API

OUTPUT_DIR = "static/results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading AI pipeline (this happens ONCE, at server startup)...")
pipeline = Pipeline()  # both models load once here, not per-request
print("Server ready.")

@app.route('/upload', methods=['POST'])
def upload():
    # NOTE: field name is "image", matching script.js's formData.append("image", selectedFile)
    file = request.files.get('image')
    if file is None:
        return jsonify({"error": "No file uploaded (expected field name 'image')"}), 400

    file_bytes = file.read()
    raw_ir = read_uploaded_ir(file_bytes)

    enhanced_ir, colorized_rgb = pipeline.process_image(raw_ir)

    session_id = str(uuid.uuid4())[:8]
    original_path = save_output_image(raw_ir / raw_ir.max(), f"{OUTPUT_DIR}/{session_id}_original.png")
    enhanced_path = save_output_image(enhanced_ir, f"{OUTPUT_DIR}/{session_id}_enhanced.png")
    rgb_path = save_output_image(colorized_rgb, f"{OUTPUT_DIR}/{session_id}_rgb.png")

    return jsonify({
        "original": f"/static/results/{session_id}_original.png",
        "enhanced": f"/static/results/{session_id}_enhanced.png",
        "rgb": f"/static/results/{session_id}_rgb.png"
    })

@app.route('/static/results/<filename>')
def serve_result(filename):
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)