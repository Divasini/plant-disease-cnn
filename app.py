import json
import os
import uuid
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import config
from predict import predict_image
from disease_info import get_disease_details, get_all_disease_guide
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(config.BASE_DIR, "uploads")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
@app.route("/")
def index():
    # Gather sample images list for quick visual card testing
    samples = []
    if os.path.isdir(config.SAMPLE_DIR):
        for fname in sorted(os.listdir(config.SAMPLE_DIR)):
            if allowed_file(fname):
                raw_class = fname.replace("_sample.JPG", "").replace("_sample.jpg", "")
                info = get_disease_details(raw_class)
                crop_category = "Tomato"
                if "pepper" in raw_class.lower():
                    crop_category = "Pepper"
                elif "potato" in raw_class.lower():
                    crop_category = "Potato"
                samples.append({
                    "filename": fname,
                    "raw_class": raw_class,
                    "crop": crop_category,
                    "plant": info["plant"],
                    "disease": info["disease"],
                    "condition": info["condition"],
                    "is_healthy": info["is_healthy"],
                })
    guide_items = get_all_disease_guide()
    return render_template(
        "index.html",
        samples=samples,
        guide_items=guide_items,
    )
@app.route("/sample/<path:filename>")
def serve_sample(filename):
    return send_from_directory(config.SAMPLE_DIR, filename)
@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)
@app.route("/api/disease-guide", methods=["GET"])
def api_disease_guide():
    """Returns the searchable catalog of all diseases."""
    return jsonify(get_all_disease_guide())
@app.route("/predict", methods=["POST"])
def predict():
    try:
        sample_name = request.form.get("sample_image")
        if sample_name:
            image_path = os.path.join(config.SAMPLE_DIR, secure_filename(sample_name))
            if not os.path.isfile(image_path):
                return jsonify({"error": f"Sample '{sample_name}' not found on server."}), 404
            image_url = f"/sample/{sample_name}"
        else:
            file = request.files.get("image") or request.files.get("file")
            if not file or file.filename == "":
                return jsonify({"error": "No image file provided in request."}), 400
            if not allowed_file(file.filename):
                return jsonify({
                    "error": "Unsupported file format. Please upload a JPG, JPEG, PNG, or WEBP image."
                }), 400
            ext = file.filename.rsplit(".", 1)[1].lower()
            unique_name = f"leaf_{uuid.uuid4().hex[:10]}.{ext}"
            saved_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
            file.save(saved_path)
            image_path = saved_path
            image_url = f"/uploads/{unique_name}"
        result = predict_image(image_path)
        result["image_url"] = image_url
        return jsonify(result), 200
    except FileNotFoundError as e:
        return jsonify({"error": f"Model or dataset file missing: {str(e)}"}), 500
    except Exception as e:
        return jsonify({"error": f"CNN Prediction error: {str(e)}"}), 500
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 5000))
    print("\n" + "=" * 65)
    print("PlantCare AI - CNN Plant Disease Diagnostic Server")
    print(f"Dashboard URL: http://127.0.0.1:{port}")
    print("=" * 65 + "\n")
    app.run(host=host, port=port, debug=False)
