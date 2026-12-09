from pathlib import Path
import time
import uuid

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from inference import analyze_image, get_runtime_status
from carbon_literature import validate_gsd, evaluate_references

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_MODELS = {"deeplabv3plus", "unet", "segformer", "pspnet"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    return jsonify(success=True, **get_runtime_status())


@app.get("/outputs/<path:filename>")
def output_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)


@app.post("/api/analyze")
def analyze():
    started = time.perf_counter()

    if "image" not in request.files:
        return jsonify(success=False, message="沒有收到圖片"), 400

    image = request.files["image"]
    if not image.filename:
        return jsonify(success=False, message="沒有選擇圖片"), 400

    suffix = Path(image.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return jsonify(success=False, message="只支援 JPG / JPEG / PNG"), 400

    model_name = request.form.get("model", "deeplabv3plus").strip().lower()
    if model_name not in ALLOWED_MODELS:
        return jsonify(success=False, message=f"不支援的模型：{model_name}"), 400

    try:
        if "carbon_coefficient" in request.form:
            raise ValueError("不再支援統一碳匯係數，請更新前端")
        gsd_cm = validate_gsd(request.form.get("gsd"), request.form.get("gsd_source"))
        context = {
            "grass_confirmed": request.form.get("grass_confirmed") == "on",
            "grass_area": request.form.get("grass_area"),
            "tree_confirmed": request.form.get("tree_confirmed") == "on",
            "crop_confirmed": request.form.get("crop_confirmed") == "on",
            "crop_type": request.form.get("crop_type", ""),
            "crop_area": request.form.get("crop_area"),
        }
    except (ValueError, OverflowError) as exc:
        return jsonify(success=False, message=str(exc)), 400

    safe_name = secure_filename(image.filename) or f"image{suffix}"
    job_id = uuid.uuid4().hex[:12]
    input_name = f"{job_id}_{safe_name}"
    input_path = UPLOAD_DIR / input_name
    image.save(input_path)

    try:
        result = analyze_image(
            image_path=input_path,
            output_dir=OUTPUT_DIR,
            job_id=job_id,
            gsd_cm_per_pixel=gsd_cm,
            model_name=model_name,
        )
    except Exception as exc:
        app.logger.exception("Analysis failed")
        return jsonify(success=False, message=f"分析失敗：{exc}"), 500

    try:
        result["carbon_reference"] = evaluate_references(result["class_stats"], gsd_cm, context)
        result["gsd_source"] = request.form.get("gsd_source")
    except (ValueError, OverflowError) as exc:
        return jsonify(success=False, message=str(exc)), 400
    result["success"] = True
    result["filename"] = safe_name
    result["inference_time"] = round(time.perf_counter() - started, 4)
    result["mask_url"] = f"/outputs/{result['mask_filename']}"
    result["overlay_url"] = f"/outputs/{result['overlay_filename']}"

    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
