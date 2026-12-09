from pathlib import Path
from collections import OrderedDict
import json
import subprocess
import hashlib
import numpy as np
from PIL import Image, UnidentifiedImageError
from carbon_literature import calculate_literature, decimal_value, validate_conditions, references, VERSION
import time
import uuid

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from inference import analyze_image, get_runtime_status

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_MODELS = {"deeplabv3plus", "unet", "segformer", "pspnet"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
_ANALYSES = OrderedDict()
try:
    BUILD_COMMIT = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=BASE_DIR, text=True, stderr=subprocess.DEVNULL).strip()
except (OSError, subprocess.CalledProcessError):
    BUILD_COMMIT = "source-package"
BUILD_FINGERPRINT = hashlib.sha256(b''.join((BASE_DIR / name).read_bytes() for name in
    ['app.py','inference.py','carbon_literature.py','carbon_coefficient_sources.json','templates/index.html','static/literature.js'])).hexdigest()[:12]


@app.get("/")
def index():
    return render_template("index.html", build_commit=BUILD_COMMIT, build_fingerprint=BUILD_FINGERPRINT)


@app.get("/api/status")
def status():
    return jsonify(success=True, literature_version=VERSION, build_commit=BUILD_COMMIT, build_fingerprint=BUILD_FINGERPRINT, **get_runtime_status())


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

    if "carbon_coefficient" in request.form or "scenario_id" in request.form:
        return jsonify(success=False, message="舊版情境與自訂係數已停用，請重新整理頁面。"), 400
    try:
        raw_gsd = request.form.get("gsd", "").strip()
        gsd_cm = float(decimal_value(raw_gsd, 'GSD', positive=True)) if raw_gsd else None
        site_conditions = validate_conditions(json.loads(request.form.get('site_conditions', '{}')))
    except (ValueError, TypeError):
        return jsonify(success=False, message="GSD 或場址條件格式錯誤"), 400

    safe_name = secure_filename(image.filename) or f"image{suffix}"
    job_id = uuid.uuid4().hex[:12]
    input_name = f"{job_id}_{safe_name}"
    input_path = UPLOAD_DIR / input_name
    image.save(input_path)

    try:
        with Image.open(input_path) as original:
            original.verify()
        with Image.open(input_path) as original:
            width,height=original.size
        scale_source=request.form.get('scale_source','manual')
        if scale_source not in {'manual','original_flair_confirmed'}:
            return jsonify(success=False,message='未知的尺度來源'),400
        if scale_source=='original_flair_confirmed':
            if (width,height)!=(512,512):
                return jsonify(success=False,message='原始FLAIR patch須為512×512；其他影像請提供實際GSD'),400
            if gsd_cm is not None and gsd_cm!=20:
                return jsonify(success=False,message='FLAIR原始尺度確認與GSD不一致'),400
            gsd_cm=20.0
        result = analyze_image(
            image_path=input_path,
            output_dir=OUTPUT_DIR,
            job_id=job_id,
            gsd_cm_per_pixel=gsd_cm,
            site_conditions=site_conditions,
            model_name=model_name,
        )
    except (ValueError, UnidentifiedImageError) as exc:
        return jsonify(success=False,message=str(exc)),400
    except Exception as exc:
        app.logger.exception("Analysis failed")
        return jsonify(success=False, message=f"分析失敗：{exc}"), 500

    _ANALYSES[job_id] = dict(mask=OUTPUT_DIR/result['class_id_mask_filename'],
        labels=result['id2label'], mapping_verified=result.get('label_mapping_verified',False),
        model=model_name, scale_source=scale_source)
    while len(_ANALYSES)>128: _ANALYSES.popitem(last=False)
    result['analysis_id']=job_id
    result['scale_source']=scale_source
    result['gsd_evidence']='使用者確認原始FLAIR；非自動地理尺度辨識' if scale_source=='original_flair_confirmed' else '使用者提供實際GSD；未自動驗證場址尺度'
    result['literature_version']=VERSION
    result['build_commit']=BUILD_COMMIT
    result['build_fingerprint']=BUILD_FINGERPRINT
    result["success"] = True
    result["filename"] = safe_name
    result["inference_time"] = round(time.perf_counter() - started, 4)
    result["mask_url"] = f"/outputs/{result['mask_filename']}"
    result["overlay_url"] = f"/outputs/{result['overlay_filename']}"

    return jsonify(result)


@app.get('/api/literature/sources')
def literature_sources():
    return jsonify(success=True, **references())


@app.post('/api/literature/recalculate')
def literature_recalculate():
    try:
        data=request.get_json(silent=True)
        if not isinstance(data,dict):raise ValueError('請提供JSON物件')
        if set(data)-{'analysis_id','gsd','site_conditions','roi'}:raise ValueError('不支援的計算欄位')
        record=_ANALYSES.get(data.get('analysis_id'))
        if record is None:return jsonify(success=False,message='分析已過期，請重新上傳分析'),404
        if not record['mapping_verified']:raise ValueError('模型類別映射待確認')
        with Image.open(record['mask']) as source:mask=np.asarray(source)
        roi=data.get('roi')
        if roi is not None:
            if not isinstance(roi,list) or len(roi)!=4 or any(type(x) is not int for x in roi):raise ValueError('選區須為四個整數 x,y,width,height')
            x,y,w,h=roi
            if min(x,y)<0 or min(w,h)<=0 or x+w>mask.shape[1] or y+h>mask.shape[0]:raise ValueError('選區超出原始影像')
            mask=mask[y:y+h,x:x+w]
        literature=calculate_literature(mask,data.get('gsd'),record['labels'],data.get('site_conditions'))
        return jsonify(success=True,analysis_id=data['analysis_id'],roi=roi,literature_analysis=literature)
    except (ValueError,TypeError) as exc:return jsonify(success=False,message=str(exc)),400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)

