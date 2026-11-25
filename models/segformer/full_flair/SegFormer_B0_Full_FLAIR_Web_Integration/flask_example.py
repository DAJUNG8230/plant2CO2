"""Optional Flask app: run via flask --app flask_example run (local development)."""
from io import BytesIO
import base64
from PIL import Image
from flask import Flask, request, jsonify
from model_loader import load_model,predict_image

def create_app(device='cpu'):
    app=Flask(__name__)
    app.config['MAX_CONTENT_LENGTH']=10*1024*1024
    model=load_model(device=device)
    def encode(array):
        output=BytesIO();Image.fromarray(array).save(output,format='PNG')
        return base64.b64encode(output.getvalue()).decode('ascii')
    @app.post('/api/segmentation')
    def segmentation():
        if 'image' not in request.files:return jsonify(error='Missing image'),400
        try:
            with Image.open(request.files['image'].stream) as image:
                result=predict_image(model,image)
            return jsonify(stats=result['stats'],class_id_mask_png_base64=encode(result['mask']),
                colored_mask_png_base64=encode(result['colored_mask']),overlay_png_base64=encode(result['overlay']))
        except (ValueError,OSError) as error:return jsonify(error=str(error)),400
    return app
