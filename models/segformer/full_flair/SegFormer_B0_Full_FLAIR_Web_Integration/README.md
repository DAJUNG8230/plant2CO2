# SegFormer-B0完整FLAIR網頁整合套件

本套件僅包含新版完整FLAIR實驗的Epoch26最佳模型，Validation mIoU=71.9302%，完整Test mIoU=44.0899%（1275張）。訓練最後完整Epoch30，於Epoch31第5036批後人工中斷，並非完成50 Epoch或Early Stopping。詳見`model_info.json`。

權重`model/best.pt`為指定正式Checkpoint的**原始完整副本**，SHA256：

`e273251ac35426bd2bd5b5bc3da0b46c0237752cdfba2db04b5a7736598c4e25`

為遵守原檔不變要求，原Checkpoint內的optimizer、scheduler、scaler及history仍保留；推論只取完整`payload['model']`並嚴格載入。沒有另附其他訓練Checkpoint或日誌。檔內原始路徑僅供追溯，執行推論不會讀取它們。

## 安裝

建議Python3.11、獨立venv；解壓後進入套件根目錄：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# 需要Flask時才另外安裝
python -m pip install -r requirements-web.txt
```

requirements為本次實際驗證版本，不主張所有其他版本均相容。PyTorch須依部署CPU或CUDA環境選用相容wheel，GPU驅動需支援所選CUDA版本。安裝階段需取得套件；執行階段模型架構、設定及權重均來自本包，不連線下載Hugging Face模型，不需要原專案、資料集或Conda完整環境。

## 單張圖片與Python介面

```powershell
python inference.py --image examples/example_rgb.png --output-dir my_result --device cpu --cpu-threads 1
# GPU可用時：--device cuda
```

```python
import torch
from model_loader import load_model, predict_image

torch.set_num_threads(1)  # 依部署CPU負載調整，程式庫不替網站全域調整
model = load_model('model/best.pt', device='cpu')
result = predict_image(model, 'examples/example_rgb.png', output_dir='my_result')
mask = result['class_id_mask']         # uint8[H,W]，只含0～5
colored = result['colored_mask']       # uint8[H,W,3]，顯示用途
overlay = result['overlay']           # uint8[H,W,3]
counts = result['class_pixel_counts']  # {class_id: pixel_count}
percentages = result['class_percentages']  # {class_id: 0～100}
seconds = result['inference_seconds']
```

`output_dir`會寫入mask.png、colored_mask.png、overlay.png與stats.json。每次請求須提供不同資料夾，避免覆寫。Mask為8-bit單通道類別ID，彩色Mask及Overlay是RGB，不能回當類別標註使用。輸出大小與原圖一致，不作全圖縮放或EXIF方向自動旋轉。若前端需轉正圖片，應在明確的網站上傳規則中處理。

回傳包含NumPy陣列，不能直接把完整result交給Flask jsonify；統計資料可直接序列化，圖片應另行編碼或儲存。計時為鎖取得後的normalization、tiling、傳輸、forward、CPU logits重組及argmax，不含解碼、著色、統計、寫檔或等待鎖；CUDA會同步計時。

## Flask整合範例

```python
from io import BytesIO
import base64
from PIL import Image
from flask import Flask, request, jsonify
from model_loader import load_model, predict_image

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
model = load_model(device='cpu')  # 每個後端程序啟動時載入一次

def png_base64(array):
    stream = BytesIO()
    Image.fromarray(array).save(stream, format='PNG')
    return base64.b64encode(stream.getvalue()).decode('ascii')

@app.post('/api/segmentation')
def segmentation():
    if 'image' not in request.files:
        return jsonify(error='缺少image檔案'), 400
    try:
        with Image.open(request.files['image'].stream) as image:
            result = predict_image(model, image)
        return jsonify(
            stats=result['stats'],
            class_id_mask_png_base64=png_base64(result['class_id_mask']),
            colored_mask_png_base64=png_base64(result['colored_mask']),
            overlay_png_base64=png_base64(result['overlay']),
        )
    except (ValueError, OSError) as error:
        return jsonify(error=str(error)), 400
```

前端以multipart/form-data送出欄位`image`，再將base64前加`data:image/png;base64,`作顯示。ID Mask仍須另外保留。範例未啟動伺服器或開啟連線，組員須整合既有路由、登入權限、檔案限制與錯誤處理。部署時避免開啟debug reloader或大量GPU worker造成重複載入。

## 正式推論流程及類別

六類ID／英文／中文／顏色與植被定義詳見`labels.json`：0裸土、1其他非植被、2草本、3灌叢、4樹木、5栽培植被。Ignore255只用於GT與評估，不是第七個輸出。

RGB順序、除以255、ImageNet mean=[0.485,0.456,0.406]、std=[0.229,0.224,0.225]；FP32、無AMP。視窗512×512、stride256（50%重疊），末端對齊原圖邊緣；不足512只在右／下補0後normalization。使用原正式SlidingWindowMerger：logits在CPU以bilinear、align_corners=False放大到512，重疊logits平均後argmax，裁回原圖尺寸。預設視窗batch4。彩色Overlay為原RGB58%＋預測色42%。大圖輸出每個原圖像素一次，統計不重複計算重疊視窗。

植被像素數為ID2+3+4+5，比例以整張輸入影像像素數作分母，不是GT有效像素評估。沒有GT的上傳圖片不能宣稱所有區域分類正確。Test GT未含Bare Soil與Cultivated，正式Test的44.0899%沿用GT或Prediction存在即納入macro規則，不能解讀為已完整驗證六類召回能力；切分仍待全組統一。

## 網站三類轉換

`website_class_mapping.json`為**獨立且預設停用**的Grassland／Barren／Background對應設定。六個ID目前均為null，不自動改寫本模型Mask；請先由組員簽核完整定義後再實作網站端轉換。Grassland是否包含灌叢、樹木與栽培植被、Barren是否等同裸土、Background是否包含人工物件均須明確決定。Brushwood與Shrub語意亦待確認。不得將Ignore或未映射像素直接當成Background，也不能把不同模型相同ID當成相同類別。

模型只輸出語意分割與像素統計，不直接輸出碳匯量。GSD、像素地理面積、碳匯係數及單位由網站另行處理；`area_m2`與`carbon_estimate`保持null，不提供臆造係數。

## CPU／GPU、範例與常見問題

- CPU已實際驗證；大圖速度依CPU及視窗數不同。GPU須明確指定cuda，不會在不可用時偷偷切換裝置或改尺寸。CPU／GPU、不同batch與函式庫版本可能產生少量邊界像素差異，不保證逐像素相同。
- 一個Predictor有執行緒鎖，避免同一模型同時forward；多個程序仍各占記憶體。載入器會沿用正式Checkpoint的全域Torch backend旗標，部署時避免與其他模型設定互相干擾。
- 預設max_pixels=20,000,000，可於load_model(max_pixels=...)設定更小限制；大圖重組需CPU RAM，並非無限記憶體。
- `examples/example_rgb.png`為本套件自行產生的合成RGB測試圖，無第三方影像授權負擔；Mask、彩色Mask及Overlay均由交付模型在CPU實際推論產生。此圖不是FLAIR Test案例，不用以主張辨識準確率。
- SHA256不符：確認傳送完整且使用本版Checkpoint；載入器會拒絕其他模型。模型無須網路或訓練；缺檔時請重新解壓完整資料夾。
- CUDA不可用／OOM：確認Torch wheel與驅動；可明確改用CPU，或降低視窗batch_size而非改變視窗尺寸。batch改變可能影響邊界像素，應自行驗證。
- Flask jsonify錯誤：不要傳NumPy陣列，依範例編碼PNG與傳送stats。
- requirements安裝失敗：核對Python3.11與作業系統支援；不要在正在訓練的環境直接升級套件。

`validation_report.json`與`manifest.json`保存本包驗收結果與檔案SHA256。網站介面及三類轉換仍需組員整合；六類推論介面可以直接被Flask呼叫。
