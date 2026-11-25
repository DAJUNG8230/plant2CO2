# plant2CO2

植被影像分割與碳匯情境估算專題，整合 DeepLabV3+、U-Net、PSPNet 與 SegFormer。

本儲存庫收錄網站、DeepLab 訓練程式、小工具、模型索引與設定。
大型模型權重、資料集、上傳影像、執行結果及本機備份不納入 Git；
下載程式後請依 [模型說明](models/README.md) 放入權重。

## 首次安裝

```powershell
git clone https://github.com/DAJUNG8230/plant2CO2.git
cd plant2CO2
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r web/requirements.txt
```

歷史權重包含 Transformers 5 系列的參數命名。已驗證環境版本見
[環境紀錄](docs/environment.md)，請在相容環境中使用提供的設定及權重。


## 啟動網站

雙擊 `start_web.bat`，開啟 http://127.0.0.1:5000 。
也可以在此資料夾執行：

```powershell
.\.venv\Scripts\python.exe -m flask --app web.app run --host 127.0.0.1 --port 5000 --no-debugger --no-reload
```

## 資料夾

| 資料夾 | 用途 |
|---|---|
| web | Flask 網頁、四模型推論、歷史版本比較、templates、static |
| models | 四模型權重；catalog.json 記錄網站可用版本及 SHA256 |
| training/deeplab/scripts | train.py、train_paper.py |
| training/deeplab/data_preparation | 資料轉換、切分、FLAIR 前處理 |
| training/deeplab/experiments | 實驗規劃、設定及灌木恢復訓練 |
| training/deeplab/automation | 自動控制、checkpoint 保存、Level2／Level4 |
| training/deeplab/monitoring | 訓練監控與 dashboard |
| training/deeplab/evaluation | DeepLab checkpoint 評估 |
| training/deeplab/docs | 訓練說明與操作指令 |
| tools | data_checks、model_checks、evaluation、packaging、reports、poster |
| data | datasets、original_images、annotations、manifests、evaluation_sets |
| runs | 網站上傳／輸出、DeepLab 訓練紀錄、共同驗證、診斷結果 |
| docs | 模型原始補件、專題報告、整理紀錄 |
| releases | 已打包的可交付 ZIP |
| archive | 歷次網站修改、原始壓縮檔、搬移前備份 |
| tests | 網站與訓練程式測試 |

## 常用指令（從此資料夾執行）

```powershell
.\.venv\Scripts\python.exe training/deeplab/scripts/train.py --help
.\.venv\Scripts\python.exe training/deeplab/scripts/train_paper.py --help
.\.venv\Scripts\python.exe training/deeplab/monitoring/monitor_v5.py --once
.\.venv\Scripts\python.exe tools/poster/poster_batch_picker.py --help
.\.venv\Scripts\python.exe tools/evaluation/evaluate_four_models_same_set.py --help
```

訓練紀錄保留於 `runs/deeplab/<原實驗資料夾>/`；對應權重位於
`models/deeplabv3plus/versions/runs/<原實驗資料夾>/`。
`project_paths.py` 統一處理模組位置及紀錄／權重路徑，請與網站一起保留。
FLAIR 資料前處理程式預設使用 `D:\FLAIR`；請依實際資料集位置調整。

舊版 ZIP、原始補件及歷史程式保留原樣，位於 releases、archive 及 docs/model_records。
搬移紀錄及原程式備份在 archive/backups/reorganization_*。

## 驗證

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/web
.\.venv\Scripts\python.exe -m unittest discover -s tests/training
```

2026-11-25 本機驗證：52 項測試通過；50 組歷史版本權重 SHA256 核對通過；
四個主模型、SegFormer V3／V4 與 DeepLab 階段比較通過實際推論。
上述推論驗證需要本機權重；GitHub 下載不包含權重。
