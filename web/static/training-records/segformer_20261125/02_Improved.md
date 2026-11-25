# SegFormer-B0 Improved｜模型說明與訓練紀錄

> 改良訓練版本；訓練紀錄 10 Epoch，最佳驗證 Epoch 9。具體改良超參數與策略尚待訓練程式確認。

## 模型類別（共 6 類）

| ID | 類別 |
|---:|---|
| 0 | Bare Soil（裸露土壤） |
| 1 | Other Non-Vegetation（其他非植被區域） |
| 2 | Herbaceous Vegetation（草本植被） |
| 3 | Brushwood（灌木叢） |
| 4 | Trees（樹木） |
| 5 | Cultivated Vegetation（栽培植被） |

## 訓練設定

| 設定 | 數值 |
|---|---|
| 模型架構 | SegFormer-B0 |
| 輸入通道 | RGB 3 通道 |
| 輸出類別 | 6 |
| Ignore Index | 255 |
| 模型 config 的 image_size | 224（不能據此認定實際訓練影像尺寸） |
| 訓練 Epoch | 10 |
| Batch Size / Learning Rate / Optimizer | 尚未確認 |

## 驗證成績

| 指標 | 最佳驗證紀錄 |
|---|---:|
| mIoU | 67.87% |
| mDice | 78.15% |

### 各類別 IoU（最佳驗證紀錄）

| ID | 類別 | IoU |
|---:|---|---:|
| 0 | Bare Soil（裸露土壤） | 82.76% |
| 1 | Other Non-Vegetation（其他非植被區域） | 86.91% |
| 2 | Herbaceous Vegetation（草本植被） | 71.44% |
| 3 | Brushwood（灌木叢） | 20.00% |
| 4 | Trees（樹木） | 78.12% |
| 5 | Cultivated Vegetation（栽培植被） | 68.02% |

## 權重檔案位置

原始：`Vegetation_7/checkpoints/segformer_b0_improved/model.safetensors`

網站匯出：`Vegetation_7/exports/segformer_b0_improved_web/model/model.safetensors`

兩者的 208 個權重項目完全相同，檔案約 14.20 MB。與 Baseline 權重不同。**現有權重是否對應最佳 Epoch 9 尚未確認。**

## 備註

所有版本均為六類輸出，網站如需轉成三類統計，必須明確制定映射。Baseline / Improved 的驗證集與 Full 系列是否完全一致，尚未確認，不宜直接將所有版本 mIoU 視為同一測試條件下的排名。
