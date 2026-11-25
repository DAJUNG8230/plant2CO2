# SegFormer-B0 Full V3｜模型說明與訓練紀錄

> 完整資料訓練版本；已確認部署權重與 Epoch 10 最新訓練 checkpoint 的模型張量完全相同。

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
| 預訓練來源 | `nvidia/segformer-b0-finetuned-ade-512-512` |
| 訓練影像尺寸 | 512 × 512 |
| Epochs | 10 |
| Batch Size | 4 |
| Learning Rate | 0.00006 |
| Optimizer | AdamW |
| Num Workers | 2 |
| Random Seed | 42 |
| Ignore Index | 255 |
| Our Data Ratio | 0.04 |
| Checkpoint 頻率 | 每 10 個 zones |

## 驗證成績

**Epoch 10**

| 指標 | FLAIR（5,715 張） | Our Data（29 張） | Combined（5,744 張） |
|---|---:|---:|---:|
| mIoU | 68.29% | 87.62% | 69.54% |
| mDice | 79.17% | 93.40% | 80.26% |
| Pixel Accuracy | 86.43% | 93.45% | 86.46% |

### 各類別 IoU（FLAIR，現存最新 Epoch）

| ID | 類別 | IoU |
|---:|---|---:|
| 0 | Bare Soil（裸露土壤） | 47.88% |
| 1 | Other Non-Vegetation（其他非植被區域） | 89.81% |
| 2 | Herbaceous Vegetation（草本植被） | 65.44% |
| 3 | Brushwood（灌木叢） | 35.42% |
| 4 | Trees（樹木） | 79.12% |
| 5 | Cultivated Vegetation（栽培植被） | 92.06% |

## 權重檔案位置

部署用：`Vegetation_7/deployment/segformer_best_v3/segformer_best_v3.pth`（約 14.24 MB）

訓練 checkpoint：`Vegetation_7/checkpoints/segformer_b0_full_v3/latest_checkpoint.pth`（約 42.8 MB）

已逐項比對 208 個模型張量完全相同。網站推論建議使用部署用的純 `state_dict`。

## 備註

所有版本均為六類輸出，網站如需轉成三類統計，必須明確制定映射。Baseline / Improved 的驗證集與 Full 系列是否完全一致，尚未確認，不宜直接將所有版本 mIoU 視為同一測試條件下的排名。
