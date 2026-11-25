# SegFormer-B0 Full V5a｜模型說明與訓練紀錄

> 從 Full V3 Epoch 10 權重開始微調，採用 Zone-based Candidate Oversampling 與 Weighted Cross Entropy。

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
| 初始 checkpoint | Full V3 `latest_checkpoint.pth` |
| Epochs | 1 |
| Batch Size | 4 |
| Learning Rate | 0.000005 |
| Optimizer | AdamW |
| Weight Decay | 0.01 |
| Loss | Weighted Cross Entropy |
| Class Weights（ID 0～5） | `[1.1909, 0.6665, 0.6766, 0.9513, 0.6054, 1.9093]` |
| 抽樣策略 | Zone-based Candidate Oversampling |
| Target Candidate Ratio | 0.4 |
| Max Extra per Candidate | 2 |
| Num Workers / Seed | 2 / 42 |

## 驗證成績

**Epoch 1**

| 指標 | FLAIR（5,715 張） | Our Data（29 張） | Combined（5,744 張） |
|---|---:|---:|---:|
| mIoU | 68.17% | 87.36% | 69.58% |
| mDice | 79.09% | 93.25% | 80.29% |
| Pixel Accuracy | 86.81% | 93.29% | 86.84% |

### 各類別 IoU（FLAIR，現存最新 Epoch）

| ID | 類別 | IoU |
|---:|---|---:|
| 0 | Bare Soil（裸露土壤） | 48.77% |
| 1 | Other Non-Vegetation（其他非植被區域） | 90.00% |
| 2 | Herbaceous Vegetation（草本植被） | 65.89% |
| 3 | Brushwood（灌木叢） | 34.47% |
| 4 | Trees（樹木） | 79.53% |
| 5 | Cultivated Vegetation（栽培植被） | 90.38% |

## 權重檔案位置

`Vegetation_7/checkpoints/segformer_b0_full_v5a/latest_checkpoint.pth`

這是含訓練狀態的 checkpoint；推論須讀取 `model_state_dict`。V5a 是從 V3 分支微調，並非接續 V4。

## 備註

所有版本均為六類輸出，網站如需轉成三類統計，必須明確制定映射。Baseline / Improved 的驗證集與 Full 系列是否完全一致，尚未確認，不宜直接將所有版本 mIoU 視為同一測試條件下的排名。
