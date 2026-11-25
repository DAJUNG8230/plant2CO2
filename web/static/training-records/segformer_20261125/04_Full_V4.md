# SegFormer-B0 Full V4｜模型說明與訓練紀錄

> 從 Full V3 Epoch 10 權重開始進行 2 Epoch 微調，使用 Weighted Cross Entropy 與 Dice Loss 混合損失。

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
| 影像尺寸（繼承 V3 設定） | 512 × 512 |
| Fine-tune Epochs | 2 |
| Batch Size | 4 |
| Learning Rate | 0.00001 |
| Optimizer | AdamW |
| Loss | Weighted CE + Dice |
| CE / Dice 比例 | 0.5 / 0.5 |
| Class Weights（ID 0～5） | `[1.1909, 0.6665, 0.6766, 0.9513, 0.6054, 1.9093]` |
| Num Workers / Seed | 2 / 42 |

## 驗證成績

| Epoch | FLAIR mIoU | FLAIR mDice |
|---|---:|---:|
| 1 | 68.55% | 79.37% |
| 2（現存最新 checkpoint） | 67.47% | 78.02% |

**Epoch 2**

| 指標 | FLAIR（5,715 張） | Our Data（29 張） | Combined（5,744 張） |
|---|---:|---:|---:|
| mIoU | 67.47% | 87.10% | 68.60% |
| mDice | 78.02% | 93.10% | 79.02% |
| Pixel Accuracy | 87.14% | 93.14% | 87.16% |

**不能把 Epoch 1 的 68.55% 指派給 Epoch 2 權重。**

### 各類別 IoU（FLAIR，現存最新 Epoch）

| ID | 類別 | IoU |
|---:|---|---:|
| 0 | Bare Soil（裸露土壤） | 47.24% |
| 1 | Other Non-Vegetation（其他非植被區域） | 90.39% |
| 2 | Herbaceous Vegetation（草本植被） | 68.06% |
| 3 | Brushwood（灌木叢） | 28.15% |
| 4 | Trees（樹木） | 78.97% |
| 5 | Cultivated Vegetation（栽培植被） | 92.01% |

## 權重檔案位置

`Vegetation_7/checkpoints/segformer_b0_full_v4/latest_checkpoint.pth`

這是含訓練狀態的 checkpoint；推論須讀取 `model_state_dict`。訓練設定檔中 `checkpoint_dir`、`result_dir` 有繼承 V3 的舊路徑，請以上述實際檔案位置為準。

## 備註

所有版本均為六類輸出，網站如需轉成三類統計，必須明確制定映射。Baseline / Improved 的驗證集與 Full 系列是否完全一致，尚未確認，不宜直接將所有版本 mIoU 視為同一測試條件下的排名。
