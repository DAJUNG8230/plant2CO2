# 共同驗證重新推論與歷史對帳

## 本次新推論（非沿用簡報）

| 模型 | 六類mIoU(%) | 二元植被IoU(%) | 覆蓋率MAE(pp) | RMSE(pp) | 平均偏差(pp) |
| --- | --- | --- | --- | --- | --- |
| unet | 68.89 | 95.7239 | 2.2351 | 6.2802 | -1.5547 |
| deeplabv3plus | 61.4285 | 94.713 | 3.4989 | 11.7368 | -2.7855 |
| pspnet | 62.4171 | 91.5846 | 3.7037 | 13.7437 | -1.1664 |
| segformer | 56.813 | 95.0329 | 2.2567 | 7.8286 | -1.0117 |

固定200組，195組有效，43,430,852有效像素；所有原圖/GT與回收manifest的400份SHA均一致。
使用同一GT!=255有效範圍、同一LUT及巨集指標定義；單張等權覆蓋率誤差與累積混淆矩陣指標分別計算。
新推論、保存舊遮罩重算、原始ZIP均分開存放。`reinference_selected/run_provenance.json`包含腳本、manifest與每個選定權重檔的hash。

## 選定版本

- unet：Stage4 E8；`/workspace/scratch/36575ccaaf79/work/review_inputs/plantco2專題/BEST_THIS_RUN_unet_resnet50_stage4_finetune50.zip`。
- deeplabv3plus：v4_plowed_land_bare_soil; checkpoint best_miou 0.707139；`/workspace/scratch/36575ccaaf79/work/review_extracted/plant2CO2_four_model_weights/models/deeplabv3plus_best.pth`。
- pspnet：E46；`/workspace/scratch/36575ccaaf79/work/review_extracted/plant2CO2_four_model_weights/models/best_pnet.pth`。
- segformer：Full FLAIR E26；`/workspace/scratch/36575ccaaf79/work/review_extracted/final_segformer/SegFormer_B0_Full_FLAIR_Web_Integration`。

本次DeepLab為取得的v4_plowed_land_bare_soil六通道權重，並非已證實的簡報v5；雖best_miou與先前本機status同值，未取得本機當前權重hash，不宣稱完整同一性。
本輪重新推論使用目前程式的512滑窗；舊論文有DeepLab 768輸入紀錄，因此前處理亦可能不同。新舊數字不同不能全部歸因權重。

## 舊資料與書面衝突

- 舊ZIP預測重算：U-Net62.2350、DeepLab61.4285、PSPNet62.4171、SegFormer-V3 47.0186%，非目前簡報的v5/Full E26結果。
- 原簡報U-Net62.23/PSPNet62.41相對於舊ZIP重算62.24/62.42有約0.01pp差異；可能為取位、函式庫或預測版本，未找到完整未取位來源，不能直接宣稱重跑完全相同。
- 書面第4.25表DeepLab62.35%，卻與第4.26表六類IoU平均46.2767%不符，屬已證實內部算術衝突。
- 最新17頁簡報第9/10頁的DeepLab46.28與逐類平均一致，但第11頁MAE14.42不能用舊ZIP的3.50或新權重結果替換而不改版本說明。
- U-Net62.2350連到舊ZIP權重ec5ad19d...；Stage4 E8連到固定hash ff26cad1...，本次同GT重推可在新表直接核對其數字，已能證實兩份權重不同。68.89來自歷史Stage4紀錄，不應掛在Comparison權重名下。
- PSPNet200張已參與選模；並非共同獨立Test，也不能解讀為單純架構公平排名。

歷史表格來源及取位對帳另存historical_reconciliation.csv；原始ZIP與紀錄未修改。

## PSPNet取位差異補查

回收包的best_epoch_confusion_matrix.csv、best_model_validation_metrics.json與本次CPU矩陣並非逐格完全一致，雖GT支持數相同；三者重算見pspnet_historical_matrix_reconciliation.csv。原始CSV/JSON保持不變。這是實際預測計數差異，不能只稱四捨五入差異；尚不能單獨歸因AMP、函式庫或resize細節。
