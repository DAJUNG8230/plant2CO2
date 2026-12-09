# 可直接放簡報的本次數據

## 版本與資料標示（表格旁必放）

200張共同驗證／195有效／43,430,852有效像素；GT Ignore=255；CPU FP32；四模型現有指定權重重新推論，非統一重訓架構競賽。
- unet：Stage4 E8；`/workspace/scratch/36575ccaaf79/work/review_inputs/plantco2專題/BEST_THIS_RUN_unet_resnet50_stage4_finetune50.zip`。
- deeplabv3plus：v4_plowed_land_bare_soil; checkpoint best_miou 0.707139；`/workspace/scratch/36575ccaaf79/work/review_extracted/plant2CO2_four_model_weights/models/deeplabv3plus_best.pth`。
- pspnet：E46；`/workspace/scratch/36575ccaaf79/work/review_extracted/plant2CO2_four_model_weights/models/best_pnet.pth`。
- segformer：Full FLAIR E26；`/workspace/scratch/36575ccaaf79/work/review_extracted/final_segformer/SegFormer_B0_Full_FLAIR_Web_Integration`。

## 共同驗證新表

| 模型 | 六類mIoU(%) | 二元植被IoU(%) | 覆蓋率MAE(pp) | RMSE(pp) | 平均偏差(pp) |
| --- | --- | --- | --- | --- | --- |
| unet | 68.89 | 95.7239 | 2.2351 | 6.2802 | -1.5547 |
| deeplabv3plus | 61.4285 | 94.713 | 3.4989 | 11.7368 | -2.7855 |
| pspnet | 62.4171 | 91.5846 | 3.7037 | 13.7437 | -1.1664 |
| segformer | 56.813 | 95.0329 | 2.2567 | 7.8286 | -1.0117 |

圖：02_common_validation/miou_comparison.png、vegetation_mae_comparison.png、class_iou_heatmap.png、confusion_matrix.png。
依本次結果，mIoU最高為unet，面積MAE最低為unet；是否不同請如實解讀，不預設一定存在排序反轉。

## GT面積與假設情境估值

| 模型 | 面積MAE(m²) | 面積RMSE(m²) | 假設估值MAE(kg CO2e/年) | 總量相對偏差(%) |
| --- | --- | --- | --- | --- |
| unet | 140.7686 | 332.3685 | 56.3074 | -1.2231 |
| deeplabv3plus | 197.2394 | 565.6474 | 78.8958 | -2.0954 |
| pspnet | 351.7249 | 1410.655 | 140.69 | -1.8592 |
| segformer | 188.1048 | 659.1648 | 75.2419 | -1.1431 |

圖：03_gt_carbon_validation/gt_vs_models_bar.png、gt_vs_models_scatter.png、carbon_error_boxplot.png、area_error_boxplot.png、representative_gt_comparison.png。
表頭請寫「GT基準情境估值／模型情境估值」，不能寫實測碳匯量。固定r=0.400；20cm依來源聲明作受控前提；未地理去重。

## 六類與方法

圖：01_model_mapping/class_color_mapping.png、six_class_examples.png；09_system_architecture/system_architecture.svg（可放大）及PNG。
簡報第4頁「19→官方13→6」應改成「原始19類依本研究LUT→6；官方挑戰13類為另一路合併定義」，避免暗示能由官方13類還原原始類別。

## 係數與GSD

0.400/0.350/0.235為官方土壤管理區間中點的試算假設，非各植物實測係數；詳細作者/年份/網址在05_carbon_sources。
GSD−10%→面積81%、+10%→121%，圖06_sensitivity_analysis/gsd_sensitivity.png。
區間圖coefficient_sensitivity.png不是信賴區間；不同類別係數的額外敏感度CSV僅為人為示例權重，不能拿去宣稱樹木實際吸碳為草本幾倍。

## 仍應暫緩的投影片聲明

1275張獨立性、94.21/−0.47/22.95/+120.70仍屬歷史數字，其中前兩項只完成歷史TP/FP/FN算術核對，未重新測試。
不要混用DeepLab46.28與62.35；不要把U-Net62.23貼到Stage4權重名下；不要用93.png模型最大差當真實誤差。
簡報最後一頁「共同評估／誤差分析／系統整合」可改稱研究方法與成果，不直接稱創新貢獻。
可證的應用發現須由本次分類/面積誤差支持；無法證明優於現有所有模型、真實碳匯更準或GPU倍速。

## 補充：本次可證的具體應用發現


U-Net Stage4 E8的六類mIoU68.8900%，覆蓋率MAE2.2351pp；舊Comparison權重62.2350%/4.1873pp。這是相同GT下的兩份已訓練權重差異，不是統一訓練消融的因果證據。

SegFormer E26的mIoU56.8130%，但覆蓋率MAE2.2567pp接近本次U-Net。兩者mIoU差12.0770pp，但覆蓋率MAE只差約0.0216pp，顯示細分類與植被覆蓋應同時衡量；不據此宣稱統計等效。

DeepLab v4的mIoU61.4285低於PSPNet62.4171，但面積MAE197.2394m²低於PSPNet351.7249m²；分類指標排序不完全代表面積用途排序。

固定r=.4時，情境值MAE恆為面積MAE×.4，並不新增獨立的碳匯準確性證據。
