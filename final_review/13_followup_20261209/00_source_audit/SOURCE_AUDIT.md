# 獨立測試來源補查

本輪新增讀取兩個保存之資料包，未修改其原始檔。

1. segformer_final_draft_2026：checkpoint Epoch4，SHA81bda487...；FLAIR Test50張，mIoU45.3001%、灌木IoU11.9024%。由其原始彙總混淆矩陣重算可吻合，但沒有逐張原始影像/GT/預測。它不是Full E26（SHA e273251a...）的1275張Test。
2. plantco2_common_evaluation_20_cases：200張共同驗證、20組GT分層示例；包內SOURCE_README明記DeepLabv4、Unet_Comparison、PSPNetE46與SegFormerV3。不能當成E26獨立Test或新版DeepLabv5。
3. deeplab_metrics_all.csv：20列checkpoint歷史評估，單列evaluated_pixels=1,545,316,202，與共同驗證43,430,852不同。同一SHA5925e996...的舊整批分數19.7471%也不能直接與共同驗證61.4285%混用；缺原始完整設定及對應矩陣檔，不能武斷認定模型退步或評估程式錯誤。

結論：尚未找到可重新推論的E26 1275張完整Test及train/val/test清單。此項維持未重驗；E4的來源檢查不能轉移為E26的資料獨立性證明。
