# 實際測試結果

## 已通過

- Python unittest：45項通過（28公式/映射、17 API契約）。API契約使用明確的合成ID mask測試資料，不是模型準確度驗證。
- 實際出貨前端JS經LinkeDOM及HTTP fixtures完成8類行為檢查：同圖四模型共同尺度/條件、禁自訂係數、六列、新圖片清除、切換模型、選區重確認、清除、遲到回應不污染新圖片。不是瀏覽器視覺驗收。
- node --check、Python compile及git diff --check通過。
- 真實Flask TCP服務在測試程序啟動，首頁/status/文獻來源/JS四路由HTTP200，測畢關閉。

## 真實影像與權重嘗試（非Windows部署）

|模型|實際CPU HTTP狀態|結果|
|---|---:|---|
|unet|200|mapping_unverified|
|deeplabv3plus|200|not_additive|
|pspnet|200|mapping_unverified|
|segformer|500|分析失敗：SegFormer 資料夾缺少 config.json 或 preprocessor_config.json|


使用先前已保存的FLAIR原圖與回收權重、CPU PyTorch2.15.0+cpu、SMP0.6.0、batch1；測試程序只在記憶體指定檔案路徑，沒有修改正式模型設定或權重。
U-Net與PSPNet真實推論成功，但回收raw state_dict缺類別語意metadata，文獻計算維持mapping_unverified；不能以六通道自動當成已核對六類映射。
DeepLab真實推論與文獻模組回傳成功；未提供場址確認，因此年度分項仍為待確認，而非捏造固碳量。
SegFormer E26回收包不是此main舊載入器支援的HF save_pretrained格式，實測HTTP500。未拿舊版inference.py覆寫以掩蓋不相容，未改權重；這是尚未通過的相容性驗收。

## 未完成

Windows原有.venv/CUDA與當前權重無法直接存取；未停止或重啟使用者Flask程序。
真瀏覽器Chromium launch實際失敗（缺可執行檔），沒有真網站截圖。website_screenshots有失敗紀錄，不放示意圖冒充。
歷史版本、訓練時間軸及既有選區功能不在所提供main追蹤檔案中，無法聲稱已驗收其保留；本輪另提供共用ID-mask文獻選區重計算。
結論：計算/契約測試通過，不等於整體驗收通過；不可合併正式main。
