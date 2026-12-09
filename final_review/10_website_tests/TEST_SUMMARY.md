# 網站驗證範圍

28項Python unittest通過，含公式、Ignore、macro規則、缺檔候選、尺寸/參數與Flask合約；其中固定預測矩陣為明示的測試fixture，非研究模型推論。
Flask真實HTTP已啟動並回應首頁、訓練比較、status及兩個catalog API。四個真實權重的額外HTTP分析測試見real_model_http目錄。
Node/linkedom對真實HTML及four-model.js的DOM模擬測試通過，檢查缺檔選單、批次模型與情境欄位；API回應為明示fixture。不是瀏覽器渲染或GPU推論。
真瀏覽器未通過：系統Chromium包只有wrapper缺主執行檔，Playwright下載回傳403。browser.log保留失敗證據，需在本機進行完整視覺驗收。
原Windows網站未修改，這裡是獨立工作副本與可審核Git變更。
