# 前後端實際計算稽核

現行為方案A：植被ID2/3/4/5像素加總後，面積=N×(GSD_cm/100)²，再乘一個使用者手動選取的管理情境係數。
裸地0與其他非植被1排除。不是逐類乘不同係數的方案B。
web/inference.py負責全圖統計；web/static/region.js對同一預測遮罩建立植被積分圖，框選數量同樣乘(GSD_cm/100)²與同一係數。未發現重複cm→m或平方錯誤。
網站tile/resize推論把mask恢復為原始影像尺寸後才統計，因此內部推論resize本身不應改變面積像素尺度；但使用者上傳前的外部縮放仍需調整GSD，系統不能自動證明真實尺度。
GeoTIFF轉PNG只讀RGB並保留寬高，未使用地理轉換自動取GSD；前端GSD由使用者填入，不能當已驗證值。
歷史native worker會改類別集合：PSPNet七類取2..6、SemanticDrone取1/3、AA六類取1/2。這些是分類語意差異，不是可靠的類別固碳係數。

已修改：抽出carbon_calculation.py供單元測試；逐類返回area_m2；保存單通道ID mask供GT重驗；回傳假設與非實測聲明；前端統一改為情境估值並說明土壤面積適用限制。
確認缺陷：舊_get_model_path只要資料夾存在即當權重存在，導致只有config的SegFormer被列為可用；改用checkpoint_files.py檢查必要檔案，但不宣稱presence等於成功載入。
另加入有限值、溢位、圖片像素上限、情境與係數一致性驗證。
legacy carbon_sink_kg_co2e欄位保留以相容既有介面，新欄位annual_scenario_estimate_kg_co2e及scenario_assumptions明確界定語意。
