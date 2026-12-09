# 實際執行網站的文獻公式修正

本次基礎為使用者正在執行的 chore/organize-project-20261125：916fdaed55499a8e29b48258d8c26f75f6a01663；檔案樹d92770ccdd7cc61ac8e78e148e6eadd36391d56b。與上一輪根目錄eef7186版本不同；上一輪更新未套到正在執行的web入口，本次已改正。

本輪直接修改web/app.py、web/inference.py、web/training_comparison.py、web/training_stage_worker.py、兩份原HTML模板、four-model.js、region.js、training-comparison.js；新增web/carbon_literature.py、設定JSON、literature_service.py、literature-ui.js、literature_panel.html。沒有搬用或覆蓋根目錄版app.py/index.html。

保留原botanical版面CSS、TIFF上傳、四模型原有載入及前處理、Mask/Overlay滑軌、拖曳選區、原生類別切換、訓練時間軸與LoveDA歷史驗證表。5個核心predict函式的AST與底稿完全相同；沒有更改權重、資料集或實驗數據。

## 真正改動的計算

各類投影面積A_i=N_i×(GSD_cm/100)^2；年度文獻參考量C_i=B_i×r_i；B_i須是來源定義面積。草本上下限分別計算，不取中點。
草本0.216–1.401為Flude2022正文範圍的近似換算，限都市草坪SOC累積；表2另有不同數值，不是所有草本的通用範圍。草坪須另填實際土地面積。
灌木約0.733仍是Ren2025候選值，面積適用性未足以啟用通用計算，顯示待確認。
樹木0.205×44/12≈0.7516667，只有確認美國都市條件參考及tree-cover分母相符才可使用AI樹冠面積。
一年生作物0僅指特定預設條件下生物量年度淨變化；溫帶蘋果園0.43×0.1×44/12≈0.1576667是地上增長，不是完整淨碳匯，須確認作物及實際地塊面積。
裸地與其他非植被不計入植被固碳，不代表土壤碳為0。不同碳庫不無條件加總，單位kg CO2/年，不宣稱完整CO2e盤查。

所有來源、作者、完整題名、DOI、原始值、面積基準、碳庫、章節/表格及限制均由共用設定供API與可展開來源區顯示。公式頁與訓練歷史提示同步更新。

選區不再從彩色Mask反推類別：使用伺服器保存的原始class-ID PNG；讀取灰階ID以維持原滑鼠高亮，實際六類及文獻計算在後端以同一份ID遮罩裁切。原生歷史標籤無法可靠映射時不假定六類。
舊係數欄位的API請求回400，避免舊瀏覽器仍送0.40。原worker的數值位置保留0作傳輸相容參數，不參與V2計算。既有歷史工作若為舊方法回409，保留原紀錄並要求重新上傳，不改寫舊數值。

## 驗證

35項公式與Flask整合測試通過；實際出貨JS的DOM/API-fixture檢查通過。四模型卡片、來源表、條件重計算、清除圖片與舊係數不再送出已核對。DOM檢查不是瀏覽器截圖。
另於隔離CPU程序啟動真Flask HTTP，以保存的真實FLAIR影像與指定既有權重完成U-Net、DeepLabV3+、PSPNet、SegFormer四模型推論，全部HTTP200。這不是新的模型準確度實驗，也不是Windows GPU驗收。詳細路徑與權重SHA見actual_http_results.json。
本次未能直接操作Windows的.venv、GPU或Flask程序，亦未取得真瀏覽器畫面；正式main保持不變。

## 正確啟動入口

本版本入口是web/app.py，不是根目錄app.py。更新分支成功後，先在原Flask視窗Ctrl+C停止舊程序，再使用原環境：
```powershell
.\.venv\Scripts\python.exe -m flask --app web.app run --host 0.0.0.0 --port 5000
```
頁尾及/api/status應顯示Literature Carbon V2 / organized UI與build_fingerprint。瀏覽器Ctrl+F5；若仍有0.40/0.35/0.235欄位或舊總量公式，代表尚未執行本次程式，不能視為更新完成。
