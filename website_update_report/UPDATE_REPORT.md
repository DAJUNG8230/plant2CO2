# plant2CO2 Literature Carbon V2 更新報告

## 基礎與備份

本次唯一程式基礎：使用者從本機main發布至feature/literature-carbon-v2的提交 **eef71866abf760cd4d5aa5bbf688b9a142415acd**，原提交訊息fix: use true full-size image clipping for comparison slider。
使用者同步建立backup/main-before-literature-v2-20261210，起點相同。此為Git已提交程式的備份，不包含未追蹤權重/資料/虛擬環境的完整磁碟備份。
使用者先前稱11/25版本，實際收到提交為eef7186；報告依實際SHA記錄，不以口述日期替代。GitHub正式main仍為4114b3a290461cdf1963c7bb89c3c1e72c72b1ee，與本機有分歧；本輪不更新或合併它。
沒有切換literature-carbon-by-class，沒有合併PR16，沒有搬用其他分支app.py/inference.py/index.html，沒有刪除分支或強制推送。

## 修改

- carbon_literature.py：共用原始ID/歷史語意映射、Ignore、尺度、條件與分項計算；不提供跨碳庫總量。
- carbon_coefficient_sources.json：原始C數值、換算、作者/題名/DOI/表格、面積、碳庫、適用性、核對與啟用狀態；任意係數輸入被拒絕。
- inference.py：只修改文獻計算、原始ID遮罩保存、Ignore統計、映射閘門與相關顯示統計；不改模型建構或前處理，不改權重。
- app.py：接收場址/尺度、停用舊係數、加入文獻來源與伺服器端原始mask重計算API，綁定analysis_id，選區用原始像素座標。
- templates/index.html、static/literature.js：保留原綠色CSS、上傳與滑軌Mask/Overlay，將係數區替換為條件確認及分項表，來源可展開、加入實際四模型逐一分析與文獻選區表；新圖片清空條件，延遲回應不污染新圖。
- tests：公式、API與前端資料切換契約；README及本目錄交付文件。

已停止原草生/耕作/果園中點、任意係數與總植被×單一係數的執行路徑。歷史實驗數值及訓練檔案未修改；舊研究結果若在其他資料夾，仍應標記legacy情境法，不能重新解讀為V2文獻量。

## 文獻與簡報

完整書目/原值/換算/定位/限制及與使用者提供簡報參數表的差異，見CARBON_LITERATURE.md與carbon_coefficient_audit.csv。
草本上下限、樹木條件參考與作物分類閘門已落實；灌木候選值不計算。未知值null，不以0替代；只有已確認的一年生作物條件分項可出現明確0。

## 功能盤點與驗收限制

提供的main只有17個追蹤檔案，網站原路由為首頁、status、outputs、analyze；沒有Git追蹤的歷史模型版本/訓練時間軸/歷史類別切換/四模型同頁比較/選區程式。不能承諾未取得的本機未追蹤功能已完整保留，也不從別的分支補蓋。
既有四模型選項、上傳、原圖、Mask、Overlay、滑軌、模型mIoU資訊保留；本次增加的是實際同圖逐模型分析與文獻選區重算，不新增假的訓練版本或評估資料。
45個Python測試及前端8類契約通過；四模型真實HTTP嘗試結果含SegFormer失敗，細節見TEST_RESULTS.md。Windows/GPU及真瀏覽器畫面仍未完成，**不可宣稱全部驗收通過或合併main**。

## 啟動

本機需先安全取得功能分支並確認未提交檔案不會被覆寫；使用原有環境，不重新安裝CUDA或PyTorch：
```powershell
cd "C:\Users\wxes1\OneDrive\桌面\plant2CO2"
git fetch origin
git switch feature/literature-carbon-v2
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m flask --app app run --host 0.0.0.0 --port 5000
```
切換如被未追蹤檔案或修改阻擋，停止，不使用force、reset或clean。本輪沒有直接操作Windows程序；若5000仍有服務，須先查明PID/命令屬於本專案，再停止，不一次終止所有python。
網站底部與/api/status會顯示Literature Carbon V2及執行中Git commit；以此驗收，不能只看網址相同就認定已更新。
