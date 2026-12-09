# 真實資料流與限制

1. 首頁讀取 `/api/model-versions`；訓練比較頁讀取 `/api/training-stages`。不可用版本由後端篩選，並不刪掉研究catalog。
2. 前端多模型操作依序提交HTTP請求，並非四模型同時在GPU平行推論。歷史版本另啟Python worker避免共用模型狀態。
3. JPG/PNG解碼RGB；TIF經rasterio讀RGB轉PNG，不縮減寬高。使用者上傳前的縮放與真正GSD仍須外部來源確認。
4. 現行best SMP：ImageNet normalization、512視窗、256步距、加權logits融合；SegFormer Full E26使用其正式滑窗合併設定。不同歷史worker可能resize/center-pad/native classes，不能概括為同一前處理。
5. argmax遮罩必須與原圖同尺寸，計數時每像素一次；重疊視窗不重複計面積。
6. 本次新增單通道ID PNG供評估；彩色Mask及Overlay只作視覺顯示，不應被當作GT或數值類別ID。
7. 六類植被ID2–5；歷史七類/四類/AA六類由worker設定自己的植被集合，不直接比較相同ID。
8. 全圖由後端算面積與估值；前端框選由同一遮罩植被積分圖計數，再乘相同GSD平方及係數。面積為投影面積。
9. 碳匯為方案A、使用者手選管理情境，沒有依影像自動判定土壤管理，也沒有各植物專屬係數。
10. GT離線驗證在GT!=255的相同有效範圍比較，與網站無GT時以整張圖片計數的分母不同。圖示的離線驗證是本輪新增工具，不是既有網站已提供的實測功能。

SVG/PNG以與Mermaid相同的節點與邊產生，依據上述程式流；不是構想架構。
