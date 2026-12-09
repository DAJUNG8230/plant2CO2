# 第13頁文獻參數同步
本分支取消舊的單一係數 0.400 / 0.350 / 0.235 及任意自訂係數。四模型和六類像素統計保持不變。
## 參考值與適用範圍
- FLAIR：Garioud et al. (2023)，原始影像 GSD 20 cm/px。其他影像需確認實際 GSD，不使用預設猜測值。
- 草本：Flude et al. (2022), Table 2, https://doi.org/10.3390/su141912423 。0.59–3.82 Mg C/ha/yr，轉為 0.2163–1.4007 kg CO2/m²/yr；草坪土壤碳累積，未扣維護排放。使用確認的實際草坪土地面積，非任意草本像素。
- 灌木：Ren et al. (2025), https://doi.org/10.3390/f16030536 。候選參考值 0.2 kg C/m²/yr，約 0.733 kg CO2/m²/yr；完整面積分母仍待核對，顯示但禁止計算。
- 樹木：Nowak et al. (2013), https://doi.org/10.1016/j.envpol.2013.03.019 。net 0.205 kg C/m² tree cover/yr，轉為 0.7517 kg CO2/m²/yr，限文獻適用的美國都市樹木。
- 作物：IPCC 2019 Refinement, Vol.4 Ch.5 §5.2.1.1, Table 5.3, https://www.ipcc-tfi.iges.or.jp/public/2019rf/pdf/4_Volume4/19R_V4_Ch05_Cropland.pdf 。持續耕作一年生作物的年度生物量淨碳庫變化預設為零，不是零光合作用。溫帶蘋果園未達成熟、未收穫地塊地上生物量增長 0.43 t C/ha/yr（±46%），轉為約 0.1577 kg CO2/m²/yr，不扣採收及移除。
- 裸地／其他非植被：不納入植被固碳項，不代表土壤碳庫為零。
## 公式
A_i = N_i × (GSD_cm / 100)^2
1 t C/ha = 0.1 kg C/m²；C→CO2 = ×44/12。使用各文獻對應的面積基準，輸出分項文獻參考量；不合計不同碳庫及毛／淨增量，不代表 CO2e 盤查或碳權。
未確認適用條件時仍輸出六類面積，但不計算該類參考量。灌木固定不計算。
## API / 測試
POST /api/analyze 需要 gsd、gsd_source（flair_original 或 verified_other），不再接受 carbon_coefficient。可選 grass_confirmed=on 與 grass_area；tree_confirmed=on；crop_confirmed=on、crop_type=annual/apple 與 crop_area。
回傳 carbon_reference.rows 與 class_stats[].area_m2；舊整體 carbon_sink 欄位為 null。
執行：python -m unittest test_carbon_literature -v；另需本機權重及完整 Flask/PyTorch 環境驗證四模型及網頁。
