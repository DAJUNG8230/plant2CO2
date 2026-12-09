# 六類標籤稽核

本次讀取程式定義，不代表已檢查缺失權重內的標籤。
最終 ID 0..5：裸地、其他非植被、草本、灌木、樹木、栽培植被；植被 ID 2,3,4,5；Ignore=255。
顯示顏色來自 web/inference.py；舊評估圖 PALETTE 不同，顏色不能用來推定 ID。

## 關鍵差異

- `prepare_flair_6class.py` 的 U-Net aligned LUT 與 `prepare_flair_paper.py` / 共同評估 LUT 在原始 ID [2, 12, 14, 15, 16, 17] 不一致。
- U-Net aligned：2、12、15 → 裸地；14 → 其他非植被；16 → 樹木；17 → 灌木。
- paper/common：上述六個原始 ID → 255。共同驗證數量與有效像素必須依明確 LUT 重新核對。
- 官方 FLAIR 原始值為 1..19；挑戰 13 類版本把大於 12 的值合併為 13。若只剩挑戰版標籤，不能再將 ID13 當成原始 swimming pool 還原，須取得真正原始 19 類標註。
- Label Studio 的現有轉換程式只明確映射草地→2、裸地→0；其餘標註名稱未在 CLASS_MAP 中。不能宣稱自建資料具有完整六類標註。
- 歷史 PSPNet 七類把針葉樹／闊葉樹分開，合成六類時需合併 ID4/5→樹木、ID6→栽培植被；不能直接用同一個數字 ID。
- SemanticDrone 四類及 AA 六類有另一套語意與植被集合，僅能按已驗證映射比較；不可直接當作最終六類。
- DeepLab 五類歷史 checkpoint、原始分類表與訓練紀錄本環境缺件，無法證實灌木當時被合併到哪一類。六類現行 loader 不能證明五類歷史版本。
- 訓練程式與 SegFormer metadata 皆宣告 Ignore=255；實際遮罩仍未檢查。
- 各模型資料量不同：存在 domain 分割、兩套 LUT、自建資料取樣比例（train.py 30%、train_paper.py 15%）及跨來源分支，但缺 manifest，不能把這些設定當成所有筆數差異的已證原因。

## 類別範例狀態

`six_class_examples.png` 已使用回收共同驗證包的真實原圖及GT生成。逐類選例依據與來源見six_class_examples_manifest.json；上游合成examples未用作研究樣本。

## 回收後補充

取得DeepLab實際checkpoint宣告num_classes=6與v4_plowed_land_bare_soil；不能把簡報中「五類有效平均」直接解讀為五通道網路。歷史E14原始checkpoint仍缺件，灌木當時的訓練ignore/合併須另追。

## 本次GT實檔來源

回收資料包labels/team_class_mapping.json的flair_raw_lut與paper_common_validation完全相符（未列ID→255），不是U-Net aligned版本。另明列7→6時合併原ID4/5，原ID6→5。已核對400份原圖/GT hash；此為團隊轉換GT，非原始19類mask實檔。

class_mapping.csv亦包含catalog各可分析版本的宣告ID與worker色票；未取得的權重只代表loader宣告，並非實際checkpoint驗證。四類與AA六類無完整證據支援一對一六類轉換者留白，不擅自合併。
