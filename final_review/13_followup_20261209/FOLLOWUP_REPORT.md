# plant2CO2 第二輪補驗報告

本輪新增結果另存13_followup_20261209，未覆寫前一輪數值、報告、權重或資料。

## 實際完成

- 新核對SegFormer舊研究ZIP、共同驗證20案例ZIP及DeepLab歷史20列評估CSV，確認其checkpoint與資料集身分，排除把E4/50張當E26/1275張。
- 重新讀取195張有效GT與四模型800份新推論ID遮罩，核對累積混淆矩陣與上一輪完全一致。
- 使用固定seed20261209，執行5,000次逐圖成對bootstrap及5,000次檔名D編號/年份群組成對bootstrap；每次重新累積矩陣計算mIoU。沒有重訓或改變GT有效區。
- 製作可離線開啟HTML研究報表：四模型、四種比較指標、六類IoU與GT/預測像素、同圖GT對照、來源/假設/限制及重抽樣區間。所有數字讀自實際CSV。
- 5項bootstrap單元測試通過，HTML真實腳本的4模型/4指標切換合約測試通過。該腳本測試採最小DOM轉接器，不宣稱真瀏覽器渲染已驗收。

## 對簡報有影響的新增發現

U-Net Stage4 E8與SegFormer E26的覆蓋率MAE差（U-Net減SegFormer）為−0.021601百分點。
逐圖重抽樣95%條件式區間：［−1.330801，1.186615］百分點。
8個來源群組重抽樣95%條件式區間：［−1.336631，1.037985］百分點。
兩者均含0，因此不能只憑2.2351與2.2567的差距，就宣稱U-Net在植被覆蓋率誤差穩健領先；亦不能反向宣稱兩模型已被證明等效。
這是固定共同驗證資料下的條件式分析；群組僅為檔名代理，未證明地理獨立，不能推廣為一般化的模型架構顯著性結論。

## 哪些仍未完成

- E26 1,275張獨立Test的原始影像、GT及完整train/val/test清單尚未找齊。新增E4資料不能替代，未產生虛假的重跑結果。
- 環境仍無NVIDIA GPU，不能實測RTX3070Ti。
- Chromium主執行檔仍缺失；前輪下載403。HTTP與DOM測試不等於真瀏覽器視覺驗收。
- 未直接掛載或改動Windows本機專題資料夾。

## 可直接改用的簡報文字

「在本次共同驗證集上，U-Net Stage4與SegFormer E26的植被覆蓋率MAE分別為2.2351及2.2567個百分點；差距很小，成對重抽樣區間包含零，目前不足以據此判定覆蓋率估算存在穩健優勢。模型仍應同時參考逐類IoU、面積誤差及資料來源限制。」

## 重現

```text
python tools/review/followup_uncertainty.py --run final_review/02_common_validation/reinference_selected --out final_review/new_uncertainty_run --replicates 5000 --seed 20261209
python -m unittest discover -s tests/review -v
python tools/review/build_followup_dashboard.py
node tools/review/test_dashboard_js.cjs final_review/13_followup_20261209/02_offline_dashboard/plant2CO2_research_dashboard.html
```

所有原始輸入及結果保留；重跑時請用新的輸出目錄。
