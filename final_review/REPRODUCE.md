# 重現與本機套用

## 輸入

回收包與SHA見00_inventory/recovered_archives.json。原ZIP各自解壓，保留原始檔。
00_inventory/selected_checkpoint_config.json目前為本次工作環境實際路徑；在Windows重跑時必須改成自己的解壓路徑，不能直接沿用Linux絕對路徑。
共同manifest同理：image與mask指向同一200組，保留SHA核對，不重新抽樣。
GSD前提見來源與實驗說明；如有外部縮放應調整尺度，或不提供scale_verified而只評像素。

## 安全規則

每次指定新的輸出目錄，例如final_review/local_run_01。推論工具拒絕覆寫已存在的run目錄；不重訓、不刪資料。
本次CPU PyTorch及依賴實際版本見00_inventory/environment.json；舊環境差異請保留。

```powershell
python tools/review/inventory_local.py --root . --out final_review/local_inventory_01 --hash-weights
python tools/review/run_selected_models.py --model-config final_review/00_inventory/selected_checkpoint_config.json --manifest final_review/00_inventory/recovered_common_manifest.csv --out final_review/local_run_01 --gt-encoding six-class
python tools/review/plot_validation.py final_review/local_run_01 --label "本機四模型重新推論"
python -m unittest discover -s tests/web -v
python -m flask --app web.app run --host 127.0.0.1 --port 5000
```

重算已保存遮罩用review_validation.py --pred NAME=DIR（四個模型重複指定），不將其稱為重新推論。
benchmark_selected.py支援指定相同config/manifest及新out；warm-up2次、重複5次，512px batch1；先與網站單tile結果逐像素核對。
test_live_models.py用真實權重與原圖啟動HTTP後檢驗API，保留實際回應；不影響Windows當前部署路徑。
test_browser.py需可用Chromium；本輪下載403時須在實際主機另做視覺操作驗證，不能忽略失敗。
