# 實際執行命令與範圍

1. rg --files / Git status / Python、RAM、CUDA套件盤點。
2. 取得上游ad9706c之129份文字檔，獨立副本初始化Git；原Windows未掛載。
3. 讀取74頁書面PDF與保存之17頁簡報，查證農業部兩篇來源及官方FLAIR文件。
4. 回收6個ZIP，分開解壓；核對200張原圖/GT之400份SHA（零不符）。
5. python tools/review/build_review.py：盤點、LUT、歷史算術與假設敏感度。
6. python tools/review/review_validation.py --manifest ... --out final_review/02_common_validation/archive_prediction_replay --gt-encoding six-class --pred unet=... --pred deeplabv3plus=... --pred pspnet=... --pred segformer_v3=...：舊800份mask重新計分。
7. python tools/review/run_selected_models.py --model-config final_review/00_inventory/selected_checkpoint_config.json --manifest final_review/00_inventory/recovered_common_manifest.csv --out final_review/02_common_validation/reinference_selected --gt-encoding six-class：四模型200張實際CPU新推論。
8. python tools/review/plot_validation.py final_review/02_common_validation/reinference_selected --label ...：真實結果繪圖。
9. python tools/review/benchmark_selected.py --model-config ... --manifest ... --out final_review/07_benchmark/cpu_measured：warm-up與分階段實測。
10. python -m unittest discover -s tests/web -v：28項通過。
11. python tools/review/test_browser.py：真HTTP路由200；Chromium缺執行檔，下載403，真瀏覽器未通過。
12. NODE_PATH=... node tools/review/test_frontend_dom.cjs：DOM模擬5項通過（API是明示fixture）。
13. python tools/review/test_live_models.py --model-config ... --manifest ... --out final_review/10_website_tests/real_model_http：四個真實權重實際HTTP分析通過。
14. python tools/review/finalize_review.py：完成結果彙整及繁體中文報告。

套件安裝：CPU torch/torchvision、segmentation-models-pytorch、transformers、rasterio、Flask、pytest、requests。實際版本見環境JSON；沒有重新訓練。
每個模型每張影像皆輸出原尺寸ID mask、彩色mask與overlay。分享壓縮包保留ID mask與圖表，排除大量逐張彩色疊圖以減少大小；原工作結果仍保留。
