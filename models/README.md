# 模型與權重

`catalog.json` 記錄網站可選版本、相對路徑、SHA256、架構設定與限制。
GitHub 只保存索引、設定和推論程式，`.pth`、`.pt`、`.safetensors` 和原始 ZIP 留在本機。
取得授權的模型檔後，依索引 `path` 欄位放入對應位置；不要任意改名或互換版本。

主模型：
- DeepLabV3+：`deeplabv3plus/deployed/deeplabv3plus_best.pth`
- U-Net：`unet/deployed/BEST_THIS_RUN_unet_resnet50_stage4_finetune50.pth`
- PSPNet：`pspnet/deployed/best_pnet.pth`
- SegFormer：`segformer/full_flair/SegFormer_B0_Full_FLAIR_Web_Integration/model/best.pt`

DeepLab 歷史階段另見 `deeplabv3plus/versions/training_stages/catalog.json`，
其中 weight 路徑相對於該清單所在資料夾。

Baseline／Improved 暫沿用 V3 前處理，原始前處理與權重 Epoch 尚未確認。
Full V4 為 Epoch 2 快照；不同驗證資料設定的分數不能直接排名。
