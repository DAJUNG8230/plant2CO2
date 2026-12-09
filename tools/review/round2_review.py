"""Re-score preserved predictions, verify identities, build round-two evidence.

No training, model selection, or inference is performed by this script.
"""
import csv, hashlib, json, os, platform, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'final_review'
RUN=OLD/'02_common_validation/reinference_selected'
OUT=ROOT/'final_review_round2'
OUT.mkdir(exist_ok=True)
EVID=OUT/'PRESENTATION_EVIDENCE'
EVID.mkdir(exist_ok=True)
MODELS=['unet','deeplabv3plus','pspnet','segformer']
LABELS=['U-Net Stage4 E8','DeepLabV3+ v4','PSPNet E46','SegFormer E26']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,s):
 p=OUT/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s,encoding='utf-8')

# Identity check is against the earlier run, not against inaccessible Windows.
prior=json.loads((RUN/'run_provenance.json').read_text())
checks=[]
for model,meta in prior['models'].items():
 for path,expected in meta['files'].items():
  p=Path(path);actual=sha(p) if p.is_file() else None
  checks.append(dict(model=model,path=path,expected_sha256=expected,actual_sha256=actual,match=actual==expected,scope='accessible recovered files; NOT current Windows disk'))
pd.DataFrame(checks).to_csv(OUT/'checkpoint_identity_checks.csv',index=False)
assert all(x['match'] for x in checks)
# Raw member identity of U-Net, independently of ZIP-container identity.
config=json.loads((OLD/'00_inventory/selected_checkpoint_config.json').read_text())
with zipfile.ZipFile(config['unet']['path']) as z:
 members=[n for n in z.namelist() if n.endswith('.pth')]
 member=next(n for n in members if 'BEST_THIS_RUN' in n)
 h=hashlib.sha256()
 with z.open(member) as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 assert h.hexdigest()=='ff26cad1c30a5c3571d6e0de3cdb8c30205e2bdbbac361c408848b9fa8a39d3a'
write('unet_member_identity.json',json.dumps(dict(member=member,sha256=h.hexdigest()),indent=2))

oldrows=pd.read_csv(RUN/'per_image_metrics.csv')
manifest=pd.read_csv(RUN/'image_manifest.csv')
assert len(manifest)==200
hashrows=[]
for r in manifest.to_dict('records'):
 for field,expected in [('image',r['image_sha256']),('mask',r['gt_sha256'])]:
  actual=sha(r[field]);assert actual==expected
  hashrows.append(dict(path=r[field],sha256=actual,match=True,kind=field))
for r in oldrows.to_dict('records'):
 actual=sha(r['prediction_path']);assert actual==r['prediction_sha256']
 hashrows.append(dict(path=r['prediction_path'],sha256=actual,match=True,kind='prediction'))
pd.DataFrame(hashrows).to_csv(OUT/'input_identity_checks.csv',index=False)

# Hard-linked copies never modified; provide filenames accepted by existing evaluator.
staging=OUT/'replay_inputs'
for model in MODELS:
 (staging/model).mkdir(parents=True,exist_ok=True)
 for r in oldrows[oldrows.model==model].to_dict('records'):
  dst=staging/model/Path(r['gt_path']).name
  if not dst.exists():os.link(r['prediction_path'],dst)
cmd=[sys.executable,str(ROOT/'tools/review/review_validation.py'),'--manifest',str(RUN/'image_manifest.csv'),'--out',str(OUT/'recomputed'),'--gt-encoding','six-class']
for model in MODELS:cmd+=['--pred',f'{model}={staging/model}']
subprocess.run(cmd,check=True)
write('execution_commands.txt',' '.join(cmd)+'\n')
NEW=OUT/'recomputed'
fresh=pd.read_csv(NEW/'common_validation_metrics.csv')
before=pd.read_csv(RUN/'common_validation_metrics.csv')
assert fresh.valid_pixels.tolist()==[43430852]*4
for col in ['macro_iou','binary_vegetation_iou','coverage_mae_pp']:
 np.testing.assert_allclose(fresh[col],before[col],rtol=0,atol=1e-12)
prov=json.loads((NEW/'run_provenance.json').read_text())
prov.update(execution_kind='ROUND2_RESCORING_OF_PREVIOUSLY_INFERRED_ID_MASKS; NOT NEW INFERENCE',
 selected_checkpoint_config=config,previous_inference_provenance=prior,
 gsd_evidence_status='20 cm/px documentary controlled assumption; original GeoTIFF transform unavailable',
 input_identity_checks='1200 checks: 400 image/GT files and 800 predictions',
 windows_latest_status='blocked; Windows filesystem not mounted')
write('recomputed/run_provenance.json',json.dumps(prov,ensure_ascii=False,indent=2))
for name in ['common_validation_metrics.csv','per_class_metrics.csv','gt_carbon_summary.csv','per_image_metrics.csv','gt_carbon_per_image.csv','gt_carbon_comparison.csv','confusion_matrices.json']:
 shutil.copy2(NEW/name,OUT/name)
subprocess.run([sys.executable,str(ROOT/'tools/review/plot_validation.py'),str(NEW),'--label','第二輪重計分｜既有預測；共同驗證 195 有效影像；非新推論'],check=True)
for n in ['class_iou_heatmap.png','confusion_matrix.png','miou_comparison.png','vegetation_mae_comparison.png','gt_vs_models_scatter.png','area_error_boxplot.png']:
 shutil.copy2(NEW/n,OUT/n)
for src,dst in [('01_model_mapping/six_class_examples.png','six_class_examples.png'),('01_model_mapping/class_color_mapping.png','class_color_mapping.png'),('09_system_architecture/system_architecture.svg','system_architecture.svg'),('09_system_architecture/system_architecture.png','system_architecture.png')]:
 shutil.copy2(OLD/src,OUT/dst)
cpu=pd.read_csv(OLD/'07_benchmark/cpu_measured/inference_benchmark.csv')
cpu['evidence_round']='prior actual CPU measurement; not remeasured round2'
cpu['gpu_benchmark_status']='blocked: no exposed NVIDIA GPU'
cpu.to_csv(OUT/'inference_benchmark.csv',index=False)
shutil.copy2(OLD/'07_benchmark/cpu_measured/environment.json',OUT/'prior_cpu_benchmark_environment.json')

# GT-only representative: most supported classes then lexical image filename.
imgs=pd.read_csv(NEW/'per_image_metrics.csv')
candidates=imgs[(imgs.model=='unet')&(imgs.valid_pixels>0)].copy()
candidates['classes']=[len(set(np.asarray(Image.open(p)).ravel())-{255}) for p in candidates.gt_path]
chosen=candidates.sort_values(['classes','image'],ascending=[False,True]).iloc[0]
rows=imgs[imgs.image==chosen.image].set_index('model')
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams['axes.unicode_minus']=False
palette=np.array([[154,103,64],[100,116,139],[132,204,22],[22,163,74],[21,128,61],[234,179,8]],dtype=np.uint8)
gt=np.asarray(Image.open(chosen.gt_path));valid=gt!=255
def color(p):
 a=np.asarray(Image.open(p));out=np.full((*a.shape,3),215,dtype=np.uint8);mask=valid&(a<6);out[mask]=palette[a[mask]];return out
gt_area=float(chosen.gt_area_m2);gt_cov=100*chosen.gt_veg_px/chosen.valid_pixels
fig,axes=plt.subplots(2,3,figsize=(18,13))
axes.flat[0].imshow(Image.open(chosen.image));axes.flat[0].set_title('原始航空影像\n'+Path(chosen.image).name,fontsize=12)
axes.flat[1].imshow(color(chosen.gt_path));axes.flat[1].set_title('Ground Truth｜共同有效範圍',fontsize=14)
axes.flat[1].set_xlabel(f'覆蓋率 {gt_cov:.2f}%｜面積 {gt_area:.2f} m²\n假設年度情境值 {gt_area*.4:.2f} kg CO2e/年\n面積/情境絕對誤差 0；相對偏差 0%',fontsize=11)
for ax,model,label in zip(list(axes.flat)[2:],MODELS,LABELS):
 r=rows.loc[model];ax.imshow(color(r.prediction_path));ax.set_title(label,fontsize=14)
 ax.set_xlabel(f'覆蓋率 {100*r.pred_veg_px/r.valid_pixels:.2f}%｜面積 {r.pred_area_m2:.2f} m²\n假設情境值 {r.pred_scenario_kg_co2e_year:.2f} kg CO2e/年\n面積絕對誤差 {r.abs_area_error_m2:.2f} m²｜情境絕對誤差 {r.abs_scenario_error_kg_co2e_year:.2f} kg/年\n面積/情境相對偏差 {100*r.relative_area_bias:+.2f}%',fontsize=11)
for ax in axes.flat:
 ax.set_xticks([]);ax.set_yticks([])
fig.suptitle('原圖、GT 與四模型：植被投影面積及受控情境比較',fontsize=20,y=.99)
fig.text(.5,.012,'GT 類別數最多、檔名排序選例，未依模型表現挑選。灰色區域不參與比較。\nGSD=0.20 m/px 為來源聲明前提；r=0.400 為假設係數；GT 情境值不是實測碳匯量。全資料集統計另附。',ha='center',fontsize=11)
fig.tight_layout(rect=[0,.055,1,.97]);fig.subplots_adjust(hspace=.45);fig.savefig(OUT/'representative_gt_comparison.png',dpi=220,facecolor='white');plt.close(fig)
rows.reset_index().to_csv(OUT/'representative_case_metrics.csv',index=False)
write('representative_case.json',json.dumps(dict(image=chosen.image,gt=chosen.gt_path,gt_classes=int(chosen.classes),selection='GT class count descending, image filename ascending; no performance selection'),ensure_ascii=False,indent=2))
raw=EVID/'representative_raw';raw.mkdir(exist_ok=True)
shutil.copy2(chosen.image,raw/'original.png');shutil.copy2(chosen.gt_path,raw/'gt_ids.png')
for model in MODELS:shutil.copy2(rows.loc[model].prediction_path,raw/f'{model}_ids.png')

# Search all accessible research archives, without extracting/modifying them.
archive_rows=[]
workspace=ROOT.parents[1]
for top in [workspace/'work/review_inputs',workspace/'work/continuation_inputs']:
 for p in top.rglob('*.zip'):
  with zipfile.ZipFile(p) as z:
   ns=z.namelist();matches=[n for n in ns if any(k in n.lower() for k in ['1275','independent','test','manifest','split'])]
   archive_rows.append(dict(path=str(p),members=len(ns),possible_test_or_manifest_entries=matches[:120],status='archive metadata searched; names alone do not establish independent test'))
write('archive_test_search.json',json.dumps(archive_rows,ensure_ascii=False,indent=2))
env=dict(platform=platform.platform(),python=sys.version,cpu_count=os.cpu_count(),nvidia_smi=shutil.which('nvidia-smi'),windows_mount_detected=Path('/mnt/c/Users').exists(),browser_binary_exists=Path('/usr/lib/chromium/chromium').is_file(),torch_installed=__import__('importlib.util').util.find_spec('torch') is not None)
write('round2_environment.json',json.dumps(env,indent=2))
subprocess.run(['git','status','--short'],cwd=ROOT,stdout=(OUT/'git_status.txt').open('w'),check=True)
for dir in ['website_screenshots','independent_test']:(OUT/dir).mkdir(exist_ok=True)
write('website_screenshots/STATUS.md','# blocked\n本輪 Playwright Chromium 安裝實際失敗：cdn.playwright.dev HTTP 403。無可用 Chromium binary；未取得你的 Windows 瀏覽器連線。沒有真瀏覽器驗收與截圖；不可將離線圖表或 API 測試當網站畫面。\n')
write('independent_test/STATUS.md','# blocked\n目前可存取的封存檔未找到完整 1,275 組原圖與 GT 及可核對的獨立 split。Windows 磁碟未掛載。200 張共同驗證不能改稱獨立測試；E4 的 50 張 Test 也不能冒充 E26 的 1,275 張。歷史 94.21%、−0.47%、22.95%、+120.70% 本輪未重驗，不填入新結果。\n')
print(json.dumps(dict(checkpoint_files_verified=len(checks),input_files_verified=len(hashrows),valid_images=195,valid_pixels=43430852,representative=Path(chosen.image).name,output=str(OUT)),ensure_ascii=False))
