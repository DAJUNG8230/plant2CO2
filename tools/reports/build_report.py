
# Resolve shared imports from the project root after directory classification.
import sys as _sys
import os as _os
from pathlib import Path as _Path
_project_root = next(p for p in _Path(__file__).resolve().parents if (p / "project_paths.py").is_file())
_sys.path.insert(0, str(_project_root))
from project_paths import PROJECT_ROOT, checkpoint_path, configure_imports
configure_imports()
if __name__ == "__main__":
    _os.chdir(PROJECT_ROOT)
from pathlib import Path
import csv,json
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor, Color
from reportlab.lib.pagesizes import A4,A3,landscape
from PIL import Image

ROOT=Path.cwd()
(ROOT/'runs/reports/previews').mkdir(parents=True, exist_ok=True)
DATA=ROOT/'runs/evaluation/common_20_cases/results_rerun'
OUT=ROOT/'docs/reports/pdf/plantco2_evaluation_20_cases.pdf'
pdfmetrics.registerFont(TTFont('Chinese','C:/Windows/Fonts/msjh.ttc',subfontIndex=0))
rows=list(csv.DictReader((DATA/'model_summary.csv').open(encoding='utf-8-sig')))
config=json.loads((DATA/'evaluation_config.json').read_text())
cases=list(csv.DictReader((DATA/'selected_cases.csv').open(encoding='utf-8-sig')))
names={'unet':'U-Net','deeplab':'DeepLabV3+','pspnet':'PSPNet','segformer':'SegFormer'}
colors=['#4B7799','#38785C','#CB9140','#8B6398']
ink=HexColor('#20332D'); muted=HexColor('#61736C')
c=canvas.Canvas(str(OUT),pagesize=A4)
c.setTitle('plant2CO2 四模型共同評估與 20 組錯誤對照')
c.setAuthor('plant2CO2')
page=0

def text(x,y,s,size=11,color=None):
 c.setFont('Chinese',size);c.setFillColor(color or ink);c.drawString(x,y,s)
def start(title,subtitle,size=A4):
 global page,W,H
 page+=1;W,H=size;c.setPageSize(size)
 c.setFillColor(HexColor('#FAFAF6'));c.rect(0,0,W,H,fill=1,stroke=0)
 text(32,H-35,'plant2CO2  /  MODEL EVALUATION',10,muted)
 text(32,H-67,title,22)
 text(32,H-89,subtitle,10,muted)
 c.setStrokeColor(HexColor('#D8E0D9'));c.line(32,31,W-32,31)
 text(32,18,'FLAIR 共同驗證集 | 2026-11-13',8,muted)
 text(W-70,18,str(page),9,muted)
def end():c.showPage()

start('四模型共同評估報告','200 張共同影像 · 195 張有效標註 · 20 組錯誤對照')
y=H-135
for line in ['本報告使用提供的評估程式，重算壓縮檔內四模型的既有預測遮罩。',
             '有效標註共 43,430,852 像素，忽略 GT = 255 的區域。',
             'GSD 採資料包設定的 20 cm/px，每像素面積為 0.04 m²。',
             '重算指標、抽樣案例與原資料包結果一致。']:
 text(32,y,line,11);y-=24
y-=18;text(32,y,'本次評估的主要結果',15);y-=33
for line in ['PSPNet 的六類宏平均 IoU 最高，為 62.42%。',
             'DeepLabV3+ 的像素準確率最高，為 86.90%。',
             'DeepLabV3+ 的植被二分類 IoU 最高，為 94.71%。',
             'DeepLabV3+ 的平均絕對面積誤差最低，為 197.24 m²。']:
 text(32,y,line,11);y-=25
y-=18;text(32,y,'圖表與案例的閱讀方式',15);y-=33
for line in ['模型指標以長條圖比較，各模型採相同顏色並標示數值。',
             '分類指標越高越好，面積與覆蓋率誤差越低越好。',
             '案例依 GT 類別輪替抽樣，固定種子 2026，共 20 張不重複影像。',
             '每組圖含原圖、GT、四模型預測、全類別錯誤及灌木 TP／FP／FN。',
             '全類別圖的紅色代表誤判；灌木圖綠色為 TP、橘色為 FP、藍色為 FN。',
             '灰色標示忽略區域。個別案例 IoU 顯示 nan 時表示分母為零。']:
 text(32,y,line,10.5);y-=24
y-=18;text(32,y,'結果適用範圍',15);y-=31
for line in ['本次執行重新評分與製圖，沿用包內已完成推論的遮罩。',
             '資料包記載的權重版本為 U-Net Comparison、DeepLabV3+ v4、',
             'PSPNet Epoch 46、SegFormer v3。結果對應這些既有預測。',
             '上述數值適用於本次 FLAIR 共同驗證集；Google 目標影像精度仍待實測。',
             '來源為使用者提供的 plantco2_common_evaluation_20_cases.zip。']:
 text(32,y,line,10);y-=21
end()

def chart(x,y,w,h,key,title,limit,unit='%',percent=True):
 text(x,y+h-17,title,13)
 vals=[float(r[key])*(100 if percent else 1) for r in rows]
 left=x+95; right=x+w-64; span=right-left
 for tick in range(5):
  tx=left+span*tick/4;c.setStrokeColor(HexColor('#DFE5DF'));c.line(tx,y+35,tx,y+h-38)
  text(tx-7,y+19,f'{limit*tick/4:g}',8,muted)
 for i,(row,val) in enumerate(zip(rows,vals)):
  by=y+h-65-i*35
  text(x,by+4,names[row['model']],10)
  c.setFillColor(HexColor(colors[i]));c.roundRect(left,by,span*val/limit,18,3,fill=1,stroke=0)
  text(left+span*val/limit+6,by+4,f'{val:.2f}{unit}',9)

size=landscape(A4)
start('分類表現比較','宏平均對 GT 有標註的類別計算；以下指標皆越高越好。',size)
for x,y,key,title in [(32,285,'macro_IoU','六類宏平均 IoU'),(438,285,'macro_Dice','六類宏平均 Dice'),(32,67,'macro_Precision','六類宏平均 Precision'),(438,67,'macro_Recall','六類宏平均 Recall')]:
 chart(x,y,370,205,key,title,100)
end()
start('像素、植被與面積估算','植被二分類整合第 2–5 類；面積與覆蓋率誤差僅統計有效 GT 區域。',size)
for x,y,key,title,limit,unit,pct in [(32,285,'pixel_accuracy','像素準確率 ↑',100,'%',True),(438,285,'binary_vegetation_IoU','植被二分類 IoU ↑',100,'%',True),(32,67,'coverage_MAE_pp','植被覆蓋率 MAE ↓',8,' pp',False),(438,67,'mean_abs_area_error_m2','植被面積 MAE ↓',600,' m²',False)]:
 chart(x,y,370,205,key,title,limit,unit,pct)
end()

for number in range(1,21):
 info=next(r for r in cases if int(r['case'])==number)
 start(f'錯誤對照 {number:02d} / 20',info['image'],A3)
 path=DATA/'error_comparisons_20'/f'case_{number:02d}.png'
 with Image.open(path) as im: iw,ih=im.size
 scale=min((W-64)/iw,(H-143)/ih)
 dw,dh=iw*scale,ih*scale
 c.drawImage(str(path),(W-dw)/2,48+(H-143-dh)/2,width=dw,height=dh)
 end()
c.save()
print(OUT)
import pypdfium2 as pdfium
from pypdf import PdfReader
reader=PdfReader(OUT);assert len(reader.pages)==23
for p in reader.pages: assert p.extract_text().strip()
doc=pdfium.PdfDocument(str(OUT))
for i in [0,1,2,3,22]:
 doc[i].render(scale=1).to_pil().save(ROOT/f'runs/reports/previews/page_{i+1:02d}.png')
print('Verified 23 pages; rendered 5 review pages.')
