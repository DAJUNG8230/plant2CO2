"""Plot only actual outputs from review_validation.py; no preset research scores."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--label',required=True,help='Explicitly distinguish reinference vs archived mask replay')
    args=parser.parse_args(); root=args.run
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'figure.figsize':(10,5)})
    summary=pd.read_csv(root/'common_validation_metrics.csv')
    classes=pd.read_csv(root/'per_class_metrics.csv')
    images=pd.read_csv(root/'per_image_metrics.csv');images=images[images.valid_pixels>0]
    carbon=pd.read_csv(root/'gt_carbon_summary.csv')
    names=summary.model.tolist();labels=['裸地','其他非植被','草本','灌木','樹木','栽培植被']
    def save(name,title,xlabel='',ylabel=''):
        plt.suptitle(title+'\n'+args.label,fontsize=12)
        plt.xlabel(xlabel);plt.ylabel(ylabel);plt.tight_layout();plt.savefig(root/name,dpi=300,facecolor='white');plt.close()
    plt.figure();plt.bar(names,summary.macro_iou*100,color='#15803D');save('miou_comparison.png','同一GT有效區域：六類mIoU',ylabel='mIoU (%)')
    plt.figure();plt.bar(names,summary.coverage_mae_pp,color='#15803D');save('vegetation_mae_comparison.png','逐張等權植被覆蓋率MAE',ylabel='MAE（百分點）')
    heat=classes.pivot(index='class_name',columns='model',values='iou').reindex(columns=names)
    heat=classes.pivot(index='class_id',columns='model',values='iou').reindex(columns=names)*100
    plt.figure();plt.imshow(heat,vmin=0,vmax=100,cmap='YlGn');plt.colorbar(label='IoU (%)');plt.xticks(range(len(names)),names);plt.yticks(range(6),labels)
    for y in range(6):
        for x in range(len(names)):plt.text(x,y,f'{heat.iloc[y,x]:.2f}',ha='center',va='center',color='white' if heat.iloc[y,x]>65 else '#173F2B')
    save('class_iou_heatmap.png','六類IoU；GT Ignore=255排除')
    matrices=json.loads((root/'confusion_matrices.json').read_text())
    fig,axs=plt.subplots(2,2,figsize=(13,10))
    for ax,(name,cm) in zip(axs.flat,matrices.items()):
        cm=np.asarray(cm);rates=np.divide(cm,cm.sum(1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(1,keepdims=True)!=0)
        ax.imshow(rates[:,:6],vmin=0,vmax=1,cmap='Greens');ax.set_title(name);ax.set_xticks(range(6),labels,rotation=45,ha='right');ax.set_yticks(range(6),labels);ax.set_xlabel('預測');ax.set_ylabel('GT')
        for i in range(6):
            for j in range(6):ax.text(j,i,f'{rates[i,j]*100:.0f}',ha='center',va='center',fontsize=9,color='white' if rates[i,j]>.55 else 'black')
    save('confusion_matrix.png','混淆矩陣：GT列正規化百分比；原始計數另存JSON')
    plt.figure();gt=images[images.model==names[0]].gt_scenario_kg_co2e_year.sum();totals=[images[images.model==n].pred_scenario_kg_co2e_year.sum() for n in names]
    plt.bar(['GT情境基準',*names],[gt,*totals],color=['#64748B',*['#15803D']*len(names)])
    save('gt_vs_models_bar.png','累計影像有效區投影面積 × 假設r=0.400；未地理去重',ylabel='年度情境估值 (kg CO2e/年；非量測)')
    plt.figure()
    for name in names:
        group=images[images.model==name];plt.scatter(group.gt_scenario_kg_co2e_year,group.pred_scenario_kg_co2e_year,s=10,alpha=.4,label=name)
    maximum=max(images.gt_scenario_kg_co2e_year.max(),images.pred_scenario_kg_co2e_year.max());plt.plot([0,maximum],[0,maximum],'k--',lw=1);plt.legend()
    save('gt_vs_models_scatter.png','逐張GT與模型：相同假設係數情境值',xlabel='GT情境基準 (kg CO2e/年)',ylabel='預測情境值 (kg CO2e/年)')
    for field,filename,title,unit in [('scenario_error_kg_co2e_year','carbon_error_boxplot.png','逐張年度情境估值誤差（非實際碳匯誤差）','kg CO2e/年'),('area_error_m2','area_error_boxplot.png','逐張植被面積誤差','m²')]:
        plt.figure();plt.boxplot([images[images.model==n][field].dropna() for n in names],tick_labels=names,showfliers=True);plt.axhline(0,color='#64748B',ls='--');save(filename,title,ylabel='預測－GT ('+unit+')')
    # Deterministic GT-only selection: most GT-supported classes, then lexical ID.
    candidates=images[images.model==names[0]].copy()
    candidates['gt_class_count']=[len(set(np.asarray(Image.open(p)).ravel())-{255}) for p in candidates.gt_path]
    chosen=candidates.sort_values(['gt_class_count','image'],ascending=[False,True]).iloc[0]
    palette=np.array([[154,103,64],[100,116,139],[132,204,22],[22,163,74],[21,128,61],[234,179,8],[230,40,180]],dtype=np.uint8)
    def color(path):
        mask=np.asarray(Image.open(path));arr=np.full((*mask.shape,3),80,dtype=np.uint8);valid=mask!=255;arr[valid]=palette[mask[valid]];return arr
    fig,axs=plt.subplots(2,3,figsize=(12,9))
    axs.flat[0].imshow(Image.open(chosen.image));axs.flat[0].set_title('原圖')
    axs.flat[1].imshow(color(chosen.gt_path));axs.flat[1].set_title('GT（灰色=Ignore）')
    for ax,name in zip(list(axs.flat)[2:],names):
        row=images[(images.model==name)&(images.image==chosen.image)].iloc[0];ax.imshow(color(row.prediction_path));ax.set_title(name)
    for ax in axs.flat:ax.set_axis_off()
    save('representative_gt_comparison.png','GT類別數最多、檔名排序選例（未依模型表現挑選）')
    (root/'representative_case.json').write_text(json.dumps(dict(image=chosen.image,gt=chosen.gt_path,selection='GT class count descending; filename ascending; not prediction performance'),ensure_ascii=False,indent=2))
    print('Figures:',root)


if __name__=='__main__':main()
