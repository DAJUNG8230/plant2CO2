"""Paired conditional bootstrap of the completed, fixed common validation run.

Resampling is performed on images and on department/year proxies read from
filenames. Neither procedure proves population independence or model causality.
"""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image


def conditional_metrics(cm, abs_sum, count, weights):
    """cm is [unit,model,GT,pred]; preserve pairing across model weights."""
    total=np.einsum('bu,umij->bmij',weights,cm)
    tp=np.diagonal(total[:,:,:,:6],axis1=2,axis2=3)
    gt=total.sum(3);pred=total.sum(2)[:,:,:6]
    union=gt+pred-tp
    values=np.divide(tp,union,out=np.full(tp.shape,np.nan),where=union!=0)
    # Original protocol: GT-supported classes; no change to fit old scores.
    supported=gt>0
    miou=np.divide(np.where(supported,np.nan_to_num(values),0).sum(2),supported.sum(2),
                   out=np.full(gt.shape[:2],np.nan),where=supported.sum(2)!=0)
    mae=(weights@abs_sum)/(weights@count)[:,None]
    return miou,mae


def summarize(samples):
    finite=np.isfinite(samples)
    values=samples[finite]
    return dict(percentile_low=float(np.percentile(values,2.5)),percentile_high=float(np.percentile(values,97.5)),
                finite_replicates=int(finite.sum()),nonfinite_replicates=int((~finite).sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--replicates',type=int,default=5000)
    parser.add_argument('--seed',type=int,default=20261209)
    args=parser.parse_args()
    if args.replicates<100:parser.error('Use at least 100 bootstrap replicates')
    args.out.mkdir(parents=True,exist_ok=False)
    frame=pd.read_csv(args.run/'per_image_metrics.csv')
    frame=frame[frame.valid_pixels>0]
    models=frame.model.drop_duplicates().tolist()
    first=frame[frame.model==models[0]].sort_values('image')
    images=first.image.tolist()
    if len(images)!=len(set(images)):raise ValueError('Duplicate image IDs')
    cubes=np.zeros((len(images),len(models),6,7),dtype=np.int64)
    errors=np.zeros((len(images),len(models)))
    index=frame.set_index(['image','model'],verify_integrity=True)
    group_names=[]
    for i,image in enumerate(images):
        match=re.match(r'(D\d+_\d{4})_',Path(image).name)
        if not match:raise ValueError('Filename cannot establish department/year proxy')
        group_names.append(match.group(1))
        for m,model in enumerate(models):
            row=index.loc[(image,model)]
            gt=np.asarray(Image.open(row.gt_path));pred=np.asarray(Image.open(row.prediction_path))
            valid=gt!=255
            if gt.shape!=pred.shape or not np.isin(pred,range(7)).all():raise ValueError('Invalid prediction')
            cubes[i,m]=np.bincount(gt[valid].astype(np.int64)*7+pred[valid],minlength=42).reshape(6,7)
            errors[i,m]=abs(row.coverage_error_pp)
            if int(cubes[i,m].sum())!=int(row.valid_pixels):raise ValueError('Valid pixels changed')
    original=json.loads((args.run/'confusion_matrices.json').read_text())
    for m,model in enumerate(models):
        np.testing.assert_array_equal(cubes[:,m].sum(0),np.asarray(original[model]))
    group_levels=sorted(set(group_names))
    group_counts=[]
    for group in group_levels:
        group_counts.append(dict(group_proxy=group,images=group_names.count(group),definition='filename department D-code + acquisition year; not proof of spatial independence'))
    pd.DataFrame(group_counts).to_csv(args.out/'source_groups.csv',index=False,encoding='utf-8-sig')
    weights=np.ones((1,len(images)),dtype=np.int64)
    point_miou,point_mae=conditional_metrics(cubes,errors,np.ones(len(images)),weights)
    results=[];paired=[]
    for scheme in ['paired_image','paired_department_year_proxy']:
        if scheme=='paired_image':
            cm,err,count=cubes,errors,np.ones(len(images))
        else:
            cm=np.stack([cubes[np.array(group_names)==group].sum(0) for group in group_levels])
            err=np.stack([errors[np.array(group_names)==group].sum(0) for group in group_levels])
            count=np.array([group_names.count(group) for group in group_levels])
        rng=np.random.default_rng(args.seed)
        samples=rng.multinomial(len(cm),np.full(len(cm),1/len(cm)),size=args.replicates)
        miou,mae=conditional_metrics(cm,err,count,samples)
        for m,model in enumerate(models):
            for metric,distribution,point in [('miou_pp',miou*100,point_miou*100),('coverage_mae_pp',mae,point_mae)]:
                results.append(dict(scheme=scheme,model=model,metric=metric,point=float(point[0,m]),
                                    **summarize(distribution[:,m]),replicates=args.replicates,seed=args.seed))
        for a,b in itertools.combinations(range(len(models)),2):
            for metric,distribution,point in [('miou_difference_pp',miou*100,point_miou*100),('coverage_mae_difference_pp',mae,point_mae)]:
                delta=distribution[:,a]-distribution[:,b]
                interval=summarize(delta)
                paired.append(dict(scheme=scheme,model_a=models[a],model_b=models[b],metric=metric,
                    point_a_minus_b=float(point[0,a]-point[0,b]),**interval,
                    interval_includes_zero=interval['percentile_low']<=0<=interval['percentile_high'],
                    bootstrap_fraction_delta_below_zero=float(np.mean(delta<0)),
                    interpretation='conditional percentile interval; fraction is not a p-value'))
    result=pd.DataFrame(results);pairs=pd.DataFrame(paired)
    result.to_csv(args.out/'bootstrap_metrics.csv',index=False,encoding='utf-8-sig')
    pairs.to_csv(args.out/'paired_model_differences.csv',index=False,encoding='utf-8-sig')
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,metric,title in zip(axes,['miou_pp','coverage_mae_pp'],['六類mIoU (%)','覆蓋率MAE（百分點）']):
        for offset,(scheme,label,color) in zip([-.12,.12],[('paired_image','逐圖重抽樣','#15803D'),('paired_department_year_proxy','來源群組重抽樣','#B7791F')]):
            part=result[(result.scheme==scheme)&(result.metric==metric)].set_index('model').loc[models]
            points=part.point.to_numpy();bounds=[points-part.percentile_low.to_numpy(),part.percentile_high.to_numpy()-points]
            ax.errorbar(np.arange(len(models))+offset,points,yerr=bounds,fmt='o',capsize=4,color=color,label=label)
        ax.set_xticks(range(len(models)),models,rotation=20);ax.set_title(title);ax.grid(axis='y',alpha=.15)
    axes[0].legend(fontsize=9)
    fig.suptitle('固定共同驗證集的95%條件式bootstrap區間（非新獨立測試）',fontsize=13)
    fig.tight_layout();fig.savefig(args.out/'model_metric_uncertainty.png',dpi=300,facecolor='white');plt.close(fig)
    target=pairs[(pairs.model_a=='unet')&(pairs.model_b=='segformer')&(pairs.metric=='coverage_mae_difference_pp')]
    text=['# 四模型成對不確定性補驗','',f'實際重用上一輪195張有效影像與四組原尺寸預測，seed={args.seed}，各{args.replicates:,}次重抽樣；未重訓或重新抽選驗證影像。',
          f'共{len(group_levels)}個D編號/年份來源群組，群組大小見source_groups.csv。',
          '', '## U-Net與SegFormer覆蓋率MAE差（U-Net減SegFormer）','']
    for row in target.itertuples():
        text.append(f'- {row.scheme}：點估差{row.point_a_minus_b:.6f}pp；95%區間[{row.percentile_low:.6f}, {row.percentile_high:.6f}]pp；包含0：{row.interval_includes_zero}。')
    text+=['','## 解讀限制','',
           '逐圖抽樣把影像視為抽樣單位；來源群組抽樣則把同D編號與年份一起抽取，用來檢查對來源相關性的敏感程度。兩者保留模型配對，並重新累積混淆矩陣後計mIoU，沒有把逐圖mIoU直接平均。',
           'D編號/年份只由檔名讀取，是來源群組代理，不等於已證明的獨立地塊；剩餘空間重疊或近似重複仍可能存在。群組數少，區間不等於母體表現保證。',
           'bootstrap fraction不是假設檢定p值；未做多重比較校正，不能因某一區間未含0就宣稱架構普遍優越。若某重抽樣缺GT類，按原GT-supported規則計算，並在輸出保留重抽樣方法。',
           '本批資料曾用於PSPNet選模，其餘模型訓練重疊仍未完全排除；這是既有共同驗證結果的條件式穩健性分析，不是獨立Test證據。']
    (args.out/'UNCERTAINTY_REPORT.md').write_text('\n'.join(text)+'\n')
    (args.out/'provenance.json').write_text(json.dumps(dict(run=str(args.run.resolve()),seed=args.seed,replicates=args.replicates,
        valid_images=len(images),source_proxy_groups=len(group_levels),valid_pixels=int(cubes[:,0].sum()),
        aggregate_confusion_matches_original=True,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        preexisting_prediction_sha256=hashlib.sha256((args.run/'per_image_metrics.csv').read_bytes()).hexdigest()),indent=2))
    print(target.to_string(index=False))


if __name__=='__main__':main()
