"""Regression: pooled coverage bias differs from mean and sum image errors."""
import csv,json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
class CoverageBiasTest(unittest.TestCase):
 def test_unequal_valid_support(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);pred=root/'pred';pred.mkdir();rows=[]
   for i,(shape,vegetation,pred_value) in enumerate([((10,10),50,2),((2,5),10,0)]):
    gt=np.zeros(shape,dtype=np.uint8);gt.flat[:vegetation]=2
    p=root/f'{i}.png';Image.fromarray(gt).save(p)
    Image.fromarray(np.full(shape,pred_value,dtype=np.uint8)).save(pred/p.name)
    rows.append(dict(image=str(p),mask=str(p)))
   manifest=root/'manifest.csv'
   with manifest.open('w',newline='') as f:
    w=csv.DictWriter(f,['image','mask']);w.writeheader();w.writerows(rows)
   subprocess.run([sys.executable,str(ROOT/'tools/review/review_validation.py'),'--manifest',str(manifest),'--out',str(root/'out'),'--gt-encoding','six-class','--pred',f'test={pred}'],check=True,capture_output=True)
   with (root/'out/common_validation_metrics.csv').open(encoding='utf-8-sig') as f:r=next(csv.DictReader(f))
   self.assertAlmostEqual(float(r['coverage_total_bias_pp']),100*40/110)
   self.assertAlmostEqual(float(r['coverage_mean_bias_pp']),-25)
   self.assertAlmostEqual(float(r['coverage_sum_image_errors_pp']),-50)

if __name__=='__main__':unittest.main()
