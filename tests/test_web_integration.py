from pathlib import Path
import sys,unittest,tempfile,json
from unittest.mock import patch
from io import BytesIO
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'web'))
import app,inference,literature_service,training_comparison

class CurrentWebsiteTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.mask=np.tile(np.arange(6,dtype=np.uint8),(4,1))
  self.patches=[patch.multiple(app,UPLOAD_DIR=self.root,OUTPUT_DIR=self.root),patch.object(inference,'predict_with_model',return_value=self.mask),patch.dict(inference._MODEL_META,{m:{'id2label':dict(enumerate(inference.CLASS_NAMES))} for m in app.ALLOWED_MODELS},clear=True),patch.object(app,'get_version',return_value={'label':'fixture'}),patch.object(app,'get_runtime_status',return_value={'models':{m:{'checkpoint_path':'fixture.pth'} for m in app.ALLOWED_MODELS}}),patch.object(training_comparison,'OUTPUT',self.root)]
  for p in self.patches:p.start()
  self.client=app.app.test_client();literature_service.contexts.clear()
 def tearDown(self):
  for p in reversed(self.patches):p.stop()
  self.tmp.cleanup()
 def form(self,**kw):
  b=BytesIO();Image.fromarray(np.zeros((4,6,3),dtype=np.uint8)).save(b,format='PNG');b.seek(0);d={'image':(b,'fixture.png'),'gsd':'20','model':'unet'};d.update(kw);return d
 def test_formula_source_page_updated_and_original_features_remain(self):
  r=self.client.get('/');self.assertEqual(r.status_code,200);s=r.text
  for text in ['Cᵢ = Bᵢ × rᵢ','0.216–1.401','0.733','0.752','0.158','literatureSources','regionLayer','fourModelGrid','LoveDA','79.40%','training-comparison','Literature Carbon V2 / organized UI']:self.assertIn(text,s)
  for text in ['id="coeff"','id="coeffPreset"','植被面積 × 年度碳匯係數','0.235','160 kg']:self.assertNotIn(text,s)
 def test_history_page_preserves_timeline_and_has_literature(self):
  r=self.client.get('/training-comparison');self.assertEqual(r.status_code,200)
  for text in ['stageTimeline','nativeLegend','literatureRows','literatureSources']:self.assertIn(text,r.text)
  self.assertNotIn('stageCoeff',r.text)
 def test_single_and_four_models_share_calculation(self):
  rows=[]
  for model in sorted(app.ALLOWED_MODELS):
   r=self.client.post('/api/analyze',data=self.form(model=model));self.assertEqual(r.status_code,200,r.text)
   self.assertNotIn('carbon_sink_kg_co2e_per_year',r.json);rows.append(r.json['literature_analysis'])
  self.assertTrue(all(a==rows[0] for a in rows))
 def test_old_coefficient_rejected(self):self.assertEqual(self.client.post('/api/analyze',data=self.form(carbon_coefficient='.4')).status_code,400)
 def test_class_id_roi_and_new_image_conditions(self):
  d=self.client.post('/api/analyze',data=self.form()).json
  r=self.client.post('/api/literature/recalculate',json={'analysis_id':d['analysis_id'],'gsd':20,'roi':[2,1,3,2]})
  self.assertEqual(r.status_code,200);self.assertEqual([x['pixels'] for x in r.json['literature_analysis']['classes']],[0,0,2,2,2,0])
  self.assertEqual(self.client.post('/api/literature/recalculate',json={'analysis_id':d['analysis_id'],'gsd':20,'roi':[-1,0,2,2]}).status_code,400)
 def test_training_upload_rejects_old_method_and_clears_conditions(self):
  self.assertEqual(self.client.post('/api/training-comparison/upload',data=self.form(coefficient='.4')).status_code,400)
  r=self.client.post('/api/training-comparison/upload',data=self.form());self.assertEqual(r.status_code,200)
  settings=json.loads((self.root/f"{r.json['job']}_comparison.json").read_text());self.assertEqual(settings['carbon_method'],'literature_by_class_v2');self.assertEqual(settings['site_conditions'],{})
 def test_rgb_mask_never_used_in_region(self):
  s=(ROOT/'web/static/region.js').read_text();self.assertIn('data.class_id_mask_url',s);self.assertNotIn('colors.has',s);self.assertNotIn('area * coefficient',s)

if __name__=='__main__':unittest.main()
