"""HTTP contracts with explicit synthetic ID-mask fixtures, NOT model validation."""
from io import BytesIO
from pathlib import Path
import sys,tempfile,unittest,json
from unittest.mock import patch
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import app as website
import inference

class LiteratureAPITests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.mask=np.tile(np.array([0,1,2,3,4,5],dtype=np.uint8),(4,1))
  self.paths=patch.multiple(website,UPLOAD_DIR=self.root,OUTPUT_DIR=self.root);self.paths.start()
  self.predict=patch.object(inference,'predict_with_model',side_effect=lambda rgb,name:self.mask.copy());self.predict.start()
  self.meta=patch.dict(inference._MODEL_META,{m:{'id2label':dict(enumerate(inference.CLASS_NAMES)),'label_mapping_verified':True} for m in website.ALLOWED_MODELS},clear=True);self.meta.start()
  self.client=website.app.test_client();website._ANALYSES.clear()
 def tearDown(self):self.meta.stop();self.predict.stop();self.paths.stop();self.tmp.cleanup()
 def form(self,**kw):
  b=BytesIO();Image.fromarray(np.zeros((*self.mask.shape,3),dtype=np.uint8)).save(b,format='PNG');b.seek(0)
  d=dict(image=(b,'fixture.png'),model='unet',gsd='20');d.update(kw);return d
 def upload(self,**kw):return self.client.post('/api/analyze',data=self.form(**kw))
 def test_home_keeps_original_slider_and_green_theme(self):
  s=self.client.get('/').text
  for x in ['compareRange','compareTop','originalImg','resultImg','--g:#178f59','Literature Carbon V2']:self.assertIn(x,s)
  for x in ['coeffPreset','id="coeff"','0.235','0.350','0.400']:self.assertNotIn(x,s)
 def test_original_mask_overlay_routes_and_raw_ids(self):
  d=self.upload().json;self.assertTrue(d['success'])
  for key in ['mask_url','overlay_url']:
   response=self.client.get(d[key]);self.assertEqual(response.status_code,200);response.close()
  np.testing.assert_array_equal(np.array(Image.open(self.root/d['class_id_mask_filename'])),self.mask)
 def test_no_old_co2e_total(self):
  d=self.upload().json;self.assertNotIn('carbon_sink_kg_co2e',d);self.assertIsNone(d['literature_analysis']['annual_total_kg_co2'])
 def test_original_flair_requires_explicit_confirmation_and_shape(self):
  self.assertEqual(self.upload(scale_source='original_flair_confirmed').status_code,400)
  self.mask=np.full((512,512),4,dtype=np.uint8)
  r=self.upload(scale_source='original_flair_confirmed',gsd='');self.assertEqual(r.status_code,200);self.assertEqual(r.json['gsd_cm_per_pixel'],20)
 def test_no_default_scale_for_unknown_image(self):
  d=self.upload(gsd='').json;self.assertIsNone(d['literature_analysis']['pixel_area_m2'])
 def test_arbitrary_old_coefficient_rejected(self):self.assertEqual(self.upload(carbon_coefficient='.4').status_code,400)
 def test_old_scenario_rejected(self):self.assertEqual(self.upload(scenario_id='grass_cover').status_code,400)
 def test_nan_scale_rejected(self):self.assertEqual(self.upload(gsd='nan').status_code,400)
 def test_recalculation_uses_saved_id_mask(self):
  d=self.upload().json;r=self.client.post('/api/literature/recalculate',json={'analysis_id':d['analysis_id'],'gsd':10,'site_conditions':{}})
  self.assertEqual(r.status_code,200);self.assertAlmostEqual(r.json['literature_analysis']['classes'][4]['projection_area_m2'],.04)
 def test_single_and_four_model_calculation_identical_on_identical_masks(self):
  results=[self.upload(model=m).json['literature_analysis'] for m in sorted(website.ALLOWED_MODELS)]
  self.assertTrue(all(x==results[0] for x in results))
 def test_selection_counts_only_original_coordinate_roi(self):
  d=self.upload().json;r=self.client.post('/api/literature/recalculate',json={'analysis_id':d['analysis_id'],'gsd':20,'roi':[2,1,3,2],'site_conditions':{}})
  self.assertEqual(r.status_code,200);a=r.json['literature_analysis'];self.assertEqual(a['valid_pixels'],6);self.assertEqual([x['pixels'] for x in a['classes']],[0,0,2,2,2,0])
 def test_invalid_selection_rejected(self):
  d=self.upload().json
  for roi in [[0,0,0,2],[-1,0,1,1],[0,0,10,10],[0,0,1.5,1]]:
   self.assertEqual(self.client.post('/api/literature/recalculate',json={'analysis_id':d['analysis_id'],'gsd':20,'roi':roi}).status_code,400)
 def test_unknown_analysis_not_reused(self):self.assertEqual(self.client.post('/api/literature/recalculate',json={'analysis_id':'unknown','gsd':20}).status_code,404)
 def test_conditions_do_not_leak_between_uploads(self):
  c={'tree_conditions_confirmed':True,'tree_projection_basis_confirmed':True}
  a=self.upload(site_conditions=json.dumps(c)).json;b=self.upload().json
  self.assertIsNotNone(a['literature_analysis']['classes'][4]['annual_reference_kg_co2']);self.assertIsNone(b['literature_analysis']['classes'][4]['annual_reference_kg_co2'])
 def test_invalid_json_conditions(self):self.assertEqual(self.upload(site_conditions='[]').status_code,400)
 def test_unknown_label_blocks_carbon_not_upload(self):
  inference._MODEL_META['unet']['label_mapping_verified']=False
  d=self.upload().json;self.assertTrue(d['success']);self.assertFalse(d['literature_analysis']['mapping_verified'])
 def test_sources_have_traceable_units_and_shrub_gate(self):
  d=self.client.get('/api/literature/sources').json;self.assertFalse(d['references']['shrub']['allow_calculation']);self.assertIn('tree cover',d['references']['trees']['area_basis'])

if __name__=='__main__':unittest.main()
