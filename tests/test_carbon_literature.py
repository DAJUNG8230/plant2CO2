import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"web"))
import numpy as np
from carbon_literature import calculate_literature,canonical_mask,references,validate_conditions

LABELS=dict(enumerate(['Bare Soil','Other Non-Veg','Herbaceous','Shrub','Trees','Cultivated']))
class CarbonLiteratureTests(unittest.TestCase):
 def result(self,mask=None,gsd=20,conditions=None):
  return calculate_literature(np.array([[0,1,2],[3,4,5]],dtype=np.uint8) if mask is None else mask,gsd,LABELS,conditions)
 def test_six_class_counts(self):
  self.assertEqual([r['pixels'] for r in self.result()['classes']],[1]*6)
 def test_ignore_is_excluded(self):
  r=self.result(np.array([[2,255],[4,255]],dtype=np.uint8));self.assertEqual(r['valid_pixels'],2);self.assertEqual(r['ignored_pixels'],2);self.assertEqual(r['classes'][2]['coverage_pct'],50)
 def test_flair_pixel_area(self):self.assertAlmostEqual(self.result()['pixel_area_m2'],.04)
 def test_gsd_square(self):self.assertAlmostEqual(self.result(gsd=18)['pixel_area_m2']/self.result()['pixel_area_m2'],.81)
 def test_unknown_scale_does_not_assume_flair(self):self.assertIsNone(self.result(gsd=None)['classes'][4]['projection_area_m2'])
 def test_tree_example(self):
  r=self.result(np.full((100,100),4,dtype=np.uint8),conditions={'tree_conditions_confirmed':True,'tree_projection_basis_confirmed':True})['classes'][4]
  self.assertEqual(r['projection_area_m2'],400);self.assertAlmostEqual(r['annual_reference_kg_co2'][0],400*.205*44/12)
 def test_tree_confirmation_required(self):self.assertIsNone(self.result()['classes'][4]['annual_reference_kg_co2'])
 def test_tree_area_basis_required(self):self.assertIsNone(self.result(conditions={'tree_conditions_confirmed':True})['classes'][4]['annual_reference_kg_co2'])
 def test_grass_range_and_actual_land_area(self):
  r=self.result(np.full((100,100),2,dtype=np.uint8),conditions={'grass_conditions_confirmed':True,'grass_area_m2':100})['classes'][2]
  self.assertEqual(r['projection_area_m2'],400);self.assertEqual(r['calculation_area_m2'],100)
  self.assertAlmostEqual(r['annual_reference_kg_co2'][0],100*.59*.1*44/12);self.assertAlmostEqual(r['annual_reference_kg_co2'][1],100*3.82*.1*44/12)
 def test_grass_does_not_automatically_use_pixels(self):self.assertIsNone(self.result(conditions={'grass_conditions_confirmed':True})['classes'][2]['annual_reference_kg_co2'])
 def test_shrub_candidate_disabled(self):self.assertEqual(self.result()['classes'][3]['status'],'pending_literature');self.assertIsNone(self.result()['classes'][3]['annual_reference_kg_co2'])
 def test_annual_crop_zero_has_scope(self):
  r=self.result(np.full((10,10),5,dtype=np.uint8),conditions={'crop_type':'annual','crop_conditions_confirmed':True,'crop_area_m2':4})['classes'][5]
  self.assertEqual(r['annual_reference_kg_co2'],[0.0]);self.assertIn('淨變化',r['reference']['carbon_pool'])
 def test_unknown_crop_is_not_zero(self):self.assertIsNone(self.result()['classes'][5]['annual_reference_kg_co2'])
 def test_apple_growth_not_total_sink(self):
  r=self.result(np.full((10,10),5,dtype=np.uint8),conditions={'crop_type':'temperate_apple','crop_conditions_confirmed':True,'crop_area_m2':4})
  self.assertAlmostEqual(r['classes'][5]['annual_reference_kg_co2'][0],4*.43*.1*44/12);self.assertIsNone(r['annual_total_kg_co2'])
 def test_crop_confirmation_required(self):self.assertIsNone(self.result(conditions={'crop_type':'annual','crop_area_m2':.04})['classes'][5]['annual_reference_kg_co2'])
 def test_unknown_values_never_become_zero(self):
  for row in self.result()['classes']:self.assertIsNone(row['annual_reference_kg_co2'])
 def test_invalid_scale(self):
  for x in [0,-1,True,'nan','inf','text',1e20]:
   with self.subTest(x=x),self.assertRaises(ValueError):self.result(gsd=x)
 def test_rgb_mask_rejected(self):
  with self.assertRaises(ValueError):self.result(np.zeros((2,2,3),dtype=np.uint8))
 def test_unmapped_historical_label_rejected(self):
  with self.assertRaises(ValueError):calculate_literature(np.array([[0]],dtype=np.uint8),20,{0:'LABEL_0'})
 def test_historical_permuted_labels(self):
  r=calculate_literature(np.array([[0,1,255]],dtype=np.uint8),20,{0:'Trees',1:'Bare Soil'})
  self.assertEqual(r['classes'][4]['pixels'],1);self.assertEqual(r['classes'][0]['pixels'],1)
 def test_historical_merged_labels(self):
  r=calculate_literature(np.array([[0,1]],dtype=np.uint8),20,{0:'Trees',1:'Tree'})
  self.assertEqual(r['classes'][4]['pixels'],2)
 def test_invalid_site_conditions(self):
  for c in [{'tree_conditions_confirmed':'true'},{'crop_type':'anything'},{'coefficient':1},{'grass_area_m2':-1}]:
   with self.subTest(c=c),self.assertRaises(ValueError):validate_conditions(c)
 def test_land_area_must_fit_valid_region(self):
  with self.assertRaises(ValueError):self.result(conditions={'grass_conditions_confirmed':True,'grass_area_m2':1000})
 def test_roi_and_full_image_same_formula(self):
  a=np.full((10,10),4,dtype=np.uint8);c={'tree_conditions_confirmed':True,'tree_projection_basis_confirmed':True}
  full=self.result(a,conditions=c);part=self.result(a[:5],conditions=c)
  self.assertEqual(full['classes'][4]['annual_reference_kg_co2'][0]/part['classes'][4]['annual_reference_kg_co2'][0],2)
 def test_all_ignore_has_no_coverage_or_reference(self):
  r=self.result(np.full((3,3),255,dtype=np.uint8));self.assertIsNone(r['classes'][2]['coverage_pct']);self.assertIsNone(r['classes'][2]['annual_reference_kg_co2'])
 def test_no_additive_total_even_with_multiple_confirmations(self):self.assertEqual(self.result()['total_status'],'not_additive');self.assertIsNone(self.result()['annual_total_kg_co2'])
 def test_coefficients_are_not_rounded_for_calculation(self):self.assertAlmostEqual(references()['references']['trees']['coefficient_kg_co2_m2_year'][0],.7516666666666667)
 def test_non_integer_mask_rejected(self):
  with self.assertRaises(ValueError):self.result(np.array([[4.0]]))

if __name__=='__main__':unittest.main()
