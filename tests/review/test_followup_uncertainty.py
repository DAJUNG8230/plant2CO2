from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/review'))
from followup_uncertainty import conditional_metrics, summarize


class PairedUncertaintyTests(unittest.TestCase):
    def fixture(self):
        cm=np.zeros((2,2,6,7),dtype=np.int64)
        for unit in range(2):
            for model in range(2):
                for cls in range(6):cm[unit,model,cls,cls]=10
            cm[unit,1,0,0]=0;cm[unit,1,0,1]=10
        return cm,np.array([[0.,2.],[0.,6.]])

    def test_manual_pooled_iou_and_image_mae(self):
        cm,errors=self.fixture()
        miou,mae=conditional_metrics(cm,errors,np.ones(2),np.ones((1,2)))
        np.testing.assert_allclose(miou,[[1,.75]])
        np.testing.assert_allclose(mae,[[0,4]])

    def test_group_collapse_preserves_point_estimate(self):
        cm,errors=self.fixture()
        a=conditional_metrics(cm,errors,np.ones(2),np.ones((1,2)))
        b=conditional_metrics(cm.sum(0,keepdims=True),errors.sum(0,keepdims=True),np.array([2]),np.ones((1,1)))
        for left,right in zip(a,b):np.testing.assert_allclose(left,right)

    def test_repeated_source_uses_image_count_denominator(self):
        cm,errors=self.fixture()
        _,mae=conditional_metrics(cm,errors,np.ones(2),np.array([[2,0],[0,2]]))
        np.testing.assert_allclose(mae,[[0,2],[0,6]])

    def test_identical_models_have_zero_paired_difference(self):
        cm,errors=self.fixture();cm[:,1]=cm[:,0];errors[:,1]=errors[:,0]
        miou,mae=conditional_metrics(cm,errors,np.ones(2),np.array([[2,0],[1,1],[0,2]]))
        np.testing.assert_array_equal(miou[:,0]-miou[:,1],np.zeros(3))
        np.testing.assert_array_equal(mae[:,0]-mae[:,1],np.zeros(3))

    def test_summary_reports_nonfinite_replicates(self):
        result=summarize(np.array([-1,0,1,np.nan]))
        self.assertEqual(result['finite_replicates'],3)
        self.assertEqual(result['nonfinite_replicates'],1)
        self.assertLess(result['percentile_low'],0)
        self.assertGreater(result['percentile_high'],0)


if __name__=='__main__':unittest.main()
