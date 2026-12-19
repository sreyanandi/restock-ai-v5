"""Regression for the trained v5.2 CPU model and decision policy."""
import unittest
import numpy as np
from app.enhanced_features import spatial_features
from app.spatial_models import load_spatial, spatial_prob, condition_mix, decide_condition

class SpatialModels(unittest.TestCase):
    def test_spatial_representation_retains_local_response(self):
        x=np.ones((2,576,3,3),dtype=np.float32)
        x[1,0]=0
        x[1,0,0,0]=9
        z=spatial_features(x)
        self.assertEqual(z.shape,(2,1728))
        self.assertAlmostEqual(float(z[0,0]),float(z[1,0]))
        self.assertGreater(z[1,576],z[0,576])
        self.assertGreater(z[1,1152],z[0,1152])

    def test_real_artifacts_and_normalized_inference(self):
        c,i,m=load_spatial()
        self.assertEqual(len(m['identity_classes']),51)
        self.assertEqual(len(m['condition_types']),17)
        z=np.ones((2,1728),dtype=np.float32)
        p=spatial_prob(z,i)
        self.assertEqual(p.shape,(2,51))
        np.testing.assert_allclose(p.sum(axis=-1),1,atol=1e-5)
        for typ in m['condition_types']:
            for scores in condition_mix(np.array([.5,.6]),z,c,typ,m):
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(((scores>=0)&(scores<=1)).all())

    def test_two_view_policy(self):
        p={'fresh':.2,'spoil':.8,'other':.4,'fresh_enabled':True}
        np.testing.assert_array_equal(decide_condition(np.array([[.1,.1],[.5,.9],[.1,.9],[.4,.5]]),p),[0,1,2,2])
        p['fresh_enabled']=False
        self.assertEqual(int(decide_condition(np.array([.01,.01]),p)),2)

    def test_spoiled_detection_not_permanently_disabled(self):
        _,_,m=load_spatial()
        for typ in ['carrot','potato']:
            p=m['condition_policies'][typ]
            self.assertEqual(int(decide_condition(np.array([1.,1.]),p)),1)
        for typ in ['potato','lemon','lulo','tamarillo']:
            self.assertFalse(m['condition_policies'][typ]['fresh_enabled'])
