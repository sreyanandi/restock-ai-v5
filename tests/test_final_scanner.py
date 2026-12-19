"""Regression tests for second recognition path, condition scores and fail-closed behavior."""
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from PIL import Image
from app.produce_vision import inspect,load
from app.produce_detector import detect
class FinalScanner(TestCase):
 def setUp(self):
  self.im=Image.open(next(Path('data/vision_samples').glob('apple_*.jpg')))
 def tearDown(self):self.im.close()
 def test_detector_rescue(self):
  # Real inference, but simulate a rejected identity to precisely test routing.
  import numpy as np
  _,h,m=load();x=np.zeros((2,576),np.float32)
  candidate={'name':'apple','score':.999,'box':(0,0,80,80)}
  with patch('app.produce_vision.wide_identity',return_value=('carrot',.35,.4,False,False)),patch('app.produce_vision.detect',return_value=[candidate]):
   r=inspect(self.im,'auto')
   self.assertEqual(r['identified_produce'],'unknown')
   self.assertEqual(r['candidate_produce'],'apple')
   self.assertEqual(r['result'],'uncertain')
   self.assertEqual(r['species']['source'],'detector-candidate')
   self.assertAlmostEqual(r['condition_scores']['fresh_looking']+r['condition_scores']['visible_spoilage'],1)
   self.assertEqual(inspect(self.im,'carrot')['result'],'uncertain')
 def test_rejection_wont_display_fabricated_scores(self):
  import numpy as np
  with patch('app.produce_vision.wide_identity',return_value=('carrot',.35,.4,False,False)),patch('app.produce_vision.detect',return_value=[]):
   r=inspect(self.im)
   self.assertEqual(r['identified_produce'],'unknown')
   self.assertEqual(r['species']['predicted'],'unknown')
   self.assertIsNone(r['condition_scores'])
 def test_cpu_detector_runs(self):
  rows=detect(self.im)
  self.assertIsInstance(rows,list)
  self.assertTrue(all(0<=d['score']<=1 and len(d['box'])==4 for d in rows))

 def test_accepted_lime_cannot_bypass_detector(self):
  candidate={'name':'apple','score':.84,'box':(0,0,80,80)}
  with patch('app.produce_vision.wide_identity',return_value=('lime',.7357,.7,True,False)),patch('app.produce_vision.detect',return_value=[candidate]) as detector:
   r=inspect(self.im,'auto');detector.assert_called_once()
   self.assertEqual(r['candidate_produce'],'apple')
   self.assertEqual(r['species']['predicted'],'apple');self.assertEqual(r['identified_produce'],'unknown')
   self.assertTrue(r['species']['model_disagreement']);self.assertEqual(r['result'],'uncertain')
   self.assertIsNotNone(r['condition_scores'])
 def test_strong_broad_identity_not_relabelled_by_limited_detector(self):
  candidate={'name':'apple','score':.84,'box':(0,0,80,80)}
  with patch('app.produce_vision.wide_identity',return_value=('lime',.99,.8,True,True)),patch('app.produce_vision.detect',return_value=[candidate]) as detector:
   r=inspect(self.im,'auto');detector.assert_called_once()
   self.assertEqual(r['identified_produce'],'lime');self.assertIsNone(r['condition_scores'])
   self.assertTrue(r['species']['model_disagreement'])
