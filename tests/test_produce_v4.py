from unittest import TestCase
from pathlib import Path
import numpy as np
from PIL import Image
from app.produce_vision import load,inspect,probe
from app.produce_common import decide
class ProduceV4(TestCase):
 def test_artifacts(self):
  s,h,m=load();self.assertEqual(s.get_providers(),['CPUExecutionProvider']);self.assertEqual(len(m['produce']),14);self.assertTrue(probe())
  for name in ['carrot','potato','tomato','bell pepper','cucumber','mango']:self.assertIn(name,m['produce'])
 def test_policy(self):
  self.assertEqual(decide(np.array([.1,.2]),[.25,.8]),0)
  self.assertEqual(decide(np.array([.1,.9]),[.25,.8]),1)
  self.assertEqual(decide(np.array([.1,.6]),[.25,.8]),2)
 def test_quality_and_unsupported(self):
  r=inspect(Image.new('RGB',(320,320),'gray'));self.assertEqual(r['result'],'uncertain');self.assertEqual(r['identified_produce'],'unknown');self.assertIsNone(r['heatmap'])
  with Image.open(next(Path('data/vision_samples').glob('apple_*.jpg'))) as im:
   r=inspect(im,'unknown');self.assertEqual(r['result'],'uncertain');self.assertIsNone(r['confidence'])
 def test_actual_image_focus_and_mismatch(self):
  for f in sorted(Path('data/vision_samples').glob('apple_*.jpg')):
   with Image.open(f) as im:
    r=inspect(im,'apple')
    if r['identified_produce']!='apple' or not r['heatmap']:continue
    self.assertTrue(r['heatmap'].startswith('data:image/jpeg;base64,'))
    self.assertEqual(inspect(im,'auto')['result'],r['result'])
    self.assertEqual(inspect(im,'apple','cnn')['result'],r['result'])
    mismatch=inspect(im,'carrot');self.assertEqual(mismatch['result'],'uncertain');self.assertEqual(mismatch['identified_produce'],'unknown')
    return
  self.fail('No accepted known fixture')
