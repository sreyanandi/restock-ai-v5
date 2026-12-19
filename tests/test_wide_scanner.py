from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image
from app.produce_vision import load_wide,inspect
class WideScanner(TestCase):
 def setUp(self):self.img=Image.open(next(Path('data/vision_samples').glob('apple_*.jpg')))
 def tearDown(self):self.img.close()
 def test_wide_artifacts(self):
  h,m=load_wide();self.assertEqual(len(m['species']),50);self.assertEqual(len(m['condition_types'])+len(m['legacy_condition_types']),17)
  self.assertEqual(h['identity_w'].shape,(51,576))
 def test_identity_only(self):
  with patch('app.produce_vision.wide_identity',return_value=('cabbage',.99,.8,True,True)),patch('app.produce_vision.detect',return_value=[]):
   r=inspect(self.img);self.assertEqual(r['identified_produce'],'cabbage');self.assertEqual(r['result'],'uncertain');self.assertIsNone(r['condition_scores']);self.assertIsNone(r['heatmap'])
   r=inspect(self.img,'apple');self.assertEqual(r['identified_produce'],'unknown')
 def test_new_condition_heads(self):
  for sp in ('lemon','lulo','tamarillo'):
   with patch('app.produce_vision.wide_identity',return_value=(sp,.99,.8,True,True)),patch('app.produce_vision.detect',return_value=[]):
    r=inspect(self.img);self.assertEqual(r['identified_produce'],sp);self.assertIsNotNone(r['condition_scores']);self.assertNotEqual(r['result'],'fresh-looking');self.assertTrue(r['heatmap'].startswith('data:image/jpeg;base64,'))
 def test_potato_safeguard(self):
  with patch('app.produce_vision.wide_identity',return_value=('potato',.99,.8,True,True)),patch('app.produce_vision.detect',return_value=[]),patch('app.produce_vision.condition',return_value=(np.zeros(2),np.zeros(2))):
   r=inspect(self.img);self.assertEqual(r['result'],'uncertain');self.assertFalse(r['fresh_enabled'])
