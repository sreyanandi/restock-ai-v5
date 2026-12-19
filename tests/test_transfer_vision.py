import unittest,json,base64,io
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from app.transfer_common import FRUITS,decision
from app.transfer_vision import inspect,load,infer,probe
class TransferTests(unittest.TestCase):
 def test_onnx_and_integrity(self):
  self.assertTrue(probe())
  _,heads,meta=load()
  self.assertEqual(meta['counts']['test'],799)
  self.assertEqual(meta['selected_head'],'fruit')
  self.assertEqual(meta['test_policy']['images'],799)
 def test_decision_thresholds_and_mismatch(self):
  sp=np.zeros((2,len(FRUITS)));sp[:,0]=1
  self.assertEqual(decision(np.array([.1,.2]),sp,'apple',.35,.55)[0],0)
  self.assertEqual(decision(np.array([.05,.8]),sp,'apple',.35,.55)[0],1)
  self.assertEqual(decision(np.array([.4,.5]),sp,'apple',.35,.55)[0],2)
  self.assertEqual(decision(np.array([.02,.02]),sp,'banana',.35,.55)[0],2)
 def test_focus_and_heatmap(self):
  img=Image.open(next(Path('data/vision_samples').glob('apple_1_*.jpg')))
  r=inspect(img,'apple')
  self.assertEqual(r['view_count'],2)
  self.assertEqual(len(r['model_scores']),3)
  self.assertEqual(r['legacy_model_scores'],[])
  decoded=base64.b64decode(r['heatmap'].split(',')[1],validate=True)
  with Image.open(io.BytesIO(decoded)) as heat:heat.verify()
  for f in ('pooled','fruit','cnn','mlp','rf'):
   d=inspect(img,'apple',f)
   self.assertEqual(d['result'],r['result'])
   self.assertEqual(d['model_scores'],r['model_scores'])
   self.assertEqual(len(d['legacy_model_scores']),3 if f in ('cnn','mlp','rf') else 0)
 def test_invalid_quality_abstention(self):
  r=inspect(Image.new('RGB',(128,128),'gray'),'apple')
  self.assertEqual(r['result'],'uncertain')
  self.assertIsNone(r['heatmap'])
  self.assertEqual(r['model_scores'],[])
if __name__=='__main__':unittest.main()
