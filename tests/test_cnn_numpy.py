import hashlib,json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.neural import cnn_probs
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
class NumpyCNN(unittest.TestCase):
    def test_original_holdout(self):
        root=Path(__file__).resolve().parents[1];paths=[];y=[];strata=[];seen=set()
        for p in sorted((root/'data/vision_samples').glob('*.jpg')):
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            if h in seen:continue
            seen.add(h);fruit,label,_=p.stem.rsplit('_',2);paths.append(p);y.append(int(label));strata.append(fruit+':'+label)
        _,test=train_test_split(np.arange(len(y)),test_size=.25,random_state=42,stratify=strata)
        pred=[]
        for i in test:
            with Image.open(paths[i]) as im:p=cnn_probs(im)
            self.assertTrue(np.isfinite(p).all());self.assertAlmostEqual(float(p.sum()),1,places=5);pred.append(int(p.argmax()))
        matrix=confusion_matrix(np.array(y)[test],pred,labels=[0,1]).tolist()
        original=json.loads((root/'models/metrics.json').read_text())['vision']['metrics']['Compact CNN']['confusion_matrix']
        self.assertEqual(matrix,original);print('NumPy CNN reproduced original held-out confusion matrix:',matrix)
if __name__=='__main__':unittest.main()
