"""Train a compact CPU CNN using the raw image subset; no external pretrained weights."""
import sys,pathlib,hashlib,json,datetime
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from app.ml import ROOT
import numpy as np
from PIL import Image,ImageOps
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
import torch
from torch import nn
torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
X=[];y=[];fruit=[];seen=set()
for p in sorted((ROOT/'data'/'vision_samples').glob('*.jpg')):
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 if h in seen:continue
 seen.add(h);f,label,idx=p.stem.rsplit('_',2);a=np.asarray(ImageOps.fit(Image.open(p).convert('RGB'),(64,64)),dtype=np.float32)/255
 X.append(a.transpose(2,0,1));y.append(int(label));fruit.append(f)
X=torch.tensor(np.asarray(X));y=torch.tensor(y);strata=np.array([f+':'+str(l.item()) for f,l in zip(fruit,y)])
a,b=train_test_split(np.arange(len(X)),test_size=.25,random_state=42,stratify=strata)
tr,va=train_test_split(a,test_size=.20,random_state=43,stratify=strata[a])
model=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,48,3,padding=1),nn.BatchNorm2d(48),nn.ReLU(),nn.MaxPool2d(2),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(768,64),nn.ReLU(),nn.Dropout(.25),nn.Linear(64,2))
opt=torch.optim.AdamW(model.parameters(),lr=.002);loss=nn.CrossEntropyLoss();best=None;bestloss=float('inf');training=[]
for epoch in range(24):
 model.train(); losses=[]
 for batch in torch.tensor(tr)[torch.randperm(len(tr))].split(24):
  z=X[batch]
  if epoch%2==0:z=z.flip(3)
  opt.zero_grad();l=loss(model(z),y[batch]);l.backward();opt.step();losses.append(l.item())
 model.eval()
 with torch.no_grad():v=float(loss(model(X[va]),y[va]))
 training.append({'epoch':epoch+1,'train_loss':round(float(np.mean(losses)),4),'validation_loss':round(v,4)})
 if v<bestloss:bestloss=v;best={k:x.clone() for k,x in model.state_dict().items()}
 print(epoch+1,training[-1],flush=True)
model.load_state_dict(best);model.eval()
with torch.no_grad(): pred=model(X[b]).argmax(1).numpy()
metric={'accuracy':round(float(accuracy_score(y[b],pred)),4),'macro_f1':round(float(f1_score(y[b],pred,average='macro')),4),'confusion_matrix':confusion_matrix(y[b],pred,labels=[0,1]).tolist()}
torch.save(model.state_dict(),ROOT/'models'/'vision_cnn.pt')
np.savez_compressed(ROOT/'models'/'vision_cnn.npz',**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
f=ROOT/'models'/'metrics.json';meta=json.loads(f.read_text());meta['vision']['metrics']['Compact CNN']=metric;meta['vision']['cnn_training']={'train_examples':len(tr),'validation_examples':len(va),'test_examples':len(b),'epochs':training,'method':'Train/validation split inside original training sample; best validation loss checkpoint; untouched original 96-image test holdout.'};f.write_text(json.dumps(meta,indent=2));print(metric,flush=True)
