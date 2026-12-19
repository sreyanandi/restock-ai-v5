import sys,pathlib,hashlib,json,datetime
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from app.ml import ROOT,image_features
from PIL import Image
import numpy as np,joblib
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
paths=sorted((ROOT/'data'/'vision_samples').glob('*.jpg'))
X=[];y=[];fruit=[];seen=set(); hashes=[]
for p in paths:
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if h in seen:continue
    seen.add(h);f,label,idx=p.stem.rsplit('_',2)
    X.append(image_features(Image.open(p)));y.append('fresh-looking' if label=='0' else 'visibly spoiled');fruit.append(f);hashes.append({'file':p.name,'sha256':h})
X=np.asarray(X);y=np.asarray(y);fruit=np.asarray(fruit)
strata=np.array([f+':'+l for f,l in zip(fruit,y)])
a,b=train_test_split(np.arange(len(X)),test_size=.25,random_state=42,stratify=strata)
models={'Deep image MLP':make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(96,48,24),max_iter=160,random_state=42,early_stopping=False)), 'Image Random Forest':RandomForestClassifier(n_estimators=150,max_depth=12,random_state=42,n_jobs=2)}
metrics={}
for n,m in models.items():
    m.fit(X[a],y[a]);pred=m.predict(X[b]);metrics[n]={'accuracy':round(float(accuracy_score(y[b],pred)),4),'macro_f1':round(float(f1_score(y[b],pred,average='macro')),4),'confusion_matrix':confusion_matrix(y[b],pred,labels=['fresh-looking','visibly spoiled']).tolist()};print(n,metrics[n],flush=True)
# Always ship the DL candidate, explicitly report competing performance.
winner='Deep image MLP'
joblib.dump({'model':models[winner],'name':winner,'fruits':sorted(set(fruit))},ROOT/'models'/'vision.joblib',compress=3)
joblib.dump(models['Image Random Forest'],ROOT/'models'/'vision_rf.joblib',compress=3)
f=ROOT/'models'/'metrics.json';meta=json.loads(f.read_text()) if f.exists() else {}
meta['vision']={'dataset':'Project-AgML/fresh_rotten_fruit_classification (CC BY 4.0), raw samples','source':'https://huggingface.co/datasets/Project-AgML/fresh_rotten_fruit_classification','method':'Sampled 12 raw rows every 100; resized images; exact duplicate hash prevention; stratified 75/25 split by fruit and label. Related captures can exist across splits; no external field validation.','count':len(X),'train_examples':len(a),'test_examples':len(b),'fruits':sorted(set(fruit)),'selected':winner,'metrics':metrics,'trained_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
f.write_text(json.dumps(meta,indent=2));(ROOT/'data'/'vision_manifest.json').write_text(json.dumps(hashes,indent=2))
print(meta['vision'],flush=True)
