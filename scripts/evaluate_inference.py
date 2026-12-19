"""Reproduce holdout predictions and report conservative decision coverage.

Also supports a separate operator-supplied field dataset manifest CSV:
path,fruit,label (label fresh-looking or visibly spoiled). No training or upload.
The legacy holdout is retrospective, not a new independent validation set.
"""
import argparse,csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from app.vision import inspect, MODEL_NAMES, POLICY_VERSION, _scores, image_issue
from app.ml import ROOT

def benchmark():
    paths=[];labels=[];strata=[];seen=set()
    for p in sorted((ROOT/'data/vision_samples').glob('*.jpg')):
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        if h in seen:continue
        seen.add(h);fruit,label,_=p.stem.rsplit('_',2);paths.append(p)
        labels.append(int(label));strata.append(fruit+':'+label)
    _,test=train_test_split(np.arange(len(labels)),test_size=.25,random_state=42,stratify=strata)
    return [(paths[i],strata[i].split(':')[0],labels[i]) for i in test]

def field(manifest):
    records=[]
    with manifest.open(encoding='utf-8-sig',newline='') as f:
        for x in csv.DictReader(f):
            label=x['label'].strip()
            if label not in ('fresh-looking','visibly spoiled'):raise ValueError('Invalid manual label; use fresh-looking or visibly spoiled')
            p=(manifest.parent/x['path']).resolve()
            records.append((p,x['fruit'].strip().lower(),int(label=='visibly spoiled')))
    if not records:raise ValueError('Empty field manifest')
    return records

def evaluate(records, source):
    tables=defaultdict(lambda:np.zeros((2,3),dtype=int))
    y=[];pred=defaultdict(list)
    for p,fruit,label in records:
        with Image.open(p) as img:
            result=inspect(img,fruit)
        decision={'fresh-looking':0,'visibly spoiled':1,'uncertain':2}[result['result']]
        tables['all'][label,decision]+=1;tables[fruit][label,decision]+=1
        if len(result['model_scores'])==3:
            y.append(label)
            for row in result['model_scores']:pred[row['id']].append(int(row['spoilage_score']>.5))
    def stats(a):
        n=int(a.sum());accepted=int(a[:,:2].sum());correct=int(a[0,0]+a[1,1]);spoiled=int(a[1].sum())
        return {'images':n,'matrix':a.tolist(),'coverage':round(accepted/n,4) if n else None,
          'accuracy_among_decided':round(correct/accepted,4) if accepted else None,
          'correct_decisions':correct,'abstentions':int(a[:,2].sum()),
          'spoiled_misclassified_fresh':int(a[1,0]),'spoiled_total':spoiled}
    original={}
    for code,pr in pred.items():
        a=confusion_matrix(y,pr,labels=[0,1]);original[MODEL_NAMES[code]]={'matrix':a.tolist(),'accuracy':round(float(np.trace(a)/a.sum()),4)}
    return {'source':source,'policy':POLICY_VERSION,
      'matrix_rows':['manual fresh-looking','manual visibly spoiled'],'matrix_columns':['fresh-looking','visibly spoiled','uncertain'],
      'single_model_argmax_on_scored_images':original,'ensemble':stats(tables['all']),
      'per_fruit':{k:stats(v) for k,v in sorted(tables.items()) if k!='all'},
      'limitations':'Retrospective same original holdout; related photos may overlap training. Abstentions are not correct predictions. Field accuracy requires separate labeled photos and human inspection.' if source=='original 96-image benchmark holdout' else 'Operator-supplied labels; verify split by store, date, and individual fruit. Visual labels are not food-safety labels.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--field-manifest',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    result=evaluate(field(a.field_manifest) if a.field_manifest else benchmark(),'operator field set' if a.field_manifest else 'original 96-image benchmark holdout')
    out=json.dumps(result,indent=2);print(out)
    if a.output:a.output.write_text(out+'\n',encoding='utf-8')
