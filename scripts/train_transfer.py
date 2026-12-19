"""Reproducible CPU transfer-learning training and validation for ReStock.
Full raw AgML benchmark + single-object labeled photos from the Zijian Chen
freshness dataset. Only raw photos; no augmented dataset copies. All source
blocks and duplicate clusters stay in a single data partition.
"""
import argparse,collections,hashlib,io,json,random,sys,time,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageOps,ImageEnhance
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix,precision_recall_fscore_support
import torch,torchvision
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
from app.transfer_common import FRUITS,whole_rgb,center_rgb,normalized,scores,decision
from app.ml import image_features
ROOT=Path(__file__).resolve().parents[1]

def ext_records(archive,output):
    output.mkdir(parents=True,exist_ok=True);records=[]
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        for path in sorted(names):
            if not path.endswith('.xml') or '/Annotations/' not in path:continue
            try:r=ET.fromstring(z.read(path));objects=r.findall('object')
            except ET.ParseError:continue
            if len(objects)!=1:continue
            name=objects[0].findtext('name','');condition,_,fruit=name.partition('_')
            if fruit not in ('apple','banana','orange') or condition not in ('fresh','rotten','normal'):continue
            filename=Path(path).stem+'.jpg';asset=path.replace('/Annotations/','/JPEGImages/').rsplit('.',1)[0]+'.jpg'
            if asset not in names:continue
            raw=z.read(asset);destination=output/filename
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im=ImageOps.exif_transpose(im).convert('RGB')
                    im.thumbnail((384,384),Image.Resampling.LANCZOS);im.save(destination,quality=92)
            except (OSError,ValueError):continue
            records.append(dict(source='chen',source_id=Path(path).stem,path=destination,fruit=fruit,label={'fresh':0,'rotten':1,'normal':2}[condition],raw_hash=hashlib.sha256(raw).hexdigest()))
    return records

def fingerprints(path):
    with Image.open(path) as im:
        im=im.convert('RGB')
        a=np.asarray(im.resize((9,8)).convert('L'));bits=(a[:,1:]>a[:,:-1]).ravel()
        value=int.from_bytes(np.packbits(bits).tobytes(),'big')
        color=np.asarray(im.resize((1,1)),dtype=int).reshape(3)
        exact=hashlib.sha256(im.resize((128,128)).tobytes()).hexdigest()
    return value,color,exact

def partition(records):
    """Raw source adjacency groups + cross-source near-duplicate heuristic.
    No guarantee of individual fruit / photographer independence (IDs unavailable).
    """
    for r in records:r['dh'],r['color'],r['exact']=fingerprints(r['path'])
    byraw=collections.defaultdict(list)
    for r in records:byraw[r['raw_hash']].append(r)
    unique=[];conflicting=0;duplicates=0
    for rr in byraw.values():
        if len({(r['fruit'],r['label']) for r in rr})>1:conflicting+=len(rr);continue
        unique.append(rr[0]);duplicates+=len(rr)-1
    byexact=collections.defaultdict(list)
    for r in unique:byexact[r['exact']].append(r)
    unique=[]
    for rr in byexact.values():
        if len({(r['fruit'],r['label']) for r in rr})>1:conflicting+=len(rr);continue
        unique.append(rr[0]);duplicates+=len(rr)-1
    # Remove near-duplicate photos from the binary set (instead of chaining all
    # their acquisition blocks into a single giant component). Give the first
    # source-row representative priority; conflicting approximate labels are
    # still grouped together below, so neither can leak across partitions.
    binary_all=[r for r in unique if r['label'] in (0,1)];normal=[r for r in unique if r['label']==2]
    binary=[];near_removed=0
    for r in binary_all:
        matched=any(r['fruit']==q['fruit'] and r['label']==q['label'] and (r['dh']^q['dh']).bit_count()<=3 and int(np.max(np.abs(r['color']-q['color'])))<=18 for q in binary)
        if matched:near_removed+=1
        else:binary.append(r)
    print('Near-duplicate same-label representatives removed',near_removed,flush=True)
    n=len(binary);parent=list(range(n))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def join(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    # Consecutive IDs often share acquisition setup. Keep 10-row blocks intact.
    blocks={}
    for i,r in enumerate(binary):
        key=(r['source'],int(r['source_id'])//10)
        if key in blocks:join(i,blocks[key])
        else:blocks[key]=i
    for i,r in enumerate(binary):
        for j in range(i):
            q=binary[j]
            if r['fruit']==q['fruit'] and r['label']!=q['label'] and (r['dh']^q['dh']).bit_count()<=3 and int(np.max(np.abs(r['color']-q['color'])))<=18:join(i,j)
    groups=np.array([find(i) for i in range(n)]);strata=np.array([r['source']+':'+r['fruit']+':'+str(r['label']) for r in binary])
    print('Group sizes', sorted(collections.Counter(groups).values(),reverse=True)[:12],flush=True)
    print('Groups per stratum', {s:len(set(groups[strata==s])) for s in sorted(set(strata))},flush=True)
    # Choose a stratified group split based solely on counts, never accuracy.
    best=None
    for seed in range(42,60):
        folds=[test for _,test in StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(np.arange(n),strata,groups)]
        for test_fold in range(5):
            for val_fold in range(5):
                if test_fold==val_fold:continue
                test,val=folds[test_fold],folds[val_fold];train=np.concatenate([folds[k] for k in range(5) if k not in (test_fold,val_fold)])
                counts=[collections.Counter(strata[t]) for t in (train,val,test)]
                if min(min(c.get(s,0) for s in set(strata)) for c in counts)<5:continue
                total=collections.Counter(strata)
                loss=sum(abs(counts[k][s]/total[s]-f) for k,f in enumerate((.6,.2,.2)) for s in total)
                if best is None or loss<best[0]:best=(loss,train,val,test,seed,test_fold,val_fold)
    if best is None:raise RuntimeError('Cannot produce balanced grouped partitions')
    _,tr,va,te,seed,tf,vf=best
    assert not (set(groups[tr])&set(groups[va]) or set(groups[tr])&set(groups[te]) or set(groups[va])&set(groups[te]))
    for name,idx in [('train',tr),('validation',va),('test',te)]:
        for i in idx:binary[i]['partition']=name;binary[i]['group']=int(groups[i])
        print(name,len(idx),dict(collections.Counter(binary[i]['source'] for i in idx)),flush=True)
    for r in normal:r['partition']='ambiguous-only'
    return binary,normal,{'duplicate_photos_removed':duplicates,'near_duplicate_photos_removed':near_removed,'conflicting_label_photos_excluded':conflicting,'group_count':len(set(groups)),'seed':seed,'test_fold':tf,'validation_fold':vf,'method':'Stratified group folds, 10 consecutive source-ID blocks plus pruning same-label and grouping conflicting-label cross-source near-duplicates (dHash <=3) with color similarity, same fruit. Split selected on coverage/count balance only.'}

def embedding_dataset(backbone,records,train_aug=True):
    result=[];base=[];idxs=[];arr=[];owners=[];views=[]
    rng=random.Random(556)
    def flush():
        if not arr:return
        with torch.inference_mode():feats=backbone(torch.from_numpy(np.stack(arr))).mean((2,3)).numpy()
        result.extend(feats);idxs.extend(owners);views.extend(base)
        arr.clear();owners.clear();base.clear()
    for i,r in enumerate(records):
        with Image.open(r['path']) as im:
            im=im.convert('RGB')
            pair=[whole_rgb(im)[0],center_rgb(im)]
            if train_aug and r['partition']=='train':
                aug=ImageEnhance.Brightness(pair[0]).enhance(rng.uniform(.75,1.25));aug=ImageEnhance.Color(aug).enhance(rng.uniform(.75,1.3))
                if rng.random()<.5:aug=ImageOps.mirror(aug)
                pair.append(aug)
            for k,v in enumerate(pair):
                arr.append(normalized(v));owners.append(i);base.append(k)
                if len(arr)>=32:flush()
        if (i+1)%250==0:print(f'Embedding {i+1}/{len(records)} photographs',flush=True)
    flush();x=np.asarray(result,np.float32)
    print('Embeddings',x.shape,flush=True)
    return x,np.asarray(idxs),np.asarray(views)

def metrics(y,pred):
    cm=confusion_matrix(y,pred,labels=[0,1]);p,r,f,_=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    return {'images':int(len(y)),'accuracy':float(accuracy_score(y,pred)),'macro_f1':float(f.mean()),'spoiled_precision':float(p[1]),'spoiled_recall':float(r[1]),'false_fresh':int(cm[1,0]),'confusion_matrix':cm.tolist()}

def selective(y,pred):
    a=np.zeros((2,3),int)
    for truth,p in zip(y,pred):a[int(truth),int(p)]+=1
    n=int(a.sum());correct=int(a[0,0]+a[1,1]);d=int(a[:,:2].sum())
    return {'images':n,'matrix':a.tolist(),'coverage':d/n if n else None,'decisions':d,'correct_decisions':correct,'wrong_decisions':d-correct,'accuracy_among_decisions':correct/d if d else None,'manual_reviews':int(a[:,2].sum()),'spoiled_as_fresh':int(a[1,0]),'spoiled_total':int(a[1].sum()),'fresh_as_spoiled':int(a[0,1]),'fresh_total':int(a[0].sum())}

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw-dir',type=Path,required=True);p.add_argument('--external-zip',type=Path,required=True);p.add_argument('--external-dir',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--threads',type=int,default=6);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads);torch.manual_seed(42);np.random.seed(42)
    raw=json.loads((a.raw_dir/'raw_manifest.json').read_text());records=[dict(source='agml',source_id=str(r['row']),path=a.raw_dir/r['file'],fruit=r['fruit'],label=int(r['label']),raw_hash=r['source_sha256']) for r in raw]
    ext=ext_records(a.external_zip,a.external_dir);print('Source counts',len(records),len(ext),collections.Counter(r['label'] for r in ext),flush=True)
    binary,normal,split=partition(records+ext);records=binary+normal
    manifest=[{k:r[k] for k in ('source','source_id','fruit','label','raw_hash','partition','group') if k in r} for r in records]
    (a.work/'transfer_split_manifest.json').write_text(json.dumps(manifest,indent=2))
    backbone=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features.eval()
    feat_path=a.work/'embeddings.npz'
    if feat_path.exists():
        save=np.load(feat_path,allow_pickle=False);assert str(save['manifest_sha'])==hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();X,owners,views=save['X'],save['owners'],save['views']
    else:
        X,owners,views=embedding_dataset(backbone,records)
        np.savez_compressed(feat_path,X=X,owners=owners,views=views,manifest_sha=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())
    y=np.array([r['label'] for r in records]);fruit=np.array([r['fruit'] for r in records]);part=np.array([r['partition'] for r in records])
    trains=part[owners]=='train';tr=np.where(part=='train')[0];va=np.where(part=='validation')[0];te=np.where(part=='test')[0];no=np.where(part=='ambiguous-only')[0]
    scaler=StandardScaler().fit(X[trains]);Z=scaler.transform(X)
    heads={'mean':scaler.mean_.astype(np.float32),'scale':scaler.scale_.astype(np.float32)}
    pooled=LogisticRegression(C=.2,max_iter=1000,class_weight='balanced',random_state=42).fit(Z[trains],y[owners[trains]])
    heads.update(pooled_w=pooled.coef_[0].astype(np.float32),pooled_b=np.float32(pooled.intercept_[0]))
    ws=[];bs=[]
    for f in FRUITS:
        t=trains&(fruit[owners]==f);m=LogisticRegression(C=.1,max_iter=1000,class_weight='balanced',random_state=42).fit(Z[t],y[owners[t]])
        ws.append(m.coef_[0]);bs.append(m.intercept_[0])
    heads.update(fruit_w=np.array(ws,np.float32),fruit_b=np.array(bs,np.float32))
    species=LogisticRegression(C=.2,max_iter=1000,class_weight='balanced',random_state=42).fit(Z[trains],fruit[owners[trains]])
    assert tuple(species.classes_)==FRUITS
    heads.update(species_w=species.coef_.astype(np.float32),species_b=species.intercept_.astype(np.float32))
    pairrows=np.zeros((len(records),2),int)
    for i,(owner,v) in enumerate(zip(owners,views)):
        if v<2:pairrows[owner,v]=i
    def predict(idx,mode):
        allp=[];sp=[]
        for i in idx:
            pp,_,_,s=scores(X[pairrows[i]],heads,fruit[i],mode)
            allp.append(pp);sp.append(s)
        return np.array(allp),np.array(sp)
    # Candidate selection strictly on validation. Prioritize macro F1 + tie break for recall.
    candidates={}
    for mode in ('pooled','fruit','blend'):
        pr,s=predict(va,mode);candidates[mode]=metrics(y[va],(pr.mean(axis=1)>=.5).astype(int))
    selected=max(candidates,key=lambda m:(candidates[m]['macro_f1'],candidates[m]['spoiled_recall']))
    print('Validation candidates:',candidates,'selected',selected,flush=True)
    pv,sv=predict(va,selected)
    # Predeclared grid and tolerances: <=2% false fresh among spoiled, <=5% false spoiled among fresh on validation.
    # Species mismatch gate included. No threshold selection from test metrics.
    def preds(idx,p,s,lo,hi):return np.array([decision(pp,ss,fruit[i],lo,hi)[0] for i,pp,ss in zip(idx,p,s)])
    options=[]
    for lo in [0.,.03,.05,.08,.10,.15,.20,.25,.30,.35]:
      for hi in [.55,.60,.65,.70,.75,.80,.85,.90,.95,1.01]:
        if hi<=lo:continue
        mm=selective(y[va],preds(va,pv,sv,lo,hi))
        if mm['spoiled_as_fresh']<=.02*mm['spoiled_total'] and mm['fresh_as_spoiled']<=.05*mm['fresh_total']:
            options.append((mm['decisions'],mm['correct_decisions'], -mm['spoiled_as_fresh'], -lo,hi,lo,mm))
    if not options:raise RuntimeError('No valid threshold')
    _,_,_,_,hi,lo,val_policy=max(options,key=lambda o:o[:5])
    pt,st=predict(te,selected);test_pred=preds(te,pt,st,lo,hi);raw_pred=(pt.mean(axis=1)>=.5).astype(int)
    final=selective(y[te],test_pred);raw_test=metrics(y[te],raw_pred)
    bysource={};byfruit={}
    for k in sorted(set(r['source'] for r in binary)):
        ix=np.array([records[i]['source']==k for i in te]);bysource[k]={'raw':metrics(y[te][ix],raw_pred[ix]),'selective':selective(y[te][ix],test_pred[ix])}
    for f in FRUITS:
        ix=fruit[te]==f;byfruit[f]={'raw':metrics(y[te][ix],raw_pred[ix]),'selective':selective(y[te][ix],test_pred[ix])}
    test_species=float(np.mean(np.array(FRUITS)[st.mean(axis=1).argmax(axis=1)]==fruit[te]))
    pn,sn=predict(no,selected);normal_pred=preds(no,pn,sn,lo,hi);normal_stats=dict(collections.Counter({str(i):int((normal_pred==i).sum()) for i in (0,1,2)}))
    print('Test raw',raw_test,'policy',final,'ambiguous',normal_stats,flush=True)
    # Same-partition non-neural baseline; no leakage from old production art.
    def legacy_features(ids):
        return np.stack([image_features(Image.open(records[i]['path'])) for i in ids])
    rf=RandomForestClassifier(n_estimators=160,max_depth=14,min_samples_leaf=2,n_jobs=4,random_state=42,class_weight='balanced')
    rf.fit(legacy_features(tr),y[tr]);baseline=metrics(y[te],rf.predict(legacy_features(te)))
    print('Same split Random Forest baseline',baseline,flush=True)
    # Predeclared release gate: any held-out source >10% labeled rotten classified fresh under policy
    # disables positive fresh-looking auto decisions globally; don't tune on test.
    gate=all(m['selective']['spoiled_as_fresh']<=.1*m['selective']['spoiled_total'] for m in bysource.values())
    model_dir=ROOT/'models';model_dir.mkdir(exist_ok=True)
    np.savez_compressed(model_dir/'vision_transfer_heads.npz',**heads)
    torch.onnx.export(backbone,torch.zeros(1,3,224,224),str(model_dir/'vision_transfer.onnx'),input_names=['image'],output_names=['features'],dynamic_axes={'image':{0:'batch'},'features':{0:'batch'}},opset_version=17,do_constant_folding=True)
    meta={'model':'MobileNetV3-Small ImageNet transfer learning','pretrained_weights':'torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1','preprocessing':'224x224 edge-padded whole view and central close view; ImageNet normalization; training-only augmentation','selected_head':selected,'fresh_limit':lo,'spoil_limit':hi,'fresh_enabled':bool(gate),'threshold_selection':'Validation grid only; <=2% labeled spoiled marked fresh, <=5% labeled fresh marked spoiled on validation; maximize decision coverage. Scores are not food-safety probabilities.','release_gate':'Disable positive fresh-looking decisions if held-out any source false-fresh >10% (no threshold tuning on test).','counts':{'agml_raw':len(raw),'chen_single_object':len(ext),'binary_unique':len(binary),'ambiguous_normal':len(normal),'train':len(tr),'validation':len(va),'test':len(te),'training_views':int(trains.sum())},'split':split,'validation_candidates':candidates,'validation_policy':val_policy,'test_raw':raw_test,'test_policy':final,'test_by_source':bysource,'test_by_fruit':byfruit,'test_species_accuracy':test_species,'ambiguous_set_decisions':normal_stats,'same_split_rf_baseline':baseline,'sources':{'agml':'https://huggingface.co/datasets/Project-AgML/fresh_rotten_fruit_classification','chen':'https://github.com/zijianchen98/Fruit-freshness-detection-dataset'},'limitations':'Grouped internal holdout on two public sources; not a separate retailer field test. Acquisition sessions/fruit identities unavailable. Normal annotations are ambiguous; not binary accuracy labels. CAM evidence is not defect segmentation or food safety validation.','artifact_sha256':{f:hashlib.sha256((model_dir/f).read_bytes()).hexdigest() for f in ('vision_transfer.onnx','vision_transfer_heads.npz')}}
    (model_dir/'vision_transfer_meta.json').write_text(json.dumps(meta,indent=2))
    (a.work/'training_report.json').write_text(json.dumps(meta,indent=2))
    print('EXPORTED',meta['counts'],meta['test_raw'],meta['test_policy'],'fresh gate',gate,flush=True)
if __name__=='__main__':main()
