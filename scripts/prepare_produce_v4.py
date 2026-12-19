"""Acquire selected real labeled image files from locally downloaded source archives.
No synthetic images. Sample before splitting with a fixed seed; resize <=384 px.
"""
import argparse,collections,hashlib,io,json,random,re,tarfile,zipfile
from pathlib import Path
from PIL import Image,ImageOps
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',choices=['base','large'],required=True);a=p.parse_args()
 root=a.root;dest=root/'samples';dest.mkdir(exist_ok=True);rng=random.Random(401)
 records=[]
 def save(data,src,key,species,label,group,split=''):
  try:
   with Image.open(io.BytesIO(data)) as im:
    im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((384,384),Image.Resampling.LANCZOS)
    sha=hashlib.sha256(data).hexdigest();f=dest/(hashlib.sha256((src+key).encode()).hexdigest()[:24]+'.jpg');im.save(f,quality=92)
   records.append(dict(source=src,key=key,species=species,label=label,group=group,path=str(f),sha=sha,official=split))
  except (OSError,ValueError):pass
 if a.stage=='base':
  # Use all original AgML images.
  old=root.parent/'vision-v3'
  for r in json.loads((old/'raw-images/raw_manifest.json').read_text()):
   f=old/'raw-images'/r['file'];save(f.read_bytes(),'agml',str(r['row']),r['fruit'],r['label'],f"{r['fruit']}-{r['label']}-{int(r['row'])//10}")
  # Entire Chen source is held out; only the previous curated single-object manifest.
  for r in json.loads((old/'training-work/transfer_split_manifest.json').read_text()):
   if r['source']=='chen' and r['label'] in (0,1):
    f=old/'external-images'/(r['source_id']+'.jpg');save(f.read_bytes(),'chen',r['source_id'],r['fruit'],r['label'],r['source_id'],'external')
  with zipfile.ZipFile(root/'kaggle-small.zip') as z:
   names=set(z.namelist());classes=['fresh apple','fresh banana','fresh bellpepper','fresh carrot','fresh cucumber','fresh mango','fresh orange','fresh potato','rotten apple','rotten banana','rotten carrot','rotten cucumber','rotten mango','rotten orange','rotten potato','rotten tomato','rotten bellpepper']
   buckets=collections.defaultdict(list)
   for n in sorted(names):
    if '/images/' not in n or not n.lower().endswith('.jpg'):continue
    lab=n.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
    if lab not in names:continue
    lines=z.read(lab).decode().strip().splitlines()
    if len(lines)!=1:continue
    cls=int(lines[0].split()[0]);condition,species=classes[cls].split();species='bell pepper' if species=='bellpepper' else species
    stem=Path(n).name.split('.rf.')[0].lower()
    expected=('fresh' if condition=='fresh' else 'rotten')+species.replace('bell pepper','pepper')
    if not stem.startswith(expected):continue
    buckets[species,condition].append((n,stem))
   for (sp,cond),items in buckets.items():
    rng.shuffle(items)
    for n,stem in items[:240]:
     idx=re.search(r'\d+',stem);group=f'{sp}-{cond}-{int(idx.group())//10}' if idx else stem
     save(z.read(n),'roboflow',n,sp,int(cond=='rotten'),group)
  # Nonproduce rejection: eight ImageNette classes train/val/test, two unseen classes test only.
  with tarfile.open(root/'imagenette.tgz') as t:
   buckets=collections.defaultdict(list)
   for n in t.getmembers():
    parts=n.name.split('/')
    if len(parts)==4 and n.isfile() and n.name.lower().endswith(('.jpeg','.jpg')):buckets[parts[1],parts[2]].append(n)
   held={'n03417042','n03888257'}
   for (split,cls),items in buckets.items():
    rng.shuffle(items)
    if cls in held and split!='val':continue
    for n in items[:(100 if split=='train' else 65)]:
     save(t.extractfile(n).read(),'imagenette',n.name,'unknown',-1,cls+'-'+n.name,'unknown-test' if cls in held else ('unknown-train' if split=='train' else 'unknown-val'))
 else:
  with zipfile.ZipFile(root/'fruitquality.zip') as z:
   buckets=collections.defaultdict(list)
   for n in z.namelist():
    if not n.lower().endswith(('.jpg','.jpeg','.png','.webp')):continue
    parts=n.lower().split('/')
    # archive is inspected before this stage; only folder condition and type labels
    if len(parts)<3:continue
    sp,cond=parts[-3:-1]
    sp={'bellpepper':'bell pepper','bell_pepper':'bell pepper','pepper':'bell pepper','grapes':'grape','apples':'apple','bananas':'banana','oranges':'orange','potatoes':'potato','tomatoes':'tomato','cucumbers':'cucumber','carrots':'carrot'}.get(sp,sp.replace('_',' '))
    if cond not in ('fresh','rotten'):continue
    buckets[sp,cond].append(n)
   print('Large archive class counts',[(k,len(v)) for k,v in buckets.items()],flush=True)
   for (sp,cond),items in sorted(buckets.items()):
    rng.shuffle(items)
    for n in items[:240]:
     # group sequentially indexed filenames, reducing same-capture split leakage.
     stem=Path(n).stem.lower();stem=re.sub(r'(?i)(?:_aug\w*|_rot\w*|_flip\w*)$','',stem)
     m=re.search(r'(\d+)(?!.*\d)',stem)
     group=f'{sp}-{cond}-{stem[:m.start()]}-{int(m.group())//10}' if m else sp+'-'+cond+'-'+stem
     save(z.read(n),'fruitquality',n,sp,int(cond=='rotten'),group)
 (root/(a.stage+'-records.json')).write_text(json.dumps(records,indent=2))
 print('Prepared',len(records),collections.Counter((r['source'],r['species'],r['label']) for r in records),flush=True)
if __name__=='__main__':main()
