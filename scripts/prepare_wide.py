"""Build additional real-image manifest. Preserve old splits. Group similar
acquisitions and discard questionable condition labels, never infer freshness
from identity. No original photographs are redistributed in the app archive."""
import argparse,collections,hashlib,io,json,re,random,sys
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np,pyarrow.parquet as pq
NAMES=['apple','banana','beetroot','bell pepper','cabbage','capsicum','carrot','cauliflower','chilli pepper','corn','cucumber','eggplant','garlic','ginger','grapes','jalepeno','kiwi','lemon','lettuce','mango','onion','orange','paprika','pear','peas','pineapple','pomegranate','potato','raddish','soy beans','spinach','sweetcorn','sweetpotato','tomato','turnip','watermelon']
ALIASES={'capsicum':'bell pepper','grapes':'grape','raddish':'radish','eggplant':'brinjal','jalepeno':'chilli pepper','sweetcorn':'corn','sweetpotato':'sweet potato','soy beans':'soybean'}
VEG={'Bean':'green bean','Bitter_Gourd':'bitter gourd','Bottle_Gourd':'bottle gourd','Brinjal':'brinjal','Broccoli':'broccoli','Cabbage':'cabbage','Cauliflower':'cauliflower','Papaya':'papaya','Pumpkin':'pumpkin','Radish':'radish'}
FRUIT={'Avocado':'avocado','Cherry':'cherry','Kaki':'persimmon','Peach':'peach','Pitahaya':'dragon fruit','Plum':'plum','Carambola':'unknown','Lychee':'unknown','Raspberry':'unknown'}
def dhash(im):
 a=np.asarray(im.convert('L').resize((9,8)));return int.from_bytes(np.packbits((a[:,1:]>a[:,:-1]).flatten()).tobytes(),'big')
def stable(s):return int(hashlib.sha256(s.encode()).hexdigest(),16)
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--recognition',type=Path,required=True);p.add_argument('--recognition-test',type=Path,required=True);a=p.parse_args()
 root=a.root;out=root/'prepared';out.mkdir(exist_ok=True)
 groups=[collections.defaultdict(list) for _ in range(4)]
 sha=set();rows=[];stats=collections.Counter();rng=random.Random(531)
 def remember(h):
  for k,b in enumerate(groups):b[(h>>(k*16))&65535].append(h)
 def near(h):return any((h^v).bit_count()<=3 for k,b in enumerate(groups) for v in b[(h>>(k*16))&65535])
 old=json.loads(Path('docs/produce_v4_split_manifest.json').read_text())
 for r in old:
  if r['source']=='ood-produce':continue # now known labels for that source
  sha.add(r['sha']);remember(int(r['dhash'],16))
 def add(raw,source,key,sp,label,group,part):
  try:
   s=hashlib.sha256(raw).hexdigest()
   if s in sha:stats['duplicates']+=1;return
   with Image.open(io.BytesIO(raw)) as im:
    im.draft('RGB',(768,768));im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((384,384),Image.Resampling.LANCZOS);h=dhash(im)
    if near(h):stats['duplicates']+=1;return
    path=out/(hashlib.sha256((source+'|'+key).encode()).hexdigest()[:24]+'.jpg');im.save(path,quality=90)
   sha.add(s);remember(h);rows.append(dict(source=source,key=key,species=sp,label=label,group=group,partition=part,path=str(path.resolve()),sha=s,dhash=format(h,'016x')));stats[source]+=1
  except (OSError,ValueError):stats['invalid']+=1
 # Process test first within recognition; official test identities have never
 # been used as known positives in the original V4 condition heads.
 for part,files in [('test',[a.recognition_test]),('train',sorted(a.recognition.glob('rec-train-*.parquet')))]:
  for f in files:
   i=0
   for b in pq.ParquetFile(f).iter_batches(batch_size=8):
    for row in b.to_pylist():
     idx=i;i+=1;sp=NAMES[int(row['label'])]
     if sp=='paprika':continue
     sp=ALIASES.get(sp,sp);key=f.name+':'+str(idx)
     split=part if part=='test' else ('validation' if stable(key)%5==0 else 'train')
     add(row['image']['bytes'],'recognition',key,sp,-1,sp+'-'+str(idx//10),split)
   print(f.name,dict(stats),flush=True)
 # New condition-labelled sets. Restrict to categories with plausible
 # multiple captures and both labels; mislabeled Pear and sequential
 # single-fruit time-lapse classes are not used for condition.
 condition_buckets=collections.defaultdict(list)
 for pth in (root/'freshness44-samples').rglob('*'):
  if not pth.is_file() or pth.suffix.lower() not in ('.jpg','.jpeg','.png','.webp'):continue
  cat=pth.parent.name;name,l=cat.rsplit('_',1)
  if name not in ('Lime','Bitter_Gourd'):continue
  sp={'Lime':'lime','Bitter_Gourd':'bitter gourd'}[name];label=int(l=='Rotten')
  base=re.split(r'\.(?:jpg|png|jpeg)_',pth.name,flags=re.I)[0];date=re.search(r'20\d{6}',base)
  # Date grouping for same capture sessions. For bitter gourd, augmentations
  # of the same photograph are reduced to one original group; very few groups.
  group=(date.group() if date else base.split('.')[0])
  if name=='Bitter_Gourd':continue # only 8 fresh original base filenames, insufficient independent groups
  condition_buckets['freshness44',sp,label].append((pth,group))
 for pth in (root/'freshness50-samples').rglob('*'):
  if not pth.is_file():continue
  name,l=pth.parent.name.rsplit('_',1)
  if name not in ('Lemon','Lulo','Tamarillo'):continue
  n=int(re.search(r'(\d+)\.',pth.name).group(1));sp=name.lower();label=int(l=='Rotten')
  condition_buckets['freshness50',sp,label].append((pth,'sequence-'+str(n//40)))
 for pth in (root/'okra-samples').rglob('*'):
  if not pth.is_file():continue
  n=int(re.search(r'(\d+)\.',pth.name).group(1));label=int('rotten' in pth.parent.name)
  condition_buckets['okra','okra',label].append((pth,'sequence-'+str(n//24)))
 for (source,sp,label),items in sorted(condition_buckets.items()):
  grouped=collections.defaultdict(list)
  for f,g in items:grouped[g].append(f)
  keys=sorted(grouped);rng.shuffle(keys);n=len(keys);print('condition groups',source,sp,label,n,flush=True)
  # Every original group is assigned together. Ensure nonempty partitions.
  if n<5:continue
  v=max(1,round(n*.2));t=max(1,round(n*.2))
  assignments={g:'test' if i<t else 'validation' if i<t+v else 'train' for i,g in enumerate(keys)}
  for g in sorted(keys,key=lambda x:{'test':0,'validation':1,'train':2}[assignments[x]]):
   fs=grouped[g];rng.shuffle(fs)
   for f in fs[:min(30,len(fs))]:add(f.read_bytes(),source,str(f.relative_to(root)),sp,label,g,assignments[g])
 print('conditions complete',dict(stats),flush=True)
 # Natural vegetable images. Use official split, sampled max per species.
 for fold in ['test','validation','train']:
  for k,sp in VEG.items():
   d=root/'vegetables-samples'/'Vegetable Images'/fold/k
   if not d.exists():continue
   fs=sorted(d.glob('*'));rng.shuffle(fs)
   for f in fs[:240 if fold=='train' else 100]:
    if f.is_file():add(f.read_bytes(),'vegetables',str(f.relative_to(root)),sp,-1,k+'-'+f.stem,fold)
 print('vegetables complete',dict(stats),flush=True)
 # Fruits360: official heldout fruit images, approximate group by image sequence.
 # Use only identity labels, never claim fresh because the photo looks clean.
 base=root/'fruit360-samples'/'fruits-360_100x100'/'fruits-360'
 for fold in ['Test','Training']:
  for d in sorted((base/fold).glob('*')):
   if not d.is_dir():continue
   species=FRUIT.get(d.name.split()[0])
   if not species:continue
   files=sorted(d.glob('*'));rng.shuffle(files)
   for f in files[:220 if fold=='Training' else 110]:
    if not f.is_file():continue
    if species=='unknown':
     part='unknown_train' if d.name.startswith('Carambola') else 'unknown_validation' if d.name.startswith('Raspberry') else 'unknown_test'
    elif fold=='Test':part='test'
    else:part='validation' if stable(d.name+'/'+str(int(re.search(r'\d+',f.name).group())//30))%5==0 else 'train'
    add(f.read_bytes(),'fruit360',str(f.relative_to(root)),species,-1,d.name,part)
 print('DONE',dict(stats),flush=True);(root/'wide-records.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
