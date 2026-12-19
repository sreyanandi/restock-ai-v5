"""Prepare secondary real identity-only photographs with overlap filtering and training-only crop augmentation."""
import argparse,io,json,hashlib,collections,sys
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np
from PIL import Image,ImageOps
NAMES=['apple','banana','beetroot','bell pepper','cabbage','capsicum','carrot','cauliflower','chilli pepper','corn','cucumber','eggplant','garlic','ginger','grapes','jalepeno','kiwi','lemon','lettuce','mango','onion','orange','paprika','pear','peas','pineapple','pomegranate','potato','raddish','soy beans','spinach','sweetcorn','sweetpotato','tomato','turnip','watermelon']
MAP={'capsicum':'bell pepper','grapes':'grape'}
def dhash(im):
 a=np.asarray(im.convert('L').resize((9,8)));return int.from_bytes(np.packbits((a[:,1:]>a[:,:-1]).flatten()).tobytes(),'big')
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--test',type=Path,required=True);a=p.parse_args()
 m=json.loads(Path('models/vision_produce_meta.json').read_text());produce=set(m['produce'])
 old=json.loads(Path('docs/produce_v4_split_manifest.json').read_text());sha=set(r['sha'] for r in old);bands=[collections.defaultdict(list) for _ in range(4)]
 def add(h):
  for k,b in enumerate(bands):b[(h>>(16*k))&65535].append(h)
 def near(h):return any((h^v).bit_count()<=3 for k,b in enumerate(bands) for v in b[(h>>(16*k))&65535])
 for r in old:add(int(r['dhash'],16))
 dest=a.root/'identity-samples';dest.mkdir(exist_ok=True);rows=[];stats=collections.Counter()
 # Test first: retain distinct test photographs; training cannot reuse them.
 for part,files in [('test',[a.test]),('train',sorted(a.root.glob('rec-train-*.parquet')))]:
  for f in files:
   i=0
   for b in pq.ParquetFile(f).iter_batches(batch_size=8):
    for row in b.to_pylist():
     idx=i;i+=1;sp=NAMES[int(row['label'])];sp=MAP.get(sp,sp)
     if sp not in produce:continue
     raw=row['image']['bytes'];s=hashlib.sha256(raw).hexdigest()
     try:
      with Image.open(io.BytesIO(raw)) as im:
       im.draft('RGB',(768,768));im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((384,384),Image.Resampling.LANCZOS)
       h=dhash(im)
       if s in sha or near(h):stats['duplicates']+=1;continue
       sha.add(s);add(h);key=f.name+':'+str(idx);path=dest/(hashlib.sha256(key.encode()).hexdigest()[:24]+'.jpg');im.save(path,quality=92)
       rows.append(dict(source='recognition-extra',key=key,species=sp,label=-1,partition=part,path=str(path),sha=s,dhash=format(h,'016x')))
       stats[part]+=1
     except (OSError,ValueError):stats['invalid']+=1
   print(f.name,stats,flush=True)
 (a.root/'identity-extra-records.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
