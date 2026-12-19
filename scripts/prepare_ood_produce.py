"""Separate identity-only vegetables and fruit, used as out-of-scope negatives.
No freshness annotation is inferred. Entire species assigned to one OOD partition."""
import argparse,json,hashlib,io
from pathlib import Path
from PIL import Image,ImageOps
import pyarrow.parquet as pq
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root;out=root/'samples';out.mkdir(exist_ok=True)
names=['apple','banana','beetroot','bell pepper','cabbage','capsicum','carrot','cauliflower','chilli pepper','corn','cucumber','eggplant','garlic','ginger','grapes','jalepeno','kiwi','lemon','lettuce','mango','onion','orange','paprika','pear','peas','pineapple','pomegranate','potato','raddish','soy beans','spinach','sweetcorn','sweetpotato','tomato','turnip','watermelon']
train={'beetroot','cabbage','garlic','kiwi','onion','pineapple','sweetpotato'}
val={'cauliflower','eggplant','lemon','lettuce','peas','watermelon'}
test={'chilli pepper','corn','ginger','jalepeno','pear','raddish','soy beans','spinach','sweetcorn','turnip'}
records=[];idx=0
for batch in pq.ParquetFile(root/'unknown-produce.parquet').iter_batches(batch_size=8):
 for row in batch.to_pylist():
  i=idx;idx+=1;sp=names[int(row['label'])]
  if sp not in train|val|test:continue
  raw=row['image']['bytes']
  try:
   with Image.open(io.BytesIO(raw)) as im:
    im.draft('RGB',(768,768));im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((384,384),Image.Resampling.LANCZOS)
    f=out/f'ood-produce-{i}.jpg';im.save(f,quality=92)
   records.append(dict(source='ood-produce',key=str(i),species=sp,label=-1,group=sp+'-'+str(i//10),path=str(f),sha=hashlib.sha256(raw).hexdigest(),official='unknown-train' if sp in train else 'unknown-val' if sp in val else 'unknown-test'))
  except (OSError,ValueError):pass
(root/'ood-produce-records.json').write_text(json.dumps(records,indent=2));print('Prepared OOD',len(records),flush=True)
