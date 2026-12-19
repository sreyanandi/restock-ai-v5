"""Private user photo regression. Provide a crop of only the produce image.
The private screenshot is not bundled. Resizes/crops are correlated cases,
not independent test photos, and were never used for model fitting."""
import argparse,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageEnhance
from app.produce_vision import inspect
p=argparse.ArgumentParser();p.add_argument('image',type=Path);p.add_argument('--other',nargs='*',type=Path,default=[]);p.add_argument('--report',type=Path,default=Path('docs/reported_apple_regression.json'));a=p.parse_args()
im=Image.open(a.image).convert('RGB')
samples=[('reported screenshot crop',im)]+[(q.name,Image.open(q).convert('RGB')) for q in a.other]
for size in [160,240,320,480,720,1024]:
 samples.append((f'resize {size}',im.resize((size,round(size*im.height/im.width)),Image.Resampling.LANCZOS)))
for quality in [45,60,75,90,95]:
 b=io.BytesIO();im.save(b,'JPEG',quality=quality);b.seek(0);samples.append((f'jpeg {quality}',Image.open(b).convert('RGB')))
for pad in [1,3,5,8]:
 samples.append((f'crop {pad} px',im.crop((pad,pad,im.width-pad,im.height-pad))))
for b in [.85,1.15]:samples.append((f'brightness {b}',ImageEnhance.Brightness(im).enhance(b)))
out=[]
for name,i in samples:
 r=inspect(i);o=dict(case=name,accepted=r['identified_produce'],predicted=(r['species'] or {}).get('predicted'),candidate=r.get('candidate_produce'),result=r['result'],spoilage=(r.get('condition_scores') or {}).get('visible_spoilage'),score=(r.get('species') or {}).get('score'));out.append(o);print(o)
 # For this known regression photo wrong identity is not acceptable,
 # and it must not be called fresh-looking; a provisional apple is correct.
 assert o['predicted']=='apple' and o['result']!='fresh-looking',o
a.report.write_text(json.dumps(out,indent=2))
