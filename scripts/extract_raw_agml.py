"""Extract the 3,200 original photographs from the four official raw Parquet shards.
Does not use augmented images; retains stable source row indices. pyarrow training-only.
"""
import argparse,io,hashlib,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image,ImageOps
import pyarrow.parquet as pq

def extract(task):
    path,offset,dest=task
    index=offset;rows=[]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            label=int(row['label']);fruit=str(row['fruit_type']).lower()
            raw=row['image']['bytes'];assert isinstance(raw,bytes)
            file=f'{fruit}_{label}_{index:04d}.jpg'
            with Image.open(io.BytesIO(raw)) as im:
                im.draft('RGB',(768,768));im=ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((384,384),Image.Resampling.LANCZOS);im.save(dest/file,quality=92)
            rows.append({'row':index,'fruit':fruit,'label':label,'file':file,'source_sha256':hashlib.sha256(raw).hexdigest()})
            index+=1
            if (index-offset)%200==0:print(f'{path.name}: {index-offset} extracted',flush=True)
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--parquet-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    files=sorted(args.parquet_dir.glob('*.parquet'));assert len(files)==4,'Expected four official raw shards'
    args.output.mkdir(parents=True,exist_ok=True)
    tasks=[];off=0
    for f in files:
        tasks.append((f,off,args.output));off+=pq.ParquetFile(f).metadata.num_rows
    assert off==3200
    with ProcessPoolExecutor(max_workers=4) as pool:records=[r for batch in pool.map(extract,tasks) for r in batch]
    assert len(records)==3200
    (args.output/'raw_manifest.json').write_text(json.dumps(records,indent=2))
    print('Extracted',len(records),'original labeled photographs',flush=True)
if __name__=='__main__':main()
