"""Replay independent detector on fixed split manifests; no photo is included in release."""
import sys,argparse,json,time,concurrent.futures
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image
from app.produce_detector import consistent_detect as detect
def work(item):
 r,path=item
 with Image.open(path) as im:ds=detect(im)
 return r['source'],r['key'],ds
def main():
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--workers',type=int,default=3);args=a.parse_args()
 rows={}
 for f in args.root.glob('*-records.json'):
  for r in json.loads(f.read_text()):rows[r['source'],r['key']]=str(args.root/'samples'/Path(r['path']).name)
 manifest=json.loads(Path('docs/produce_v4_split_manifest.json').read_text())
 jobs=[(r,rows[r['source'],r['key']]) for r in manifest if r['partition'] in ('validation','test','external','unknown_validation','unknown_test')]
 start=time.time();out=[]
 with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
  for i,entry in enumerate(pool.map(work,jobs,chunksize=16)):
   out.append(entry)
   if i%500==0:print(i,len(jobs),round(time.time()-start,1),flush=True)
 args.out.write_text(json.dumps(out));print('complete',len(out),time.time()-start,flush=True)
if __name__=='__main__':main()
