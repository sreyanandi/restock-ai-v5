import sys, pathlib, json, hashlib, datetime, warnings
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
from app.ml import features,ROOT
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error,mean_squared_error
import pyarrow.parquet as pq
source=pathlib.Path(sys.argv[1])
p=pq.ParquetFile(source)
# Select distributed complete row groups to cover a variety of store/product IDs.
indices=np.linspace(0,p.num_row_groups-1,min(65,p.num_row_groups),dtype=int)
cols=['store_id','product_id','dt','sale_amount','stock_hour6_22_cnt']
df=pd.concat([p.read_row_group(int(i),columns=cols).to_pandas() for i in indices],ignore_index=True)
df['dt']=pd.to_datetime(df.dt)
tr=[];te=[]; kept=[]
for (store,sku),g in df.groupby(['store_id','product_id']):
    g=g.sort_values('dt').drop_duplicates('dt')
    if len(g)<75:continue
    # Only consecutive observations; omit censored target days.
    if (g.dt.diff().dropna()!=pd.Timedelta(days=1)).any():continue
    vals=g.sale_amount.to_numpy(dtype=float); days=g.dt.tolist(); stock=g.stock_hour6_22_cnt.to_numpy()
    for i in range(28,len(g)):
        if stock[i]>0:continue
        x,s=features(vals[:i],days[i]); rec=(x, vals[i]/s,s,vals[i],np.mean(vals[i-7:i]))
        (tr if i<len(g)-14 else te).append(rec)
    kept.append(g)
if not tr or not te:raise RuntimeError('Insufficient complete series')
a,b,c,d,e=map(np.array,zip(*tr)); x,y,s,actual,base=map(np.array,zip(*te))
metrics={}
def score(name,pred):
    pred=np.maximum(pred,0); metrics[name]={'MAE':round(float(mean_absolute_error(actual,pred)),4),'RMSE':round(float(mean_squared_error(actual,pred)**.5),4),'WAPE':round(float(np.abs(actual-pred).sum()/max(actual.sum(),.0001)*100),2)}
score('7-day mean',base)
models={'Random Forest':RandomForestRegressor(n_estimators=70,max_depth=12,min_samples_leaf=5,n_jobs=2,random_state=42),'Gradient Boosting':HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=25,random_state=42),'Deep MLP':make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32,16),early_stopping=True,max_iter=100,random_state=42))}
for name,m in models.items():
    m.fit(a,b);score(name,m.predict(x)*s);print(name,metrics[name],flush=True)
# Runtime uses the best nonbaseline model only when enough history is available.
winner=min(models,key=lambda n:metrics[n]['MAE'])
joblib.dump({'model':models[winner],'name':winner},ROOT/'models'/'forecast.joblib',compress=3)
# Preserve source-derived slice, not full download.
out=pd.concat(kept).sort_values(['store_id','product_id','dt'])
out.to_csv(ROOT/'data'/'retail_benchmark.csv.gz',index=False,compression='gzip')
meta={'forecast':{'dataset':'Dingdong-Inc/FreshRetailNet-50K (CC BY 4.0)','source':'https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K','source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'method':'65 evenly spaced parquet row groups; complete contiguous series; last 14 dates per series held out; stockout target days excluded; history may contain censored sales. One-step observed-sales backtest, not latent demand or multi-step validation.','series':len(kept),'source_rows':len(out),'train_examples':len(tr),'test_examples':len(te),'metrics':metrics,'selected':winner,'baseline_beats_selected':metrics['7-day mean']['MAE']<metrics[winner]['MAE'],'trained_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}}
f=ROOT/'models'/'metrics.json'
old=json.loads(f.read_text()) if f.exists() else {};old.update(meta);f.write_text(json.dumps(old,indent=2))
print(meta,flush=True)
