"""Recheck the *deployed* forecast model on the original chronological holdout."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import joblib
from app.ml import ROOT,features
from sklearn.metrics import mean_absolute_error,mean_squared_error
def evaluate():
    df=pd.read_csv(ROOT/'data'/'retail_benchmark.csv.gz',parse_dates=['dt'])
    bundle=joblib.load(ROOT/'models'/'forecast.joblib')
    xs=[];scales=[];actual=[];baseline=[]
    for _,g in df.groupby(['store_id','product_id']):
        g=g.sort_values('dt')
        a=g.sale_amount.to_numpy(float);days=g.dt.tolist();stock=g.stock_hour6_22_cnt.to_numpy()
        for i in range(max(28,len(a)-14),len(a)):
            if stock[i]>0:continue
            x,s=features(a[:i],days[i]);xs.append(x);scales.append(s);actual.append(a[i]);baseline.append(a[i-7:i].mean())
    actual=np.asarray(actual);pred=np.maximum(0,bundle['model'].predict(np.asarray(xs))*np.asarray(scales))
    if not len(actual) or not np.isfinite(pred).all():raise RuntimeError('Invalid forecast output')
    def metrics(p):
        return {'MAE':round(float(mean_absolute_error(actual,p)),4),'RMSE':round(float(mean_squared_error(actual,p)**.5),4),'WAPE':round(float(np.abs(actual-p).sum()/max(actual.sum(),.0001)*100),2)}
    return {'model':bundle['name'],'test_examples':len(actual),'model_metrics':metrics(pred),'baseline_metrics':metrics(baseline),
        'evaluation':'Original chronological one-step observed sales holdout; not independent field evaluation or seven-day backtest.'}
if __name__=='__main__':print(json.dumps(evaluate(),indent=2))
