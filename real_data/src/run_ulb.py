"""Real ULB/Worldline card transaction feature benchmark. Local Spark + Hive.
No source data is distributed. No card IDs: windows are stream-wide, not per-card.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, Window, functions as F, types as T
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score
import sklearn, pyspark

RAW_COLS = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
BASE = [f'V{i}' for i in range(1,29)] + ['Amount']
ENGINEERED = ['amount_log', 'count_prev60s', 'count_prev300s', 'mean_amount_prev60s', 'mean_amount_prev300s', 'amount_to_mean300s']
SOURCE = 'https://www.openml.org/data/v1/download/1673544/creditcard.arff'


def convert_arff(source: Path, target: Path):
    h = hashlib.sha256()
    with source.open('rb') as inp, target.open('wb') as out:
        cols = []
        for line in inp:
            h.update(line)
            if line.lower().startswith(b'@attribute '):
                cols.append(line.decode().split()[1])
            if line.strip().lower() == b'@data':
                break
        if cols != RAW_COLS:
            raise ValueError(f'Unexpected ARFF columns: {cols}')
        out.write((','.join(cols)+'\n').encode())
        for line in inp:
            h.update(line)
            out.write(line)
    return h.hexdigest()


def stream_features(df):
    # Aggregate transactions per second; each second sees only prior seconds.
    # Replicate the last 300 seconds of each hour into the next partition (halo)
    # so the 60s/300s trailing windows are exact across hour boundaries.
    sec = df.groupBy('Time').agg(F.count('*').alias('n'),F.sum('Amount').alias('s'))
    own = sec.withColumn('bucket', F.floor(F.col('Time')/3600)).withColumn('halo', F.lit(False))
    halo = own.filter(F.pmod('Time', F.lit(3600)) >= 3300).withColumn('bucket',F.col('bucket')+1).withColumn('halo',F.lit(True))
    work = own.unionByName(halo)
    for seconds in (60,300):
        w = Window.partitionBy('bucket').orderBy('Time').rangeBetween(-seconds,-1)
        work = work.withColumn(f'count_prev{seconds}s', F.coalesce(F.sum('n').over(w),F.lit(0)))
        work = work.withColumn(f'sum_prev{seconds}s',F.coalesce(F.sum('s').over(w),F.lit(0.0)))
        work = work.withColumn(f'mean_amount_prev{seconds}s', F.when(F.col(f'count_prev{seconds}s')>0,F.col(f'sum_prev{seconds}s')/F.col(f'count_prev{seconds}s')).otherwise(F.lit(0.0)))
    hist = work.filter(~F.col('halo')).select('Time','count_prev60s','count_prev300s','mean_amount_prev60s','mean_amount_prev300s')
    return df.join(hist, 'Time', 'inner').withColumn('amount_log',F.log1p('Amount')).withColumn('amount_to_mean300s', F.when(F.col('mean_amount_prev300s')>0,F.col('Amount')/F.col('mean_amount_prev300s')).otherwise(F.lit(0.0)))


def reference_check(pdf):
    # Independent prefix-sum oracle, all rows, with strict earlier timestamps.
    grouped = pdf.groupby('Time',sort=True)['Amount'].agg(['count','sum'])
    t = grouped.index.to_numpy(); n = np.r_[0,grouped['count'].cumsum().to_numpy()]; s=np.r_[0.,grouped['sum'].cumsum().to_numpy()]
    pos = np.searchsorted(t,pdf.Time.to_numpy(),side='left')
    checks = {}
    for window in (60,300):
        start = np.searchsorted(t,pdf.Time.to_numpy()-window,side='left')
        count=n[pos]-n[start]; total=s[pos]-s[start]; mean=np.divide(total,count,out=np.zeros_like(total),where=count>0)
        np.testing.assert_array_equal(pdf[f'count_prev{window}s'].to_numpy(), count)
        np.testing.assert_allclose(pdf[f'mean_amount_prev{window}s'].to_numpy(),mean,rtol=1e-8,atol=1e-8)
        checks[f'{window}s_counts_and_means_match_numpy_all_rows']=True
    np.testing.assert_allclose(pdf.amount_log,np.log1p(pdf.Amount))
    expected_ratio=np.divide(pdf.Amount,pdf.mean_amount_prev300s,out=np.zeros(len(pdf)),where=pdf.mean_amount_prev300s>0)
    np.testing.assert_allclose(pdf.amount_to_mean300s,expected_ratio)
    checks['amount_transforms_match_numpy_all_rows']=True
    return checks


def metrics(y, proba):
    # AP at natural prevalence; fixed budget, no test threshold tuning.
    k=max(1,int(np.ceil(len(y)*0.005))); idx=np.argsort(-proba,kind='stable')[:k]; pred=np.zeros(len(y),int); pred[idx]=1
    return dict(roc_auc=float(roc_auc_score(y,proba)),average_precision=float(average_precision_score(y,proba)),review_budget=k,precision_at_budget=float(precision_score(y,pred,zero_division=0)),recall_at_budget=float(recall_score(y,pred,zero_division=0)))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--master',default='local[4]'); a=p.parse_args()
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    csv=out/'raw_converted.csv'; raw_sha=convert_arff(a.input,csv)
    os.environ.setdefault('SPARK_LOCAL_IP','127.0.0.1')
    spark=(SparkSession.builder.master(a.master).appName('RealCardTxnULB').config('spark.sql.shuffle.partitions','24').config('spark.sql.warehouse.dir',str(out/'warehouse')).config('spark.driver.memory','4g').config('spark.driver.extraJavaOptions',f'-Dderby.system.home={out / "derby"}').config('spark.ui.enabled','false').enableHiveSupport().getOrCreate())
    spark.sparkContext.setLogLevel('WARN')
    start=time.perf_counter()
    schema=T.StructType([T.StructField(c,T.IntegerType() if c=='Class' else T.DoubleType(),True) for c in RAW_COLS])
    df=spark.read.option('header',True).option('mode','FAILFAST').option('quote', "'").schema(schema).csv(str(csv)).cache()
    assert df.filter((F.col('Time') < 0) | (F.col('Time') != F.floor('Time'))).count()==0
    df=df.withColumn('Time', F.col('Time').cast('long')).cache()
    profile=df.agg(F.count('*').alias('rows'),F.sum('Class').alias('fraud'),F.min('Time').alias('min_time'),F.max('Time').alias('max_time'),F.min('Amount').alias('min_amount')).first().asDict()
    assert profile['rows']==284807 and profile['fraud']==492 and profile['min_amount']>=0,profile
    assert df.filter('Class NOT IN (0, 1)').count()==0
    assert df.filter(' OR '.join(f'`{c}` IS NULL' for c in RAW_COLS)).count()==0
    ingest_s=time.perf_counter()-start
    start=time.perf_counter()
    feat=stream_features(df)
    feat.write.mode('overwrite').parquet(str(out/'features'))
    feature_s=time.perf_counter()-start
    f=spark.read.parquet(str(out/'features'))
    assert f.count()==profile['rows']
    assert f.agg(F.sum('Class')).first()[0]==profile['fraud']
    assert f.filter(' OR '.join(f'`{c}` IS NULL' for c in ENGINEERED)).count()==0
    # Hive-compatible external table, backed by the generated Parquet.
    spark.sql('CREATE DATABASE IF NOT EXISTS real_card_txn')
    spark.sql('DROP TABLE IF EXISTS real_card_txn.features')
    spark.sql(f"CREATE TABLE real_card_txn.features USING PARQUET LOCATION '{(out/'features').as_uri()}'")
    start=time.perf_counter(); hive=spark.sql('SELECT COUNT(*) AS row_count, SUM(Class) AS fraud_count FROM real_card_txn.features').first().asDict(); hive_s=time.perf_counter()-start
    assert hive['row_count']==profile['rows'] and hive['fraud_count']==profile['fraud']
    pdf=f.toPandas().sort_values(['Time']+BASE,kind='stable').reset_index(drop=True)
    checks=reference_check(pdf)
    checks.update({'row_and_fraud_counts_preserved':True,'no_null_features':True,'hive_count_reconciled':True,'binary_class_and_nonnegative_amount':True})
    spark.stop()
    # Chronological timestamp groups, no random resampling or oversampling.
    cut1,cut2=[int(pdf.Time.quantile(x)) for x in (.6,.8)]
    masks=[pdf.Time<cut1,(pdf.Time>=cut1)&(pdf.Time<cut2),pdf.Time>=cut2]
    partitions={name:{'rows':int(m.sum()),'fraud':int(pdf.loc[m,'Class'].sum()),'time_min':int(pdf.loc[m,'Time'].min()),'time_max':int(pdf.loc[m,'Time'].max())} for name,m in zip(('train','validation','test'),masks)}
    assert all(0<v['fraud']<v['rows'] for v in partitions.values())
    model_results={}
    for name,cols in [('baseline',BASE),('engineered',BASE+ENGINEERED)]:
        train,val,test=[pdf.loc[m,cols].to_numpy() for m in masks]; ys=[pdf.loc[m,'Class'].to_numpy() for m in masks]
        clf=HistGradientBoostingClassifier(max_iter=150,learning_rate=.08,max_leaf_nodes=31,min_samples_leaf=20,l2_regularization=1.,class_weight='balanced',early_stopping=False,random_state=42)
        s=time.perf_counter(); clf.fit(train,ys[0]); fit_s=time.perf_counter()-s
        model_results[name]={'feature_count':len(cols),'fit_seconds':fit_s,'validation':metrics(ys[1],clf.predict_proba(val)[:,1]),'test':metrics(ys[2],clf.predict_proba(test)[:,1])}
    res={'dataset':{'source':SOURCE,'sha256':raw_sha,**profile,'bytes':a.input.stat().st_size,'real_anonymized':True},'environment':{'spark':pyspark.__version__,'sklearn':sklearn.__version__,'python':platform.python_version(),'master':a.master,'catalog':'local Hive/Derby','cpu_count':os.cpu_count(),'cloud_run':False},'engineered_columns':ENGINEERED,'checks':checks,'timings_seconds':{'ingest_and_validate':ingest_s,'feature_build_write':feature_s,'hive_count':hive_s},'hive_counts':hive,'split_cutoffs':{'validation_time':cut1,'test_time':cut2},'partitions':partitions,'models':model_results,'limitations':['PCA inputs supplied by dataset publisher; cannot establish preprocessing fit scope','No card or merchant IDs; windows are global transaction stream, not per-card','Historical offline replay, not production or AWS EMR','No training-speed improvement claim; same model specification, added features evaluated vs baseline']}
    (out/'results.json').write_text(json.dumps(res,indent=2)+'\n'); print(json.dumps(res,indent=2))

if __name__=='__main__': main()
