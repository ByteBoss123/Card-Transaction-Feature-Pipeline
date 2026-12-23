import sys
from pathlib import Path
import numpy as np
from pyspark.sql import SparkSession
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from run_ulb import stream_features, reference_check

def test_prior_windows_exclude_timestamp_peers_and_cross_hour():
    spark = (SparkSession.builder.master('local[2]').appName('RealCardWindowTest')
             .config('spark.ui.enabled','false').config('spark.sql.shuffle.partitions','4')
             .getOrCreate())
    try:
        rows=[(3299,1.,0),(3300,2.,1),(3599,4.,0),(3600,8.,0),(3600,16.,1),(3660,32.,0)]
        df=spark.createDataFrame(rows,['Time','Amount','Class'])
        result=stream_features(df).toPandas().sort_values(['Time','Amount'])
        reference_check(result)
        at_boundary=result[result.Time==3600]
        np.testing.assert_array_equal(at_boundary.count_prev300s,[2,2])
        np.testing.assert_array_equal(at_boundary.count_prev60s,[1,1])
        np.testing.assert_allclose(at_boundary.mean_amount_prev300s,[3.,3.])
        assert result[result.Time==3660].count_prev60s.item()==2
        # Features must not depend on the fraud label.
        changed=stream_features(df.withColumn('Class',1-df.Class)).drop('Class').toPandas().sort_values(['Time','Amount']).reset_index(drop=True)
        expected=result.drop(columns=['Class']).reset_index(drop=True)
        assert changed.equals(expected)
    finally:
        spark.stop()
