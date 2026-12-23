# Real card transaction benchmark (ULB / Worldline)

Separate real-data extension to the original IBM TabFormer synthetic EMR benchmark. Executed locally on 23 December 2026 with Spark 4.0.1 (four local worker threads), Java 21, Python 3.12, Hive/Derby and scikit-learn 1.8. No cloud deployment is claimed.

## Source and scope

[OpenML creditcard, data ID 1597](https://www.openml.org/search?id=1597&type=data) contains **284,807 real anonymized European card transactions**, including 492 labeled frauds, collected during two days in September 2013. The source attributes are 28 anonymized PCA components, amount, elapsed time, and the binary label. Card and merchant IDs are absent: this implementation cannot produce per-card or per-merchant histories. Raw records and feature tables are not included in this repository. Cite the ULB/Worldline dataset creators: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM, 2015.

## Execution and correctness

1. Convert ARFF to CSV without changing source values; hash the original file, ingest with Spark's explicit schema and validate timestamps, amounts, labels and row counts.
2. Aggregate per second, partition by hour, and widen each hourly partition with the previous hour's last 300 seconds. Spark range windows calculate **prior 60-second and 300-second counts and average transaction amounts**. Current-second transactions are excluded to avoid timestamp-tie look-ahead. Generate log amount and current amount divided by historical mean.
3. Write Parquet and publish a Hive external table. Validate the two historical counts and means, and the two amount transformations, independently against NumPy prefix sums for every transaction. Verify counts, fraud totals and non-null engineered features.
4. Compare a 29-feature baseline (PCA features + amount) with 35 features using the same fixed HistGradientBoosting specification, fit on the earliest 60% of records. The timestamp group boundaries remain disjoint. Evaluate both on the next 20% validation and the final 20% test without changing test fraud prevalence. Average precision (AP) is the area approximation for the precision-recall ranking; top 0.5% review budget is fixed before evaluation.

## Measured outcomes

| Metric | Value |
|---|---:|
| Real transactions | 284,807 |
| Labeled frauds | 492 |
| Engineered features | 6 |
| Spark build + Parquet write | 5.60 s |
| Hive row-count reconciliation | 284,807 rows, 492 frauds |
| Hive count + fraud sum query | 0.43 s |
| Full-data validation assertions | 7 passed |
| Boundary/peer/label-independence unit test | Passed |

| Held-out chronological test (56,963 rows; 75 frauds) | Baseline | Engineered |
|---|---:|---:|
| ROC-AUC | 0.9779 | 0.9667 |
| Average precision | 0.8007 | 0.7917 |
| Recall with 285 reviewed transactions | 88.0% | 82.7% |
| Fit time (local; one measurement) | 2.03 s | 2.30 s |

Validation AP is 0.7829 vs 0.7843. Despite that small validation gain, adding stream-wide features **did not improve** the chronological test. Prefer the baseline for this offline experiment; the feature pipeline is useful as an engineering and data-quality benchmark, not proof of fraud-model improvement. The provided PCA preprocessing provenance is incomplete, the test has only 75 frauds, and feature history is stream-wide over a fixed two-day public dataset. Timings are machine-specific and are not EMR or production guarantees.

See [results/results.json](results/results.json) for input checksum, exact metrics, time bounds, checks and execution environment. The existing 24.4M synthetic AWS EMR results remain a distinct experiment.

## Reproduce locally

Use Python 3.12 and Java 21.

```bash
cd real_data
python -m pip install -r requirements.txt
mkdir -p data
curl -fL https://www.openml.org/data/v1/download/1673544/creditcard.arff -o data/creditcard.arff
export SPARK_LOCAL_IP=127.0.0.1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python src/run_ulb.py --input data/creditcard.arff --output run_output
python -m pytest -q tests
```

The generated raw CSV, Parquet, local Hive metastore and results are in `run_output/`. Only code, documentation and aggregate metrics are versioned. A direct execution of the boundary test also succeeds without pytest:
```bash
python -c "import runpy; runpy.run_path('tests/test_ulb_features.py')['test_prior_windows_exclude_timestamp_peers_and_cross_hour']()"
```
