# Final revision — graph-propagated IoT intrusion detection
**Aziza Kutmyrza · Aruzhan Kuat · Narxoz University · Paper P375**

This additive final-exam revision preserves the original coursework and replaces its experimental claims with a documented, runnable feasibility benchmark. The included results are **synthetic only**, not BoT-IoT measurements. The original BoT-IoT subset and raw run logs were not available; the old numbers are not carried forward as verified results. Quantum inference is not implemented and is not evaluated. The graph model is fixed SGC-style propagation plus a trained logistic head, not a fully trainable GNN.

## Reproduce the included experiment
From the repository root:

```bash
cd final_revision
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_benchmark
python run_all.py --out results/reproduction
python verify_reference.py
```

Tested with Python 3.13.5 and the pinned versions in requirements.txt. The bundled `results/synthetic/` is the reference run used by the revised manuscript; keep it unchanged. Class counts and classification metrics should match on the same software environment; latency and RSS vary with hardware, OS and load. The benchmark creates all data from seed 42 and never sends network traffic. The repeated reference check passed: data hash, class counts, per-fold classification scores and individual predictions matched. See `results/reproducibility.log`. The supplied logs and predictions are raw artifacts; no pretrained weights are necessary because each fold trains deterministically.

## Docker (target emulation, not yet executed for the reference results)
From `final_revision/`, build and run:

```bash
docker build -t iot-final .
docker run --rm --cpus=1 --memory=512m -v "${PWD}/docker_results:/app/results" iot-final python run_all.py --out results/synthetic
```

The reference results were measured on a Linux cloud container with cgroup limits of 4 CPU equivalents and 4 GiB RAM, BLAS thread count 1; they are not the Docker target results. Run the Docker command locally or use the included GitHub Actions workflow after upload. Do not replace the paper's hardware claims with Docker claims without a successful new run and updated tables. Docker build/run is unverified here.

## Optional evaluation on real BoT-IoT data (not executed in the reference run)
1. Download the official full-feature 5% CSVs from https://research.unsw.edu.au/projects/bot-iot-dataset (not the reduced-feature variant without timestamps). Keep raw files private/local in `data/raw/`. Read the dataset terms and cite Koroniotis et al. (2019).
2. The importer expects `stime,saddr,daddr,dur,pkts,bytes,rate,attack,category,subcategory`. It reads CSVs in chunks, drops invalid rows, samples up to 2,000 valid records per category/subcategory with a seeded random priority, deduplicates sampled records, replaces endpoint strings with tokens, and records input hashes and class counts. Category/subcategory combinations are **subtypes**, not automatically distinct independent attack families. The official taxonomy is not the synthetic scenario naming scheme.

```bash
python prepare_data.py --input "data/raw/*.csv" --output data/bot_iot.csv --cap 2000
python run_all.py --csv data/bot_iot.csv --out results/bot_iot
```

This mode accepts a normalized CSV too: timestamp, src_ip, dst_ip, duration, pkts, bytes, rate, label (0/1), family. The import routine was tested on a small artificial CSV with the same schema, not the actual UNSW files. Real-data results require a separate run; check class counts, source taxonomy and protocol before interpretation. Keep normalized real flows and row-level outputs private unless the dataset terms permit their release; publish aggregate tables, input hashes, configuration and a lawful reproducible download procedure instead.

## Method and measurement
- One sorted input table per partition; 60/40 chronological benign split; one held-out attack subtype per fold. No train/test graph edges; scaler and quantization scales fitted on train only. Test graph uses within-batch context, so this is an offline held-out-subtype proxy, not proof of causal online detection.
- Non-overlapping blocks of up to 1,000 chronological rows. Undirected edges link consecutive flows sharing either endpoint; add self-loops and symmetric normalization. All blocks are processed, including the remainder.
- Flat-LR (0 hops), Random Forest (50 trees, max depth 10, min leaf 2), Graph-1hop, Graph-FP32 (2 hops) and Graph-INT8 (same FP32 coefficients quantized after training). LR C=1, lbfgs, max_iter=1000. Fixed per-tensor symmetric scale: max absolute value / 127, clipping to [-127,127]; training propagated features supply activation scale. INT32 multiply/accumulate, FP32 bias and dequantization. NumPy implementation is not a hardware-optimized INT8 kernel.
- Timing covers standardization, graph building, propagation and head prediction on pre-sorted in-memory data, including INT8 activation quantization/dequantization. Excludes capture, disk I/O, sorting, waiting for batches and training. 3 warmups, 30 repeats, seeded randomized model order; same test batch per fold. Report median and IQR per fold; aggregate equal-weight fold medians.
- RSS sampled approximately every 1 ms in a shared process; not an isolated peak and may miss brief spikes. Python heap measured separately using tracemalloc. Raw weight bytes, numeric head payload including scales/bias, and pickle bytes including the scaler and model metadata are reported separately. Pickle sizes are environment-specific; never load untrusted pickle files.
- Report attack-class F1, macro-F1, precision, unseen-subtype recall and benign FPR. No confirmatory p-value: folds share training observations and benign test rows, and synthetic scenarios do not validate real attacks. Report paired fold effects and original numeric thresholds, not post-hoc significance.

## Output files
`dataset_counts.csv`, `per_fold.csv`, `predictions.csv`, `timing_raw.csv`, `latency_by_fold.csv`, `summary.csv`, `paired_effects.csv`, `guardrails.csv`, `environment.json`, `statistics_note.txt`, `f1.png/pdf`, `latency.png/pdf`. The reference run also includes `results/run.log` and `results/tests.log`.

Paper and point-by-point responses are in `paper/` and `docs/`. Read them before the defense. A real-data run and independently verified 1-CPU/512-MB target execution remain outstanding. The study is a feasibility benchmark, not a production IDS claim.
