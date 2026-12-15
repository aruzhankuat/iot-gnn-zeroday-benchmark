# Final Exam — Paper P375

**Graph-Propagated IoT Intrusion Detection**  
Aziza Kutmyrza · Aruzhan Kuat · Narxoz University

This repository compares Flat-LR, Random Forest, Graph-1hop, Graph-FP32 and Graph-INT8 using fixed graph propagation and held-out attack subtype evaluation (LOAO). The graph model is not a fully trainable GNN; quantum inference is not implemented.

## Results

- Synthetic reference: 7,200 flows, six artificial scenarios; GitHub Actions previously verified the deterministic reference outputs.
- BoT-IoT extension: all four full-feature 5% CSVs (3,668,522 valid records), a seeded sample of 14,961 flows, ten attack subtype holdouts and initially five timed repetitions per model and fold. A separate full 30-repeat rerun matched all 81,970 predictions and 50 fold/model metric sets (1,500 timed calls); independent rerunning of the importer yielded byte-identical normalized data and provenance.
- Random Forest achieves BoT-IoT F1 0.9300, versus 0.8108 for both Graph-FP32 and Graph-INT8. INT8 reduces raw weight bytes by 75% but the full numeric head by 20%; measured processing latency increases by 0.053% in the 30-repeat run (6.1% in the earlier five-repeat run). Neither hypothesis is confirmed.

## Run the synthetic reference

Python 3.13.5; run commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_benchmark
python run_all.py --out results/reproduction
python verify_reference.py
```

## Constrained Docker benchmark (synthetic)

[GitHub Actions run 49624264935](https://github.com/aruzhankuat/iot-gnn-zeroday-benchmark/actions/runs/49624264935) passed all three unit tests and exact reference classification checks. The CPU quota was one CPU, memory limit 512 MiB, cgroup memory peak 133.35 MiB, and OOM kills zero. With 30 repeats per fold/model, Graph-FP32 and Graph-INT8 processing latency was 8.7814 and 8.8186 ms/batch, respectively (1,872 flows); F1 was 0.8028 and 0.8008. See [Docker log](results/docker/docker.log), [environment](results/docker/environment.json) and [summary](results/docker/summary.csv). Cgroup memory peak is not process RSS. The separate BoT-IoT Docker verification is documented below.

## Constrained Docker benchmark (BoT-IoT)

The private GitHub Actions run passed with one CPU, 512 MiB RAM, zero swap, and zero OOM events or kills. Peak cgroup memory was 143,777,792 bytes (137.12 MiB). All three unit tests, data SHA-256, class counts, per-fold metrics and prediction digest matched the reference. There were 1,500 timed calls (30 per model and fold). FP32/INT8 latency was 7.9722/8.0031 ms per batch (+0.39%); F1 was 0.8108 for both. See [log](results/bot_iot_docker/docker.log), [summary](results/bot_iot_docker/summary.csv) and [environment](results/bot_iot_docker/environment.json).

To reproduce locally after preparing the normalized data, use Bash and Docker from the repository root:

```bash
mkdir -p input output
cp data/bot_iot.csv input/
docker build -t p375-bot-iot .
set -o pipefail

docker run --rm --cpus=1 --memory=512m --memory-swap=512m \
  -v "$PWD/input:/app/input:ro" \
  -v "$PWD/results/bot_iot:/app/reference:ro" \
  -v "$PWD/output:/app/output" \
  -v "$PWD/run_docker_check.sh:/app/run_docker_check.sh:ro" \
  p375-bot-iot sh /app/run_docker_check.sh 2>&1 | tee output/docker.log
```

Keep input and output private. The script removes individual predictions after successful verification; a failed run may leave them on disk. This is not physical-device validation.

## Reproduce the BoT-IoT extension

Download the four full-feature 5% CSVs from the [official UNSW dataset page](https://research.unsw.edu.au/projects/bot-iot-dataset) and place them locally under `data/raw/`. Do not publish raw or normalized real-data rows. Compare input hashes with [dataset provenance](results/bot_iot/dataset_provenance.json).

```bash
python prepare_data.py --input "data/raw/*.csv" --output data/bot_iot.csv --cap 2000
python run_all.py --csv data/bot_iot.csv --out results/bot_iot_reproduction --repeats 30
python verify_bot_iot.py --candidate results/bot_iot_reproduction
```

Keep the published `results/bot_iot/` and `results/synthetic/` references unchanged. The real-data output directory includes individual predictions; keep it private. Run `python verify_bot_iot.py --candidate results/bot_iot_reproduction` to compare the input hash, fold metrics and prediction digest without publishing individual predictions. Timing and RSS depend on hardware and workload. The synthetic `verify_reference.py` defaults must not be used as a comparison against BoT-IoT.

To regenerate the cross-dataset F1 figure using the saved reference summaries: `python compare_results.py`.

## Project materials

- [Final IEEE Paper](paper/Final_Paper.pdf)
- [Response to Reviewers](docs/RESPONSE_TO_REVIEWERS.md)
- [Results report](docs/RESULTS_REPORT.md)
- [Synthetic reference summary](results/synthetic/summary.csv)
- [BoT-IoT summary](results/bot_iot/summary.csv)
- [BoT-IoT aggregate outputs](results/bot_iot/)
- [GitHub Actions](https://github.com/aruzhankuat/iot-gnn-zeroday-benchmark/actions)

## Method and limitations

Seed 42; up to 2,000 sampled rows per category/subcategory; chronological 60/40 benign split; separate train/test graphs; scaler and INT8 calibration fitted on train only; consecutive endpoint links in blocks of up to 1,000 sorted rows; zero/one/two hops. Timing includes scaling, graph building, propagation and prediction, excludes capture, sorting, disk I/O, waiting and training. Three warmups; 30 repeats on synthetic data and the final BoT-IoT rerun. The original five-repeat BoT-IoT run is preserved separately. No independent-fold p-value is claimed. Ten subtypes are not ten independent attack families. Class imbalance, within-batch future context and capture-session dependence limit generalization. Both Docker runs are verified under a one-CPU quota and 512 MiB memory limit. Same-input BoT-IoT classification reproducibility passed (81,970 predictions; 50 fold/model checks). Raw-data re-preparation and full 30-repeat timing are verified. Constrained BoT-IoT execution passed; physical edge-device validation remains unverified.

## Recorded-data classification verification

See [verification report](results/bot_iot/classification_verification.json), [per-fold checks](results/bot_iot/classification_check.csv) and [reference hashes](results/bot_iot/classification_reference.json). The verification retrained the models with the same normalized CSV. The subsequent 30-repeat rerun and raw preparation also passed; see [verification](results/bot_iot_30/reproduction_verification.json), [summary](results/bot_iot_30/summary.csv), [timing](results/bot_iot_30/timing_raw.csv) and [log](results/bot_iot_30/run.log). Neither establishes independent capture-session generalization.
