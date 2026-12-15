# Final results — P375

The synthetic reference is preserved unchanged. The BoT-IoT extension uses all four full-feature 5% input files (3,668,522 valid records), sampled up to 2,000 per subtype and deduplicated to 14,961 flows (477 benign, 14,484 malicious). Ten subtype holdouts are evaluated. Three warmups and five measured calls per model/fold; 250 timing records. The initial 30-repeat attempt was stopped due to execution limits; a subsequent full rerun completed successfully. See source hashes and class counts in `results/bot_iot/dataset_provenance.json`.

| Model | F1 | Macro-F1 | Precision | Recall | FPR | ms/batch |
|---|---:|---:|---:|---:|---:|---:|
| Flat-LR | .8097 | .4487 | .7549 | .9993 | .9534 | 1.9362 |
| Random Forest | .9300 | .9118 | .9169 | .9759 | .0560 | 9.7754 |
| Graph-1hop | .8119 | .4758 | .7578 | .9992 | .9241 | 12.5251 |
| Graph-FP32 | .8108 | .4767 | .7574 | .9822 | .9220 | 12.1027 |
| Graph-INT8 | .8108 | .4767 | .7574 | .9822 | .9220 | 12.8454 |

F1 gain FP32 vs Flat-LR = 0.0010236 (target 0.15). INT8 F1 drop = 0; head payload reduction = 20%, raw weights = 75%; processing latency increases by 6.136%. Neither H1 nor H2 is confirmed. The real-data run is descriptive, not a causal online test or physical edge evaluation. A fresh classification-only rerun on the same normalized input matched all 81,970 predictions and all 50 fold/model metric sets; a subsequent 30-repeat timing run completed successfully (1,500 observations). Individual real-data predictions and raw flow files are not published. Synthetic results remain separate and unchanged.

## Constrained synthetic Docker run

GitHub Actions run [49624264935](https://github.com/aruzhankuat/iot-gnn-zeroday-benchmark/actions/runs/49624264935): one-CPU quota (cpu.max=100000 100000), 512 MiB (536870912 bytes), cgroup memory peak 139825152 bytes (133.35 MiB), zero OOM events/kills. Three unit tests and reference verification passed. FP32/INT8 F1 = 0.802845/0.800814; processing = 8.781435/8.818628 ms per 1,872-flow batch (mean fold medians, 30 repetitions). This is a separate synthetic run; not a BoT-IoT or physical-device validation. See `results/docker/`.

## Final BoT-IoT 30-repeat verification

Repeated preparation of all four source CSVs produced byte-identical normalized data and provenance. The full rerun matched all 81,970 predictions and 50 classification metric sets. The source and output hashes are in `results/bot_iot_30/reproduction_verification.json`. The original five-repeat table above is retained for comparison.

| Model | F1 | Mean fold-median ms/batch |
|---|---:|---:|
| Flat-LR | 0.8097 | 1.3439 |
| Random Forest | 0.9300 | 6.9424 |
| Graph-1hop | 0.8119 | 9.0484 |
| Graph-FP32 | 0.8108 | 9.0389 |
| Graph-INT8 | 0.8108 | 9.0437 |

INT8 latency increased by 0.053%; the 30% reduction criterion still fails. Results are from the normal cloud environment (four-CPU quota, 4 GiB), not the one-CPU / 512 MiB Docker target. No independent capture-session inference is claimed.

## Constrained BoT-IoT Docker run (verified)

The uploaded artifact records `PASS: constrained BoT-IoT benchmark`. CPU quota 1, memory 512 MiB, swap 0, cgroup peak 143,777,792 bytes (137.12 MiB), zero OOM events and kills. Three unit tests, data hash, class counts, fold metrics and prediction digest passed. The aggregate artifact contains 30 timing rows for each of 50 model/fold pairs.

| Model | F1 | Mean fold-median ms/batch |
|---|---:|---:|
| Flat-LR | 0.8097 | 1.1339 |
| Random Forest | 0.9300 | 6.1954 |
| Graph-1hop | 0.8119 | 7.9276 |
| Graph-FP32 | 0.8108 | 7.9722 |
| Graph-INT8 | 0.8108 | 8.0031 |

INT8 latency increased by 0.3875%; the 30% reduction target fails. Both Docker runs are verified, but physical hardware and independent capture-session generalization remain unverified. Evidence: `results/bot_iot_docker/`. Individual real-data predictions are excluded.
