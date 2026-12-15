# Final experimental results — reference run

The reference data are synthetic numerical fixtures, not BoT-IoT. The final benchmark includes 7,200 flows: 2,880 benign and 720 in each of six artificial attack scenarios. Six LOAO folds each contain 5,328 training flows and 1,872 test flows. There are five model variants and 30 measured timing repetitions per model/fold (900 raw timings), plus three warmups. All graphs and feature arrays use consistent chronological ordering. The real-data importer is available but has not been run on official CSVs.

| Model | Attack F1 | Macro-F1 | Precision | Recall | FPR | Processing ms/batch |
|---|---:|---:|---:|---:|---:|---:|
| Flat-LR | .602 | .525 | .451 | .909 | .692 | 1.130 |
| Random Forest | .621 | .588 | .482 | .873 | .585 | 14.266 |
| Graph-1hop | .731 | .754 | .632 | .874 | .316 | 9.442 |
| Graph-FP32 | .803 | .830 | .733 | .897 | .203 | 9.341 |
| Graph-INT8 | .801 | .828 | .730 | .896 | .205 | 9.671 |

FP32 minus Flat-LR F1 = +0.201; FPR change = -0.489. INT8 F1 loss = 0.002. Weight bytes decrease from 16 to 4 (-75%), but numeric head payload decreases from 20 to 16 (-20%) and serialized bytes increase from 757 to 820. INT8 total processing is 3.5% slower in this run. H1 fails the latency, head-size and precision targets; H2 meets numeric synthetic F1/FPR targets but does not demonstrate real-world or statistical confirmation.

Reference measurements were run on a Linux cloud container with Intel Xeon Platinum 8573C, four CPU-equivalent cgroup quota, 4 GiB RAM and one BLAS thread. The timing covers scaling, graph building, propagation and the head on a presorted in-memory test batch. It excludes capture, sorting, training, disk I/O and waiting for a batch. The 1 CPU / 512 MB Docker target was not tested locally. RSS is approximate process-level memory, not isolated model peak.

The data hash, class counts, per-fold classification metrics and predictions matched on an independent repeat in the same environment; see `results/reproducibility.log`. Timing and memory were not required to match. CSV and plot sources are under `results/synthetic/`. See the IEEE paper for detailed methodology and discussion.
