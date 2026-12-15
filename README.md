# Final Exam — Paper P375

## Graph-Propagated IoT Intrusion Detection

**Authors:** Aziza Kutmyrza and Aruzhan Kuat

**University:** Narxoz University

## Project Overview

This project investigates whether graph-based feature propagation improves unseen attack detection in IoT networks and whether INT8 quantization reduces computational costs compared to FP32.

The evaluation uses the Leave-One-Attack-Out (LOAO) protocol with 7,200 synthetic network flows and six synthetic attack scenarios.

## Evaluated Models

- Flat Logistic Regression
- Random Forest
- Graph-1hop
- Graph-FP32
- Graph-INT8

## Methodology

1. Data generation and preprocessing.
2. Leave-One-Attack-Out evaluation.
3. Independent training and testing graph construction.
4. Graph feature propagation.
5. Model training and INT8 quantization.
6. Performance and resource evaluation.

## Evaluation Metrics

- F1-score
- Macro-F1
- Precision
- Recall
- False Positive Rate (FPR)
- Processing latency
- Memory consumption
- Model parameter size

## Installation and Execution

Python version: 3.13.5

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run unit tests:

```bash
python -m unittest -v test_benchmark
```

Run the complete experiment:

```bash
python run_all.py --out results/reproduction
```

Verify reproducibility:

```bash
python verify_reference.py
```

## Project Materials

- [Final IEEE Paper](paper/Final_Paper.pdf)
- [Response to Reviewers](docs/RESPONSE_TO_REVIEWERS.md)
- [Experimental Results](results/synthetic/summary.csv)
- [Raw Experimental Results](results/synthetic/)
- [GitHub Actions](https://github.com/aruzhankuat/iot-gnn-zeroday-benchmark/actions)

## Peer Review Integration

The final revision includes:

- Improved training and testing data separation.
- Random Forest as an additional baseline.
- Graph propagation depth ablation.
- Training-only INT8 calibration.
- Processing latency measurements.
- Memory and model size measurements.
- Per-fold experimental results.
- Automated reproducibility verification.
- Revised scientific claims and limitations.

## Reproducibility

The benchmark uses a fixed random seed of 42.

GitHub Actions successfully completed dependency installation, unit testing, benchmark execution, reference result verification and artifact generation.

Classification metrics and predictions are reproducible. Latency and memory measurements may vary depending on hardware and system load.

## Limitations

- Reference experiments use synthetic data, not real BoT-IoT measurements.
- The graph model uses fixed feature propagation rather than a fully trainable GNN.
- Quantum inference is not implemented or evaluated.
- Docker execution under 1 CPU and 512 MB RAM remains unverified.
- Statistical confirmation and real-world generalization require further experiments.

## Conclusion

Graph propagation demonstrates potential improvements in intrusion detection within the synthetic benchmark.

INT8 quantization reduces raw weight storage while maintaining comparable detection performance. However, it does not guarantee faster processing of the entire pipeline.

## License

MIT License.
