# Final Exam — Paper P375

## Graph-Propagated IoT Intrusion Detection

Authors: Aziza Kutmyrza and Aruzhan Kuat

University: Narxoz University

## Project Overview

This project evaluates graph-based intrusion detection
using fixed graph propagation and FP32 and INT8
classification heads.

## Evaluated Models

- Flat Logistic Regression
- Random Forest
- Graph-1hop
- Graph-FP32
- Graph-INT8

## Final Revision

The final revision addresses peer-review comments
through improved data separation, graph construction,
additional baselines, graph-depth ablation,
training-only INT8 calibration, latency measurements,
memory measurements and reproducibility checks.

## Project Materials

- [Final Documentation](final_revision/README.md)
- [Final IEEE Paper](final_revision/paper/Final_Paper.pdf)
- [Response to Reviewers](final_revision/docs/RESPONSE_TO_REVIEWERS.md)
- [Experimental Results](final_revision/results/synthetic/summary.csv)

## Reproducibility

The benchmark uses a fixed random seed of 42.

All reference experimental results use synthetic
network flows, not real BoT-IoT measurements.

Real-data validation and independently verified
Docker target execution remain outstanding.

Quantum inference is not implemented or evaluated.
