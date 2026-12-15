# Response to Reviewers — P375
**Aziza Kutmyrza and Aruzhan Kuat | Narxoz University**

**Revised title:** Graph-Propagated Logistic Models for Zero-Day IoT Intrusion Detection: A Reproducible FP32/INT8 Feasibility Benchmark

We thank both reviewers for their detailed feedback. The revision replaces the earlier, non-reproducible numerical claims with a new reproducible feasibility experiment. We implemented a separate benchmark, tested it, and repeated its deterministic classification outputs. The exact original BoT-IoT subset and raw records were unavailable; the new reference run uses 7,200 synthetic flows from six artificial scenarios and is not a real-data or physical edge evaluation. We provide an importer for official BoT-IoT CSVs and a Docker/CI configuration, but these real-data and target-environment experiments remain outstanding. The statuses below distinguish implementation changes and reporting corrections from unresolved empirical requests. The paper and public repository must be synchronized by the authors before submission.

## Reviewer 1 — Major comments

### M1. Limited dataset coverage and statistical evidence
**Response (partial):** We replaced the unreproducible two-fold table with six explicitly synthetic LOAO folds, reported the exact class counts and fold-specific paired effects, and restricted the conclusion to feasibility. Six artificial scenarios are not additional real attack families. We have supplied a BoT-IoT importer but have not run it on official files. No confirmatory p-value is claimed.
**Location:** Sections I-B, II-A/B/E, III-A, IV-A/B; `dataset_counts.csv`, `per_fold.csv`, `paired_effects.csv`.

### M2. Graph construction and potential leakage
**Response (implemented for the new benchmark):** We split first and sort each partition once, retaining aligned features and labels. We build separate sparse graphs, with symmetric consecutive endpoint links and self-loops, in nonoverlapping chronological blocks of at most 1,000 rows. All blocks are propagated. The adjacency equation specifies boundaries and symmetry. Unit tests check disjoint rows and graph properties. Within-test-batch context is disclosed; this is not causal online inference.
**Location:** Sections II-B/C and IV-B; `benchmark.py`, `test_benchmark.py`.

### M3. Limited baseline comparison
**Response (implemented):** We added random forest with fixed hyperparameters and a 0/1/2-hop propagation comparison, using the same fold partitions and features. We describe the model as fixed propagation plus logistic regression, not a learned GNN. The results are synthetic only.
**Location:** Sections II-D, III-A, Table I; `per_fold.csv`.

### M4. Incomplete edge inference efficiency
**Response (implemented within measured scope; target execution pending):** The new timing includes scaling, graph construction, propagation and prediction, including INT8 quantization and dequantization. We report stage times, per-fold medians, quartiles and raw observations. Timing excludes capture, sorting, disk I/O, batch waiting and training. Weight bytes, head payload, serialized bytes, sampled process RSS and Python heap are distinct. The reference run does not use the planned 1-CPU/512-MB target, and the sampled RSS is not an isolated model peak.
**Location:** Sections III-B, IV-B, Tables III/IV; `timing_raw.csv`, `latency_by_fold.csv`, `environment.json`.

### M5. INT8 reproducibility
**Response (implemented):** We specify symmetric per-tensor scales, clipping to [-127,127], training-only activation calibration, INT32 accumulation, FP32 bias and dequantization. INT8 uses the same trained FP32 head coefficients. The implementation is a NumPy prototype, not a hardware-optimized kernel.
**Location:** Section II-D, equations (4)-(5); `benchmark.py`, `test_benchmark.py`.

## Reviewer 1 — Minor comments

### m1. Wilcoxon direction and paired observations
**Response (clarified):** The earlier proposal was exact two-sided paired Wilcoxon; fold differences compare methods on the same held-out scenario. Overlapping training sets and reused benign rows preclude a defensible confirmatory test here. We report descriptive paired effects, not a p-value.
**Location:** Sections II-E, IV-A; `paired_effects.csv`, `statistics_note.txt`.

### m2. Exact class counts
**Response (implemented for the synthetic run):** We report 2,880 benign flows and 720 per artificial scenario. Each fold has 5,328 training and 1,872 test flows. Real-data counts remain unavailable; the importer records them when run.
**Location:** Sections II-A/B; `dataset_counts.csv`, `per_fold.csv`.

### m3. Quantum placeholder in abstract and conclusion
**Response (corrected):** QGNN is excluded from empirical comparison; the title and abstract no longer imply quantum evaluation. Quantum implementation remains future work.
**Location:** Title, Abstract, Sections I-A and V.

### m4. CPU and quantization overhead in latency
**Response (clarified):** The reference CPU and software versions, cgroup limits, batch size and measurement boundaries are stated. INT8 activation quantization and dequantization are included in the timed head. No GPU or quantum hardware is used.
**Location:** Section III-B; `environment.json`.

### m5. Parameter size terminology
**Response (corrected and measured):** Raw weights, numeric head payload (including scales and bias), serialized model bytes, sampled RSS and Python heap are reported separately. The reference FP32 and INT8 heads occupy 20 and 16 bytes; raw weights alone are 16 and 4 bytes.
**Location:** Table IV, Sections III-B and IV-B.

### m6. References and citation consistency
**Response (corrected):** We rebuilt the manuscript in IEEEtran, removed unsupported references and aligned citations with graph convolution, SGC, quantization, the dataset, random forest and the public repository. The bibliography is in citation order.
**Location:** References and corresponding in-text citations.

## Reviewer 2 — Major comments

### M1. Statistical inference and guardrail reporting
**Response (partial):** The new six-fold synthetic evaluation reports individual F1 differences, a separate macro-F1 metric, and clearly marked numeric guardrails. The original reported F1 gain 0.14 was below 0.15 and is not reused. New synthetic mean F1 gain 0.201 meets the numeric threshold, but neither it nor repeated timing calls proves generalization or statistical significance. H1 fails several numeric criteria, and H2 is not confirmed for real attacks. Independent real capture sessions are still needed.
**Location:** Sections I-B, II-E, III-A, IV-A; Tables II/V.

### M2. Incomplete quantum architecture
**Response (corrected by scope):** We removed quantum evaluation claims from the title, research questions and results. QGNN is not included as an experimental model. No quantum advantage is claimed.
**Location:** Title, Abstract, Sections I-A and V.

### M3. Incomplete latency and edge evaluation
**Response (implemented within measured scope; target pending):** The new benchmark measures the four processing stages on identical batches, reports median, IQR and p95 per fold, and separates classification-head from broader processing time. No claim is made about physical IoT devices. Docker and target limits are documented but not validated for the reference run.
**Location:** Section III-B, Table III, Fig. 2; `latency_by_fold.csv`, `timing_raw.csv`.

### M4. Graph construction and data leakage
**Response (implemented for new benchmark):** We define block membership, undirected consecutive endpoint links, self-loops, normalization and independent partition graphs mathematically. All feature matrices and graph nodes share the sorted row order. No cross-partition edges are permitted. The approach is inductive across partitions but uses contextual test batches; causal streaming is not evaluated.
**Location:** Section II-B/C, equations (1)-(3); unit tests.

### M5. Baselines and architecture
**Response (implemented):** We added random forest and one-hop propagation alongside zero-hop Flat-LR and two-hop Graph-FP32. We identify the fixed propagation method as SGC-style, not a fully trainable GNN. The comparison does not establish performance relative to GCN/GraphSAGE on real traffic.
**Location:** Section II-D, Table I, Fig. 1.

### M6. Independent reproducibility
**Response (implemented for synthetic reference; real data pending):** The package includes pinned dependencies, seed 42, generator and importer, fold counts, models, frozen calibration, executable scripts, Dockerfile, workflow, raw predictions and 900 timing observations. An independent repeat in the same local software environment matched the data hash and all classification outputs. Docker execution and the exact original real dataset remain unverified.
**Location:** Sections II-A/D, IV-C; README, `results/`, `verify_reference.py`.

### M7. Memory and parameter size
**Response (implemented with limitations):** We report actual weight array bytes, numeric head payload, pickle length, Python heap and sampled process RSS. We acknowledge RSS includes all models in a shared process and may miss peaks. No 75% total-RAM reduction is asserted.
**Location:** Table IV, Sections III-B and IV-B.

## Reviewer 2 — Minor comments

### m1. Ambiguous mathematical notation
**Response (corrected):** Graph depth is denoted h, row window W, and the number of held-out scenarios is stated separately. The earlier conflicting notation is removed.
**Location:** Section II-C/E.

### m2. Benign split
**Response (corrected):** Benign flows are sorted and allocated 60% train / 40% test. The held-out attack subtype appears only in test. Both sets of counts are stated explicitly.
**Location:** Section II-B; `per_fold.csv`.

### m3. Architecture figure
**Response (corrected):** We removed the obsolete four-head diagram that included a nonfunctional QGNN branch. The revised methods define only the five actually executed model variants; the two figures show measured synthetic results.
**Location:** Sections II-C/D, III, Figs. 1/2.

### m4. Latency units
**Response (corrected):** All reported time values are milliseconds per 1,872-flow batch, not per flow. Raw timings also record batch size; the same test batch is used across each fold's models.
**Location:** Section III-B, Table III; `timing_raw.csv`.

## Outstanding empirical work
- Run the supplied importer on lawful official full-feature BoT-IoT CSVs, document actual data coverage, class distribution, capture-session dependence and fold composition, and rerun all models.
- Execute the 1-CPU/512-MB Docker workflow and/or physical target-device experiment; collect isolated model memory if necessary.
- Evaluate independent capture sessions and appropriate pre-specified statistical tests before claiming significance or real-world detection.
- Publish the revision in the existing public repository and verify the exact final commit. The earlier Task 4 numbers are not verified by this package.

The manuscript and package now constitute a reproducible synthetic feasibility study. We do not claim that the reviewers' requested real-data or physical-edge experiments have already been completed.
