# Response to Reviewers — P375
**Aziza Kutmyrza and Aruzhan Kuat | Narxoz University**

**Revised title:** Graph-Propagated Logistic Models for Zero-Day IoT Intrusion Detection: A Reproducible FP32/INT8 Feasibility Benchmark

We thank both reviewers for their detailed feedback. The revision replaces the earlier, non-reproducible numerical claims with a new reproducible feasibility experiment. We implemented a separate benchmark, tested it, and repeated its deterministic classification outputs. The exact original BoT-IoT subset and raw records were unavailable. We now report two distinct experiments: the previously verified 7,200-flow synthetic fixture and a newly executed 14,961-flow sample from all four official full-feature 5% BoT-IoT CSVs. The new data have ten subtype holdouts across four broad malicious categories; they are not ten independent attack families. Both benchmarks were verified in Docker with a one-CPU quota and 512 MiB memory limit. The statuses below distinguish implementation changes and reporting corrections from unresolved empirical requests. The paper and public repository must be synchronized by the authors before submission.

## Reviewer 1 — Major comments

### M1. Limited dataset coverage and statistical evidence
**Response (partial):** We now report six synthetic and ten recorded-traffic subtype holdouts separately. All four official CSVs were read, yielding 3,668,522 valid records and a seeded 14,961-flow sample. Exact counts and paired fold effects are reported. Ten subtypes do not establish ten independent families, and no confirmatory p-value is claimed.
**Location:** Sections I-B, II-A/B/E, III-A, IV-A/B; `dataset_counts.csv`, `per_fold.csv`, `paired_effects.csv`.

### M2. Graph construction and potential leakage
**Response (implemented for the new benchmark):** We split first and sort each partition once, retaining aligned features and labels. We build separate sparse graphs, with symmetric consecutive endpoint links and self-loops, in nonoverlapping chronological blocks of at most 1,000 rows. All blocks are propagated. The adjacency equation specifies boundaries and symmetry. Unit tests check disjoint rows and graph properties. Within-test-batch context is disclosed; this is not causal online inference.
**Location:** Sections II-B/C and IV-B; `benchmark.py`, `test_benchmark.py`.

### M3. Limited baseline comparison
**Response (implemented):** We added random forest with fixed hyperparameters and a 0/1/2-hop propagation comparison, using the same fold partitions and features. We describe the model as fixed propagation plus logistic regression, not a learned GNN. Both synthetic and sampled BoT-IoT results are reported separately. Random Forest leads on BoT-IoT (F1 0.9300), compared with graph FP32 (0.8108).
**Location:** Sections II-D, III-A, Tables II/III; `per_fold.csv`.

### M4. Incomplete edge inference efficiency
**Response (implemented within measured scope; both Docker targets verified):** The new timing includes scaling, graph construction, propagation and prediction, including INT8 quantization and dequantization. We report stage times, per-fold medians, quartiles and raw observations. The final BoT-IoT rerun used 30 measured repeats per model/fold after three warmups (1,500 observations). The earlier five-repeat run is retained separately. Timing excludes capture, sorting, disk I/O, batch waiting and training. Weight bytes, head payload, serialized bytes, sampled process RSS and Python heap are distinct. A separate synthetic Docker run verified the one-CPU quota and 512 MiB limit, with 30 repeats, exact classification agreement, and zero OOM kills. The logged cgroup memory peak was 133.35 MiB; it is not equivalent to sampled process RSS. The BoT-IoT Docker run also passed: 1,500 timings, peak cgroup memory 137.12 MiB, zero OOM kills; FP32/INT8 latency 7.9722/8.0031 ms/batch.
**Location:** Sections III-B, IV-B, Table IV and resource discussion; `timing_raw.csv`, `latency_by_fold.csv`, `environment.json`.

### M5. INT8 reproducibility
**Response (implemented):** We specify symmetric per-tensor scales, clipping to [-127,127], training-only activation calibration, INT32 accumulation, FP32 bias and dequantization. INT8 uses the same trained FP32 head coefficients. The implementation is a NumPy prototype, not a hardware-optimized kernel.
**Location:** Section II-D, equations (4)-(5); `benchmark.py`, `test_benchmark.py`.

## Reviewer 1 — Minor comments

### m1. Wilcoxon direction and paired observations
**Response (clarified):** The earlier proposal was exact two-sided paired Wilcoxon; fold differences compare methods on the same held-out scenario. Overlapping training sets and reused benign rows preclude a defensible confirmatory test here. We report descriptive paired effects, not a p-value.
**Location:** Sections II-E, IV-A; `paired_effects.csv`, `statistics_note.txt`.

### m2. Exact class counts
**Response (implemented for both runs):** We report 2,880 benign flows and 720 per artificial scenario. Each fold has 5,328 training and 1,872 test flows. The new BoT-IoT sample has 477 benign and 14,484 malicious flows, with ten sampled subtypes. Each real fold uses 286 benign training and 191 benign test rows; test sizes range from 197 to 2,188. See Table I and results/bot_iot/dataset_counts.csv.
**Location:** Sections II-A/B; `dataset_counts.csv`, `per_fold.csv`.

### m3. Quantum placeholder in abstract and conclusion
**Response (corrected):** QGNN is excluded from empirical comparison; the title and abstract no longer imply quantum evaluation. Quantum implementation remains future work.
**Location:** Title, Abstract, Sections I-A and V.

### m4. CPU and quantization overhead in latency
**Response (clarified):** The CPU and software versions, cgroup limits, variable batch sizes, 30-repeat timing protocol for the final BoT-IoT rerun and measurement boundaries are stated. INT8 activation quantization and dequantization are included in the timed head. No GPU or quantum hardware is used.
**Location:** Section III-B; `environment.json`.

### m5. Parameter size terminology
**Response (corrected and measured):** Raw weights, numeric head payload (including scales and bias), serialized model bytes, sampled RSS and Python heap are reported separately. The reference FP32 and INT8 heads occupy 20 and 16 bytes; raw weights alone are 16 and 4 bytes.
**Location:** Sections III-B and IV-B.

### m6. References and citation consistency
**Response (corrected):** We rebuilt the manuscript in IEEEtran, removed unsupported references and aligned citations with graph convolution, SGC, quantization, the dataset, random forest and the public repository. The bibliography is in citation order.
**Location:** References and corresponding in-text citations.

## Reviewer 2 — Major comments

### M1. Statistical inference and guardrail reporting
**Response (partial):** The new six-fold synthetic evaluation reports individual F1 differences, a separate macro-F1 metric, and clearly marked numeric guardrails. The original reported F1 gain 0.14 was below 0.15 and is not reused. New synthetic mean F1 gain 0.201 meets the numeric threshold, but the BoT-IoT gain is only 0.0010. H1 fails latency, full-head storage and precision criteria; H2 fails the F1 threshold on recorded traffic. Neither hypothesis is confirmed. Independent real capture sessions are still needed.
**Location:** Sections I-B, II-E, III-A, IV-A; Tables III/V and paired_effects.csv.

### M2. Incomplete quantum architecture
**Response (corrected by scope):** We removed quantum evaluation claims from the title, research questions and results. QGNN is not included as an experimental model. No quantum advantage is claimed.
**Location:** Title, Abstract, Sections I-A and V.

### M3. Incomplete latency and edge evaluation
**Response (implemented within measured scope; both Docker targets verified):** The new benchmark measures the four processing stages on identical batches, reports median, IQR and p95 per fold, and separates classification-head from broader processing time. No claim is made about physical IoT devices. A separate synthetic Docker run passed under a one-CPU quota and 512 MiB limit. FP32 and INT8 mean fold-median processing times were 8.7814 and 8.8186 ms/batch. BoT-IoT also passed under these limits: FP32/INT8 latency 7.9722/8.0031 ms/batch; cgroup peak 137.12 MiB; zero OOM kills.
**Location:** Section III-B, Table IV, Fig. 2; `latency_by_fold.csv`, `timing_raw.csv`.

### M4. Graph construction and data leakage
**Response (implemented for new benchmark):** We define block membership, undirected consecutive endpoint links, self-loops, normalization and independent partition graphs mathematically. All feature matrices and graph nodes share the sorted row order. No cross-partition edges are permitted. The approach is inductive across partitions but uses contextual test batches; causal streaming is not evaluated.
**Location:** Section II-B/C, equations (1)-(3); unit tests.

### M5. Baselines and architecture
**Response (implemented):** We added random forest and one-hop propagation alongside zero-hop Flat-LR and two-hop Graph-FP32. We identify the fixed propagation method as SGC-style, not a fully trainable GNN. Random Forest outperforms all graph variants on the sampled recorded traffic. The comparison does not establish performance relative to GCN/GraphSAGE.
**Location:** Section II-D, Tables II/III, Fig. 1.

### M6. Independent reproducibility
**Response (synthetic reference verified; recorded-data classification repeated):** The package includes pinned dependencies, seed 42, generator and importer, fold counts, models, frozen calibration, executable scripts, Dockerfile, workflow, raw predictions and 900 timing observations. An independent repeat in the same local software environment matched the data hash and all classification outputs. The BoT-IoT reference has ten folds and 250 original timing observations. A full 30-repeat rerun completed 1,500 observations, matching the data hash, class counts, all 81,970 predictions and all 50 fold/model metric sets. Repeating raw-data preparation produced byte-identical normalized output and provenance. Constrained BoT-IoT Docker execution also passed all three tests and the input hash, class counts, fold metrics and prediction digest checks; 1,500 timings were recorded (results/bot_iot_docker/docker.log). The separate synthetic Docker run matched the reference data hash, class counts, per-fold classification metrics and predictions; all three unit tests passed (results/docker/docker.log). The exact original Task 4 subset is not reconstructed. Real row-level predictions are retained locally, not in the public update.
**Location:** Sections II-A/D, IV-C; README, `results/`, `verify_reference.py`.

### M7. Memory and parameter size
**Response (implemented with limitations):** We report actual weight array bytes, numeric head payload, pickle length, Python heap and sampled process RSS. We acknowledge RSS includes all models in a shared process and may miss peaks. No 75% total-RAM reduction is asserted.
**Location:** Sections III-B and IV-B.

## Reviewer 2 — Minor comments

### m1. Ambiguous mathematical notation
**Response (corrected):** Graph depth is denoted h, row window W, and the number of held-out scenarios is stated separately. The earlier conflicting notation is removed.
**Location:** Section II-C/E.

### m2. Benign split
**Response (corrected):** Benign flows are sorted and allocated 60% train / 40% test. The held-out attack subtype appears only in test. Both sets of counts are stated explicitly.
**Location:** Section II-B; `per_fold.csv`.

### m3. Architecture figure
**Response (corrected):** We removed the obsolete four-head diagram that included a nonfunctional QGNN branch. The revised methods define only the five actually executed model variants; the figures show the synthetic/BoT-IoT comparison and BoT-IoT stage timings.
**Location:** Sections II-C/D, III, Figs. 1/2.

### m4. Latency units
**Response (corrected):** Synthetic timing uses 1,872-flow batches; BoT-IoT uses 197–2,188-flow batches. All timings are milliseconds per batch, not per flow. Raw timings also record batch size; the same test batch is used across each fold's models.
**Location:** Section III-B, Table IV; `timing_raw.csv`.

## Outstanding empirical work
- The supplied importer has now run on all four full-feature 5% CSVs. Raw-data preparation and 30-repeat timing were repeated successfully; evaluate capture-session separation and broader benign coverage.
- Evaluate physical target devices and collect isolated model memory if necessary; both constrained Docker runs have passed.
- Evaluate independent capture sessions and appropriate pre-specified statistical tests before claiming significance or real-world detection.
- Publish the revision in the existing public repository and verify the exact final commit. The earlier Task 4 numbers are not verified by this package.

The manuscript now reports a reproducible synthetic reference and an executed sampled BoT-IoT extension. Both constrained Docker runs are verified; BoT-IoT raw preparation, classification and 30-repeat timing repetition passed. Confirmatory generalization and physical-device validation remain outstanding.
