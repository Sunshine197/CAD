# CAD Output Report Benchmark

MedGemma writes a five-section report for the *actual* output of the trained classifier. Each case comes from a real forward pass over the held-out test split; nothing in this benchmark is scored against a human-written reference.

## Configuration

| Field | Value |
| --- | --- |
| Benchmark version | `cad-output-benchmark-v2` |
| Prompt version | `medgemma-cad-report-v5` |
| Validation version | `cad-output-report-validation-v3` |
| Model | `medgemma1.5:4b` |
| Generation options | `{"frequency_penalty": 0.4, "num_predict": 1024, "seed": 42, "temperature": 0.2}` |
| Score precision | 3 decimals |
| Cases | 63 |

## Acceptance

| Metric | Count | Rate |
| --- | --- | --- |
| Accepted | 63 | 100.0% |
| Rejected | 0 | 0.0% |
| First attempt accepted | 63 | 100.0% |
| Retry recovered | 0 | — |

## Acceptance By CAD Output Bucket

| Predicted class | Separation | Cases | Accepted | Rate |
| --- | --- | --- | --- | --- |
| cataract | close | 5 | 5 | 100.0% |
| cataract | moderate | 6 | 6 | 100.0% |
| cataract | clear | 8 | 8 | 100.0% |
| glaucoma | close | 8 | 8 | 100.0% |
| glaucoma | moderate | 8 | 8 | 100.0% |
| glaucoma | clear | 8 | 8 | 100.0% |
| normal | close | 4 | 4 | 100.0% |
| normal | moderate | 8 | 8 | 100.0% |
| normal | clear | 8 | 8 | 100.0% |

## Remaining Rejection Flags

No rejection flags were raised.

## Rejection Categories

No rejection categories were raised.

## Generation Diagnostics

| Metric | Value |
| --- | --- |
| Truncated generations (`done_reason=length`) | 0 |
| Stripped thought traces | 0 |
| Deterministic fallbacks used | 0 |
| Mean response time (s) | 8.379 |
| Median response time (s) | 8.311 |

## Classifier Context

| Metric | Value |
| --- | --- |
| Predictions matching the dataset label | 39 / 63 |
| Agreement rate | 61.9% |

Agreement is reported for context only.  Report quality is judged on fidelity to the emitted classifier output, including cases where the classifier itself is wrong.

## Acceptance Criterion

A case is accepted only when the deterministic validator reports zero flags. Scores, ranking, gaps, and separation language must match the CAD output exactly; the five sections must appear in order; and the report must carry the calibration, image, and diagnostic limitations. No human-written answer key and no text-similarity metric is involved.

## Limitations

- Cases are drawn from the held-out test split of the training archive, not from a clinical cohort.
- The classifier emits no uncertainty flag and its argmax always equals the predicted label, so the uncertainty-flag and label-score-conflict branches are covered by unit tests rather than by this benchmark.
- Acceptance measures faithfulness to the supplied CAD output, not the clinical correctness of the classifier.
