# CAD Output Report Benchmark

MedGemma writes a four-section report for the *actual* output of the trained classifier. Each case comes from a real forward pass over the held-out test split; nothing in this benchmark is scored against a human-written reference.

## Configuration

| Field | Value |
| --- | --- |
| Benchmark version | `cad-output-benchmark-v2` |
| Prompt version | `medgemma-cad-report-v25` |
| Validation version | `cad-output-report-validation-v10` |
| Model | `medgemma1.5:4b` |
| Generation options | `{"frequency_penalty": 0.4, "num_predict": 2048, "seed": 42, "temperature": 0.2}` |
| Score precision | 3 decimals |
| Cases | 63 |

## Acceptance

| Metric | Count | Rate |
| --- | --- | --- |
| Accepted | 48 | 76.2% |
| Rejected | 15 | 23.8% |
| First attempt accepted | 48 | 76.2% |
| Retry recovered | 0 | — |

## What This Acceptance Rate Measures

Every figure below is deterministic validator acceptance (conformance), not clinical accuracy and not overall report quality. The validator checks report structure, numerical fidelity to the CAD output, required separation and uncertainty wording, and a closed set of unsupported-claim patterns. It does not judge relevance, clarity, completeness, or clinical usefulness, so an accepted report can still be thin or unhelpful, and a rejected report can still be sound.

The count above covers the model's own report only. 15 of 63 cases ended in the deterministic fallback after the model report was rejected; that renderer is checked against every case in this sample by the test suite, so what a user sees is always a passing report, while the figure above still records the model failure.

## Sampling Method

Cases are not a random sample of the held-out split. The predictions of that split are partitioned into nine buckets (three predicted classes by three score-separation bands: close, moderate, clear), and up to eight cases are drawn per bucket with a fixed seed of 42. Buckets holding eight cases or fewer are used in full, so those buckets are a census rather than a sample. Most held-out predictions are clearly separated, so close and moderate cases are strongly over-represented compared with their natural frequency: this is a stratified stress sample of the hard cases, not a population estimate.

## Tuning Scope

The prompt and the validator were developed and tuned on this same sample: the uncertainty requirement, the sentence-bounded gap parsing, and the unsupported-claim patterns were added in response to failures observed in these cases. No held-out prompt-development split exists, so the acceptance rate is an upper bound measured on the tuning sample, not an unbiased estimate of behaviour on unseen data.

## Acceptance By CAD Output Bucket

| Predicted class | Separation | Cases | Accepted | Rate |
| --- | --- | --- | --- | --- |
| cataract | close | 5 | 5 | 100.0% |
| cataract | moderate | 6 | 6 | 100.0% |
| cataract | clear | 8 | 7 | 87.5% |
| glaucoma | close | 8 | 8 | 100.0% |
| glaucoma | moderate | 8 | 8 | 100.0% |
| glaucoma | clear | 8 | 7 | 87.5% |
| normal | close | 4 | 0 | 0.0% |
| normal | moderate | 8 | 4 | 50.0% |
| normal | clear | 8 | 3 | 37.5% |

## Remaining Rejection Flags

| Flag | Cases |
| --- | --- |
| `repetitive_wording` | 13 |
| `class_score_mapping_mismatch` | 1 |
| `next_steps_assessment_missing` | 1 |

## Rejection Categories

| Category | Cases |
| --- | --- |
| report_structure_and_formatting | 14 |
| class_score_factuality | 1 |

## Generation Diagnostics

| Metric | Value |
| --- | --- |
| Truncated generations (`done_reason=length`) | 14 |
| Stripped thought traces | 0 |
| Deterministic fallbacks used | 15 |
| Mean response time (s) | 15.033 |
| Median response time (s) | 12.747 |

## Classifier Context

| Metric | Value |
| --- | --- |
| Predictions matching the dataset label | 39 / 63 |
| Agreement rate | 61.9% |

Agreement is reported for context only.  Report quality is judged on fidelity to the emitted classifier output, including cases where the classifier itself is wrong.

## Acceptance Criterion

A case is accepted only when the deterministic validator reports zero flags. Scores, ranking, gaps, and separation language must match the CAD output exactly; close scores must also be described as uncertain; the four sections must appear in order; and the report must carry the calibration, image, and diagnostic limitations. No human-written answer key and no text-similarity metric is involved.

## Limitations

- Cases are drawn from the held-out test split of the training archive, not from a clinical cohort.
- The classifier emits no uncertainty flag and its argmax always equals the predicted label, so the uncertainty-flag and label-score-conflict branches are covered by unit tests rather than by this benchmark.
- Acceptance measures faithfulness to the supplied CAD output, not the clinical correctness of the classifier.
- The validator matches patterns from a closed list: clinically wrong statements that use unfamiliar wording can still pass, so acceptance is not evidence of medical correctness.

## Rejected Cases

| Case | Predicted | Separation | Flags |
| --- | --- | --- | --- |
| `glaucoma|cataract|1515_left` | cataract | clear | `repetitive_wording` |
| `glaucoma|glaucoma|_6_2143075` | glaucoma | clear | `class_score_mapping_mismatch` |
| `glaucoma|normal|1291_right` | normal | close | `repetitive_wording` |
| `normal|normal|2499_right` | normal | close | `repetitive_wording` |
| `normal|normal|3204_left` | normal | close | `repetitive_wording` |
| `normal|normal|3319_right` | normal | close | `repetitive_wording` |
| `cataract|normal|1994_left` | normal | moderate | `repetitive_wording` |
| `glaucoma|normal|1210_right` | normal | moderate | `repetitive_wording` |
| `glaucoma|normal|1474_left` | normal | moderate | `repetitive_wording` |
| `normal|normal|2887_left` | normal | moderate | `repetitive_wording` |
| `normal|normal|2538_right` | normal | clear | `repetitive_wording` |
| `normal|normal|2641_right` | normal | clear | `repetitive_wording` |
| `normal|normal|2979_right` | normal | clear | `next_steps_assessment_missing` |
| `normal|normal|3110_left` | normal | clear | `repetitive_wording` |
| `normal|normal|3304_right` | normal | clear | `repetitive_wording` |
