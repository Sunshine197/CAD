# CAD Output Report Benchmark

MedGemma writes a four-section report for the *actual* output of the trained classifier. Each case comes from a real forward pass over the held-out test split; nothing in this benchmark is scored against a human-written reference.

## Configuration

| Field | Value |
| --- | --- |
| Benchmark version | `cad-output-benchmark-v2` |
| Prompt version | `medgemma-cad-report-v27` |
| Validation version | `cad-output-report-validation-v10` |
| Model | `medgemma1.5:4b` |
| Generation options | `{"frequency_penalty": 0.4, "num_ctx": 8192, "num_predict": 2048, "seed": 42, "temperature": 0.2}` |
| Score precision | 3 decimals |
| Cases | 63 |

## Acceptance

| Metric | Count | Rate |
| --- | --- | --- |
| Accepted | 52 | 82.5% |
| Rejected | 11 | 17.5% |
| First attempt accepted | 50 | 79.4% |
| Retry recovered | 2 | — |

## What This Acceptance Rate Measures

Every figure below is deterministic validator acceptance (conformance), not clinical accuracy and not overall report quality. The validator checks report structure, numerical fidelity to the CAD output, required separation and uncertainty wording, and a closed set of unsupported-claim patterns. It does not judge relevance, clarity, completeness, or clinical usefulness, so an accepted report can still be thin or unhelpful, and a rejected report can still be sound.

The count above covers the model's own report only. 11 of 63 cases ended in the deterministic fallback after the model report was rejected; that renderer is checked against every case in this sample by the test suite, so what a user sees is always a passing report, while the figure above still records the model failure.

## Sampling Method

Cases are not a random sample of the held-out split. The predictions of that split are partitioned into nine buckets (three predicted classes by three score-separation bands: close, moderate, clear), and up to eight cases are drawn per bucket with a fixed seed of 42. Buckets holding eight cases or fewer are used in full, so those buckets are a census rather than a sample. Most held-out predictions are clearly separated, so close and moderate cases are strongly over-represented compared with their natural frequency: this is a stratified stress sample of the hard cases, not a population estimate.

## Tuning Scope

The prompt and the validator were developed and tuned on this same sample: the uncertainty requirement, the sentence-bounded gap parsing, and the unsupported-claim patterns were added in response to failures observed in these cases. No held-out prompt-development split exists, so the acceptance rate is an upper bound measured on the tuning sample, not an unbiased estimate of behaviour on unseen data.

## Acceptance By CAD Output Bucket

| Predicted class | Separation | Cases | Accepted | Rate |
| --- | --- | --- | --- | --- |
| cataract | close | 5 | 2 | 40.0% |
| cataract | moderate | 6 | 4 | 66.7% |
| cataract | clear | 8 | 5 | 62.5% |
| glaucoma | close | 8 | 8 | 100.0% |
| glaucoma | moderate | 8 | 7 | 87.5% |
| glaucoma | clear | 8 | 8 | 100.0% |
| normal | close | 4 | 4 | 100.0% |
| normal | moderate | 8 | 7 | 87.5% |
| normal | clear | 8 | 7 | 87.5% |

## Remaining Rejection Flags

| Flag | Cases |
| --- | --- |
| `repetitive_wording` | 5 |
| `unsupported_claim:patient_specific_claim` | 4 |
| `unsupported_claim:invented_clinical_finding` | 2 |
| `next_steps_reference_missing` | 1 |

## Rejection Categories

| Category | Cases |
| --- | --- |
| unsupported_clinical_or_anatomical_claims | 6 |
| report_structure_and_formatting | 5 |

## Generation Diagnostics

| Metric | Value |
| --- | --- |
| Truncated generations (`done_reason=length`) | 4 |
| Stripped thought traces | 1 |
| Deterministic fallbacks used | 11 |
| Mean response time (s) | 18.296 |
| Median response time (s) | 12.615 |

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
| `cataract|cataract|_292_2084855` | cataract | close | `unsupported_claim:patient_specific_claim` |
| `cataract|cataract|_345_8957256` | cataract | close | `unsupported_claim:invented_clinical_finding` |
| `normal|cataract|3054_right` | cataract | close | `unsupported_claim:patient_specific_claim` |
| `glaucoma|cataract|_216_1547406` | cataract | moderate | `repetitive_wording` |
| `glaucoma|cataract|_28_7928893` | cataract | moderate | `repetitive_wording` |
| `cataract|cataract|2180_right` | cataract | clear | `unsupported_claim:patient_specific_claim` |
| `cataract|cataract|_128_4502689` | cataract | clear | `unsupported_claim:invented_clinical_finding` |
| `cataract|cataract|_164_4857097` | cataract | clear | `repetitive_wording` |
| `glaucoma|glaucoma|_307_9597397` | glaucoma | moderate | `next_steps_reference_missing`, `repetitive_wording` |
| `normal|normal|2887_left` | normal | moderate | `repetitive_wording` |
| `normal|normal|3304_right` | normal | clear | `unsupported_claim:patient_specific_claim` |
