"""Benchmark MedGemma report fidelity against real classifier output.

Every case in this benchmark is produced by an actual forward pass of the
trained checkpoint over the held-out test split.  Cases therefore contain the
exact class scores that the CAD pipeline emits at inference time; there is no
human-written answer key and no text-similarity scoring.  A report is judged
solely on whether the deterministic validator agrees that it faithfully
describes the supplied classifier output.
"""

import argparse
import hashlib
import json
import random
import statistics
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.evaluator import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_DATASET_PATH,
    load_labeled_images,
    reconstruct_notebook_split,
)

from src.llm_brief import (
    BRIEF_GENERATION_OPTIONS,
    BRIEF_PROMPT_VERSION,
    BRIEF_THINK,
    BRIEF_VALIDATION_VERSION,
    generate_brief_explanation,
)
from src.llm_evaluator import (
    CLASS_ORDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    REQUEST_TIMEOUT_SECONDS,
    SCORE_DECIMALS,
    BenchmarkInputError,
    OllamaError,
    _append_raw_record,
    _atomic_write_json,
    _json_bytes,
    _read_raw_records,
    get_model_details,
    quantize_scores,
)
from src.llm_hardening import CLOSE_SCORE_MARGIN_THRESHOLD, MODERATE_SCORE_MARGIN_THRESHOLD
from src.medgemma_prompt import MEDGEMMA_SYSTEM_PROMPT
from src.predictor import CLASS_NAMES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = PROJECT_ROOT / "evaluation"
PREDICTIONS_PATH = BENCHMARK_DIR / "cad_test_predictions.jsonl"
CASES_PATH = BENCHMARK_DIR / "cad_benchmark_cases.jsonl"
RAW_PATH = BENCHMARK_DIR / "cad_benchmark_raw_responses.jsonl"
RESULTS_PATH = BENCHMARK_DIR / "cad_benchmark_results.json"
REPORT_PATH = BENCHMARK_DIR / "cad_benchmark_report.md"

BENCHMARK_VERSION = "cad-output-benchmark-v2"
DEFAULT_PER_BUCKET = 8
SEPARATION_BUCKETS = ("close", "moderate", "clear")


class BenchmarkError(RuntimeError):
    """Raised when a benchmark input or artifact is unusable."""


def _separation(top_two_gap: float) -> str:
    if top_two_gap < CLOSE_SCORE_MARGIN_THRESHOLD:
        return "close"
    if top_two_gap < MODERATE_SCORE_MARGIN_THRESHOLD:
        return "moderate"
    return "clear"


def _materialize_dataset(dataset_path: Path) -> Tuple[Any, Path]:
    """Return a cleanup handle and a filesystem root for the dataset images."""
    dataset_path = Path(dataset_path)
    if dataset_path.is_dir():
        return None, dataset_path
    if not zipfile.is_zipfile(dataset_path):
        raise BenchmarkError(f"Dataset must be a directory or ZIP archive: {dataset_path}")
    handle = tempfile.TemporaryDirectory(prefix="cad_benchmark_")
    with zipfile.ZipFile(dataset_path) as archive:
        archive.extractall(handle.name)
    return handle, Path(handle.name)


def predict_test_split(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    device: Optional[str] = None,
    progress_every: int = 50,
) -> List[Dict[str, Any]]:
    """Run the real classifier over the held-out test split exactly once."""
    from src.predictor import EyeDiseasePredictor

    samples, _ = load_labeled_images(Path(dataset_path))
    test_samples = reconstruct_notebook_split(samples)["test"]
    cleanup_handle, dataset_root = _materialize_dataset(Path(dataset_path))

    predictor = EyeDiseasePredictor(checkpoint_path=checkpoint_path, device=device)
    records: List[Dict[str, Any]] = []
    for index, sample in enumerate(test_samples, start=1):
        image_path = dataset_root / Path(sample.source)
        if not image_path.is_file():
            image_path = dataset_root / Path(*Path(sample.source).parts[1:])
        prediction = predictor.predict(image_path)
        scores = {name: float(prediction["scores"][name]) for name in CLASS_ORDER}
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top_two_gap = round(ranked[0][1] - ranked[1][1], 10)
        records.append(
            {
                "source": sample.source,
                "true_label": CLASS_NAMES[sample.label],
                "predicted_class": str(prediction["predicted_class"]),
                "scores": scores,
                "class_order": list(CLASS_ORDER),
                "top_two_gap": top_two_gap,
                "separation": _separation(top_two_gap),
            }
        )
        if progress_every and index % progress_every == 0:
            print(f"Predicted {index}/{len(test_samples)} test images")

    if cleanup_handle is not None:
        cleanup_handle.cleanup()
    if not records:
        raise BenchmarkError("The held-out test split is empty.")
    return records


def save_predictions(
    records: Sequence[Mapping[str, Any]], path: Optional[Path] = None
) -> None:
    path = PREDICTIONS_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as destination:
        for record in records:
            destination.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_predictions(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = PREDICTIONS_PATH if path is None else path
    if not path.is_file():
        raise BenchmarkError(
            f"Missing classifier predictions at {path}; run with --build-cases first."
        )
    return _read_raw_records(path)


def select_benchmark_cases(
    records: Sequence[Mapping[str, Any]],
    per_bucket: int = DEFAULT_PER_BUCKET,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Stratify by predicted class and score separation so hard cases are included.

    Each case stores the classifier output at report precision, so the bucket,
    the top-two gap, and the numbers the report must quote all agree.
    """
    if per_bucket < 1:
        raise BenchmarkError("per_bucket must be a positive integer.")
    buckets: Dict[tuple, List[Dict[str, Any]]] = {}
    for record in records:
        scores = quantize_scores(record["scores"])
        ranked = sorted(
            CLASS_ORDER, key=lambda name: (-scores[name], CLASS_ORDER.index(name))
        )
        gap = round(scores[ranked[0]] - scores[ranked[1]], SCORE_DECIMALS)
        case = {
            "case_id": "{}|{}|{}".format(
                record["true_label"],
                record["predicted_class"],
                Path(record["source"]).stem,
            ),
            "source": record["source"],
            "true_label": record["true_label"],
            "classifier_input": {
                "predicted_class": record["predicted_class"],
                "scores": scores,
                "class_order": list(record["class_order"]),
            },
            "separation": _separation(gap),
            "top_two_gap": gap,
            "classifier_agrees_with_true_label": (
                record["predicted_class"] == record["true_label"]
            ),
        }
        buckets.setdefault(
            (case["classifier_input"]["predicted_class"], case["separation"]), []
        ).append(case)

    rng = random.Random(seed)
    cases: List[Dict[str, Any]] = []
    for predicted_class in CLASS_ORDER:
        for separation in SEPARATION_BUCKETS:
            bucket = sorted(
                buckets.get((predicted_class, separation), []), key=lambda c: c["source"]
            )
            if len(bucket) > per_bucket:
                bucket = sorted(rng.sample(bucket, per_bucket), key=lambda c: c["source"])
            cases.extend(bucket)
    if not cases:
        raise BenchmarkError("No benchmark cases could be selected.")
    return cases


def save_cases(cases: Sequence[Mapping[str, Any]], path: Optional[Path] = None) -> None:
    path = CASES_PATH if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as destination:
        for case in cases:
            destination.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")


def load_cases(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = CASES_PATH if path is None else path
    if not path.is_file():
        raise BenchmarkError(f"Missing benchmark cases at {path}.")
    return _read_raw_records(path)


def _fingerprint(case: Mapping[str, Any], model: str, digest: Optional[str]) -> str:
    material = {
        "case_id": case["case_id"],
        "classifier_input": case["classifier_input"],
        "model": model,
        "digest": digest,
        "options": BRIEF_GENERATION_OPTIONS,
        "think": BRIEF_THINK,
        "system_prompt": MEDGEMMA_SYSTEM_PROMPT,
        "prompt_version": BRIEF_PROMPT_VERSION,
        "validation_version": BRIEF_VALIDATION_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
    }
    return hashlib.sha256(_json_bytes(material)).hexdigest()


def _case_record(
    case: Mapping[str, Any],
    result: Mapping[str, Any],
    fingerprint: str,
) -> Dict[str, Any]:
    validation = result["validation"]
    attempts = result["attempts"]
    return {
        "case_id": case["case_id"],
        "source": case["source"],
        "true_label": case["true_label"],
        "predicted_class": case["classifier_input"]["predicted_class"],
        "separation": case["separation"],
        "classifier_agrees_with_true_label": case["classifier_agrees_with_true_label"],
        "classifier_input": case["classifier_input"],
        "fingerprint": fingerprint,
        "status": result["status"],
        "accepted": validation["accepted"],
        "flags": validation["flags"],
        "categories": validation["categories"],
        "first_attempt_accepted": result["first_attempt_accepted"],
        "retry_attempted": result["retry_attempted"],
        "retry_accepted": result["retry_accepted"],
        "retry_error": result["retry_error"],
        "model_response_text": result["model_response_text"],
        "display_text": result["display_text"],
        "presentation_source": result["presentation_source"],
        "attempts": [
            {
                "attempt_number": attempt["attempt_number"],
                "response_text": attempt["response_text"],
                "raw_response_text": attempt["raw_response_text"],
                "thought_trace_stripped": attempt["thought_trace_stripped"],
                "done_reason": attempt["done_reason"],
                "validation": attempt["validation"],
                "duration_seconds": attempt["duration_seconds"],
            }
            for attempt in attempts
        ],
        "metadata": result["metadata"],
        "prompt_version": BRIEF_PROMPT_VERSION,
        "validation_version": BRIEF_VALIDATION_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }


def run_benchmark(
    cases: Sequence[Mapping[str, Any]],
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    raw_path: Optional[Path] = None,
    limit: Optional[int] = None,
    resume: bool = True,
) -> List[Dict[str, Any]]:
    """Generate and validate one report per case, resuming finished cases."""
    raw_path = RAW_PATH if raw_path is None else raw_path
    if limit is not None:
        if limit < 1:
            raise BenchmarkError("limit must be a positive integer.")
        cases = list(cases)[:limit]

    model_details = get_model_details(base_url, model)
    cached: Dict[str, Dict[str, Any]] = {}
    if resume and raw_path.is_file():
        for record in _read_raw_records(raw_path):
            if record.get("prompt_version") != BRIEF_PROMPT_VERSION:
                continue
            if record.get("validation_version") != BRIEF_VALIDATION_VERSION:
                continue
            cached[str(record.get("fingerprint"))] = record

    records: List[Dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        fingerprint = _fingerprint(case, model, model_details.get("digest"))
        if fingerprint in cached:
            records.append(cached[fingerprint])
            print(f"[{index}/{len(cases)}] cached {case['case_id']}")
            continue
        try:
            result = generate_brief_explanation(
                case["classifier_input"],
                model=model,
                base_url=base_url,
                timeout=timeout,
            )
        except BenchmarkInputError as error:
            raise BenchmarkError(
                f"Case {case['case_id']} has an invalid classifier input: {error}"
            ) from error
        record = _case_record(case, result, fingerprint)
        _append_raw_record(raw_path, record)
        records.append(record)
        print(
            "[{}/{}] {} -> {} ({})".format(
                index,
                len(cases),
                case["case_id"],
                "accepted" if record["accepted"] else "rejected",
                record["separation"],
            )
        )
    return records


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return round(numerator / denominator, 4) if denominator else None


def _flag_counts(records: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for record in records:
        for flag in record["flags"]:
            counts[flag] = counts.get(flag, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _category_counts(records: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for record in records:
        for category in record["categories"]:
            counts[category] = counts.get(category, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _bucket_table(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for predicted_class in CLASS_ORDER:
        for separation in SEPARATION_BUCKETS:
            subset = [
                record
                for record in records
                if record["predicted_class"] == predicted_class
                and record["separation"] == separation
            ]
            if not subset:
                continue
            accepted = sum(1 for record in subset if record["accepted"])
            rows.append(
                {
                    "predicted_class": predicted_class,
                    "separation": separation,
                    "cases": len(subset),
                    "accepted": accepted,
                    "acceptance_rate": _ratio(accepted, len(subset)),
                }
            )
    return rows


def build_results(
    records: Sequence[Mapping[str, Any]],
    model: str = OLLAMA_MODEL,
    model_digest: Optional[str] = None,
) -> Dict[str, Any]:
    if not records:
        raise BenchmarkError("Cannot build results from an empty benchmark run.")
    total = len(records)
    accepted = sum(1 for record in records if record["accepted"])
    first_attempt = sum(1 for record in records if record["first_attempt_accepted"])
    retried = [record for record in records if record["retry_attempted"]]
    recovered = [record for record in retried if record["retry_accepted"]]
    durations = [
        record["metadata"]["response_duration_seconds"]
        for record in records
        if isinstance(record.get("metadata", {}).get("response_duration_seconds"), (int, float))
    ]
    truncated = [
        record
        for record in records
        if any(attempt.get("done_reason") == "length" for attempt in record["attempts"])
    ]
    traces = [
        record
        for record in records
        if any(attempt.get("thought_trace_stripped") for attempt in record["attempts"])
    ]
    agrees = sum(1 for record in records if record["classifier_agrees_with_true_label"])

    return {
        "benchmark_version": BENCHMARK_VERSION,
        "prompt_version": BRIEF_PROMPT_VERSION,
        "validation_version": BRIEF_VALIDATION_VERSION,
        "generation_options": dict(BRIEF_GENERATION_OPTIONS),
        "think": BRIEF_THINK,
        "score_decimals": SCORE_DECIMALS,
        "model": model,
        "model_digest": model_digest,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "acceptance": {
            "cases": total,
            "accepted": accepted,
            "rejected": total - accepted,
            "acceptance_rate": _ratio(accepted, total),
            "rejection_rate": _ratio(total - accepted, total),
            "first_attempt_accepted": first_attempt,
            "first_attempt_acceptance_rate": _ratio(first_attempt, total),
            "retry_attempted": len(retried),
            "retry_recovered": len(recovered),
        },
        "classifier_context": {
            "cases_where_prediction_matches_true_label": agrees,
            "classifier_agreement_rate": _ratio(agrees, total),
            "note": (
                "Agreement is reported for context only.  Report quality is judged on "
                "fidelity to the emitted classifier output, including cases where the "
                "classifier itself is wrong."
            ),
        },
        "failure_flags": _flag_counts(records),
        "failure_categories": _category_counts(records),
        "buckets": _bucket_table(records),
        "diagnostics": {
            "cases_with_truncated_generation": len(truncated),
            "cases_with_stripped_thought_trace": len(traces),
            "cases_using_deterministic_fallback": sum(
                1 for record in records if record["presentation_source"] == "deterministic_fallback"
            ),
            "mean_response_seconds": round(statistics.mean(durations), 3) if durations else None,
            "median_response_seconds": round(statistics.median(durations), 3) if durations else None,
        },
        "criterion": (
            "A case is accepted only when the deterministic validator reports zero flags. "
            "Scores, ranking, gaps, and separation language must match the CAD output "
            "exactly; close scores must also be described as uncertain; the four sections "
            "must appear in order; and the report must carry the calibration, image, and "
            "diagnostic limitations. No human-written answer key and no text-similarity "
            "metric is involved."
        ),
        "scope": (
            "Every figure below is deterministic validator acceptance (conformance), not "
            "clinical accuracy and not overall report quality. The validator checks report "
            "structure, numerical fidelity to the CAD output, required separation and "
            "uncertainty wording, and a closed set of unsupported-claim patterns. It does "
            "not judge relevance, clarity, completeness, or clinical usefulness, so an "
            "accepted report can still be thin or unhelpful, and a rejected report can "
            "still be sound."
        ),
        "sampling": (
            "Cases are not a random sample of the held-out split. The predictions of that "
            "split are partitioned into nine buckets (three predicted classes by three "
            "score-separation bands: close, moderate, clear), and up to eight cases are "
            "drawn per bucket with a fixed seed of 42. Buckets holding eight cases or fewer "
            "are used in full, so those buckets are a census rather than a sample. Most "
            "held-out predictions are clearly separated, so close and moderate cases are "
            "strongly over-represented compared with their natural frequency: this is a "
            "stratified stress sample of the hard cases, not a population estimate."
        ),
        "tuning_scope": (
            "The prompt and the validator were developed and tuned on this same sample: the "
            "uncertainty requirement, the sentence-bounded gap parsing, and the "
            "unsupported-claim patterns were added in response to failures observed in "
            "these cases. No held-out prompt-development split exists, so the acceptance "
            "rate is an upper bound measured on the tuning sample, not an unbiased estimate "
            "of behaviour on unseen data."
        ),
        "limitations": [
            "Cases are drawn from the held-out test split of the training archive, not from a clinical cohort.",
            "The classifier emits no uncertainty flag and its argmax always equals the predicted label, so the uncertainty-flag and label-score-conflict branches are covered by unit tests rather than by this benchmark.",
            "Acceptance measures faithfulness to the supplied CAD output, not the clinical correctness of the classifier.",
            "The validator matches patterns from a closed list: clinically wrong statements that use unfamiliar wording can still pass, so acceptance is not evidence of medical correctness.",
        ],
    }


def render_report(results: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> str:
    acceptance = results["acceptance"]
    diagnostics = results["diagnostics"]
    lines = [
        "# CAD Output Report Benchmark",
        "",
        "MedGemma writes a four-section report for the *actual* output of the trained "
        "classifier. Each case comes from a real forward pass over the held-out test "
        "split; nothing in this benchmark is scored against a human-written reference.",
        "",
        "## Configuration",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Benchmark version | `{results['benchmark_version']}` |",
        f"| Prompt version | `{results['prompt_version']}` |",
        f"| Validation version | `{results['validation_version']}` |",
        f"| Model | `{results['model']}` |",
        f"| Generation options | `{json.dumps(results['generation_options'], sort_keys=True)}` |",
        f"| Score precision | {results['score_decimals']} decimals |",
        f"| Cases | {acceptance['cases']} |",
        "",
        "## Acceptance",
        "",
        "| Metric | Count | Rate |",
        "| --- | --- | --- |",
        "| Accepted | {} | {} |".format(
            acceptance["accepted"], _percent(acceptance["acceptance_rate"])
        ),
        "| Rejected | {} | {} |".format(
            acceptance["rejected"], _percent(acceptance["rejection_rate"])
        ),
        "| First attempt accepted | {} | {} |".format(
            acceptance["first_attempt_accepted"],
            _percent(acceptance["first_attempt_acceptance_rate"]),
        ),
        "| Retry recovered | {} | — |".format(acceptance["retry_recovered"]),
        "",
        "## What This Acceptance Rate Measures",
        "",
        results["scope"],
        "",
        "The count above covers the model's own report only. {} of {} cases ended in the "
        "deterministic fallback after the model report was rejected; that renderer is "
        "checked against every case in this sample by the test suite, so what a user "
        "sees is always a passing report, while the figure above still records the "
        "model failure.".format(
            diagnostics["cases_using_deterministic_fallback"], acceptance["cases"]
        ),
        "",
        "## Sampling Method",
        "",
        results["sampling"],
        "",
        "## Tuning Scope",
        "",
        results["tuning_scope"],
        "",
        "## Acceptance By CAD Output Bucket",
        "",
        "| Predicted class | Separation | Cases | Accepted | Rate |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in results["buckets"]:
        lines.append(
            "| {} | {} | {} | {} | {} |".format(
                row["predicted_class"],
                row["separation"],
                row["cases"],
                row["accepted"],
                _percent(row["acceptance_rate"]),
            )
        )

    lines.extend(["", "## Remaining Rejection Flags", ""])
    if results["failure_flags"]:
        lines.extend(["| Flag | Cases |", "| --- | --- |"])
        for flag, count in results["failure_flags"].items():
            lines.append(f"| `{flag}` | {count} |")
    else:
        lines.append("No rejection flags were raised.")

    lines.extend(["", "## Rejection Categories", ""])
    if results["failure_categories"]:
        lines.extend(["| Category | Cases |", "| --- | --- |"])
        for category, count in results["failure_categories"].items():
            lines.append(f"| {category} | {count} |")
    else:
        lines.append("No rejection categories were raised.")

    lines.extend(
        [
            "",
            "## Generation Diagnostics",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Truncated generations (`done_reason=length`) | {diagnostics['cases_with_truncated_generation']} |",
            f"| Stripped thought traces | {diagnostics['cases_with_stripped_thought_trace']} |",
            f"| Deterministic fallbacks used | {diagnostics['cases_using_deterministic_fallback']} |",
            f"| Mean response time (s) | {diagnostics['mean_response_seconds']} |",
            f"| Median response time (s) | {diagnostics['median_response_seconds']} |",
            "",
            "## Classifier Context",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            "| Predictions matching the dataset label | {} / {} |".format(
                results["classifier_context"]["cases_where_prediction_matches_true_label"],
                acceptance["cases"],
            ),
            "| Agreement rate | {} |".format(
                _percent(results["classifier_context"]["classifier_agreement_rate"])
            ),
            "",
            results["classifier_context"]["note"],
            "",
            "## Acceptance Criterion",
            "",
            results["criterion"],
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in results["limitations"])

    rejected = [record for record in records if not record["accepted"]]
    if rejected:
        lines.extend(["", "## Rejected Cases", "", "| Case | Predicted | Separation | Flags |", "| --- | --- | --- | --- |"])
        for record in rejected:
            lines.append(
                "| `{}` | {} | {} | {} |".format(
                    record["case_id"],
                    record["predicted_class"],
                    record["separation"],
                    ", ".join(f"`{flag}`" for flag in record["flags"]) or "—",
                )
            )
    return "\n".join(lines) + "\n"


def _percent(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def save_outputs(
    records: Sequence[Mapping[str, Any]],
    results: Mapping[str, Any],
    results_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
) -> None:
    results_path = RESULTS_PATH if results_path is None else results_path
    report_path = REPORT_PATH if report_path is None else report_path
    _atomic_write_json(results_path, results)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(results, records), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark MedGemma report fidelity against real classifier output."
    )
    parser.add_argument("--build-cases", action="store_true", help="re-run the classifier over the test split")
    parser.add_argument("--cases-per-class", type=int, default=DEFAULT_PER_BUCKET)
    parser.add_argument("--limit", type=int, default=None, help="cap the number of generated reports")
    parser.add_argument("--model", default=OLLAMA_MODEL)
    parser.add_argument("--base-url", default=OLLAMA_BASE_URL)
    parser.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT_SECONDS)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-resume", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.build_cases:
        predictions = predict_test_split(device=arguments.device)
        save_predictions(predictions)
        cases = select_benchmark_cases(predictions, per_bucket=arguments.cases_per_class)
        save_cases(cases)
        print(f"Wrote {len(cases)} benchmark cases to {CASES_PATH}")
    cases = load_cases()

    try:
        model_details = get_model_details(arguments.base_url, arguments.model, timeout=5)
    except OllamaError as error:
        results = {
            "benchmark_version": BENCHMARK_VERSION,
            "prompt_version": BRIEF_PROMPT_VERSION,
            "validation_version": BRIEF_VALIDATION_VERSION,
            "generation_options": dict(BRIEF_GENERATION_OPTIONS),
            "model": arguments.model,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "status": "blocked_ollama_unavailable",
            "error": str(error),
            "acceptance": {"cases": 0, "accepted": 0, "rejected": 0, "acceptance_rate": None},
        }
        _atomic_write_json(RESULTS_PATH, results)
        print(f"Benchmark blocked: {error}")
        return 1

    records = run_benchmark(
        cases,
        model=arguments.model,
        base_url=arguments.base_url,
        timeout=arguments.timeout,
        limit=arguments.limit,
        resume=not arguments.no_resume,
    )
    results = build_results(records, model=arguments.model, model_digest=model_details.get("digest"))
    save_outputs(records, results)
    acceptance = results["acceptance"]
    print(
        "Accepted {}/{} ({})".format(
            acceptance["accepted"], acceptance["cases"], _percent(acceptance["acceptance_rate"])
        )
    )
    print(f"Results: {RESULTS_PATH}")
    print(f"Report:  {REPORT_PATH}")
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
