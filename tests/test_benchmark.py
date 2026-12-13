import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import benchmark
from src.llm_brief import (
    BRIEF_PROMPT_VERSION,
    BRIEF_VALIDATION_VERSION,
    render_brief_fallback,
    validate_brief_explanation,
)
from src.llm_hardening import build_factual_summary

VALID_REPORT = (
    "**CAD Result:** The classifier-generated predicted class is glaucoma.\n"
    "**Score Interpretation:** Scores rank glaucoma (0.6), cataract (0.2), "
    "normal (0.2). The leading scores are clearly separated, with a top-two "
    "score gap of 0.4.\n"
    "**Findings:** The structured output reports a predicted class and "
    "classifier scores only; it does not provide retinal findings.\n"
    "**Impression:** The algorithm-generated classification result is "
    "glaucoma; it is not a confirmed clinical diagnosis.\n"
    "**Limitations:** Scores are uncalibrated softmax outputs, not calibrated "
    "probabilities. No image was inspected, so no image findings or medical "
    "diagnosis can be established.\n"
    "**Next Steps:** The suggestions below support a clinician's "
    "interpretation of this output and describe the assessment a clinician may "
    "consider before acting on the result.\n"
    "**Recommended Clinical Assessment:** Measurement of intraocular pressure "
    "and examination of the optic nerve head are appropriate, with visual field "
    "testing when clinically indicated.\n"
    "**Clinical Follow-up Considerations:** If the assessment supports the CAD "
    "impression, further management should follow established clinical guidance "
    "for that condition.\n"
    "**Clinical Limitations:** A retinal fundus photograph alone cannot establish "
    "glaucoma, which requires intraocular pressure measurement.\n"
    "**References:** American Academy of Ophthalmology, Preferred Practice "
    "Pattern: Primary Open-Angle Glaucoma; National Eye Institute: Glaucoma."
)


def record(true_label="glaucoma", predicted="glaucoma", gap=0.4, source="glaucoma/img1.jpg"):
    """Build a classifier record whose scores imply *gap* at report precision."""
    others = [name for name in ("cataract", "glaucoma", "normal") if name != predicted]
    remainder = round(1.0 - gap, 3)
    scores = {predicted: round(gap + remainder / 2, 3)}
    scores[others[0]] = round(remainder / 2, 3)
    scores[others[1]] = round(remainder - scores[others[0]], 3)
    return {
        "source": source,
        "true_label": true_label,
        "predicted_class": predicted,
        "scores": scores,
        "class_order": ["cataract", "glaucoma", "normal"],
        "top_two_gap": gap,
        "separation": benchmark._separation(gap),
    }


def ophthalmic_case(case_id="glaucoma|glaucoma|img1", separation="clear"):
    return {
        "case_id": case_id,
        "source": "glaucoma/img1.jpg",
        "true_label": "glaucoma",
        "classifier_input": {
            "predicted_class": "glaucoma",
            "scores": {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2},
            "class_order": ["cataract", "glaucoma", "normal"],
        },
        "separation": separation,
        "top_two_gap": 0.4,
        "classifier_agrees_with_true_label": True,
    }


class SeparationTests(unittest.TestCase):
    def test_thresholds_are_inclusive_on_the_lower_bucket(self):
        self.assertEqual(benchmark._separation(0.0), "close")
        self.assertEqual(benchmark._separation(0.09), "close")
        self.assertEqual(benchmark._separation(0.10), "moderate")
        self.assertEqual(benchmark._separation(0.29), "moderate")
        self.assertEqual(benchmark._separation(0.30), "clear")
        self.assertEqual(benchmark._separation(0.99), "clear")


class CaseSelectionTests(unittest.TestCase):
    def _predictions(self, per_cell=20):
        predictions = []
        for predicted in ("cataract", "glaucoma", "normal"):
            for gap in (0.05, 0.20, 0.50):
                for index in range(per_cell):
                    predictions.append(
                        record(
                            predicted=predicted,
                            gap=gap,
                            source="{}/img{:02d}.jpg".format(predicted, index),
                        )
                    )
        return predictions

    def test_every_bucket_is_capped_and_represented(self):
        cases = benchmark.select_benchmark_cases(self._predictions(), per_bucket=4)
        self.assertEqual(len(cases), 3 * 3 * 4)
        buckets = {}
        for case in cases:
            key = (case["classifier_input"]["predicted_class"], case["separation"])
            buckets[key] = buckets.get(key, 0) + 1
        self.assertEqual(set(buckets.values()), {4})
        self.assertEqual(len(buckets), 9)

    def test_selection_is_deterministic_for_a_fixed_seed(self):
        first = benchmark.select_benchmark_cases(self._predictions(), per_bucket=3)
        second = benchmark.select_benchmark_cases(self._predictions(), per_bucket=3)
        self.assertEqual(
            [case["case_id"] for case in first], [case["case_id"] for case in second]
        )

    def test_cases_only_contain_real_cad_output(self):
        case = benchmark.select_benchmark_cases(self._predictions(), per_bucket=1)[0]
        self.assertEqual(
            set(case),
            {
                "case_id",
                "source",
                "true_label",
                "classifier_input",
                "separation",
                "top_two_gap",
                "classifier_agrees_with_true_label",
            },
        )
        self.assertEqual(
            set(case["classifier_input"]),
            {"predicted_class", "scores", "class_order"},
        )
        self.assertNotIn("reference_report", case)

    def test_agreement_flag_tracks_misclassification(self):
        predictions = [
            record(true_label="glaucoma", predicted="normal", gap=0.5, source="a.jpg")
        ]
        case = benchmark.select_benchmark_cases(predictions, per_bucket=2)[0]
        self.assertFalse(case["classifier_agrees_with_true_label"])
        self.assertEqual(case["classifier_input"]["predicted_class"], "normal")

    def test_invalid_bucket_size_is_rejected(self):
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.select_benchmark_cases(self._predictions(), per_bucket=0)

    def test_empty_prediction_set_is_rejected(self):
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.select_benchmark_cases([], per_bucket=4)

    def test_cases_round_trip_through_jsonl(self):
        cases = benchmark.select_benchmark_cases(self._predictions(), per_bucket=1)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "cases.jsonl"
            benchmark.save_cases(cases, path)
            self.assertEqual(benchmark.load_cases(path), cases)
            with self.assertRaises(benchmark.BenchmarkError):
                benchmark.load_cases(Path(temp_dir) / "absent.jsonl")


class BenchmarkRunTests(unittest.TestCase):
    def test_accepted_generation_is_recorded_and_reused_on_resume(self):
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": VALID_REPORT},
            "done_reason": "stop",
            "eval_count": 120,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_path = Path(temp_dir) / "raw.jsonl"
            with patch(
                "src.benchmark.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "digest-1"},
            ), patch(
                "src.llm_brief.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "digest-1"},
            ), patch(
                "src.llm_brief._request_json", return_value=(response, 0.25)
            ) as request:
                first = benchmark.run_benchmark(
                    [ophthalmic_case()], raw_path=raw_path
                )
                second = benchmark.run_benchmark(
                    [ophthalmic_case()], raw_path=raw_path
                )

        self.assertEqual(len(first), 1)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(first[0]["case_id"], second[0]["case_id"])
        self.assertTrue(first[0]["accepted"])
        self.assertEqual(first[0]["presentation_source"], "medgemma")
        self.assertEqual(first[0]["classifier_input"]["predicted_class"], "glaucoma")
        self.assertEqual(first[0]["prompt_version"], BRIEF_PROMPT_VERSION)
        self.assertEqual(first[0]["validation_version"], BRIEF_VALIDATION_VERSION)

    def test_records_from_an_older_validation_version_are_not_reused(self):
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": VALID_REPORT},
            "done_reason": "stop",
            "eval_count": 120,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_path = Path(temp_dir) / "raw.jsonl"
            with patch(
                "src.benchmark.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "digest-1"},
            ), patch(
                "src.llm_brief.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "digest-1"},
            ), patch(
                "src.llm_brief._request_json", return_value=(response, 0.25)
            ) as request:
                benchmark.run_benchmark([ophthalmic_case()], raw_path=raw_path)

                # Re-label the recorded case as if it came from the previous
                # validation build, keeping its fingerprint untouched.
                stale = [
                    json.loads(line)
                    for line in raw_path.read_text("utf-8").splitlines()
                ]
                self.assertEqual(len(stale), 1)
                for record in stale:
                    record["validation_version"] = "cad-output-report-validation-v9"
                raw_path.write_text(
                    "".join(json.dumps(record) + "\n" for record in stale),
                    encoding="utf-8",
                )

                benchmark.run_benchmark([ophthalmic_case()], raw_path=raw_path)

        self.assertEqual(request.call_count, 2)

    def test_changed_generation_options_are_not_reused(self):
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": VALID_REPORT},
            "done_reason": "stop",
            "eval_count": 120,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_path = Path(temp_dir) / "raw.jsonl"
            with patch(
                "src.benchmark.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "digest-1"},
            ), patch(
                "src.llm_brief.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "digest-1"},
            ), patch(
                "src.llm_brief._request_json", return_value=(response, 0.25)
            ) as request:
                benchmark.run_benchmark([ophthalmic_case()], raw_path=raw_path)

                # Same case, model, prompt, and validation build; only the sampling
                # configuration differs, so the cached row must not be reused.
                with patch.dict(
                    benchmark.BRIEF_GENERATION_OPTIONS, {"num_ctx": 4096}
                ):
                    benchmark.run_benchmark([ophthalmic_case()], raw_path=raw_path)
            fingerprints = [
                json.loads(line)["fingerprint"]
                for line in raw_path.read_text("utf-8").splitlines()
            ]

        self.assertEqual(request.call_count, 2)
        self.assertEqual(len(fingerprints), 2)
        self.assertNotEqual(fingerprints[0], fingerprints[1])

    def test_rejected_generation_falls_back_and_records_flags(self):
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": "The patient has severe glaucoma."},
            "done_reason": "stop",
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "src.benchmark.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "digest-1"},
            ), patch(
                "src.llm_brief.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "digest-1"},
            ), patch(
                "src.llm_brief._request_json", return_value=(response, 0.25)
            ):
                records = benchmark.run_benchmark(
                    [ophthalmic_case()], raw_path=Path(temp_dir) / "raw.jsonl"
                )

        self.assertFalse(records[0]["accepted"])
        self.assertEqual(records[0]["presentation_source"], "deterministic_fallback")
        self.assertTrue(records[0]["flags"])
        self.assertIn("report_sections_missing_or_out_of_order", records[0]["flags"])

    def test_limit_caps_generated_reports(self):
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": VALID_REPORT},
            "done_reason": "stop",
        }
        cases = [ophthalmic_case(case_id="a"), ophthalmic_case(case_id="b")]
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "src.benchmark.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "d"},
            ), patch(
                "src.llm_brief.get_model_details",
                return_value={"model": "medgemma1.5:4b", "digest": "d"},
            ), patch(
                "src.llm_brief._request_json", return_value=(response, 0.1)
            ):
                records = benchmark.run_benchmark(
                    cases, raw_path=Path(temp_dir) / "raw.jsonl", limit=1
                )
        self.assertEqual([item["case_id"] for item in records], ["a"])

    def test_invalid_limit_is_rejected(self):
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.run_benchmark([ophthalmic_case()], limit=0)


class ResultsAggregationTests(unittest.TestCase):
    def _records(self):
        accepted = {
            "case_id": "accepted",
            "source": "a.jpg",
            "true_label": "glaucoma",
            "predicted_class": "glaucoma",
            "separation": "clear",
            "classifier_agrees_with_true_label": True,
            "classifier_input": {"predicted_class": "glaucoma"},
            "fingerprint": "f1",
            "status": "accepted",
            "accepted": True,
            "flags": [],
            "categories": {},
            "first_attempt_accepted": True,
            "retry_attempted": False,
            "retry_accepted": None,
            "retry_error": None,
            "model_response_text": VALID_REPORT,
            "display_text": VALID_REPORT,
            "presentation_source": "medgemma",
            "attempts": [{"attempt_number": 1, "done_reason": "stop",
                          "thought_trace_stripped": False}],
            "metadata": {"response_duration_seconds": 2.0},
        }
        rejected = json.loads(json.dumps(accepted))
        rejected.update(
            {
                "case_id": "rejected",
                "source": "b.jpg",
                "true_label": "normal",
                "predicted_class": "normal",
                "separation": "close",
                "classifier_agrees_with_true_label": False,
                "status": "rejected",
                "accepted": False,
                "flags": ["prohibited_score_description:probability"],
                "categories": {"limitations_and_safety": [
                    "prohibited_score_description:probability"]},
                "first_attempt_accepted": False,
                "retry_attempted": True,
                "retry_accepted": False,
                "presentation_source": "deterministic_fallback",
                "attempts": [
                    {"attempt_number": 1, "done_reason": "length",
                     "thought_trace_stripped": True},
                    {"attempt_number": 2, "done_reason": "length",
                     "thought_trace_stripped": False},
                ],
                "metadata": {"response_duration_seconds": 4.0},
            }
        )
        return [accepted, rejected]

    def test_acceptance_counts_and_rates(self):
        results = benchmark.build_results(self._records())
        acceptance = results["acceptance"]
        self.assertEqual(acceptance["cases"], 2)
        self.assertEqual(acceptance["accepted"], 1)
        self.assertEqual(acceptance["rejected"], 1)
        self.assertEqual(acceptance["acceptance_rate"], 0.5)
        self.assertEqual(acceptance["first_attempt_accepted"], 1)
        self.assertEqual(acceptance["retry_attempted"], 1)
        self.assertEqual(acceptance["retry_recovered"], 0)
        self.assertEqual(results["classifier_context"]["classifier_agreement_rate"], 0.5)

    def test_flags_buckets_and_diagnostics(self):
        results = benchmark.build_results(self._records())
        self.assertEqual(
            results["failure_flags"],
            {"prohibited_score_description:probability": 1},
        )
        self.assertEqual(len(results["buckets"]), 2)
        self.assertEqual(results["diagnostics"]["cases_with_truncated_generation"], 1)
        self.assertEqual(results["diagnostics"]["cases_with_stripped_thought_trace"], 1)
        self.assertEqual(results["diagnostics"]["cases_using_deterministic_fallback"], 1)
        self.assertEqual(results["diagnostics"]["mean_response_seconds"], 3.0)

    def test_empty_run_cannot_be_aggregated(self):
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.build_results([])

    def test_report_is_reference_free_and_reports_the_rate(self):
        records = self._records()
        report = benchmark.render_report(benchmark.build_results(records), records)
        self.assertIn("# CAD Output Report Benchmark", report)
        self.assertIn("50.0%", report)
        self.assertIn("## Acceptance By CAD Output Bucket", report)
        self.assertIn("## Rejected Cases", report)
        self.assertIn("prohibited_score_description:probability", report)
        for forbidden in ("BLEU", "ROUGE", "reference report"):
            self.assertNotIn(forbidden, report)

    def test_outputs_are_written_to_disk(self):
        records = self._records()
        results = benchmark.build_results(records)
        with tempfile.TemporaryDirectory() as temp_dir:
            results_path = Path(temp_dir) / "results.json"
            report_path = Path(temp_dir) / "report.md"
            benchmark.save_outputs(records, results, results_path, report_path)
            self.assertEqual(
                json.loads(results_path.read_text(encoding="utf-8"))["acceptance"]["cases"],
                2,
            )
            self.assertTrue(report_path.read_text(encoding="utf-8").startswith("#"))


class DeterministicFallbackCoverageTests(unittest.TestCase):
    def test_fallback_is_valid_for_every_committed_benchmark_case(self):
        """The deterministic fallback must be acceptable for the whole sample, not
        just for one hand-written case: it is what users see when generation fails.
        """
        cases = benchmark.load_cases()
        self.assertGreater(len(cases), 1)
        for case in cases:
            with self.subTest(case=case["case_id"]):
                summary = build_factual_summary(case["classifier_input"])
                validation = validate_brief_explanation(
                    render_brief_fallback(summary), summary
                )
                self.assertTrue(validation["accepted"], validation["flags"])


class BlockedRunTests(unittest.TestCase):
    def test_unavailable_ollama_records_a_blocked_run_without_generating(self):
        from src.llm_evaluator import OllamaError

        with tempfile.TemporaryDirectory() as temp_dir:
            results_path = Path(temp_dir) / "results.json"
            cases_path = Path(temp_dir) / "cases.jsonl"
            benchmark.save_cases([ophthalmic_case()], cases_path)
            with patch.object(benchmark, "CASES_PATH", cases_path), patch.object(
                benchmark, "RESULTS_PATH", results_path
            ), patch(
                "src.benchmark.get_model_details",
                side_effect=OllamaError("Ollama unavailable for test."),
            ), patch(
                "src.benchmark.generate_brief_explanation"
            ) as generate:
                exit_code = benchmark.main([])

            generate.assert_not_called()
            self.assertEqual(exit_code, 1)
            written = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertEqual(written["status"], "blocked_ollama_unavailable")
            self.assertEqual(written["acceptance"]["cases"], 0)
            self.assertIsNone(written["acceptance"]["acceptance_rate"])


if __name__ == "__main__":
    unittest.main()
