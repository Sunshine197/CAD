import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from src.llm_evaluator import (
    CLASS_ORDER,
    GENERATION_OPTIONS,
    SCORE_DECIMALS,
    BenchmarkInputError,
    OllamaError,
    _append_raw_record,
    _atomic_write_json,
    _json_bytes,
    _read_raw_records,
    _request_json,
    get_model_details,
    quantize_scores,
    validate_classifier_input,
)


def valid_prediction():
    return {
        "predicted_class": "glaucoma",
        "scores": {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2},
        "class_order": ["cataract", "glaucoma", "normal"],
    }


class MockResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ClassifierInputContractTests(unittest.TestCase):
    def test_valid_input_is_normalized_to_canonical_class_order(self):
        clean = validate_classifier_input(valid_prediction())
        self.assertEqual(clean["predicted_class"], "glaucoma")
        self.assertEqual(clean["class_order"], list(CLASS_ORDER))
        self.assertEqual(
            clean["scores"], {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2}
        )
        self.assertIsInstance(clean["scores"]["glaucoma"], float)

    def test_label_score_contradiction_is_preserved_not_resolved(self):
        contradictory = valid_prediction()
        contradictory["predicted_class"] = "cataract"
        self.assertEqual(
            validate_classifier_input(contradictory)["predicted_class"], "cataract"
        )

    def test_optional_uncertainty_flag_is_not_invented(self):
        self.assertNotIn("uncertainty_flag", validate_classifier_input(valid_prediction()))

    def test_malformed_inputs_are_rejected(self):
        cases = []

        missing_class = valid_prediction()
        missing_class["scores"].pop("normal")
        cases.append((missing_class, "exactly the three"))

        extra_class = valid_prediction()
        extra_class["scores"]["diabetic_retinopathy"] = 0.0
        cases.append((extra_class, "exactly the three"))

        nan_score = valid_prediction()
        nan_score["scores"]["normal"] = float("nan")
        cases.append((nan_score, "finite"))

        bool_score = valid_prediction()
        bool_score["scores"]["cataract"] = True
        cases.append((bool_score, "finite"))

        out_of_range = valid_prediction()
        out_of_range["scores"]["cataract"] = 1.4
        cases.append((out_of_range, "finite"))

        bad_sum = valid_prediction()
        bad_sum["scores"]["cataract"] = 0.9
        cases.append((bad_sum, "sum"))

        bad_label = valid_prediction()
        bad_label["predicted_class"] = "diabetic_retinopathy"
        cases.append((bad_label, "cataract, glaucoma, or normal"))

        bad_order = valid_prediction()
        bad_order["class_order"] = ["normal", "glaucoma", "cataract"]
        cases.append((bad_order, "Class order"))

        missing_order = valid_prediction()
        missing_order.pop("class_order")
        cases.append((missing_order, "Class order"))

        for value, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(BenchmarkInputError, message):
                    validate_classifier_input(value)

    def test_non_object_input_is_rejected(self):
        for value in (None, "scores", [], 3):
            with self.subTest(value=value):
                with self.assertRaisesRegex(BenchmarkInputError, "object"):
                    validate_classifier_input(value)

    def test_scores_within_tolerance_sum_are_accepted(self):
        near_one = {
            "predicted_class": "normal",
            "scores": {"cataract": 0.3, "glaucoma": 0.3, "normal": 0.4005},
            "class_order": ["cataract", "glaucoma", "normal"],
        }
        self.assertEqual(validate_classifier_input(near_one)["predicted_class"], "normal")


class ScorePrecisionTests(unittest.TestCase):
    def test_softmax_floats_are_reported_at_three_decimals(self):
        quantized = quantize_scores(
            {
                "cataract": 0.5157204270362854,
                "glaucoma": 0.47596389055252075,
                "normal": 0.008315687999129295,
            }
        )
        self.assertEqual(
            quantized, {"cataract": 0.516, "glaucoma": 0.476, "normal": 0.008}
        )
        self.assertAlmostEqual(sum(quantized.values()), 1.0, places=9)

    def test_existing_ties_and_ordering_are_preserved(self):
        self.assertEqual(
            quantize_scores({"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2}),
            {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2},
        )

    def test_precision_increases_when_rounding_would_break_a_comparison(self):
        scores = {"cataract": 0.33335, "glaucoma": 0.33335, "normal": 0.3333}
        self.assertEqual(quantize_scores(scores), scores)

    def test_validation_reports_quantized_scores(self):
        clean = validate_classifier_input(
            {
                "predicted_class": "cataract",
                "scores": {
                    "cataract": 0.5157204270362854,
                    "glaucoma": 0.47596389055252075,
                    "normal": 0.008315687999129295,
                },
                "class_order": ["cataract", "glaucoma", "normal"],
            }
        )
        self.assertEqual(
            clean["scores"], {"cataract": 0.516, "glaucoma": 0.476, "normal": 0.008}
        )
        self.assertEqual(SCORE_DECIMALS, 3)


class TransportTests(unittest.TestCase):
    def test_get_request_returns_decoded_body_and_duration(self):
        body = json.dumps({"models": []}).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=MockResponse(body)):
            result, duration = _request_json("http://localhost:11434/api/tags", 5)
        self.assertEqual(result, {"models": []})
        self.assertGreaterEqual(duration, 0.0)

    def test_post_request_sends_json_payload(self):
        body = json.dumps({"message": {"content": "ok"}}).encode("utf-8")
        captured = {}

        def fake_urlopen(request, timeout):
            captured["data"] = request.data
            captured["content_type"] = request.headers.get("Content-type")
            captured["timeout"] = timeout
            return MockResponse(body)

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result, _ = _request_json(
                "http://localhost:11434/api/chat", 30, {"model": "medgemma1.5:4b"}
            )

        self.assertEqual(result["message"]["content"], "ok")
        self.assertEqual(json.loads(captured["data"].decode("utf-8")), {
            "model": "medgemma1.5:4b"
        })
        self.assertEqual(captured["content_type"], "application/json")
        self.assertEqual(captured["timeout"], 30)

    def test_http_error_reports_status_code_only(self):
        http_error = urllib.error.HTTPError(
            "http://localhost", 503, "internal text", {}, None
        )
        with patch("urllib.request.urlopen", side_effect=http_error):
            with self.assertRaisesRegex(OllamaError, "503"):
                _request_json("http://localhost", timeout=1)

    def test_connection_failure_is_reported_as_unreachable(self):
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError()),
        ):
            with self.assertRaisesRegex(OllamaError, "connect"):
                _request_json("http://localhost", timeout=1)

    def test_timeout_is_reported_distinctly(self):
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError(TimeoutError("timed out")),
        ):
            with self.assertRaisesRegex(OllamaError, "timed out"):
                _request_json("http://localhost", timeout=1)

    def test_unreadable_and_unexpected_bodies_are_rejected(self):
        with patch("urllib.request.urlopen", return_value=MockResponse(b"not json")):
            with self.assertRaisesRegex(OllamaError, "unreadable"):
                _request_json("http://localhost", timeout=1)

        with patch("urllib.request.urlopen", return_value=MockResponse(b"[1, 2]")):
            with self.assertRaisesRegex(OllamaError, "structure"):
                _request_json("http://localhost", timeout=1)


class ModelDiscoveryTests(unittest.TestCase):
    def test_present_model_returns_its_digest(self):
        body = json.dumps(
            {"models": [{"name": "medgemma1.5:4b", "digest": "sha256:abc"}]}
        ).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=MockResponse(body)):
            details = get_model_details()
        self.assertEqual(details, {"model": "medgemma1.5:4b", "digest": "sha256:abc"})

    def test_absent_digest_is_reported_as_none(self):
        body = json.dumps({"models": [{"name": "medgemma1.5:4b"}]}).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=MockResponse(body)):
            details = get_model_details()
        self.assertIsNone(details["digest"])

    def test_missing_model_names_the_pull_command(self):
        body = json.dumps({"models": [{"name": "other:1b"}]}).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=MockResponse(body)):
            with self.assertRaisesRegex(OllamaError, "not available locally"):
                get_model_details()

    def test_unexpected_model_list_is_rejected(self):
        body = json.dumps({"models": "nope"}).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=MockResponse(body)):
            with self.assertRaisesRegex(OllamaError, "model list"):
                get_model_details()


class RawLogTests(unittest.TestCase):
    def test_append_and_read_round_trip_preserves_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nested" / "raw.jsonl"
            _append_raw_record(path, {"case_id": "b", "value": 2})
            _append_raw_record(path, {"case_id": "a", "value": 1})
            records = _read_raw_records(path)
            self.assertEqual([record["case_id"] for record in records], ["b", "a"])
            self.assertEqual(
                path.read_text(encoding="utf-8").splitlines()[0],
                '{"case_id": "b", "value": 2}',
            )

    def test_missing_log_reads_as_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self.assertEqual(_read_raw_records(Path(temp_dir) / "absent.jsonl"), [])

    def test_blank_lines_are_skipped_and_malformed_lines_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "raw.jsonl"
            path.write_text('{"case_id": "a"}\n\n', encoding="utf-8")
            self.assertEqual(len(_read_raw_records(path)), 1)

            path.write_text('{"case_id": "a"}\nnot json\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                _read_raw_records(path)

            path.write_text("[1, 2]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not an object"):
                _read_raw_records(path)

    def test_atomic_write_leaves_no_temporary_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "out" / "results.json"
            _atomic_write_json(path, {"ok": True, "nested": {"a": [1, 2]}})
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"ok": True, "nested": {"a": [1, 2]}},
            )
            self.assertEqual(
                [item.name for item in path.parent.iterdir()], ["results.json"]
            )

    def test_json_bytes_is_stable_and_key_sorted(self):
        first = _json_bytes({"b": 1, "a": 2})
        second = _json_bytes({"a": 2, "b": 1})
        self.assertEqual(first, second)
        self.assertEqual(first, b'{"a":2,"b":1}')


class ConfigurationTests(unittest.TestCase):
    def test_generation_defaults_are_pinned_and_deterministic(self):
        self.assertEqual(GENERATION_OPTIONS["temperature"], 0.2)
        self.assertEqual(GENERATION_OPTIONS["seed"], 42)
        self.assertEqual(GENERATION_OPTIONS["num_predict"], 1024)
        self.assertEqual(GENERATION_OPTIONS["frequency_penalty"], 0.4)

    def test_class_order_is_canonical(self):
        self.assertEqual(CLASS_ORDER, ("cataract", "glaucoma", "normal"))


if __name__ == "__main__":
    unittest.main()
