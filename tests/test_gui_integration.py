"""GUI integration tests: uploaded image -> classifier -> report pipeline.

The mock-based tests drive the Gradio presentation layer through an injected
:class:`InferenceService`, so they verify the wiring (image path, classifier
output, validation status, fallback labelling) without a language model.

``ActualModelIntegrationTests`` performs a real forward pass with the committed
checkpoint; it is skipped automatically when the checkpoint is missing.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import gradio as gr

import app
from src.inference_service import InferenceService
from src.llm_evaluator import CLASS_ORDER, OllamaError
from src.predictor import InvalidImageError

VALID_REPORT = (
    "**CAD Result:** The classifier-generated class is glaucoma.\n"
    "**Score Interpretation:** Glaucoma has a score of 0.6; cataract and "
    "normal each have a score of 0.2. The leading classes are clearly "
    "separated, with a top-two score gap of 0.4.\n"
    "**Limitations:** This report is based on the CAD system's classification "
    "results. MedGemma does not independently examine the retinal image or "
    "verify the classification. The scores represent the model's output and "
    "should not be interpreted as confirmed probabilities. The result is not a "
    "confirmed medical diagnosis and should be reviewed by a qualified "
    "eye-care professional.\n"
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
UNSAFE_REPORT = "The image shows severe glaucoma; start treatment immediately."
CHECKPOINT = Path(__file__).resolve().parents[1] / "best_eye_disease_model.pth"


class FakePredictor:
    """Stands in for EyeDiseasePredictor and records the uploaded path."""

    def __init__(self, prediction=None, error=None):
        self.prediction = prediction or {
            "predicted_class": "glaucoma",
            "scores": {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2},
        }
        self.error = error
        self.calls = []

    def predict(self, image_path):
        self.calls.append(str(image_path))
        if self.error is not None:
            raise self.error
        return self.prediction


def make_image(directory, name="upload.png"):
    path = Path(directory) / name
    Image.new("RGB", (64, 64), color=(90, 40, 40)).save(path)
    return str(path)


def generated_result(text, **overrides):
    generated = {
        "model_response_text": text,
        "prompt_version": "test-prompt",
        "metadata": {"model": "medgemma1.5:4b", "response_duration_seconds": 1.5},
        "first_attempt_accepted": True,
        "retry_attempted": False,
        "retry_accepted": None,
    }
    generated.update(overrides)
    return generated


class ImageToClassifierTests(unittest.TestCase):
    def test_uploaded_image_path_reaches_the_predictor(self):
        predictor = FakePredictor()
        service = InferenceService(predictor=predictor, llm_enabled=False)
        with tempfile.TemporaryDirectory() as tmp:
            path = make_image(tmp)
            analysis = app.analyze_image(path, service=service)
        self.assertTrue(analysis["ok"])
        self.assertEqual(predictor.calls, [path])
        classifier = analysis["result"]["classifier"]
        self.assertEqual(classifier["predicted_class"], "glaucoma")
        self.assertEqual(
            list(classifier["scores"]), ["cataract", "glaucoma", "normal"]
        )
        self.assertEqual(classifier["score_separation"], "clear")

    def test_classifier_output_is_passed_to_the_report_generator(self):
        captured = {}

        def generator(classifier_input):
            captured.update(classifier_input)
            return generated_result(VALID_REPORT)

        service = InferenceService(
            predictor=FakePredictor(), explanation_generator=generator
        )
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=service)
        self.assertTrue(analysis["ok"])
        self.assertEqual(captured["predicted_class"], "glaucoma")
        self.assertEqual(
            captured["scores"],
            {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2},
        )
        self.assertEqual(list(captured["class_order"]), list(CLASS_ORDER))
        classifier = analysis["result"]["classifier"]
        self.assertEqual(
            classifier["scores"],
            {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2},
        )

    def test_empty_or_unsupported_uploads_never_reach_the_classifier(self):
        predictor = FakePredictor()
        service = InferenceService(predictor=predictor, llm_enabled=False)
        missing = app.analyze_image(None, service=service)
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["error_code"], "no_image")
        unsupported = app.analyze_image("clinical-notes.txt", service=service)
        self.assertFalse(unsupported["ok"])
        self.assertEqual(unsupported["error_code"], "unsupported_format")
        self.assertEqual(predictor.calls, [])


class ReportProvenanceTests(unittest.TestCase):
    def _valid_service(self):
        return InferenceService(
            predictor=FakePredictor(),
            explanation_generator=Mock(return_value=generated_result(VALID_REPORT)),
        )

    def test_medgemma_generated_report_is_labelled_correctly(self):
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=self._valid_service())
        view = app.build_view(analysis)
        self.assertIn("MedGemma-generated report", view["source_badge"])
        self.assertIn("Passed — zero flags", view["validation"])
        self.assertIn("Not required — first attempt passed", view["validation"])
        self.assertIn("1.5 s", view["validation"])
        download = Path(view["download"])
        try:
            self.assertEqual(download.suffix, ".pdf")
            data = download.read_bytes()
        finally:
            download.unlink()
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertIn(b"Report source", data)
        self.assertIn(b"MedGemma-generated report", data)
        self.assertIn(b"not a confirmed medical diagnosis", data)
        self.assertIn(b"Next Steps", data)

    def test_report_sections_are_rendered_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=self._valid_service())
        view = app.build_view(analysis)
        headings = [
            "### CAD Result",
            "### Score Interpretation",
            "### Limitations",
            "### Next Steps",
        ]
        positions = [view["report"].find(heading) for heading in headings]
        self.assertNotIn(-1, positions)
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("### Findings", view["report"])
        self.assertNotIn("### Impression", view["report"])
        Path(view["download"]).unlink()

    def test_next_steps_subsections_appear_in_text_and_pdf(self):
        """Both formats must carry the same four clinical sub-sections."""
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=self._valid_service())
        view = app.build_view(analysis)
        for label in (
            "#### Recommended Clinical Assessment",
            "#### Clinical Follow-up Considerations",
            "#### Clinical Limitations",
            "#### References",
        ):
            self.assertIn(label, view["report"])
        path = Path(view["download"])
        try:
            data = path.read_bytes()
        finally:
            path.unlink()
        for label in (
            b"Recommended Clinical Assessment",
            b"Clinical Follow-up Considerations",
            b"Clinical Limitations",
            b"References",
            b"American Academy of Ophthalmology",
        ):
            self.assertIn(label, data)

    def test_bulleted_subheadings_are_normalised(self):
        """MedGemma sometimes writes sub-headings as Markdown bullets."""
        body = (
            "Lead sentence.\n"
            "*   **Recommended Clinical Assessment:** measurement of visual "
            "acuity.\n"
            "*   **References:** American Academy of Ophthalmology."
        )
        blocks = app._section_blocks(body)
        self.assertEqual(
            [label for label, _ in blocks],
            [None, "Recommended Clinical Assessment", "References"],
        )
        self.assertEqual(blocks[1][1], "measurement of visual acuity.")
        markdown = app.report_to_markdown("**Next Steps:** " + body)
        self.assertIn("#### Recommended Clinical Assessment", markdown)
        self.assertNotIn("*   ", markdown)

    def test_rejected_draft_displays_a_labelled_fallback(self):
        service = InferenceService(
            predictor=FakePredictor(),
            explanation_generator=Mock(
                return_value=generated_result(UNSAFE_REPORT, first_attempt_accepted=False)
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=service)
        self.assertTrue(analysis["ok"])
        view = app.build_view(analysis)
        self.assertIn('source-title">Deterministic fallback report', view["source_badge"])
        self.assertIn("not MedGemma-generated", view["source_badge"])
        self.assertNotIn(
            'source-title">MedGemma-generated report', view["source_badge"]
        )
        self.assertIn("Rejected", view["validation"])
        self.assertIn("### CAD Result", view["report"])
        download = Path(view["download"])
        try:
            self.assertEqual(download.suffix, ".pdf")
            data = download.read_bytes()
        finally:
            download.unlink()
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertIn(b"Deterministic fallback report", data)

    def test_ollama_unavailable_is_labelled_as_fallback(self):
        service = InferenceService(
            predictor=FakePredictor(),
            explanation_generator=Mock(
                side_effect=OllamaError("connection refused at localhost:11434")
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=service)
        self.assertTrue(analysis["ok"])
        view = app.build_view(analysis)
        self.assertIn("Deterministic fallback report", view["source_badge"])
        self.assertIn("Ollama", view["source_badge"])
        self.assertIn("Not attempted — Ollama unavailable", view["validation"])
        self.assertIn("Not attempted", view["validation"])
        self.assertNotIn("localhost", json.dumps(analysis))
        self.assertIn("### CAD Result", view["report"])

    def test_retry_metadata_is_displayed(self):
        generated = generated_result(
            VALID_REPORT,
            first_attempt_accepted=False,
            retry_attempted=True,
            retry_accepted=True,
        )
        service = InferenceService(
            predictor=FakePredictor(),
            explanation_generator=Mock(return_value=generated),
        )
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=service)
        view = app.build_view(analysis)
        self.assertIn("Used — recovered on the second attempt", view["validation"])


class ValidationBeforeDisplayTests(unittest.TestCase):
    def test_model_text_failing_validation_is_never_displayed(self):
        service = InferenceService(
            predictor=FakePredictor(),
            explanation_generator=Mock(
                return_value=generated_result(UNSAFE_REPORT, first_attempt_accepted=False)
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=service)
        view = app.build_view(analysis)
        self.assertNotIn("start treatment", view["report"])
        self.assertNotIn("start treatment", view["source_badge"])
        self.assertTrue(
            analysis["result"]["explanation"]["validation_flags"],
            "the rejected draft should expose its validation flags",
        )

    def test_validation_details_do_not_claim_clinical_correctness(self):
        service = InferenceService(
            predictor=FakePredictor(),
            explanation_generator=Mock(return_value=generated_result(VALID_REPORT)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=service)
        view = app.build_view(analysis)
        self.assertIn("not proof of clinical correctness", view["validation"])
        self.assertNotIn("clinically correct", view["validation"])


class CloseScorePresentationTests(unittest.TestCase):
    def test_close_scores_show_the_uncertainty_warning(self):
        # Synthetic scores only: not a patient, image, or benchmark case.
        predictor = FakePredictor(
            {
                "predicted_class": "glaucoma",
                "scores": {"cataract": 0.33, "glaucoma": 0.35, "normal": 0.32},
            }
        )
        service = InferenceService(predictor=predictor, llm_enabled=False)
        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(make_image(tmp), service=service)
        classifier = analysis["result"]["classifier"]
        self.assertEqual(classifier["score_separation"], "close")
        view = app.build_view(analysis)
        self.assertIn("Close scores", view["separation"])
        self.assertIn("uncertain", view["separation"])
        for value in ("0.350", "0.330", "0.320"):
            self.assertIn(value, view["scores"])


class ErrorHandlingTests(unittest.TestCase):
    def test_invalid_image_is_reported_without_leaking_paths(self):
        service = InferenceService(
            predictor=FakePredictor(error=InvalidImageError("C:/private/scan.jpg")),
            llm_enabled=False,
        )
        analysis = app.analyze_image("C:/private/scan.jpg", service=service)
        self.assertFalse(analysis["ok"])
        self.assertEqual(analysis["error_code"], "invalid_image")
        self.assertIn("could not be read as an image", analysis["error_message"])
        self.assertNotIn("private", json.dumps(analysis))
        view = app.build_view(analysis)
        self.assertIn("Analysis failed", view["predicted"])
        self.assertIsNone(view["download"])

    def test_missing_checkpoint_degrades_at_startup_and_at_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            service = InferenceService(checkpoint_path=Path(tmp) / "missing.pth")
            status = app.startup_status(service)
            analysis = app.analyze_image(make_image(tmp), service=service)
        self.assertIn("unavailable", status)
        self.assertFalse(analysis["ok"])
        self.assertEqual(analysis["error_code"], "checkpoint_unavailable")
        self.assertIn("checkpoint", analysis["error_message"].lower())

    def test_unexpected_pipeline_errors_are_contained_by_the_handler(self):
        with patch("app.analyze_image", side_effect=RuntimeError("boom")):
            with patch("app.gr.Warning"):
                outputs = app.handle_analyze("anything.png")
        self.assertIn("Analysis failed", outputs[1])
        self.assertIsNone(outputs[-1])

    def test_clear_resets_outputs_and_removes_the_uploaded_image(self):
        outputs = app.handle_clear()
        self.assertIsNone(outputs[0], "the uploaded image should be cleared")
        self.assertIsNone(outputs[1])
        self.assertEqual(outputs[2], app.INITIAL_PREDICTED)
        self.assertEqual(outputs[6], app.INITIAL_REPORT)
        self.assertIsNone(outputs[-1])


class EnglishOnlyInterfaceTests(unittest.TestCase):
    def _analysis(self):
        service = InferenceService(
            predictor=FakePredictor(),
            explanation_generator=Mock(return_value=generated_result(VALID_REPORT)),
        )
        with tempfile.TemporaryDirectory() as tmp:
            return app.analyze_image(make_image(tmp), service=service)

    def test_view_is_rendered_in_english(self):
        analysis = self._analysis()
        view = app.build_view(analysis)
        try:
            self.assertIn("Report source", view["validation"])
            self.assertIn("MedGemma-generated report", view["source_badge"])
            self.assertIn("Clearly separated scores", view["separation"])
        finally:
            Path(view["download"]).unlink()

    def test_language_selector_is_not_part_of_the_interface(self):
        demo = app.build_app()
        components = [
            block
            for block in demo.blocks.values()
            if isinstance(block, gr.components.Component)
        ]
        self.assertTrue(components)
        self.assertFalse(
            any(isinstance(block, gr.Dropdown) for block in components),
            "the interface must not expose a language selector",
        )
        for removed in ("العربية", "Interface language"):
            self.assertFalse(
                any(
                    removed in str(getattr(block, "label", ""))
                    for block in components
                ),
                removed,
            )
        self.assertFalse(hasattr(app, "handle_language_change"))

    def test_theme_uses_a_readable_system_font(self):
        theme = app.theme_for_launch()
        self.assertIn("Segoe UI", str(theme.font))
        self.assertNotIn("Montserrat", str(theme.font))
        self.assertIn('"Segoe UI"', app.CSS)

    def test_findings_and_impression_are_not_part_of_the_report(self):
        analysis = self._analysis()
        view = app.build_view(analysis)
        path = Path(view["download"])
        try:
            data = path.read_bytes()
        finally:
            path.unlink()
        for heading in ("Findings", "Impression"):
            self.assertNotIn(heading, view["report"])
            self.assertNotIn(heading.encode(), data)
        self.assertIn(b"Next Steps", data)

    def test_limitations_use_plain_language_without_technical_jargon(self):
        analysis = self._analysis()
        view = app.build_view(analysis)
        path = Path(view["download"])
        try:
            data = path.read_bytes()
        finally:
            path.unlink()
        for phrase in (
            "based on the CAD system's classification results",
            "does not independently examine the retinal image",
            "should not be interpreted as confirmed probabilities",
            "qualified eye-care professional",
        ):
            self.assertIn(phrase, view["report"])
        # The PDF wraps long sentences, so only line-sized spans are searchable.
        for phrase in (
            "classification results",
            "confirmed probabilities",
            "eye-care professional",
        ):
            self.assertIn(phrase.encode(), data)
        for jargon in ("uncalibrated", "softmax"):
            self.assertNotIn(jargon, view["report"].lower())
            self.assertNotIn(jargon.encode(), data.lower())

    def test_download_is_a_pdf_for_the_displayed_report(self):
        analysis = self._analysis()
        view = app.build_view(analysis)
        path = Path(view["download"])
        try:
            data = path.read_bytes()
        finally:
            path.unlink()
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertIn(b"CAD Result", data)
        self.assertIn(b"Score Interpretation", data)


@unittest.skipUnless(CHECKPOINT.is_file(), "trained checkpoint is not available")
class ActualModelIntegrationTests(unittest.TestCase):
    """Real forward pass through the committed classifier (no language model)."""

    @classmethod
    def setUpClass(cls):
        cls.service = InferenceService()
        failure = cls.service.warm_up()
        if failure is not None:
            raise unittest.SkipTest(
                f"classifier unavailable: {failure['error']['code']}"
            )

    def test_real_forward_pass_produces_scores_and_a_valid_report(self):
        from src.llm_brief import validate_brief_explanation
        from src.llm_hardening import build_factual_summary

        with tempfile.TemporaryDirectory() as tmp:
            analysis = app.analyze_image(
                make_image(tmp, "fundus.png"), service=self.service, use_llm=False
            )
        self.assertTrue(analysis["ok"], analysis.get("error_message"))
        classifier = analysis["result"]["classifier"]
        self.assertIn(classifier["predicted_class"], CLASS_ORDER)
        self.assertEqual(set(classifier["scores"]), set(CLASS_ORDER))
        self.assertAlmostEqual(sum(classifier["scores"].values()), 1.0, places=2)
        self.assertIn(
            classifier["score_separation"], {"close", "moderate", "clear"}
        )

        explanation = analysis["result"]["explanation"]
        self.assertEqual(
            explanation["presentation_source"], "deterministic_fallback"
        )
        report = explanation["text"]
        for heading in (
            "CAD Result:",
            "Score Interpretation:",
            "Limitations:",
        ):
            self.assertIn(heading, report)

        summary = build_factual_summary(
            {
                "predicted_class": classifier["predicted_class"],
                "scores": classifier["scores"],
                "class_order": list(CLASS_ORDER),
            }
        )
        self.assertTrue(validate_brief_explanation(report, summary)["accepted"])


if __name__ == "__main__":
    unittest.main()
