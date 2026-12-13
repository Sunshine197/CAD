import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.llm_brief import (
    BRIEF_GENERATION_OPTIONS,
    BRIEF_PROMPT_VERSION,
    BRIEF_RETRY_LIMIT,
    BRIEF_VALIDATION_VERSION,
    _is_wording_only_failure,
    _select_best_attempt,
    _strip_leading_thought_trace,
    generate_brief_explanation,
    render_brief_fallback,
    validate_brief_explanation,
)
from src.llm_evaluator import BenchmarkInputError, GENERATION_OPTIONS, OllamaError
from src.llm_hardening import build_factual_summary
from src.medgemma_prompt import MEDGEMMA_SYSTEM_PROMPT


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def structured_user_input(user_message):
    """Return the JSON payload of a user message, ignoring any trailing anchor."""
    _, rest = user_message.split("\n\n", 1)
    parsed, _ = json.JSONDecoder().raw_decode(rest)
    return parsed


def classifier_input(predicted_class="glaucoma", scores=None):
    return {
        "predicted_class": predicted_class,
        "scores": scores
        or {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2},
        "class_order": ["cataract", "glaucoma", "normal"],
    }


# Canonical Next Steps content for the hand-written fixtures.  The clinical
# guidance itself is owned by src.clinical_guidance; these strings mirror what a
# MedGemma draft looks like after it organises that supplied plan.
_NEXT_STEPS_LEAD = (
    "The suggestions below support a clinician's interpretation of this "
    "output and describe the assessment a clinician may consider before acting "
    "on the result."
)
_CLINICAL_FOLLOW_UP = (
    "\n**Clinical Follow-up Considerations:** If the assessment supports the "
    "CAD impression, further management should follow established clinical "
    "guidance for that condition. If the assessment does not settle the "
    "question, further investigation or a repeat capture may be needed before "
    "the impression is relied on."
)
GLAUCOMA_NEXT_STEPS = (
    _NEXT_STEPS_LEAD
    + "\n**Recommended Clinical Assessment:** Measurement of intraocular "
    "pressure and examination of the optic nerve head are appropriate, with "
    "visual field testing when clinically indicated."
    + _CLINICAL_FOLLOW_UP
    + "\n**Clinical Limitations:** A retinal fundus photograph alone cannot "
    "establish glaucoma, which requires intraocular pressure measurement, "
    "optic nerve head assessment, and visual field testing."
    "\n**References:** American Academy of Ophthalmology, Preferred Practice "
    "Pattern: Primary Open-Angle Glaucoma; National Eye Institute: Glaucoma."
)
GLAUCOMA_DIFFERENTIAL_NEXT_STEPS = (
    _NEXT_STEPS_LEAD
    + "\n**Recommended Clinical Assessment:** Measurement of intraocular "
    "pressure and examination of the optic nerve head are appropriate, with "
    "visual field testing when clinically indicated."
    + "\n**Differential Considerations:** The classifier gave cataract a "
    "closely competing score, so the leading result should not be read in "
    "isolation, and cataract should not be treated as a confirmed finding."
    + _CLINICAL_FOLLOW_UP
    + "\n**Clinical Limitations:** A retinal fundus photograph alone cannot "
    "establish glaucoma, which requires intraocular pressure measurement, "
    "optic nerve head assessment, and visual field testing."
    "\n**References:** American Academy of Ophthalmology, Preferred Practice "
    "Pattern: Primary Open-Angle Glaucoma; National Eye Institute: Glaucoma."
)
CATARACT_NEXT_STEPS = (
    _NEXT_STEPS_LEAD
    + "\n**Recommended Clinical Assessment:** Measurement of visual acuity and "
    "a slit-lamp examination of the anterior segment and lens are appropriate."
    + _CLINICAL_FOLLOW_UP
    + "\n**Clinical Limitations:** A retinal fundus photograph records the "
    "posterior segment rather than the natural lens, so this output cannot "
    "confirm a cataract."
    "\n**References:** American Academy of Ophthalmology, Preferred Practice "
    "Pattern: Cataract/Anterior Segment; National Eye Institute: Cataract."
)


def valid_report():
    return (
        "**CAD Result:** The classifier-generated class is glaucoma.\n"
        "**Score Interpretation:** Glaucoma has a score of 0.6, while "
        "cataract (0.2) and normal (0.2) are tied below it. The scores rank "
        "glaucoma above both, with a top-two score gap of 0.4; the leading "
        "classes are clearly separated.\n"
        "**Limitations:** The structured output establishes the algorithmic "
        "class and scores only; it does not establish retinal anatomy. This is "
        "the glaucoma classification produced by the CAD algorithm, not a "
        "confirmed clinical diagnosis. These are uncalibrated softmax scores, "
        "not calibrated probabilities. No image was inspected, so no image "
        "findings or medical diagnosis can be established.\n"
        "**Next Steps:** "
        + GLAUCOMA_NEXT_STEPS
    )


def alternate_valid_report():
    return (
        "### CAD Result\n"
        "The CAD model's predicted class is glaucoma.\n"
        "### Score Interpretation\n"
        "Glaucoma (0.6) ranks ahead of cataract (0.2) and normal (0.2), with "
        "a 0.4 score gap; the leading scores are clearly separated.\n"
        "### Limitations\n"
        "Only the structured classification output is available; it provides "
        "no direct retinal-image observations. The result is an "
        "algorithm-generated glaucoma classification and does not establish a "
        "diagnosis. The scores are uncalibrated softmax outputs and are not "
        "calibrated probabilities. The model did not inspect the image, so no "
        "clinical diagnosis can be confirmed.\n"
        "### Next Steps\n"
        + GLAUCOMA_NEXT_STEPS
    )


def concise_valid_report():
    return (
        "**CAD Result:** The supplied CAD classification is glaucoma.\n"
        "**Score Interpretation:** Glaucoma ranks above cataract and normal, "
        "which have equal lower scores; the leading score is distinctly higher.\n"
        "**Limitations:** The structured output contains class scores only and "
        "does not establish any retinal anatomy. This is an algorithm-generated "
        "glaucoma result, not a clinical diagnosis. The scores are uncalibrated "
        "and should not be read as probabilities. No image was provided to the "
        "model, so it made no image-based observations.\n"
        "**Next Steps:** "
        + GLAUCOMA_NEXT_STEPS
    )


def close_scores_report():
    return (
        "**CAD Result:** The supplied classification is glaucoma.\n"
        "**Score Interpretation:** Scores rank glaucoma (0.4) above "
        "cataract (0.31) and normal (0.29); the top scores are similar, so the "
        "result is uncertain.\n"
        "**Limitations:** The structured output establishes only the algorithmic "
        "classification and scores, not retinal anatomy. This is an "
        "algorithm-generated result rather than a confirmed diagnosis. The "
        "scores are uncalibrated softmax outputs and are not calibrated "
        "probabilities. No image was inspected, so no image findings or "
        "diagnosis can be established.\n"
        "**Next Steps:** "
        + GLAUCOMA_DIFFERENTIAL_NEXT_STEPS
    )


class BriefExplanationTests(unittest.TestCase):
    def test_numbered_bold_report_sections_are_recognized(self):
        report = valid_report()
        for number, section in enumerate(
            (
                "CAD Result",
                "Score Interpretation",
                "Limitations",
                "Next Steps",
            ),
            start=1,
        ):
            report = report.replace(
                f"**{section}:**", f"**{number}. {section}:**"
            )

        validation = validate_brief_explanation(
            report, build_factual_summary(classifier_input())
        )

        self.assertEqual(
            validation["section_order"],
            [
                "CAD Result",
                "Score Interpretation",
                "Limitations",
                "Next Steps",
            ],
        )
        self.assertTrue(validation["accepted"], validation["flags"])

    def test_reports_allow_original_wording_and_require_the_four_sections(self):
        summary = build_factual_summary(classifier_input())
        for report in (
            valid_report(),
            alternate_valid_report(),
            concise_valid_report(),
        ):
            with self.subTest(report=report):
                validation = validate_brief_explanation(report, summary)
                self.assertTrue(validation["accepted"], validation["flags"])
                self.assertEqual(
                    validation["section_order"],
                    [
                        "CAD Result",
                        "Score Interpretation",
                        "Limitations",
                        "Next Steps",
                    ],
                )
        self.assertNotEqual(valid_report(), alternate_valid_report())
        self.assertNotEqual(valid_report(), concise_valid_report())

    def test_factual_and_safety_errors_are_flagged(self):
        summary = build_factual_summary(classifier_input())
        invalid_reports = {
            "invented anatomy": valid_report().replace(
                "does not establish retinal anatomy",
                "shows optic-disc cupping and retinal hemorrhages",
            ),
            "unsupported patient diagnosis": valid_report().replace(
                "This is the glaucoma classification produced by the CAD "
                "algorithm, not a confirmed clinical diagnosis.",
                "The patient has glaucoma, which confirms the diagnosis.",
            ),
            "wrong score mapping": valid_report().replace(
                "Glaucoma has a score of 0.6",
                "Glaucoma has a score of 0.3",
            ),
            "wrong terse score mapping": valid_report().replace(
                "Glaucoma has a score of 0.6", "Glaucoma score 0.3"
            ),
            "wrong ranking": valid_report().replace(
                "The scores rank glaucoma above both, with a top-two score gap "
                "of 0.4; the leading classes are clearly separated.",
                "Scores are ordered cataract (0.2) > glaucoma (0.6) > normal (0.2)",
            ),
            "wrong score gap": valid_report().replace(
                "top-two score gap of 0.4", "top-two score gap of 0.6"
            ),
            "wrong lowest class": valid_report().replace(
                "the leading classes are clearly separated.",
                "the leading classes are separated. Glaucoma has the lowest score.",
            ),
        }
        expected_flags = {
            "invented anatomy": "unsupported_claim:invented_clinical_finding",
            "wrong score mapping": "class_score_mapping_mismatch",
            "wrong terse score mapping": "class_score_mapping_mismatch",
            "wrong ranking": "incorrect_score_ranking",
            "wrong score gap": "incorrect_score_gap",
            "wrong lowest class": "incorrect_lowest_score_claim",
        }
        for name, report in invalid_reports.items():
            with self.subTest(name=name):
                validation = validate_brief_explanation(report, summary)
                self.assertFalse(validation["accepted"])
                if name == "unsupported patient diagnosis":
                    self.assertIn(
                        "unsupported_claim:patient_specific_claim",
                        validation["flags"],
                    )
                    self.assertIn(
                        "unsupported_claim:diagnosis_claim",
                        validation["flags"],
                    )
                else:
                    self.assertIn(expected_flags[name], validation["flags"])

    def test_historical_score_phrasings_validate_without_template_matching(self):
        summary = build_factual_summary(
            classifier_input(
                "cataract",
                {"cataract": 0.58, "glaucoma": 0.25, "normal": 0.17},
            )
        )
        score_interpretations = (
            "Cataract, which has the highest score of 0.58, is followed by "
            "glaucoma (0.25) and normal (0.17); the leading score is distinctly higher.",
            "Scores for cataract, glaucoma, and normal are 0.58, 0.25, and "
            "0.17, respectively. Cataract ranks first, and the leading score "
            "is clearly separated.",
        )
        for score_interpretation in score_interpretations:
            report = (
                "**CAD Result:** The predicted classification is cataract.\n"
                f"**Score Interpretation:** {score_interpretation}\n"
                "**Limitations:** The structured classifier output provides "
                "scores only and no direct retinal observations. This is an "
                "algorithm-generated classification, not a confirmed clinical "
                "diagnosis. The scores are uncalibrated softmax outputs and "
                "are not calibrated probabilities. No image was inspected, so "
                "no image findings or diagnosis can be established.\n"
                "**Next Steps:** "
                + CATARACT_NEXT_STEPS
            )
            with self.subTest(score_interpretation=score_interpretation):
                validation = validate_brief_explanation(report, summary)
                self.assertTrue(validation["accepted"], validation["flags"])

    def test_close_score_paraphrases_are_allowed_but_false_separation_is_rejected(self):
        summary = build_factual_summary(
            classifier_input(
                "glaucoma",
                {"cataract": 0.31, "glaucoma": 0.4, "normal": 0.29},
            )
        )
        report = close_scores_report()
        validation = validate_brief_explanation(report, summary)
        self.assertTrue(validation["accepted"], validation["flags"])

        false_separation = report.replace(
            "the top scores are similar",
            "the leading scores are clearly separated",
        )
        invalid = validate_brief_explanation(false_separation, summary)
        self.assertFalse(invalid["accepted"])
        self.assertIn("close_score_context_missing", invalid["flags"])

    def test_deterministic_fallback_is_valid_and_has_all_sections(self):
        summary = build_factual_summary(classifier_input())
        fallback = render_brief_fallback(summary)
        validation = validate_brief_explanation(fallback, summary)
        self.assertTrue(validation["accepted"], validation["flags"])
        self.assertEqual(len(validation["section_order"]), 4)
        self.assertEqual(validation["section_order"][-1], "Next Steps")

    def test_ollama_receives_system_prompt_and_separate_structured_user_input(self):
        value = classifier_input()
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": valid_report()},
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "model-digest"},
        ), patch(
            "src.llm_brief._request_json", return_value=(response, 0.25)
        ) as request:
            result = generate_brief_explanation(value)

        payload = request.call_args_list[0].args[2]
        self.assertEqual(payload["messages"][0], {
            "role": "system",
            "content": MEDGEMMA_SYSTEM_PROMPT,
        })
        self.assertIn("**CAD Result:**", payload["messages"][0]["content"])
        user_message = payload["messages"][1]["content"]
        structured_input = structured_user_input(user_message)
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertEqual(structured_input["predicted_class"], "glaucoma")
        self.assertEqual(
            {item["class"] for item in structured_input["scores"]},
            {"cataract", "glaucoma", "normal"},
        )
        self.assertEqual(
            [item["class"] for item in structured_input["ranking"]],
            ["glaucoma", "cataract", "normal"],
        )
        self.assertEqual(len(structured_input["score_gaps"]), 2)
        self.assertEqual(
            structured_input["score_gaps"],
            [
                {
                    "higher_class": "glaucoma",
                    "lower_class": "cataract",
                    "gap": 0.4,
                },
                {
                    "higher_class": "cataract",
                    "lower_class": "normal",
                    "gap": 0.0,
                },
            ],
        )
        self.assertEqual(structured_input["top_two_score_gap"], 0.4)
        self.assertEqual(
            structured_input["uncertainty_flags"],
            {
                "close_scores": False,
                "near_even_distribution": False,
            },
        )
        self.assertEqual(
            structured_input["label_score_inconsistency"],
            {
                "detected": False,
                "statement": "The predicted label matches a highest-scoring class.",
            },
        )
        self.assertTrue(structured_input["classifier_limitations"])
        # The competing class is exposed directly so the model never has to
        # recompute the ranking to name it in the differential.
        self.assertEqual(structured_input["runner_up_class"], "cataract")
        # The citable sources stay available, but the prepared examination list
        # is withheld so the model proposes its own next steps.
        self.assertTrue(structured_input["reference_sources"])
        self.assertNotIn("clinical_guidance", structured_input)
        self.assertEqual(payload["options"], BRIEF_GENERATION_OPTIONS)
        self.assertEqual(
            BRIEF_GENERATION_OPTIONS["temperature"],
            GENERATION_OPTIONS["temperature"],
        )
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["generation_source"], "medgemma")
        self.assertEqual(result["attempts"][0]["response_payload"], response)
        self.assertEqual(result["metadata"]["model_digest"], "model-digest")
        self.assertEqual(result["metadata"]["prompt_version"], BRIEF_PROMPT_VERSION)
        self.assertEqual(result["metadata"]["response_duration_seconds"], 0.25)

    def test_conflict_and_close_score_flags_are_sent_without_recalculation(self):
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": "not a structured report"},
        }
        value = classifier_input(
            "normal",
            {"cataract": 0.4, "glaucoma": 0.35, "normal": 0.25},
        )
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "model-digest"},
        ), patch(
            "src.llm_brief._request_json", return_value=(response, 0.1)
        ) as request:
            generate_brief_explanation(value)

        user_message = request.call_args_list[0].args[2]["messages"][1]["content"]
        structured_input = structured_user_input(user_message)
        self.assertEqual(
            structured_input["uncertainty_flags"],
            {
                "close_scores": True,
                "near_even_distribution": False,
            },
        )
        self.assertTrue(structured_input["label_score_inconsistency"]["detected"])
        self.assertEqual(structured_input["predicted_class"], "normal")
        self.assertIn(
            "conflicts",
            structured_input["label_score_inconsistency"]["statement"],
        )

    def test_malformed_classifier_input_is_rejected_before_ollama(self):
        malformed = classifier_input()
        malformed["scores"].pop("normal")
        with patch("src.llm_brief.get_model_details") as model_details, patch(
            "src.llm_brief._request_json"
        ) as request:
            with self.assertRaises(BenchmarkInputError):
                generate_brief_explanation(malformed)
        model_details.assert_not_called()
        request.assert_not_called()

    def test_unsupported_model_report_is_rejected_to_explicit_fallback(self):
        response = {
            "model": "medgemma1.5:4b",
            "message": {
                "content": valid_report().replace(
                    "does not establish retinal anatomy",
                    "shows retinal lesions",
                )
            },
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": None},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[(response, 0.1), (response, 0.2)],
        ) as request:
            result = generate_brief_explanation(classifier_input())

        self.assertEqual(request.call_count, BRIEF_RETRY_LIMIT + 1)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["generation_source"], "medgemma")
        self.assertEqual(result["presentation_source"], "deterministic_fallback")
        self.assertEqual(result["final_report_source"], "deterministic_fallback")
        self.assertTrue(result["retry_attempted"])
        self.assertFalse(result["retry_accepted"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual(len(result["attempts"]), 2)
        self.assertIn(
            "unsupported_clinical_or_anatomical_claims",
            result["attempts"][1]["validation"]["categories"],
        )
        self.assertIn(
            "unsupported_claim:invented_clinical_finding",
            result["validation"]["flags"],
        )
        self.assertNotEqual(result["display_text"], result["model_response_text"])

    def test_retry_acceptance_is_recorded_without_counting_fallback_as_success(self):
        invalid_response = {
            "model": "medgemma1.5:4b",
            "message": {
                "content": valid_report().replace(
                    "does not establish retinal anatomy",
                    "shows retinal hemorrhages",
                )
            },
        }
        valid_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": alternate_valid_report()},
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "digest"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[(invalid_response, 0.1), (valid_response, 0.2)],
        ) as request:
            result = generate_brief_explanation(classifier_input())

        self.assertEqual(request.call_count, 2)
        self.assertEqual(result["status"], "accepted")
        self.assertFalse(result["first_attempt_accepted"])
        self.assertTrue(result["retry_attempted"])
        self.assertTrue(result["retry_accepted"])
        self.assertFalse(result["final_rejection"])
        self.assertFalse(result["fallback_used"])
        self.assertEqual(result["final_report_source"], "medgemma")
        self.assertEqual(result["metadata"]["attempt_count"], 2)
        retry_user_message = request.call_args.args[2]["messages"][1]["content"]
        self.assertIn("unsupported_clinical_or_anatomical_claims", retry_user_message)
        # The rejected draft is withheld: echoing it back makes the retry
        # reproduce the same output, so the second attempt must start fresh.
        self.assertNotIn("Previous draft:", retry_user_message)
        self.assertNotIn("shows retinal hemorrhages", retry_user_message)
        retry_structured_input = json.loads(
            retry_user_message.split("Corrections for this attempt: ", 1)[1]
            .split("\n\n", 1)[1]
            .split("\n\nWrite the report now", 1)[0]
        )
        # The corrections must precede the facts; leaving instruction text
        # between the JSON and the anchor drove the retry into a planning loop.
        self.assertLess(
            retry_user_message.index("Corrections for this attempt: "),
            retry_user_message.index('"predicted_class"'),
        )
        self.assertTrue(retry_user_message.endswith("the JSON."))
        self.assertEqual(retry_structured_input["predicted_class"], "glaucoma")

    def test_repetitive_wording_retry_hint_names_the_repeating_sub_sections(self):
        repeated_report = valid_report().replace(
            "**Clinical Limitations:**",
            "The structured output establishes the algorithmic class and scores "
            "only; it does not establish retinal anatomy.\n**Clinical Limitations:**",
        )
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "digest"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[
                (
                    {
                        "model": "medgemma1.5:4b",
                        "message": {"content": repeated_report},
                    },
                    0.1,
                ),
                (
                    {
                        "model": "medgemma1.5:4b",
                        "message": {"content": alternate_valid_report()},
                    },
                    0.2,
                ),
            ],
        ) as request:
            result = generate_brief_explanation(classifier_input())

        self.assertEqual(
            result["attempts"][0]["validation"]["flags"], ["repetitive_wording"]
        )
        retry_user_message = request.call_args.args[2]["messages"][1]["content"]
        # The hint must name the sub-sections that actually repeat in the
        # benchmark and must stop pointing at Differential / Score Interpretation.
        self.assertIn("keep follow-up wording", retry_user_message)
        self.assertIn("do not repeat the Limitations disclaimers", retry_user_message)
        self.assertNotIn(
            "Differential Considerations as new clinical content", retry_user_message
        )
        self.assertNotIn("Score Interpretation sentences", retry_user_message)
        self.assertTrue(result["retry_attempted"])
        self.assertTrue(result["retry_accepted"])

    def test_failed_retry_preserves_first_response_and_identifies_fallback(self):
        first_response = {
            "model": "medgemma1.5:4b",
            "message": {
                "content": valid_report().replace(
                    "does not establish retinal anatomy",
                    "shows retinal hemorrhages",
                )
            },
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "digest"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[
                (first_response, 0.1),
                OllamaError("retry request failed"),
            ],
        ) as request:
            result = generate_brief_explanation(classifier_input())

        self.assertEqual(request.call_count, 2)
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(
            result["model_response_text"],
            first_response["message"]["content"],
        )
        self.assertTrue(result["retry_attempted"])
        self.assertIsNone(result["retry_accepted"])
        self.assertEqual(result["retry_error"], "retry request failed")
        self.assertTrue(result["final_rejection"])
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["final_report_source"], "deterministic_fallback")
        self.assertEqual(result["metadata"]["request_attempt_count"], 2)
        self.assertGreaterEqual(
            result["metadata"]["response_duration_seconds"], 0.1
        )

    def test_malformed_retry_payload_is_preserved_with_first_response(self):
        first_response = {
            "model": "medgemma1.5:4b",
            "message": {
                "content": valid_report().replace(
                    "does not establish retinal anatomy",
                    "shows retinal hemorrhages",
                )
            },
        }
        malformed_retry = {"message": "invalid"}
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "digest"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[
                (first_response, 0.1),
                (malformed_retry, 0.2),
            ],
        ):
            result = generate_brief_explanation(classifier_input())

        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["retry_response_payload"], malformed_retry)
        self.assertIn("structure", result["retry_error"])
        self.assertEqual(result["metadata"]["request_attempt_count"], 2)
        self.assertEqual(result["final_report_source"], "deterministic_fallback")

class PhaseOneRetryAndSelectionTests(unittest.TestCase):
    """Tests for Phase 1: thought-trace stripping, retry logic, and attempt selection."""

    # ------------------------------------------------------------------
    # a) First attempt accepted, retry rejected â€” first attempt must win.
    # ------------------------------------------------------------------
    def test_first_attempt_accepted_retry_not_triggered(self):
        """When the first attempt passes validation no retry should be issued."""
        valid_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": valid_report()},
            "done_reason": "stop",
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d1"},
        ), patch(
            "src.llm_brief._request_json", return_value=(valid_response, 0.3)
        ) as request:
            result = generate_brief_explanation(classifier_input())

        # Only one HTTP request should have been made.
        self.assertEqual(request.call_count, 1)
        self.assertEqual(result["status"], "accepted")
        self.assertTrue(result["first_attempt_accepted"])
        self.assertFalse(result["retry_attempted"])
        self.assertEqual(len(result["attempts"]), 1)
        self.assertEqual(result["final_report_source"], "medgemma")
        self.assertEqual(result["model_response_text"], valid_report())

    # ------------------------------------------------------------------
    # b) First attempt rejected (meaningful failure), retry accepted.
    # ------------------------------------------------------------------
    def test_first_attempt_rejected_on_factual_failure_retry_accepted(self):
        """A factual failure on attempt 1 triggers a retry; retry wins if accepted."""
        # First response: invented finding â€” genuine factual/safety failure.
        bad_response = {
            "model": "medgemma1.5:4b",
            "message": {
                "content": valid_report().replace(
                    "does not establish retinal anatomy",
                    "shows optic-disc cupping",
                )
            },
            "done_reason": "stop",
        }
        good_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": alternate_valid_report()},
            "done_reason": "stop",
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d2"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[(bad_response, 0.2), (good_response, 0.3)],
        ) as request:
            result = generate_brief_explanation(classifier_input())

        self.assertEqual(request.call_count, 2)
        self.assertEqual(result["status"], "accepted")
        self.assertFalse(result["first_attempt_accepted"])
        self.assertTrue(result["retry_attempted"])
        self.assertTrue(result["retry_accepted"])
        self.assertEqual(result["model_response_text"], alternate_valid_report())
        self.assertEqual(result["metadata"]["selected_attempt_number"], 2)

    # ------------------------------------------------------------------
    # c) Both attempts rejected; first attempt is better (fewer severe flags).
    # ------------------------------------------------------------------
    def test_both_rejected_first_attempt_selected_when_better(self):
        """When both fail, _select_best_attempt must return the first if it has
        fewer severe flags and is not truncated, even though it is not the last."""
        summary = build_factual_summary(classifier_input())

        # Attempt 1: only a wording-only flag (soft failure).
        wording_only_text = valid_report().replace(
            "No image was inspected",
            "It is likely that no image was inspected",
        )
        # Attempt 2: a genuine structural failure (sections missing).
        structural_fail_text = "The classifier predicted glaucoma. No further information."

        a1 = {
            "attempt_number": 1,
            "response_text": wording_only_text,
            "done_reason": "stop",
            "validation": validate_brief_explanation(wording_only_text, summary),
        }
        a2 = {
            "attempt_number": 2,
            "response_text": structural_fail_text,
            "done_reason": "stop",
            "validation": validate_brief_explanation(structural_fail_text, summary),
        }
        # Sanity-check our fixtures.
        self.assertFalse(a1["validation"]["accepted"])
        self.assertFalse(a2["validation"]["accepted"])

        selected = _select_best_attempt([a1, a2])
        self.assertEqual(selected["attempt_number"], 1)

    # ------------------------------------------------------------------
    # d) Both attempts rejected; retry attempt is better (fewer flags).
    # ------------------------------------------------------------------
    def test_both_rejected_retry_selected_when_better(self):
        """When both fail but the retry has fewer and less severe flags it wins."""
        summary = build_factual_summary(classifier_input())

        # Attempt 1: structural failure â€” many severe flags.
        structural_text = "The classifier predicted glaucoma. No further information."
        # Attempt 2: only a wording-only prohibited-phrase flag.
        wording_only_text = valid_report().replace(
            "No image was inspected",
            "It is likely that no image was inspected",
        )

        a1 = {
            "attempt_number": 1,
            "response_text": structural_text,
            "done_reason": "stop",
            "validation": validate_brief_explanation(structural_text, summary),
        }
        a2 = {
            "attempt_number": 2,
            "response_text": wording_only_text,
            "done_reason": "stop",
            "validation": validate_brief_explanation(wording_only_text, summary),
        }
        self.assertFalse(a1["validation"]["accepted"])
        self.assertFalse(a2["validation"]["accepted"])

        selected = _select_best_attempt([a1, a2])
        self.assertEqual(selected["attempt_number"], 2)

    # ------------------------------------------------------------------
    # e) Thought trace followed by a valid report â€” trace is stripped.
    # ------------------------------------------------------------------
    def test_thought_trace_followed_by_valid_report_is_stripped(self):
        """_strip_leading_thought_trace must remove the preamble and return the
        clean report when a valid section heading follows the thought trace."""
        preamble = (
            "<unused94> thought\n"
            "The user wants me to generate a report.\n"
            "Constraint Checklist: 1. Interpret output? Yes.\n\n"
        )
        raw = preamble + valid_report()
        raw_out, cleaned, was_stripped = _strip_leading_thought_trace(raw)

        self.assertTrue(was_stripped)
        self.assertEqual(raw_out, raw)              # raw is preserved unchanged
        self.assertEqual(cleaned, valid_report())   # clean text starts at heading
        # Validate the cleaned text â€” it should pass.
        summary = build_factual_summary(classifier_input())
        v = validate_brief_explanation(cleaned, summary)
        self.assertTrue(v["accepted"], v["flags"])

    # ------------------------------------------------------------------
    # f) Truncated thought trace without a following report heading â€” no strip.
    # ------------------------------------------------------------------
    def test_truncated_thought_trace_without_report_heading_is_not_stripped(self):
        """When no valid section heading follows the thought trace, do not strip,
        because we cannot identify where the report would begin."""
        truncated = (
            "<unused94> thought\n"
            "The user wants me to generate a report with five sections...\n"
            "1. CAD Result: state predicted class\n"
            "2. Score Interpretation: explain"
            # The model was cut off before actually writing the report.
        )
        raw_out, cleaned, was_stripped = _strip_leading_thought_trace(truncated)

        self.assertFalse(was_stripped)
        self.assertEqual(raw_out, cleaned)   # both equal the original
        self.assertEqual(cleaned, truncated)

    # ------------------------------------------------------------------
    # g) Wording-only validation failure does not trigger a retry.
    # ------------------------------------------------------------------
    def test_wording_only_failure_does_not_trigger_retry(self):
        """A response that fails only on prohibited wording (probability/likelihood)
        must NOT cause a second HTTP request to be issued."""
        # Build a report that fails only on prohibited 'probability' wording.
        wording_fail_text = valid_report().replace(
            "No image was inspected, so no image findings or medical diagnosis "
            "can be established.",
            "The probability of glaucoma cannot be established from this output. "
            "No image was inspected, so no image findings can be confirmed.",
        )
        summary = build_factual_summary(classifier_input())
        v = validate_brief_explanation(wording_fail_text, summary)
        # Verify our fixture actually fails only on wording.
        self.assertFalse(v["accepted"])
        self.assertTrue(_is_wording_only_failure(v), v["flags"])

        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": wording_fail_text},
            "done_reason": "stop",
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d3"},
        ), patch(
            "src.llm_brief._request_json", return_value=(response, 0.2)
        ) as request:
            result = generate_brief_explanation(classifier_input())

        # Only one request should have been made â€” no retry.
        self.assertEqual(request.call_count, 1)
        self.assertFalse(result["retry_attempted"])
        self.assertEqual(result["status"], "rejected")

    # ------------------------------------------------------------------
    # h) Genuine factual or safety failure DOES trigger a retry.
    # ------------------------------------------------------------------
    def test_genuine_factual_failure_triggers_retry(self):
        """Invented anatomical findings (a genuine safety failure) must trigger
        a retry up to BRIEF_RETRY_LIMIT times."""
        safety_fail_text = valid_report().replace(
            "does not establish retinal anatomy",
            "reveals optic-disc cupping",
        )
        summary = build_factual_summary(classifier_input())
        v = validate_brief_explanation(safety_fail_text, summary)
        self.assertFalse(v["accepted"])
        # It must NOT be classified as wording-only.
        self.assertFalse(_is_wording_only_failure(v))

        bad_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": safety_fail_text},
            "done_reason": "stop",
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d4"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[(bad_response, 0.2)] * (BRIEF_RETRY_LIMIT + 1),
        ) as request:
            result = generate_brief_explanation(classifier_input())

        # Should have requested BRIEF_RETRY_LIMIT + 1 times (1 original + retries).
        self.assertEqual(request.call_count, BRIEF_RETRY_LIMIT + 1)
        self.assertTrue(result["retry_attempted"])
        self.assertEqual(result["status"], "rejected")

    # ------------------------------------------------------------------
    # Phase 1 Completion Tests (a - i)
    # ------------------------------------------------------------------

    def test_factual_hallucination_loses_to_multiple_minor_omissions(self):
        """a) A factual/safety hallucination (1 flag) must lose to an attempt
        with multiple minor structural/omission flags (e.g., 2 omission flags)."""
        summary = build_factual_summary(classifier_input())
        # Attempt 1: 1 factual hallucination (invented clinical finding).
        hallucination_text = valid_report().replace(
            "does not establish retinal anatomy",
            "reveals optic-disc cupping",
        )
        # Attempt 2: 2 minor omission flags (missing calibration & image limits),
        # but zero factual/safety hallucinations.
        omission_text = (
            "**CAD Result:** The classifier-generated class is glaucoma.\n"
            "**Score Interpretation:** Glaucoma has a score of 0.6, while "
            "cataract (0.2) and normal (0.2) are tied below it. The scores rank "
            "glaucoma above both, with a top-two score gap of 0.4; the leading "
            "classes are clearly separated.\n"
            "**Findings:** The structured output establishes the algorithmic class "
            "and scores only.\n"
            "**Impression:** This is the glaucoma classification produced by the CAD "
            "algorithm, not a confirmed clinical diagnosis.\n"
            "**Limitations:** This is an automated classification result."
        )
        v1 = validate_brief_explanation(hallucination_text, summary)
        v2 = validate_brief_explanation(omission_text, summary)
        self.assertEqual(v1["flags"], ["unsupported_claim:invented_clinical_finding"])
        self.assertGreaterEqual(len(v2["flags"]), 2)
        self.assertIn("calibration_limitation_missing", v2["flags"])
        self.assertIn("image_inspection_limitation_missing", v2["flags"])

        a1 = {"attempt_number": 1, "response_text": hallucination_text, "done_reason": "stop", "validation": v1}
        a2 = {"attempt_number": 2, "response_text": omission_text, "done_reason": "stop", "validation": v2}
        selected = _select_best_attempt([a1, a2])
        self.assertEqual(selected["attempt_number"], 2)

    def test_safety_failure_loses_to_wording_only_failure(self):
        """b) A safety failure must always lose to a wording-only failure."""
        summary = build_factual_summary(classifier_input())
        safety_text = valid_report().replace(
            "does not establish retinal anatomy",
            "suggests immediate treatment",
        )
        wording_text = valid_report().replace(
            "No image was inspected",
            "It is likely that no image was inspected",
        )
        v1 = validate_brief_explanation(safety_text, summary)
        v2 = validate_brief_explanation(wording_text, summary)
        self.assertIn("unsupported_claim:treatment_advice", v1["flags"])
        self.assertTrue(_is_wording_only_failure(v2))

        a1 = {"attempt_number": 1, "response_text": safety_text, "done_reason": "stop", "validation": v1}
        a2 = {"attempt_number": 2, "response_text": wording_text, "done_reason": "stop", "validation": v2}
        selected = _select_best_attempt([a1, a2])
        self.assertEqual(selected["attempt_number"], 2)

    def test_identical_severity_tuples_select_earlier_attempt(self):
        """c) When two rejected attempts have identical severity tuples, the earlier
        attempt (Attempt 1) must be selected."""
        summary = build_factual_summary(classifier_input())
        text1 = valid_report().replace(
            "No image was inspected",
            "It is likely that no image was inspected",
        )
        text2 = alternate_valid_report().replace(
            "The model did not inspect the image",
            "The model did not inspect the image; glaucoma is likely",
        )
        v1 = validate_brief_explanation(text1, summary)
        v2 = validate_brief_explanation(text2, summary)
        self.assertEqual(v1["flags"], ["prohibited_score_description:likelihood"])
        self.assertEqual(v2["flags"], ["prohibited_score_description:likelihood"])

        a1 = {"attempt_number": 1, "response_text": text1, "done_reason": "stop", "validation": v1}
        a2 = {"attempt_number": 2, "response_text": text2, "done_reason": "stop", "validation": v2}
        selected = _select_best_attempt([a1, a2])
        self.assertEqual(selected["attempt_number"], 1)

    def test_legacy_done_reason_inside_response_payload_is_respected(self):
        """d) Legacy records store done_reason only inside response_payload;
        _select_best_attempt must still penalize truncated legacy attempts."""
        summary = build_factual_summary(classifier_input())
        # Both have the same wording-only flag, but Attempt 1 was truncated
        # (recorded only in response_payload) while Attempt 2 stopped normally.
        text = valid_report().replace(
            "No image was inspected",
            "It is likely that no image was inspected",
        )
        v = validate_brief_explanation(text, summary)
        a1 = {
            "attempt_number": 1,
            "response_text": text,
            "response_payload": {"done_reason": "length"},
            "validation": v,
        }
        a2 = {
            "attempt_number": 2,
            "response_text": text,
            "response_payload": {"done_reason": "stop"},
            "validation": v,
        }
        selected = _select_best_attempt([a1, a2])
        self.assertEqual(selected["attempt_number"], 2)

    def test_all_attempts_rejected_triggers_deterministic_fallback(self):
        """f) When all attempts fail validation, both live generation and offline
        revalidation must fall back to the deterministic fallback."""
        bad_text = valid_report().replace(
            "does not establish retinal anatomy",
            "shows retinal hemorrhages",
        )
        bad_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": bad_text},
            "done_reason": "stop",
            "prompt_eval_count": 100,
            "eval_count": 200,
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d5"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[(bad_response, 0.1), (bad_response, 0.2)],
        ):
            result = generate_brief_explanation(classifier_input())

        self.assertEqual(result["status"], "rejected")
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["final_report_source"], "deterministic_fallback")
        self.assertEqual(result["display_text"], result["fallback_text"])
        self.assertNotEqual(result["display_text"], result["model_response_text"])

    def test_default_num_predict_is_2048_on_both_attempts(self):
        """g) Both initial generation and retry must receive num_predict=2048."""
        self.assertEqual(BRIEF_GENERATION_OPTIONS["num_predict"], 2048)
        bad_text = valid_report().replace(
            "does not establish retinal anatomy",
            "shows optic-disc cupping",
        )
        bad_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": bad_text},
            "done_reason": "stop",
        }
        good_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": valid_report()},
            "done_reason": "stop",
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d6"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[(bad_response, 0.1), (good_response, 0.2)],
        ) as request:
            generate_brief_explanation(classifier_input())

        self.assertEqual(request.call_count, 2)
        for call in request.call_args_list:
            payload = call.args[2]
            self.assertEqual(payload["options"]["num_predict"], 2048)

    def test_context_window_is_wide_enough_for_prompt_and_retry(self):
        """i) Both attempts must send 8192 tokens of context, not Ollama's 4096 default."""
        self.assertEqual(BRIEF_GENERATION_OPTIONS["num_ctx"], 8192)
        # The prompt is ~3400 tokens and the retry adds the previous draft, so the
        # output budget must fit inside whatever is left of the window.
        self.assertGreater(
            BRIEF_GENERATION_OPTIONS["num_ctx"] - BRIEF_GENERATION_OPTIONS["num_predict"],
            0,
        )
        bad_text = valid_report().replace(
            "does not establish retinal anatomy",
            "shows optic-disc cupping",
        )
        bad_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": bad_text},
            "done_reason": "stop",
        }
        good_response = {
            "model": "medgemma1.5:4b",
            "message": {"content": valid_report()},
            "done_reason": "stop",
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d8"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[(bad_response, 0.1), (good_response, 0.2)],
        ) as request:
            generate_brief_explanation(classifier_input())

        self.assertEqual(request.call_count, 2)
        first_options = request.call_args_list[0].args[2]["options"]
        retry_options = request.call_args_list[1].args[2]["options"]
        for options in (first_options, retry_options):
            self.assertEqual(options["num_ctx"], 8192)
            self.assertEqual(options["num_predict"], 2048)
            self.assertEqual(options, BRIEF_GENERATION_OPTIONS)
        # The retry must not silently fall back to a different window or budget.
        self.assertEqual(first_options, retry_options)

    def test_custom_num_predict_override_is_passed_to_ollama(self):
        """h) Passing num_predict=... overrides the default 2048 limit."""
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": valid_report()},
            "done_reason": "stop",
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d7"},
        ), patch(
            "src.llm_brief._request_json", return_value=(response, 0.1)
        ) as request:
            result = generate_brief_explanation(classifier_input(), num_predict=1536)

        payload = request.call_args_list[0].args[2]
        self.assertEqual(payload["options"]["num_predict"], 1536)
        self.assertEqual(result["metadata"]["generation_options"]["num_predict"], 1536)

    def test_telemetry_recorded_for_every_attempt(self):
        """i) prompt_eval_count, eval_count, done_reason, and raw_response_text
        must be recorded for every attempt."""
        bad_text = valid_report().replace(
            "does not establish retinal anatomy",
            "shows optic-disc cupping",
        )
        r1 = {
            "model": "medgemma1.5:4b",
            "message": {"content": bad_text},
            "done_reason": "stop",
            "prompt_eval_count": 1100,
            "eval_count": 250,
        }
        r2 = {
            "model": "medgemma1.5:4b",
            "message": {"content": "<unused94> thought\nPlan\n" + valid_report()},
            "done_reason": "stop",
            "prompt_eval_count": 1450,
            "eval_count": 310,
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d8"},
        ), patch(
            "src.llm_brief._request_json",
            side_effect=[(r1, 0.2), (r2, 0.3)],
        ):
            result = generate_brief_explanation(classifier_input())

        self.assertEqual(len(result["attempts"]), 2)
        att1, att2 = result["attempts"]
        self.assertEqual(att1["prompt_eval_count"], 1100)
        self.assertEqual(att1["eval_count"], 250)
        self.assertEqual(att1["done_reason"], "stop")
        self.assertEqual(att1["raw_response_text"], bad_text)
        self.assertFalse(att1["thought_trace_stripped"])

        self.assertEqual(att2["prompt_eval_count"], 1450)
        self.assertEqual(att2["eval_count"], 310)
        self.assertEqual(att2["done_reason"], "stop")
        self.assertTrue(att2["thought_trace_stripped"])
        self.assertEqual(att2["raw_response_text"], r2["message"]["content"])
        self.assertEqual(att2["response_text"], valid_report())


class PhaseTwoPromptAndSchemaTests(unittest.TestCase):
    def _capture_user_json(self, clf_input):
        response = {
            "model": "medgemma1.5:4b",
            "message": {"content": valid_report()},
            "done_reason": "stop",
            "prompt_eval_count": 900,
            "eval_count": 200,
        }
        with patch(
            "src.llm_brief.get_model_details",
            return_value={"model": "medgemma1.5:4b", "digest": "d-p2"},
        ), patch(
            "src.llm_brief._request_json", return_value=(response, 0.1)
        ) as request:
            generate_brief_explanation(clf_input)

        payload = request.call_args_list[0].args[2]
        user_content = payload["messages"][1]["content"]
        return structured_user_input(user_content), payload

    def test_exponent_scores_are_sent_to_the_model_as_plain_decimals(self):
        # 1e-05 cannot be written as a three-decimal score, and json.dumps
        # renders it in exponent form, which the report cannot express.
        clf = classifier_input(
            scores={"cataract": 1e-05, "glaucoma": 0.99997, "normal": 2e-05}
        )
        parsed, payload = self._capture_user_json(clf)
        raw = payload["messages"][1]["content"]
        self.assertNotIn("e-05", raw)
        scores = {item["class"]: item["score"] for item in parsed["scores"]}
        self.assertEqual(scores["cataract"], "0.00001")
        self.assertEqual(scores["normal"], "0.00002")
        # 0.99997 is a plain decimal already: it must stay a JSON number.
        self.assertEqual(scores["glaucoma"], 0.99997)
        self.assertIsInstance(scores["glaucoma"], float)
        self.assertEqual(parsed["ranking"][0]["class"], "glaucoma")

    def test_ordinary_scores_keep_their_native_json_types(self):
        parsed, _ = self._capture_user_json(classifier_input())
        scores = {item["class"]: item["score"] for item in parsed["scores"]}
        self.assertEqual(
            scores, {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2}
        )
        self.assertEqual(parsed["top_two_score_gap"], 0.4)

    def test_prompt_version_and_instructions_are_pinned(self):
        self.assertEqual(BRIEF_PROMPT_VERSION, "medgemma-cad-report-v28")
        self.assertEqual(
            BRIEF_VALIDATION_VERSION, "cad-output-report-validation-v10"
        )
        _, payload = self._capture_user_json(classifier_input())
        system_prompt = payload["messages"][0]["content"]
        user_prompt = payload["messages"][1]["content"]
        self.assertIn("score_separation", system_prompt)
        self.assertNotIn("python_calculated_facts", system_prompt)
        self.assertIn("the CAD system's own output", system_prompt)
        self.assertIn("Never convert decimal scores into percentages", system_prompt)
        self.assertIn("three decimal places", system_prompt)
        self.assertIn("never answer with JSON", system_prompt)
        self.assertIn("Write every section exactly once", system_prompt)
        self.assertIn("Every sentence must appear only once", system_prompt)
        self.assertIn("Each sub-section has one job", system_prompt)
        self.assertIn(
            "Recommended Clinical Assessment** is the examination plan", system_prompt
        )
        self.assertIn(
            "Clinical Follow-up Considerations** is the care pathway that follows "
            "the assessment",
            system_prompt,
        )
        self.assertIn(
            "clinician's own judgment taking precedence when it disagrees with the "
            "CAD output",
            system_prompt,
        )
        self.assertIn(
            "Do not mention any score, gap, ranking, or separation in this section",
            system_prompt,
        )
        self.assertIn("plain, non-technical language", system_prompt)
        self.assertIn(
            "should not be interpreted as confirmed probabilities", system_prompt
        )
        self.assertIn("Never use statistical jargon", system_prompt)
        self.assertIn("and that the result is therefore **uncertain**", system_prompt)
        self.assertIn("**moderate separation** (or a **moderate margin**)", system_prompt)
        self.assertIn("CAD Result:", system_prompt)
        self.assertIn("Limitations:", system_prompt)
        self.assertIn("Next Steps:", system_prompt)
        self.assertIn("what are the next steps?", system_prompt)
        self.assertIn("four sections in this exact order", system_prompt)
        for subheading in (
            "Recommended Clinical Assessment",
            "Differential Considerations",
            "Clinical Follow-up Considerations",
            "Clinical Limitations",
            "References",
        ):
            self.assertIn(subheading, system_prompt)
        self.assertIn("reference_sources", system_prompt)
        self.assertIn("Propose those next steps yourself", system_prompt)
        # `close` and `near_even_distribution` describe different things; the report
        # must not turn a close top two into a near-even distribution.
        self.assertIn("compares only the leading pair", system_prompt)
        self.assertIn(
            "describes the spread across every class", system_prompt
        )
        self.assertIn("unless `near_even_distribution` is `true`", system_prompt)
        # The differential must add new clinical content, not restate the scores.
        self.assertIn("the distinguishing examinations would be", system_prompt)
        self.assertIn(
            "the shape is a constraint, not wording to copy", system_prompt
        )
        # The renderer keys styling on the bold label form.
        self.assertIn("write every label in bold with the colon inside it", system_prompt)
        self.assertIn(
            "with no digits at all and without the words close", system_prompt
        )
        self.assertIn("required whenever `score_separation` is", system_prompt)
        self.assertIn(
            "none of those examinations may repeat one already named", system_prompt
        )
        self.assertIn("Do not argue why `runner_up_class` is plausible", system_prompt)
        self.assertNotIn("patient factors", system_prompt)
        self.assertIn("reference_sources", user_prompt)
        self.assertIn("no prepared recommendation list", user_prompt)
        self.assertIn("score_separation", user_prompt)
        self.assertIn("do not return JSON or YAML", user_prompt)
        self.assertTrue(
            user_prompt.rstrip().endswith("and do not restate the JSON."), user_prompt
        )
        self.assertIn("beginning immediately with `**CAD Result:**`", user_prompt)

    def test_score_separation_values_in_structured_output(self):
        cases = [
            (
                "close",
                {
                    "predicted_class": "normal",
                    "scores": {"cataract": 0.08, "glaucoma": 0.45, "normal": 0.47},
                    "class_order": ["cataract", "glaucoma", "normal"],
                },
            ),
            (
                "moderate",
                {
                    "predicted_class": "glaucoma",
                    "scores": {"cataract": 0.04, "glaucoma": 0.62, "normal": 0.34},
                    "class_order": ["cataract", "glaucoma", "normal"],
                },
            ),
            (
                "clear",
                {
                    "predicted_class": "normal",
                    "scores": {"cataract": 0.05, "glaucoma": 0.10, "normal": 0.85},
                    "class_order": ["cataract", "glaucoma", "normal"],
                },
            ),
        ]
        for expected_separation, clf in cases:
            with self.subTest(score_separation=expected_separation):
                parsed, _ = self._capture_user_json(clf)
                self.assertEqual(parsed["score_separation"], expected_separation)

    def test_supplied_uncertainty_flag_is_forwarded_verbatim(self):
        clf = {
            "predicted_class": "glaucoma",
            "scores": {"cataract": 0.04, "glaucoma": 0.62, "normal": 0.34},
            "class_order": ["cataract", "glaucoma", "normal"],
            "uncertainty_flag": True,
        }
        parsed, _ = self._capture_user_json(clf)
        self.assertTrue(parsed["uncertainty_flags"]["supplied_classifier_flag"])
        self.assertEqual(parsed["score_separation"], "moderate")
        self.assertNotIn("cad_input", parsed)
        self.assertNotIn("python_calculated_facts", parsed)

        without_flag, _ = self._capture_user_json(classifier_input())
        self.assertNotIn("supplied_classifier_flag", without_flag["uncertainty_flags"])


if __name__ == "__main__":
    unittest.main()
