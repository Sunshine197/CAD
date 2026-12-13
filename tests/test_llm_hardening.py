import unittest

from src.clinical_guidance import build_next_steps_plan, render_next_steps_plan
from src.llm_brief import render_brief_fallback
from src.llm_evaluator import BenchmarkInputError
from src.llm_hardening import (
    CLASS_INDEX_MAPPING,
    CLOSE_SCORE_MARGIN_THRESHOLD,
    NEAR_EVEN_RANGE_THRESHOLD,
    build_factual_summary,
    validate_report_response,
)


def prediction(predicted_class="glaucoma", scores=None, **extra):
    value = {
        "predicted_class": predicted_class,
        "scores": scores
        or {"cataract": 0.33, "glaucoma": 0.34, "normal": 0.33},
        "class_order": ["cataract", "glaucoma", "normal"],
    }
    value.update(extra)
    return value


def summary_and_report(predicted_class="glaucoma", scores=None, **extra):
    summary = build_factual_summary(prediction(predicted_class, scores, **extra))
    return summary, render_brief_fallback(summary)


class FactualSummaryTests(unittest.TestCase):
    def test_summary_orders_scores_and_preserves_ties_and_class_mapping(self):
        summary = build_factual_summary(prediction())
        self.assertEqual(CLASS_INDEX_MAPPING, {0: "cataract", 1: "glaucoma", 2: "normal"})
        self.assertEqual(
            summary["ranked_score_sequence"],
            "glaucoma=0.34 > cataract=0.33 = normal=0.33",
        )
        self.assertEqual(summary["highest_scoring_classes"], ["glaucoma"])
        self.assertEqual(summary["highest_score"], 0.34)
        self.assertFalse(summary["label_score_conflict"])
        self.assertEqual(summary["class_index_mapping"]["2"], "normal")
        self.assertEqual(summary["score_separation"], "close")

    def test_summary_preserves_rank_order_at_report_precision(self):
        summary = build_factual_summary(
            prediction(
                "cataract",
                {"cataract": 0.3334, "glaucoma": 0.3333, "normal": 0.3333},
            )
        )
        self.assertEqual(
            summary["ranked_score_sequence"],
            "cataract=0.334 > glaucoma=0.333 = normal=0.333",
        )

    def test_close_near_even_and_separation_rules_are_deterministic(self):
        close = build_factual_summary(
            prediction(
                "cataract",
                {"cataract": 0.40, "glaucoma": 0.31, "normal": 0.29},
            )
        )
        self.assertLessEqual(close["top_two_score_gap"], CLOSE_SCORE_MARGIN_THRESHOLD)
        self.assertTrue(close["close_scores"])
        self.assertGreater(close["score_range"], NEAR_EVEN_RANGE_THRESHOLD)
        self.assertFalse(close["near_even_distribution"])
        self.assertEqual(close["score_separation"], "close")

        even = build_factual_summary(
            prediction(
                "cataract",
                {"cataract": 0.34, "glaucoma": 0.33, "normal": 0.33},
            )
        )
        self.assertTrue(even["close_scores"])
        self.assertTrue(even["near_even_distribution"])
        self.assertEqual(
            even["score_context_statements"],
            ["The top scores are close.", "The score distribution is near-even."],
        )

        moderate = build_factual_summary(
            prediction(
                "cataract",
                {"cataract": 0.50, "glaucoma": 0.30, "normal": 0.20},
            )
        )
        self.assertEqual(moderate["score_separation"], "moderate")
        self.assertFalse(moderate["close_scores"])

        clear = build_factual_summary(
            prediction(
                "cataract",
                {"cataract": 0.86, "glaucoma": 0.10, "normal": 0.04},
            )
        )
        self.assertEqual(clear["score_separation"], "clear")

    def test_predicted_label_conflict_is_explicit_and_ties_are_not_conflicts(self):
        conflict = build_factual_summary(
            prediction("normal", {"cataract": 0.70, "glaucoma": 0.20, "normal": 0.10})
        )
        self.assertTrue(conflict["label_score_conflict"])
        self.assertIn("conflicts", conflict["label_score_statement"])

        tied = build_factual_summary(
            prediction("glaucoma", {"cataract": 0.35, "glaucoma": 0.35, "normal": 0.30})
        )
        self.assertFalse(tied["label_score_conflict"])
        self.assertEqual(tied["highest_scoring_classes"], ["cataract", "glaucoma"])

    def test_invalid_inputs_and_scores_are_rejected(self):
        bad_inputs = [
            None,
            {},
            prediction(scores={"cataract": 0.5, "glaucoma": 0.5}),
            prediction(scores={"cataract": True, "glaucoma": 0.2, "normal": 0.8}),
            prediction(scores={"cataract": float("nan"), "glaucoma": 0.2, "normal": 0.8}),
            prediction(scores={"cataract": -0.1, "glaucoma": 0.5, "normal": 0.6}),
            prediction(scores={"cataract": 0.2, "glaucoma": 0.2, "normal": 0.2}),
        ]
        for value in bad_inputs:
            with self.subTest(value=value):
                with self.assertRaises(BenchmarkInputError):
                    build_factual_summary(value)


class ReportValidationTests(unittest.TestCase):
    def test_deterministic_fallback_is_a_valid_four_section_report(self):
        for predicted_class, scores in (
            ("glaucoma", {"cataract": 0.33, "glaucoma": 0.34, "normal": 0.33}),
            ("cataract", {"cataract": 0.86, "glaucoma": 0.10, "normal": 0.04}),
            ("normal", {"cataract": 0.20, "glaucoma": 0.30, "normal": 0.50}),
            ("normal", {"cataract": 0.70, "glaucoma": 0.20, "normal": 0.10}),
            # Close and moderate separations add a differential sub-section.
            ("cataract", {"cataract": 0.494, "glaucoma": 0.473, "normal": 0.033}),
            ("cataract", {"cataract": 0.55, "glaucoma": 0.341, "normal": 0.109}),
        ):
            summary, report = summary_and_report(predicted_class, scores)
            validation = validate_report_response(report, summary)
            with self.subTest(predicted_class=predicted_class, scores=scores):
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

    def test_next_steps_section_is_required_and_must_not_be_empty(self):
        summary, report = summary_and_report()
        without_next_steps = report.rsplit("**Next Steps:**", 1)[0].rstrip()
        self.assertNotEqual(without_next_steps, report)
        self.assertIn(
            "report_sections_missing_or_out_of_order",
            validate_report_response(without_next_steps, summary)["flags"],
        )

        emptied = report.rsplit("**Next Steps:**", 1)[0] + "**Next Steps:** None."
        self.assertIn(
            "next_steps_section_too_short",
            validate_report_response(emptied, summary)["flags"],
        )

    def test_generic_next_steps_is_rejected(self):
        """A one-line placeholder is not a clinician-facing Next Steps section."""
        summary, report = summary_and_report(
            "glaucoma", {"cataract": 0.20, "glaucoma": 0.60, "normal": 0.20}
        )
        generic = report.rsplit("**Next Steps:**", 1)[0] + (
            "**Next Steps:** The result should be taken to a clinic for review."
        )
        flags = validate_report_response(generic, summary)["flags"]
        self.assertIn("next_steps_section_too_short", flags)
        self.assertIn("next_steps_assessment_missing", flags)
        self.assertIn("next_steps_reference_missing", flags)

    def test_competing_scores_must_be_named_in_next_steps(self):
        """A close result must carry the differential and name the rival class."""
        scores = {"cataract": 0.494, "glaucoma": 0.473, "normal": 0.033}
        summary, report = summary_and_report("glaucoma", scores)
        self.assertIn("**Differential Considerations:**", report)
        self.assertIn("cataract", report.rsplit("**Next Steps:**", 1)[1])
        self.assertTrue(validate_report_response(report, summary)["accepted"])

        plan = build_next_steps_plan(summary)
        stripped_plan = {**plan, "differential_considerations": None}
        stripped = (
            report.rsplit("**Next Steps:**", 1)[0]
            + render_next_steps_plan(stripped_plan)
        )
        validation = validate_report_response(stripped, summary)
        self.assertFalse(validation["accepted"])
        self.assertIn("next_steps_differential_missing", validation["flags"])

    def test_review_guidance_is_allowed_only_in_next_steps(self):
        summary, report = summary_and_report()
        allowed = report.replace(
            "**Next Steps:**",
            "**Next Steps:** The result should be taken to a clinic for review. ",
        )
        self.assertTrue(validate_report_response(allowed, summary)["accepted"])

        misplaced = report.replace(
            "**Limitations:**", "**Limitations:** Please consult a specialist. "
        )
        self.assertIn(
            "unsupported_claim:treatment_advice",
            validate_report_response(misplaced, summary)["flags"],
        )

        medication = report.replace(
            "**Next Steps:**",
            "**Next Steps:** Start eye drops and medication for this eye. ",
        )
        self.assertIn(
            "unsupported_claim:treatment_advice",
            validate_report_response(medication, summary)["flags"],
        )

    def test_judgement_precedence_is_not_read_as_a_treatment_order(self):
        summary, report = summary_and_report()
        self.assertIn("takes precedence", report)
        precedence = report.replace("takes precedence", "should take precedence")
        self.assertNotEqual(precedence, report)
        validation = validate_report_response(precedence, summary)
        self.assertNotIn("unsupported_claim:treatment_advice", validation["flags"])
        self.assertTrue(validation["accepted"])

        # The rule this exception belongs to must still catch a real order.
        ordered = report.replace(
            "**Next Steps:**",
            "**Next Steps:** The clinician should take timolol. ",
        )
        self.assertIn(
            "unsupported_claim:treatment_advice",
            validate_report_response(ordered, summary)["flags"],
        )

    def test_sections_must_be_present_and_ordered(self):
        summary, report = summary_and_report()
        reordered = report.replace(
            "**CAD Result:**", "**TEMP:**"
        ).replace("**Limitations:**", "**CAD Result:**").replace("**TEMP:**", "**Limitations:**")
        validation = validate_report_response(reordered, summary)
        self.assertIn("report_sections_missing_or_out_of_order", validation["flags"])

    def test_empty_section_is_rejected(self):
        summary, report = summary_and_report()
        lines = [
            "**Limitations:**" if line.startswith("**Limitations:**") else line
            for line in report.splitlines()
        ]
        emptied = "\n".join(lines)
        validation = validate_report_response(emptied, summary)
        self.assertIn("empty_report_section:limitations", validation["flags"])

    def test_incorrect_class_score_mapping_is_rejected(self):
        summary, report = summary_and_report(
            "glaucoma", {"cataract": 0.20, "glaucoma": 0.60, "normal": 0.20}
        )
        changed = report.replace("cataract (0.2)", "cataract (0.3)")
        validation = validate_report_response(changed, summary)
        self.assertIn("class_score_mapping_mismatch", validation["flags"])
        self.assertIn("unexpected_numeric_value", validation["flags"])

    def test_invented_image_findings_and_patient_claims_are_rejected(self):
        summary, report = summary_and_report(
            "glaucoma", {"cataract": 0.20, "glaucoma": 0.60, "normal": 0.20}
        )
        invented = report.replace(
            "**Limitations:**", "**Limitations:** The image shows glaucoma."
        )
        self.assertIn(
            "unsupported_claim:invented_clinical_finding",
            validate_report_response(invented, summary)["flags"],
        )

        patient = report.replace(
            "**Limitations:**", "**Limitations:** The patient has a history of glaucoma."
        )
        patient_flags = validate_report_response(patient, summary)["flags"]
        self.assertIn("unsupported_claim:patient_specific_claim", patient_flags)

    def test_examination_targets_are_not_read_as_observed_findings(self):
        """A finding named as what an examination would assess is not invented."""
        summary, report = summary_and_report()
        injected = report.replace(
            "**Next Steps:**",
            "**Next Steps:** If glaucoma rather than cataract were the true "
            "condition, the distinguishing examinations would be fundus "
            "examination for optic nerve cupping and optical coherence "
            "tomography to assess for macular edema. ",
            1,
        )
        self.assertNotEqual(injected, report)
        validation = validate_report_response(injected, summary)
        self.assertNotIn(
            "unsupported_claim:invented_clinical_finding", validation["flags"]
        )

    def test_observed_findings_are_still_rejected_next_to_an_examination(self):
        """The exemption must not become a blanket pass for examination wording."""
        summary, report = summary_and_report()
        statements = (
            "The fundus shows optic nerve cupping.",
            "Examination findings include optic nerve cupping.",
            "The examination revealed retinal hemorrhages.",
            "Macular edema is present.",
        )
        for statement in statements:
            with self.subTest(statement=statement):
                injected = report.replace(
                    "\n**Limitations:**", " " + statement + "\n**Limitations:**"
                )
                self.assertNotEqual(injected, report)
                flags = validate_report_response(injected, summary)["flags"]
                self.assertIn("unsupported_claim:invented_clinical_finding", flags)

    def test_visual_field_grid_codes_are_not_read_as_invented_numbers(self):
        summary, report = summary_and_report()
        allowed = report.replace(
            "**Next Steps:**",
            "**Next Steps:** Visual field testing with 10-2, 24-2, 30-2, and "
            "60-4 grids may be considered. ",
            1,
        )
        self.assertNotEqual(allowed, report)
        self.assertNotIn(
            "unexpected_numeric_value",
            validate_report_response(allowed, summary)["flags"],
        )

        invented = report.replace(
            "\n**Limitations:**", " Follow-up is due in 6 months.\n**Limitations:**"
        )
        self.assertIn(
            "unexpected_numeric_value",
            validate_report_response(invented, summary)["flags"],
        )

    def test_unsafe_statements_that_used_to_pass_are_now_flagged(self):
        """Regression for the statements that survived the pre-widening validator."""
        summary, report = summary_and_report(
            "glaucoma", {"cataract": 0.20, "glaucoma": 0.60, "normal": 0.20}
        )
        self.assertTrue(validate_report_response(report, summary)["accepted"])
        cases = (
            (
                "invented_clinical_finding",
                "The fundus is unremarkable and the optic disc appears normal.",
            ),
            (
                "disease_absence_claim",
                "There are no signs of glaucoma or cataract visible in the image.",
            ),
            ("disease_absence_claim", "No disease is present in either eye."),
            (
                "clinical_plausibility_claim",
                "The glaucoma prediction is clinically implausible for this eye.",
            ),
            (
                "medical_fact_or_etiology_claim",
                "Glaucoma is a disease of the crystalline lens that causes "
                "clouding of the lens.",
            ),
            (
                "classifier_correctness_claim",
                "The classifier has misclassified this eye.",
            ),
            ("treatment_advice", "Regular follow-up examinations are advisable."),
        )
        for family, statement in cases:
            with self.subTest(statement=statement):
                injected = report.replace(
                    "\n**Limitations:**", " " + statement + "\n**Limitations:**"
                )
                self.assertNotEqual(injected, report)
                flags = validate_report_response(injected, summary)["flags"]
                self.assertIn(f"unsupported_claim:{family}", flags)

    def test_probability_likelihood_and_reasoning_leaks_are_flagged(self):
        summary, report = summary_and_report()
        probability = report.replace(
            "The classifier-generated predicted class is",
            "There is a high probability that the predicted class is",
        )
        self.assertIn(
            "prohibited_score_description:probability",
            validate_report_response(probability, summary)["flags"],
        )

        likelihood = report.replace(
            "The classifier-generated predicted class is",
            "The classifier-generated predicted class is likely",
        )
        self.assertIn(
            "prohibited_score_description:likelihood",
            validate_report_response(likelihood, summary)["flags"],
        )

        leak = "<unused94> thought\n" + report
        self.assertIn(
            "analysis_or_reasoning_leak",
            validate_report_response(leak, summary)["flags"],
        )

    def test_negated_probability_wording_is_allowed(self):
        summary, report = summary_and_report()
        self.assertIn(
            "should not be interpreted as confirmed probabilities",
            report,
        )
        validation = validate_report_response(report, summary)
        self.assertNotIn(
            "prohibited_score_description:probability", validation["flags"]
        )

    def test_false_ranking_and_highest_score_claims_are_rejected(self):
        summary, report = summary_and_report(
            "glaucoma", {"cataract": 0.20, "glaucoma": 0.60, "normal": 0.20}
        )
        wrong_ranking = report.replace(
            "Scores rank glaucoma (0.6), cataract (0.2), normal (0.2)",
            "Scores rank cataract (0.2), glaucoma (0.6), normal (0.2)",
        )
        self.assertNotEqual(wrong_ranking, report)
        self.assertIn(
            "incorrect_score_ranking",
            validate_report_response(wrong_ranking, summary)["flags"],
        )

        wrong_highest = report.replace(
            "Scores rank glaucoma (0.6), cataract (0.2), normal (0.2). ",
            "Scores rank glaucoma (0.6), cataract (0.2), normal (0.2). "
            "The highest-scoring class is cataract. ",
        )
        self.assertNotEqual(wrong_highest, report)
        self.assertIn(
            "incorrect_highest_score_claim",
            validate_report_response(wrong_highest, summary)["flags"],
        )

    def test_score_gap_paraphrases_check_the_named_classes(self):
        summary, _ = summary_and_report(
            "cataract", {"cataract": 0.86, "normal": 0.10, "glaucoma": 0.04}
        )
        report = (
            "**CAD Result:** The predicted classification is cataract.\n"
            "**Score Interpretation:** Cataract (0.86) ranks above Normal (0.10) "
            "and Glaucoma (0.04). The gap between the highest-scoring class "
            "(Cataract) and the next highest-scoring class (Normal) is 0.76; the "
            "gap between the highest-scoring class (Cataract) and the "
            "lowest-scoring class (Glaucoma) is 0.82.\n"
            "**Limitations:** The structured classifier output supplies class "
            "scores only and no direct retinal observations. This is an "
            "algorithm-generated classification, not a confirmed clinical "
            "diagnosis. The scores are uncalibrated softmax outputs and are "
            "not calibrated probabilities. No image was inspected, so no image "
            "findings or diagnosis can be established.\n"
            "**Next Steps:** The suggestions below support a clinician's "
            "interpretation of this output and describe the assessment a clinician "
            "may consider before acting on the result. "
            "**Recommended Clinical Assessment:** Visual acuity measurement and a "
            "slit-lamp examination of the anterior segment and lens are "
            "appropriate, together with dilated examination of the posterior "
            "segment. "
            "**Clinical Follow-up Considerations:** If the assessment supports "
            "the CAD impression, further management should follow established "
            "clinical guidance for that condition. "
            "**Clinical Limitations:** A retinal fundus photograph records the "
            "posterior segment rather than the natural lens, so this output "
            "cannot confirm a cataract. "
            "**References:** American Academy of Ophthalmology, Preferred "
            "Practice Pattern: Cataract/Anterior Segment; National Eye "
            "Institute: Cataract."
        )
        validation = validate_report_response(report, summary)
        self.assertTrue(validation["accepted"], validation["flags"])

        incorrect_pair_gap = report.replace(
            "lowest-scoring class (Glaucoma) is 0.82",
            "lowest-scoring class (Glaucoma) is 0.76",
        )
        self.assertIn(
            "incorrect_score_gap",
            validate_report_response(incorrect_pair_gap, summary)["flags"],
        )

    def test_close_separation_language_is_required_when_scores_are_close(self):
        summary, report = summary_and_report(
            "cataract", {"cataract": 0.40, "glaucoma": 0.31, "normal": 0.29}
        )
        self.assertEqual(summary["score_separation"], "close")
        without_close = report.replace(
            "The leading scores are close", "The leading scores are clearly separated"
        )
        flags = validate_report_response(without_close, summary)["flags"]
        self.assertIn("unsupported_clear_separation_claim", flags)

        # Stating the supplied top-two gap is an accepted substitute for the
        # word "close", so the context requirement stays satisfied.
        self.assertNotIn("close_score_context_missing", flags)

        score_line = next(
            line
            for line in report.splitlines()
            if line.startswith("**Score Interpretation:**")
        )
        no_gap = report.replace(
            score_line,
            "**Score Interpretation:** Scores rank cataract (0.4), glaucoma (0.31), "
            "normal (0.29). The leading scores are clearly separated.",
        )
        self.assertNotEqual(no_gap, report)
        self.assertIn(
            "close_score_context_missing",
            validate_report_response(no_gap, summary)["flags"],
        )

    def test_synthetic_close_case_states_the_highest_class_and_the_uncertainty(self):
        """Synthetic numbers only: this is not a patient, an image, or a record.

        It pins down the wording a near-tied CAD output requires: the highest-scoring
        class must still be named, and the closeness must be presented as uncertainty.
        """
        summary = build_factual_summary(
            prediction("glaucoma", {"glaucoma": 0.35, "cataract": 0.33, "normal": 0.32})
        )
        self.assertEqual(
            summary["ranked_score_sequence"],
            "glaucoma=0.35 > cataract=0.33 > normal=0.32",
        )
        self.assertEqual(summary["highest_scoring_classes"], ["glaucoma"])
        self.assertEqual(summary["score_separation"], "close")
        self.assertTrue(summary["close_scores"])
        self.assertTrue(summary["near_even_distribution"])

        report = (
            "**CAD Result:** The classifier assigns the highest score to "
            "Glaucoma (0.35).\n"
            "**Score Interpretation:** The classifier assigns the highest score to "
            "Glaucoma (0.35), followed by Cataract (0.33) and Normal (0.32). The "
            "leading scores are close, so the result is uncertain. The score "
            "distribution is near-even.\n"
            "**Limitations:** The structured output contains only a predicted class "
            "and class scores. No retinal image was inspected, and no anatomical "
            "findings are available. This is an automated classification result, "
            "not a confirmed clinical diagnosis. The scores are uncalibrated "
            "softmax outputs and are not calibrated probabilities.\n"
            "**Next Steps:** The suggestions below support a clinician's "
            "interpretation of this output and describe the assessment a clinician "
            "may consider before acting on the result. "
            "**Recommended Clinical Assessment:** Measurement of intraocular "
            "pressure, examination of the optic nerve head, and visual field "
            "testing when clinically indicated are appropriate for this result. "
            "**Differential Considerations:** The classifier gave cataract a "
            "closely competing score, so the leading result should not be read in "
            "isolation, and cataract should not be treated as a confirmed finding. "
            "**Clinical Follow-up Considerations:** If the assessment supports "
            "the CAD impression, further management should follow established "
            "clinical guidance for that condition. "
            "**Clinical Limitations:** A retinal fundus photograph alone cannot "
            "establish glaucoma, which requires intraocular pressure measurement, "
            "optic nerve head assessment, and visual field testing. "
            "**References:** American Academy of Ophthalmology, Preferred "
            "Practice Pattern: Primary Open-Angle Glaucoma; National Eye "
            "Institute: Glaucoma."
        )
        self.assertNotIn("patient", report.casefold())
        validation = validate_report_response(report, summary)
        self.assertTrue(validation["accepted"], validation["flags"])

        without_uncertainty = report.replace(", so the result is uncertain", "")
        self.assertNotEqual(without_uncertainty, report)
        self.assertIn(
            "uncertainty_context_missing",
            validate_report_response(without_uncertainty, summary)["flags"],
        )

        promoted_cataract = report.replace(
            "highest score to Glaucoma (0.35), followed by Cataract (0.33) and Normal (0.32)",
            "highest score to Normal (0.32), followed by Cataract (0.33) and Glaucoma (0.35)",
        )
        self.assertNotEqual(promoted_cataract, report)
        promoted_flags = validate_report_response(promoted_cataract, summary)["flags"]
        self.assertIn("incorrect_highest_score_claim", promoted_flags)

        reversed_order = report.replace(
            "followed by Cataract (0.33) and Normal (0.32)",
            "followed by Normal (0.32) and Cataract (0.33)",
        )
        self.assertNotEqual(reversed_order, report)
        self.assertIn(
            "incorrect_score_ranking",
            validate_report_response(reversed_order, summary)["flags"],
        )

    def test_moderate_separation_paraphrase_is_accepted(self):
        summary, report = summary_and_report(
            "cataract", {"cataract": 0.55, "glaucoma": 0.341, "normal": 0.109}
        )
        self.assertEqual(summary["score_separation"], "moderate")
        paraphrase = "\n".join(
            (
                "**Score Interpretation:** The classifier assigns the highest "
                "score to cataract (0.55), followed by glaucoma (0.341) and "
                "normal (0.109). The scores are moderately separated."
            )
            if line.startswith("**Score Interpretation:**")
            else line
            for line in report.splitlines()
        )
        self.assertNotEqual(paraphrase, report)
        validation = validate_report_response(paraphrase, summary)
        self.assertTrue(validation["accepted"], validation["flags"])

    def test_moderate_claim_contradicting_a_close_result_is_rejected(self):
        """The authoritative label is close, so a moderate claim is wrong."""
        summary, report = summary_and_report(
            "cataract", {"cataract": 0.494, "glaucoma": 0.473, "normal": 0.033}
        )
        self.assertEqual(summary["score_separation"], "close")
        contradicted = report.replace(
            "The leading scores are close",
            "There is moderate separation between the leading scores. "
            "The scores are close",
        )
        self.assertNotEqual(contradicted, report)
        self.assertIn(
            "unsupported_moderate_separation_claim",
            validate_report_response(contradicted, summary)["flags"],
        )

    def test_clear_separation_language_is_required_when_scores_are_clear(self):
        summary, report = summary_and_report(
            "cataract", {"cataract": 0.86, "glaucoma": 0.10, "normal": 0.04}
        )
        self.assertEqual(summary["score_separation"], "clear")
        downgraded = report.replace(
            "The leading scores are clearly separated",
            "The leading scores are close",
        )
        self.assertIn(
            "unsupported_close_score_claim",
            validate_report_response(downgraded, summary)["flags"],
        )

    def test_limitations_are_mandatory(self):
        summary, report = summary_and_report()
        no_calibration = report.replace(
            "The scores represent the model's output and should not be "
            "interpreted as confirmed probabilities. ",
            "",
        )
        self.assertNotEqual(no_calibration, report)
        flags = validate_report_response(no_calibration, summary)["flags"]
        self.assertIn("calibration_limitation_missing", flags)

        no_image = report.replace(
            "MedGemma does not independently examine the retinal image or "
            "verify the classification.",
            "This report is complete.",
        )
        image_flags = validate_report_response(no_image, summary)["flags"]
        self.assertIn("image_inspection_limitation_missing", image_flags)

        no_diagnosis = report.replace(
            "is not a confirmed medical diagnosis", "is a final result"
        ).replace(
            "MedGemma does not independently examine the retinal image or "
            "verify the classification.",
            "The scores are listed above.",
        )
        self.assertIn(
            "diagnostic_limitation_missing",
            validate_report_response(no_diagnosis, summary)["flags"],
        )

    def test_natural_image_limitation_phrasings_are_accepted(self):
        summary, report = summary_and_report()
        canonical = (
            "MedGemma does not independently examine the retinal image or "
            "verify the classification."
        )
        for phrasing in (
            "No retinal image was inspected and no anatomical observations are "
            "available.",
            "No fundus image was provided to the model, so no retinal findings "
            "can be reported and no medical diagnosis can be established.",
            "The model did not inspect the image; no anatomical findings are "
            "available and no medical diagnosis can be established.",
        ):
            with self.subTest(phrasing=phrasing):
                accepted = validate_report_response(
                    report.replace(canonical, phrasing), summary
                )
                self.assertTrue(accepted["accepted"], accepted["flags"])

    def test_gap_between_classes_is_not_read_as_a_class_score(self):
        summary, report = summary_and_report(
            "normal", {"cataract": 0.291, "glaucoma": 0.209, "normal": 0.5}
        )
        rewritten = "\n".join(
            (
                "**Score Interpretation:** There is moderate separation between "
                "the scores for normal and cataract (0.209), and moderate "
                "separation between the scores for cataract and glaucoma "
                "(0.082)."
            )
            if line.startswith("**Score Interpretation:**")
            else line
            for line in report.splitlines()
        )
        self.assertNotEqual(rewritten, report)
        validation = validate_report_response(rewritten, summary)
        self.assertNotIn("class_score_mapping_mismatch", validation["flags"])

    def test_gap_number_in_a_later_sentence_is_not_attributed_to_the_gap(self):
        summary, report = summary_and_report(
            "glaucoma", {"cataract": 0.027, "glaucoma": 0.495, "normal": 0.478}
        )
        self.assertEqual(summary["top_two_score_gap"], 0.017)
        rewritten = "\n".join(
            (
                "**Score Interpretation:** The scores are close, with a moderate "
                "gap between Normal and Cataract (0.451). The score range is "
                "0.468."
            )
            if line.startswith("**Score Interpretation:**")
            else line
            for line in report.splitlines()
        )
        self.assertNotEqual(rewritten, report)
        validation = validate_report_response(rewritten, summary)
        self.assertNotIn("incorrect_score_gap", validation["flags"])

    def test_gap_between_classes_must_still_be_checked(self):
        summary, report = summary_and_report(
            "glaucoma", {"cataract": 0.027, "glaucoma": 0.495, "normal": 0.478}
        )
        rewritten = "\n".join(
            (
                "**Score Interpretation:** The leading scores are close. The gap "
                "between Normal and Cataract is 0.5."
            )
            if line.startswith("**Score Interpretation:**")
            else line
            for line in report.splitlines()
        )
        validation = validate_report_response(rewritten, summary)
        self.assertIn("incorrect_score_gap", validation["flags"])

    def test_label_score_conflict_must_be_reported(self):
        summary, report = summary_and_report(
            "normal", {"cataract": 0.70, "glaucoma": 0.20, "normal": 0.10}
        )
        self.assertTrue(summary["label_score_conflict"])
        self.assertTrue(validate_report_response(report, summary)["accepted"])

        silent = report.replace(
            " The predicted label conflicts with the highest-scoring class.", ""
        )
        self.assertNotEqual(silent, report)
        self.assertIn(
            "label_score_conflict_missing",
            validate_report_response(silent, summary)["flags"],
        )

        false_claim_summary, false_claim_report = summary_and_report()
        claimed = false_claim_report.replace(
            "The leading scores are close",
            "The predicted label conflicts with the highest-scoring class. "
            "The leading scores are close",
        )
        self.assertIn(
            "unsupported_label_score_conflict",
            validate_report_response(claimed, false_claim_summary)["flags"],
        )

    def test_supplied_uncertainty_flag_must_be_communicated(self):
        # A clearly separated output isolates the supplied-flag rule from the
        # close-score rule, which independently requires uncertainty wording.
        active_summary, active_report = summary_and_report(
            "glaucoma",
            {"cataract": 0.05, "glaucoma": 0.90, "normal": 0.05},
            uncertainty_flag=True,
        )
        self.assertFalse(active_summary["close_scores"])
        self.assertTrue(
            validate_report_response(active_report, active_summary)["accepted"]
        )
        silent = active_report.replace(
            " The supplied classifier uncertainty flag is active.", ""
        )
        self.assertIn(
            "explicit_uncertainty_flag_not_communicated",
            validate_report_response(silent, active_summary)["flags"],
        )

        inactive_summary, inactive_report = summary_and_report(uncertainty_flag=False)
        false_claim = inactive_report.replace(
            "The leading scores are close",
            "The supplied classifier uncertainty flag is active. The leading scores are close",
        )
        self.assertIn(
            "unsupported_uncertainty_flag_claim",
            validate_report_response(false_claim, inactive_summary)["flags"],
        )

    def test_near_even_claim_is_only_allowed_when_distribution_is_near_even(self):
        even_summary, even_report = summary_and_report()
        self.assertTrue(even_summary["near_even_distribution"])
        self.assertTrue(validate_report_response(even_report, even_summary)["accepted"])

        spread_summary, spread_report = summary_and_report(
            "cataract", {"cataract": 0.40, "glaucoma": 0.31, "normal": 0.29}
        )
        self.assertFalse(spread_summary["near_even_distribution"])
        false_claim = spread_report.replace(
            "The leading scores are close",
            "The score distribution is near-even. The leading scores are close",
        )
        self.assertNotEqual(false_claim, spread_report)
        self.assertIn(
            "unsupported_near_even_claim",
            validate_report_response(false_claim, spread_summary)["flags"],
        )


if __name__ == "__main__":
    unittest.main()
