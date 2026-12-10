import unittest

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
    def test_deterministic_fallback_is_a_valid_five_section_report(self):
        for predicted_class, scores in (
            ("glaucoma", {"cataract": 0.33, "glaucoma": 0.34, "normal": 0.33}),
            ("cataract", {"cataract": 0.86, "glaucoma": 0.10, "normal": 0.04}),
            ("normal", {"cataract": 0.20, "glaucoma": 0.30, "normal": 0.50}),
            ("normal", {"cataract": 0.70, "glaucoma": 0.20, "normal": 0.10}),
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
                        "Findings",
                        "Impression",
                        "Limitations",
                    ],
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
            "**Findings:**" if line.startswith("**Findings:**") else line
            for line in report.splitlines()
        ]
        emptied = "\n".join(lines)
        validation = validate_report_response(emptied, summary)
        self.assertIn("empty_report_section:findings", validation["flags"])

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
            "**Findings:**", "**Findings:** The image shows glaucoma."
        )
        self.assertIn(
            "unsupported_claim:invented_clinical_finding",
            validate_report_response(invented, summary)["flags"],
        )

        patient = report.replace(
            "**Impression:**", "**Impression:** The patient has a history of glaucoma."
        )
        patient_flags = validate_report_response(patient, summary)["flags"]
        self.assertIn("unsupported_claim:patient_specific_claim", patient_flags)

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
            "not calibrated probabilities",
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
            "The algorithm-generated classification result is glaucoma",
            "The algorithm-generated classification result is glaucoma, but cataract has the highest score",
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
            "**Findings:** The structured classifier output supplies class scores "
            "only and no direct retinal observations.\n"
            "**Impression:** This is an algorithm-generated classification, not "
            "a confirmed clinical diagnosis.\n"
            "**Limitations:** The scores are uncalibrated softmax outputs and are "
            "not calibrated probabilities. No image was inspected, so no image "
            "findings or diagnosis can be established."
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
            "Scores are uncalibrated softmax outputs, not calibrated probabilities. ", ""
        )
        self.assertNotEqual(no_calibration, report)
        flags = validate_report_response(no_calibration, summary)["flags"]
        self.assertIn("calibration_limitation_missing", flags)

        no_image = report.replace(
            "No image was inspected, so no image findings or medical diagnosis "
            "can be established.",
            "This report is complete.",
        )
        image_flags = validate_report_response(no_image, summary)["flags"]
        self.assertIn("image_inspection_limitation_missing", image_flags)

        no_diagnosis = report.replace(
            "it is not a confirmed clinical diagnosis", "it is a final result"
        ).replace(
            "No image was inspected, so no image findings or medical diagnosis "
            "can be established.",
            "No image was inspected.",
        )
        self.assertIn(
            "diagnostic_limitation_missing",
            validate_report_response(no_diagnosis, summary)["flags"],
        )

    def test_natural_image_limitation_phrasings_are_accepted(self):
        summary, report = summary_and_report()
        canonical = (
            "No image was inspected, so no image findings or medical diagnosis "
            "can be established."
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
        active_summary, active_report = summary_and_report(uncertainty_flag=True)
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
            "The leading scores are close, with",
            "The score distribution is near-even. The leading scores are close, with",
        )
        self.assertIn(
            "unsupported_near_even_claim",
            validate_report_response(false_claim, spread_summary)["flags"],
        )


if __name__ == "__main__":
    unittest.main()
