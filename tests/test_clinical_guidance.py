"""Tests for the reference-traceable clinical guidance knowledge base."""

import re
import unittest

from src.clinical_guidance import (
    CARE_PATHWAYS,
    FOLLOW_UP_CONSIDERATIONS,
    LEAD_SENTENCE,
    NEXT_STEPS_SECTION,
    NEXT_STEPS_SUBSECTIONS,
    REFERENCES,
    build_next_steps_plan,
    render_next_steps_plan,
    requires_differential,
    runner_up_class,
)
from src.llm_hardening import build_factual_summary


def summary(predicted_class="glaucoma", scores=None):
    return build_factual_summary(
        {
            "predicted_class": predicted_class,
            "scores": scores or {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2},
            "class_order": ["cataract", "glaucoma", "normal"],
        }
    )


# One clearly separated output per supported class.
CLEAR_CASES = (
    ("cataract", {"cataract": 0.86, "glaucoma": 0.10, "normal": 0.04}),
    ("glaucoma", {"cataract": 0.2, "glaucoma": 0.6, "normal": 0.2}),
    ("normal", {"cataract": 0.1, "glaucoma": 0.15, "normal": 0.75}),
)


class KnowledgeBaseTests(unittest.TestCase):
    def test_every_supported_class_has_assessment_limitation_and_references(self):
        self.assertEqual(set(CARE_PATHWAYS), {"cataract", "glaucoma", "normal"})
        self.assertEqual(set(REFERENCES), set(CARE_PATHWAYS))
        for name, pathway in CARE_PATHWAYS.items():
            with self.subTest(class_name=name):
                self.assertGreaterEqual(len(pathway["assessment"]), 2)
                self.assertTrue(pathway["limitation"].strip())
                self.assertTrue(pathway["differential_focus"].strip())
                self.assertGreaterEqual(len(REFERENCES[name]), 2)

    def test_guidance_text_is_free_of_digits_patient_wording_and_treatment_advice(self):
        blocks = [LEAD_SENTENCE, *FOLLOW_UP_CONSIDERATIONS]
        for pathway in CARE_PATHWAYS.values():
            blocks.extend(pathway["assessment"])
            blocks.append(pathway["limitation"])
            blocks.append(pathway["differential_focus"])
        for references in REFERENCES.values():
            blocks.extend(references)
        for block in blocks:
            with self.subTest(text=block):
                self.assertIsNone(re.search(r"\d", block))
                folded = block.casefold()
                self.assertNotIn("patient", folded)
                self.assertNotIn("probabilit", folded)
                self.assertNotIn("likelihood", folded)
                for banned in ("prescri", "medication", "surgery", "eye drop"):
                    self.assertNotIn(banned, folded)

    def test_every_reference_cites_a_named_source(self):
        for name, references in REFERENCES.items():
            with self.subTest(class_name=name):
                self.assertRegex(
                    " ".join(references),
                    r"American Academy of Ophthalmology|National Eye Institute|NICE",
                )


class PlanTests(unittest.TestCase):
    def test_clear_prediction_has_no_differential(self):
        for name, scores in CLEAR_CASES:
            with self.subTest(class_name=name):
                case = summary(name, scores)
                self.assertFalse(requires_differential(case))
                self.assertIsNone(
                    build_next_steps_plan(case)["differential_considerations"]
                )

    def test_competing_scores_add_the_runner_up_class(self):
        close = summary(
            "cataract", {"cataract": 0.494, "glaucoma": 0.473, "normal": 0.033}
        )
        self.assertEqual(close["score_separation"], "close")
        self.assertTrue(requires_differential(close))
        self.assertEqual(runner_up_class(close), "glaucoma")
        plan = build_next_steps_plan(close)
        self.assertEqual(
            plan["differential_considerations"]["competing_class"], "glaucoma"
        )
        self.assertEqual(
            plan["differential_considerations"]["focus"],
            CARE_PATHWAYS["glaucoma"]["differential_focus"],
        )
        rendered = render_next_steps_plan(plan)
        self.assertIn("Differential Considerations", rendered)
        self.assertIn("glaucoma", rendered)

    def test_moderate_separation_also_raises_a_differential(self):
        moderate = summary(
            "cataract", {"cataract": 0.55, "glaucoma": 0.341, "normal": 0.109}
        )
        self.assertEqual(moderate["score_separation"], "moderate")
        self.assertTrue(requires_differential(moderate))
        rendered = render_next_steps_plan(build_next_steps_plan(moderate))
        self.assertIn("at a moderate margin", rendered)

    def test_label_score_conflict_also_requires_a_differential(self):
        conflict = summary(
            "normal", {"cataract": 0.70, "glaucoma": 0.20, "normal": 0.10}
        )
        self.assertTrue(requires_differential(conflict))
        plan = build_next_steps_plan(conflict)
        self.assertEqual(
            plan["differential_considerations"]["competing_class"], "cataract"
        )

    def test_rendered_block_carries_every_required_subsection(self):
        for name, scores in CLEAR_CASES:
            plan = build_next_steps_plan(summary(name, scores))
            rendered = render_next_steps_plan(plan)
            with self.subTest(class_name=name):
                self.assertTrue(rendered.startswith(f"**{NEXT_STEPS_SECTION}:**"))
                for subheading in NEXT_STEPS_SUBSECTIONS:
                    if subheading == "Differential Considerations":
                        self.assertNotIn(subheading, rendered)
                    else:
                        self.assertIn(f"**{subheading}:**", rendered)


if __name__ == "__main__":
    unittest.main()
