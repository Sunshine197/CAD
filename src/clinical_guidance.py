"""Reference-traceable clinical guidance for the report's Next Steps section.

This module is the single source of truth for the *clinical* content of the
Next Steps section of the deterministic fallback report.  Every recommendation
is written into a small, condition-specific knowledge base that cites the
guideline it is derived from (American Academy of Ophthalmology, National Eye
Institute, NICE).

The same knowledge base is passed to the language model as optional reference
material.  MedGemma proposes the next steps itself and may use, adapt, extend,
or disregard these items; the structured plan keeps the fallback complete and
consistent when the model is unavailable.

The same knowledge base renders the deterministic fallback report, so the
MedGemma path and the fallback path present the same clinical framing.

Constraints that all text here must respect (enforced by
:func:`src.llm_hardening.validate_report_response`):

* no digits, so the report's numeric-fidelity check stays meaningful;
* no treatment, medication, surgery, or dosage recommendation;
* no probability, likelihood, or confidence wording;
* no invented anatomical finding, severity claim, or patient detail.
"""

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

# Label of the section these sub-sections belong to, and of each sub-section.
NEXT_STEPS_SECTION = "Next Steps"
NEXT_STEPS_SUBSECTIONS = (
    "Recommended Clinical Assessment",
    "Differential Considerations",
    "Clinical Follow-up Considerations",
    "Clinical Limitations",
    "References",
)

# A section carrying four sub-sections is never a one-line placeholder; the
# validator rejects anything shorter than this.
NEXT_STEPS_MINIMUM_WORDS = 30

# Source documents, cited verbatim so each recommendation stays traceable.
# Guideline numbers are deliberately omitted: the report validator rejects any
# number that is not one of the classifier's own scores or gaps.
REFERENCES = {
    "cataract": (
        "American Academy of Ophthalmology, Preferred Practice Pattern: "
        "Cataract/Anterior Segment",
        "National Eye Institute: Cataract",
        "NICE guideline on cataract management",
    ),
    "glaucoma": (
        "American Academy of Ophthalmology, Preferred Practice Pattern: "
        "Primary Open-Angle Glaucoma",
        "NICE guideline on glaucoma diagnosis and management",
        "National Eye Institute: Glaucoma",
    ),
    "normal": (
        "American Academy of Ophthalmology, Preferred Practice Pattern: "
        "Comprehensive Adult Medical Eye Evaluation",
        "National Eye Institute: Eye Health",
    ),
}

# Condition-specific content.  ``assessment`` lists the examinations a clinician
# may consider, ``differential_focus`` says which structures to evaluate when
# this condition is the competing class, and ``limitation`` states why the
# imaging modality and classifier cannot settle this condition.
CARE_PATHWAYS: Dict[str, Dict[str, Any]] = {
    "cataract": {
        "assessment": (
            "measurement of visual acuity",
            "slit-lamp examination of the anterior segment and lens",
            "assessment of lens opacity and its effect on vision",
            "dilated examination of the posterior segment for co-existing disease",
        ),
        "differential_focus": "lens clarity and visual acuity",
        "limitation": (
            "A retinal fundus photograph records the posterior segment rather "
            "than the natural lens, so this output cannot confirm a cataract and "
            "cannot describe how far it has progressed."
        ),
    },
    "glaucoma": {
        "assessment": (
            "measurement of intraocular pressure",
            "examination of the optic nerve head",
            "gonioscopy when the angle has not already been documented",
            "optical coherence tomography of the optic nerve head when "
            "clinically indicated",
            "visual field testing when clinically indicated",
        ),
        "differential_focus": "intraocular pressure and the optic nerve head",
        "limitation": (
            "A retinal fundus photograph alone cannot establish glaucoma, which "
            "requires intraocular pressure measurement, optic nerve head "
            "assessment, and visual field testing."
        ),
    },
    "normal": {
        "assessment": (
            "review of the symptoms and examination findings already available",
            "dilated fundus examination for conditions outside the supported classes",
            "routine eye-care review at an interval set by the clinician",
        ),
        "differential_focus": "the possibility that the eye is within normal limits",
        "limitation": (
            "A normal classifier output covers only the supported classes, so it "
            "does not exclude conditions this model cannot detect, and it does "
            "not assess the anterior segment, intraocular pressure, or the "
            "visual field."
        ),
    },
}

# The wording deliberately avoids the vocabulary that other sections own: it
# claims neither a diagnosis limitation nor uncertainty, so those requirements
# stay in the Score Interpretation and Limitations sections where they belong.
FOLLOW_UP_CONSIDERATIONS = (
    "If the assessment supports the CAD impression, further management should "
    "follow established clinical guidance for that condition.",
    "If the assessment does not settle the question, further investigation or a "
    "repeat capture may be needed before the impression is relied on.",
    "If the clinical assessment disagrees with the CAD output, the clinician's "
    "assessment takes precedence.",
)

LEAD_SENTENCE = (
    "The suggestions below support a clinician's interpretation of this output "
    "and describe the assessment a clinician may consider before acting on the "
    "result."
)

# Vocabulary the validator uses to confirm that the Next Steps section actually
# carries condition-specific clinical content rather than a generic sentence.
ASSESSMENT_TERMS = {
    "cataract": re.compile(
        r"\bvisual acuity\b|\bslit[- ]lamp\b|\blens\b|\banterior segment\b|"
        r"\bdilated\b|\bcataract\b"
    ),
    "glaucoma": re.compile(
        r"\bintraocular pressure\b|\boptic nerve\b|\boptic disc\b|"
        r"\bgonioscopy\b|\bvisual field\b|\bcoherence tomography\b|\bglaucoma\b"
    ),
    "normal": re.compile(
        r"\bsymptoms?\b|\bexamination\b|\bhistory\b|\broutine\b|\bclinician\b|"
        r"\bfundus\b|\bnormal limits\b"
    ),
}
# Any of these proves the citation trail survived the report generation.
REFERENCE_MARKERS = re.compile(
    r"American Academy of Ophthalmology|Preferred Practice Pattern|"
    r"National Eye Institute|\bAAO\b|\bNEI\b|\bNICE\b"
)


def _separation(factual_summary: Mapping[str, Any]) -> str:
    """Return the authoritative separation label, tolerating a bare summary."""
    separation = factual_summary.get("score_separation")
    if separation in {"close", "moderate", "clear"}:
        return str(separation)
    if factual_summary.get("close_scores"):
        return "close"
    gap = factual_summary.get("top_two_score_gap")
    if isinstance(gap, (int, float)) and gap < 0.30:
        return "moderate"
    return "clear"


def runner_up_class(factual_summary: Mapping[str, Any]) -> Optional[str]:
    """Return the class that competes with the predicted class, if any."""
    ranking: List[str] = [
        str(item["class"]) for item in factual_summary.get("ranking") or []
    ]
    if not ranking:
        return None
    predicted = str(factual_summary.get("predicted_class"))
    if ranking[0] != predicted:
        return ranking[0]
    return ranking[1] if len(ranking) > 1 else None


def requires_differential(factual_summary: Mapping[str, Any]) -> bool:
    """Return True when a competing class must be discussed with the clinician.

    A differential is warranted when the leading scores compete (``close`` or
    ``moderate`` separation) or when the predicted label conflicts with the
    highest-scoring class.  For a clearly separated result no differential is
    raised, so the report does not manufacture doubt that the data does not
    support.
    """
    if factual_summary.get("label_score_conflict"):
        return True
    return _separation(factual_summary) in {"close", "moderate"}


def _pathway(class_name: str) -> Dict[str, Any]:
    return CARE_PATHWAYS.get(class_name) or CARE_PATHWAYS["normal"]


def build_next_steps_plan(factual_summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the grounded clinical plan for this classifier output.

    The plan is JSON-serialisable and is passed to the language model as the
    only permitted source for the Next Steps section.
    """
    predicted = str(factual_summary.get("predicted_class"))
    pathway = _pathway(predicted)
    separation = _separation(factual_summary)
    plan: Dict[str, Any] = {
        "predicted_class": predicted,
        "score_separation": separation,
        "recommended_clinical_assessment": list(pathway["assessment"]),
        "clinical_follow_up": list(FOLLOW_UP_CONSIDERATIONS),
        "clinical_limitation": pathway["limitation"],
        "references": list(REFERENCES.get(predicted, REFERENCES["normal"])),
        "differential_considerations": None,
    }
    competing = runner_up_class(factual_summary)
    if requires_differential(factual_summary) and competing and competing != predicted:
        plan["differential_considerations"] = {
            "competing_class": competing,
            "separation": separation,
            "focus": _pathway(competing)["differential_focus"],
        }
    return plan


def _join_items(items: Sequence[str]) -> str:
    """Join clinical items into one capitalised, comma-separated sentence."""
    values = [str(item).strip().rstrip(".") for item in items if str(item).strip()]
    if not values:
        return ""
    if len(values) == 1:
        joined = values[0]
    else:
        joined = ", ".join(values[:-1]) + ", and " + values[-1]
    return joined[0].upper() + joined[1:] + "."


def _differential_sentence(differential: Mapping[str, Any]) -> str:
    """Render the competing-class sentence for the differential sub-section."""
    competing = str(differential["competing_class"])
    if differential.get("separation") == "close":
        opener = (
            "The classifier gave {0} a closely competing score, so the leading "
            "result should not be read in isolation.".format(competing)
        )
    else:
        opener = (
            "The classifier also scored {0} at a moderate margin, so it should "
            "not be set aside entirely.".format(competing)
        )
    return (
        "{0} The assessment should therefore also address {1}, and {2} should "
        "not be treated as a confirmed finding.".format(
            opener, differential["focus"], competing
        )
    )


def render_next_steps_plan(plan: Mapping[str, Any]) -> str:
    """Render the plan as the markdown body of the Next Steps section.

    Called with the plan produced by :func:`build_next_steps_plan`, this is the
    deterministic fallback for the whole section.
    """
    blocks = [
        "**{0}:** {1}".format(NEXT_STEPS_SECTION, LEAD_SENTENCE),
        "**Recommended Clinical Assessment:** {0}".format(
            _join_items(plan.get("recommended_clinical_assessment") or [])
        ),
    ]
    differential = plan.get("differential_considerations")
    if differential:
        blocks.append(
            "**Differential Considerations:** {0}".format(
                _differential_sentence(differential)
            )
        )
    blocks.append(
        "**Clinical Follow-up Considerations:** {0}".format(
            " ".join(str(item) for item in plan.get("clinical_follow_up") or [])
        )
    )
    blocks.append(
        "**Clinical Limitations:** {0}".format(plan.get("clinical_limitation", ""))
    )
    blocks.append(
        "**References:** {0}".format(
            "; ".join(str(item) for item in plan.get("references") or []) + "."
        )
    )
    return "\n\n".join(blocks)
