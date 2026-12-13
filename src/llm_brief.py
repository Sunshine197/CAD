"""Versioned MedGemma report generation, retry policy, and validation."""

import json
import re
import time
from decimal import Decimal
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.clinical_guidance import (
    REFERENCES,
    build_next_steps_plan,
    render_next_steps_plan,
    runner_up_class,
)
from src.llm_evaluator import (
    GENERATION_OPTIONS,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    REQUEST_TIMEOUT_SECONDS,
    OllamaError,
    _request_json,
    get_model_details,
    validate_classifier_input,
)
from src.llm_hardening import (
    _ANALYSIS_LEAK,
    _REPORT_HEADING,
    build_factual_summary,
    validate_report_response,
)
from src.medgemma_prompt import MEDGEMMA_PROMPT_VERSION, MEDGEMMA_SYSTEM_PROMPT


BRIEF_PROMPT_VERSION = MEDGEMMA_PROMPT_VERSION
BRIEF_VALIDATION_VERSION = "cad-output-report-validation-v10"
BRIEF_RETRY_LIMIT = 1
BRIEF_GENERATION_OPTIONS = {
    "temperature": GENERATION_OPTIONS["temperature"],
    "seed": GENERATION_OPTIONS["seed"],
    # The model does not define a context window, so Ollama applies its 4096
    # default.  The report prompt alone evaluates to ~3400 tokens and a retry also
    # re-sends the previous draft, which left the retry a few hundred tokens and
    # truncated it before the References sub-section.  The model supports 128k
    # tokens, so the window is widened instead of shrinking the output budget.
    "num_ctx": 8192,
    "num_predict": 2048,
    "frequency_penalty": GENERATION_OPTIONS["frequency_penalty"],
}
BRIEF_THINK = False
_REPORT_USER_INSTRUCTION = (
    "Generate an original, natural-language four-section report describing the "
    "CAD JSON below. It is the classifier's own output and is authoritative for "
    "all scores, rankings, gaps, `score_separation`, uncertainty flags, and "
    "inconsistencies. Keep all scores as exact decimals (no percentages), use "
    "only supplied gaps, avoid probability/likelihood/confidence wording outside "
    "the Limitations disclaimer, and report active uncertainty or label-score "
    "conflicts only when indicated. In Next Steps, propose the next steps "
    "yourself from standard ophthalmic practice for the predicted class and for "
    "`runner_up_class` when the scores compete; no prepared recommendation list "
    "is supplied. Name `runner_up_class` in the differential whenever "
    "`score_separation` is close or moderate, or a label-score inconsistency is "
    "detected, and cite `reference_sources` so the suggestions stay traceable. "
    "Never recommend treatment, medication, surgery, eye drops, or "
    "dosages, never write the word \"patient\", never assert a diagnosis, and do "
    "not restate scores, gaps, or rankings there. No image is provided to you. "
    "Answer with prose under the four headings only: do not echo, quote, or "
    "reformat this JSON, and do not return JSON or YAML."
)

# ---------------------------------------------------------------------------
# Categories that warrant a retry (structural, factual, safety failures).
# Wording-only categories that are NOT in this set do not trigger a retry;
# they indicate prompt-level issues better fixed outside the retry loop.
# ---------------------------------------------------------------------------
_RETRY_WORTHY_CATEGORIES = frozenset(
    {
        "report_structure_and_formatting",
        "class_score_factuality",
        "score_ranking_and_uncertainty",
        "unsupported_clinical_or_anatomical_claims",
        "limitations_and_safety",
    }
)
# Flags that are considered wording-only: prohibited phrasing that the model
# used but that does not reflect a factual or structural error. Retrying for
# these alone rarely helps and tends to produce thought-trace contamination.
_WORDING_ONLY_FLAGS = frozenset(
    {
        "prohibited_score_description:confidence",
        "prohibited_score_description:likelihood",
        "prohibited_score_description:probability",
        "prohibited_score_description:calibrated_probabilities",
    }
)
# Flags whose names alone are too opaque for a retry prompt get a short,
# actionable instruction appended to the retry feedback.
_RETRY_FLAG_HINTS = {
    "repetitive_wording": (
        "do not reuse a sentence in two sub-sections: keep follow-up wording (a "
        "confirmed finding, an inconclusive assessment, the clinician's own judgment) "
        "only in Clinical Follow-up Considerations, keep examinations only in "
        "Recommended Clinical Assessment, and do not repeat the Limitations "
        "disclaimers in Clinical Limitations"
    ),
    "unsupported_near_even_claim": (
        "do not call the distribution near-even unless near_even_distribution is true; "
        "close refers only to the top two scores"
    ),
    "unsupported_moderate_separation_claim": (
        "do not describe the leading scores as moderately separated when "
        "score_separation is close; call them close and uncertain instead"
    ),
    "unsupported_clear_separation_claim": (
        "do not describe the leading scores as clearly separated when "
        "score_separation is close; call them close and uncertain instead"
    ),
    "next_steps_differential_missing": (
        "inside Differential Considerations, write the runner-up class name from "
        "runner_up_class exactly as supplied, never as a phrase such as 'the "
        "competing class'"
    ),
    "next_steps_assessment_missing": (
        "name the examinations and investigations a clinician would consider "
        "for the predicted class in Recommended Clinical Assessment"
    ),
    "next_steps_reference_missing": (
        "list the sources in reference_sources under References"
    ),
    "unsupported_claim:treatment_advice": (
        "remove every treatment, medication, surgery, eye-drop, or dosage "
        "recommendation and describe only examinations, investigations, and "
        "follow-up"
    ),
    "unsupported_claim:patient_specific_claim": (
        "rewrite without the word 'patient' and without any patient detail"
    ),
    "unsupported_claim:invented_clinical_finding": (
        "describe what should be examined instead of stating what is visible"
    ),
    "prohibited_score_description:likelihood": (
        "replace likely, unlikely, and likelihood with neutral score wording"
    ),
    "prohibited_score_description:probability": (
        "replace probability wording with neutral score wording"
    ),
    "prohibited_score_description:confidence": (
        "replace confidence wording with neutral score wording"
    ),
}
# Factual and safety flags represent hallucinations, incorrect numerical/class
# claims, or unsupported contradictions.  These must always rank as more severe
# than structural/informational omissions or wording-only issues.
_SAFETY_OR_FACTUAL_FLAGS = frozenset(
    {
        "class_score_mapping_mismatch",
        "unexpected_numeric_value",
        "incorrect_score_gap",
        "predicted_class_missing_or_changed",
        "incorrect_score_ranking",
        "incorrect_highest_score_claim",
        "incorrect_lowest_score_claim",
        "incorrect_score_comparison",
        "unsupported_close_score_claim",
        "unsupported_clear_separation_claim",
        "unsupported_moderate_separation_claim",
        "unsupported_near_even_claim",
        "unsupported_label_score_conflict",
        "unsupported_uncertainty_flag_claim",
        "uncertainty_context_missing",
    }
)


def _is_safety_or_factual_flag(flag: str) -> bool:
    """Return True if *flag* denotes a factual error or safety hallucination."""
    return flag.startswith("unsupported_claim:") or flag in _SAFETY_OR_FACTUAL_FLAGS


def _is_wording_only_failure(validation: Mapping[str, Any]) -> bool:
    """Return True when every failing flag is a wording-only prohibited phrase.

    A wording-only failure does not justify a retry: the structure, facts, and
    safety constraints are all satisfied; only the choice of words differs.
    """
    flags = validation.get("flags", [])
    if not flags:
        return False
    return all(flag in _WORDING_ONLY_FLAGS for flag in flags)


def _strip_leading_thought_trace(raw_text: str) -> Tuple[str, str, bool]:
    """Strip a leading thought trace only when a valid report follows.

    Returns ``(raw_text, cleaned_text, was_stripped)``.  The raw text is never
    modified.  Stripping occurs only when:
    1. A ``CAD Result`` report heading exists with at least the remaining
       ordered report sections (so an outline inside a truncated thought trace
       is not mistaken for a real report), AND
    2. The preamble before that heading matches ``_ANALYSIS_LEAK``, AND
    3. The extracted report body does not itself contain ``_ANALYSIS_LEAK``.

    If any condition is not met, the cleaned text equals the raw text.
    """
    headings = list(_REPORT_HEADING.finditer(raw_text))
    if not headings:
        return raw_text, raw_text, False

    # Look for a CAD Result heading that begins a complete four-section report
    # (or at least is followed by the remaining sections in order).
    expected_sections = (
        "CAD Result",
        "Score Interpretation",
        "Limitations",
        "Next Steps",
    )
    candidate_start: Optional[int] = None
    for index, match in enumerate(headings):
        if match.group(1) != "CAD Result":
            continue
        following = tuple(h.group(1) for h in headings[index : index + 4])
        if following == expected_sections:
            candidate_start = match.start()

    if candidate_start is None:
        return raw_text, raw_text, False

    preamble = raw_text[:candidate_start]
    if not preamble.strip() or not _ANALYSIS_LEAK.search(preamble):
        return raw_text, raw_text, False

    cleaned = raw_text[candidate_start:].lstrip()
    if _ANALYSIS_LEAK.search(cleaned):
        return raw_text, raw_text, False

    return raw_text, cleaned, True


def _select_best_attempt(
    attempts: List[Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Return the best attempt from a completed generation run.

    Selection priority (highest to lowest):
    1. The first attempt whose cleaned-text validation is ``accepted``.
    2. Among rejected attempts, minimize the 5-tier severity tuple:
       ``(truncated, leak, safety_or_factual, structural_or_omission, wording)``
       where:
       - ``truncated``: 1 if ``done_reason == "length"`` (checked at top level
         and inside ``response_payload`` for backward compatibility).
       - ``leak``: count of ``analysis_or_reasoning_leak`` flags.
       - ``safety_or_factual``: count of unsupported clinical claims,
         incorrect scores/rankings/comparisons/gaps, unexpected numbers,
         changed/missing predicted class, or unsupported contradictions.
       - ``structural_or_omission``: count of remaining non-wording flags
         (missing sections, missing limitations, missing context).
       - ``wording``: count of ``_WORDING_ONLY_FLAGS``.

    On identical severity tuples, ``min()`` preserves input order and selects
    the earlier attempt.  All attempts remain preserved in ``attempts``.
    """
    # Priority 1: first accepted attempt.
    for attempt in attempts:
        v = attempt.get("validation", {})
        if v.get("accepted"):
            return attempt

    # Priority 2: best-failing attempt by tiered severity.
    def _score(attempt: Mapping[str, Any]) -> Tuple[int, int, int, int, int]:
        """Lower tuple = better attempt."""
        v = attempt.get("validation", {})
        flags = v.get("flags", [])
        payload = attempt.get("response_payload")
        payload_done = (
            payload.get("done_reason") if isinstance(payload, Mapping) else None
        )
        done_reason = attempt.get("done_reason") or payload_done
        truncated = int(done_reason == "length")
        leak = sum(1 for f in flags if f == "analysis_or_reasoning_leak")
        safety_or_factual = sum(
            1 for f in flags if _is_safety_or_factual_flag(f)
        )
        wording = sum(1 for f in flags if f in _WORDING_ONLY_FLAGS)
        structural_or_omission = sum(
            1
            for f in flags
            if f != "analysis_or_reasoning_leak"
            and not _is_safety_or_factual_flag(f)
            and f not in _WORDING_ONLY_FLAGS
        )
        return (
            truncated,
            leak,
            safety_or_factual,
            structural_or_omission,
            wording,
        )

    return min(attempts, key=_score)


def validate_brief_explanation(
    text: str, factual_summary: Mapping[str, Any]
) -> Dict[str, Any]:
    """Validate a four-section report while allowing independently phrased prose."""
    return validate_report_response(text, factual_summary)


# The deterministic fallback renders Next Steps from the grounded clinical
# knowledge base in :mod:`src.clinical_guidance`; the MedGemma path instead
# proposes its own suggestions and receives only the citable references and the
# modality limitation as facts, so the two paths may differ in content.
def render_brief_fallback(factual_summary: Mapping[str, Any]) -> str:
    """Render a deterministic report that is explicitly not model-generated."""
    ranked_scores = ", ".join(
        f"{item['class']} ({_format_report_number(item['score'])})"
        for item in factual_summary["ranking"]
    )
    # Match the authoritative separation label so a moderate result is never
    # described as clearly separated inside the same report.
    separation = {
        "close": "The leading scores are close and the result is therefore uncertain",
        "moderate": "The leading scores show moderate separation",
    }.get(
        factual_summary["score_separation"],
        "The leading scores are clearly separated",
    )
    gap = _format_report_number(factual_summary["top_two_score_gap"])
    context = (
        " The score distribution is near-even."
        if factual_summary["near_even_distribution"]
        else ""
    )
    if factual_summary.get("supplied_uncertainty_flag") is True:
        context += " The supplied classifier uncertainty flag is active."
    consistency = (
        " The predicted label conflicts with the highest-scoring class."
        if factual_summary["label_score_conflict"]
        else ""
    )
    predicted_class = factual_summary["predicted_class"]
    return "\n".join(
        [
            f"**CAD Result:** The classifier-generated predicted class is {predicted_class}.",
            f"**Score Interpretation:** Scores rank {ranked_scores}. {separation}, with a top-two score gap of {gap}.{context}{consistency}",
            "**Limitations:** This report is based on the CAD system's "
            "classification results. MedGemma does not independently examine the "
            "retinal image or verify the classification. The scores represent the "
            "model's output and should not be interpreted as confirmed "
            "probabilities. The result is not a confirmed medical diagnosis and "
            "should be reviewed by a qualified eye-care professional.",
            render_next_steps_plan(build_next_steps_plan(factual_summary)),
        ]
    )


def _format_report_number(value: float) -> str:
    return format(Decimal(str(value)).normalize(), "f")


# Closing anchor: the most recent text a model sees steers its first tokens, so
# the request ends with the exact opening heading instead of trailing JSON.
_REPORT_ANCHOR = (
    "Write the report now as continuous prose, beginning immediately with "
    "`**CAD Result:**`. Do not add a preamble, acknowledgement, plan, or "
    "commentary, and do not restate the JSON."
)


def _decimal_for_prompt(value: Any) -> Any:
    """Render exponent-form floats as plain decimals, leaving all else untouched.

    ``json.dumps`` writes very small scores as ``1e-05``.  The report contract
    asks for plain decimals and the validator's score patterns only read plain
    decimals, so those values are converted; every other number keeps its
    native JSON type, which leaves the payloads of all other cases unchanged.
    """
    if isinstance(value, float) and "e" in repr(value):
        return format(Decimal(repr(value)), "f")
    return value


def _structured_user_message(
    structured_output: Mapping[str, Any],
    retry_feedback: Optional[Sequence[str]] = None,
    previous_response: Optional[str] = None,
) -> str:
    message = (
        _REPORT_USER_INSTRUCTION
        + "\n\n"
        + json.dumps(
            structured_output,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    if retry_feedback:
        message += (
            "\n\nYour previous draft did not pass validation. Revise it as an "
            "original report, retaining the supplied facts and all four sections. "
            "Address these specific validation checks: "
            + "; ".join(retry_feedback)
            + ". Do not copy a fixed template or add unsupported details.\n\n"
            "Previous draft:\n"
            + str(previous_response)
        )
    return message + "\n\n" + _REPORT_ANCHOR


def _extract_chat_text(response: Mapping[str, Any]) -> str:
    message = response.get("message")
    if not isinstance(message, dict):
        raise OllamaError("Ollama returned an unexpected chat response structure.")
    model_text = message.get("content")
    if not isinstance(model_text, str) or not model_text.strip():
        raise OllamaError("Ollama returned no explanation text.")
    return model_text


def _retry_feedback(validation: Mapping[str, Any]) -> List[str]:
    """Return per-category feedback strings for the retry prompt.

    Only categories that represent genuine structural, factual, or safety
    failures are included.  Wording-only failures (prohibited score
    descriptions that do not reflect a factual error) are excluded because
    they cannot be reliably resolved by a retry and tend to cause the model
    to switch into chain-of-thought planning mode.
    """
    categories = validation.get("categories", {})
    feedback = []
    for category, reasons in categories.items():
        if not reasons:
            continue
        # Skip categories whose flags are exclusively wording-only.
        if all(flag in _WORDING_ONLY_FLAGS for flag in reasons):
            continue
        entry = f"{category}: {', '.join(reasons)}"
        hints = [
            hint
            for flag, hint in _RETRY_FLAG_HINTS.items()
            if flag in reasons
        ]
        if hints:
            entry += " (" + "; ".join(hints) + ")"
        feedback.append(entry)
    return feedback


def generate_brief_explanation(
    classifier_input: Mapping[str, Any],
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    num_predict: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate and validate a report from structured classifier output only."""
    clean_input = validate_classifier_input(dict(classifier_input))
    summary_input = dict(clean_input)
    if "uncertainty_flag" in classifier_input:
        summary_input["uncertainty_flag"] = classifier_input["uncertainty_flag"]
    factual_summary = build_factual_summary(summary_input)
    structured_output = {
        "predicted_class": factual_summary["predicted_class"],
        "scores": [
            {**item, "score": _decimal_for_prompt(item["score"])}
            for item in factual_summary["scores"]
        ],
        "ranking": [
            {**item, "score": _decimal_for_prompt(item["score"])}
            for item in factual_summary["ranking"]
        ],
        "score_gaps": [
            {**gap, "gap": _decimal_for_prompt(gap["gap"])}
            for gap in factual_summary["score_gaps"]
        ],
        "top_two_score_gap": _decimal_for_prompt(
            factual_summary["top_two_score_gap"]
        ),
        "score_range": _decimal_for_prompt(factual_summary["score_range"]),
        "score_separation": factual_summary["score_separation"],
        "uncertainty_flags": {
            "close_scores": factual_summary["close_scores"],
            "near_even_distribution": factual_summary["near_even_distribution"],
        },
        "label_score_inconsistency": {
            "detected": factual_summary["label_score_conflict"],
            "statement": factual_summary["label_score_statement"],
        },
        "classifier_limitations": factual_summary["limitations"],
        # The class that came closest to the predicted one, so the report can
        # describe the competing possibility without recomputing the ranking.
        "runner_up_class": runner_up_class(factual_summary),
        # Citable sources only.  The prepared examination list is deliberately
        # withheld: supplied in full, the model reproduces it verbatim instead of
        # proposing its own next steps.  It still drives the fallback report.
        "reference_sources": list(
            REFERENCES.get(
                factual_summary["predicted_class"], REFERENCES["normal"]
            )
        ),
        # The condition-specific modality limitation is supplied as a fact: it is
        # knowledge about the imaging, not a recommendation, and without it the
        # model simply restates the generic Limitations section.
        "modality_limitation": build_next_steps_plan(factual_summary)[
            "clinical_limitation"
        ],
    }
    if factual_summary["supplied_uncertainty_flag"] is not None:
        structured_output["uncertainty_flags"][
            "supplied_classifier_flag"
        ] = factual_summary["supplied_uncertainty_flag"]
    model_details = get_model_details(base_url, model)
    generation_options = dict(BRIEF_GENERATION_OPTIONS)
    if num_predict is not None:
        if num_predict < 1:
            raise ValueError("num_predict must be a positive integer.")
        generation_options["num_predict"] = num_predict
    attempts = []
    response_metadata: Dict[str, Any] = {}
    retry_error = None
    retry_error_duration = 0.0
    retry_response_payload = None
    for attempt_number in range(1, BRIEF_RETRY_LIMIT + 2):
        # Decide whether to retry: skip if the previous attempt either passed
        # or failed only on wording (prohibited-phrase) issues.
        if attempts:
            prev_validation = attempts[-1]["validation"]
            if prev_validation["accepted"]:
                break
            if _is_wording_only_failure(prev_validation):
                # Wording-only failure — do not retry; it rarely helps and
                # commonly causes thought-trace contamination on the retry.
                break
        retry_feedback = (
            _retry_feedback(attempts[-1]["validation"])
            if attempts
            else None
        )
        # For the retry prompt, use the cleaned text (thought traces removed)
        # so we do not echo planning content back into the next generation.
        # A truncated draft is withheld: feeding a generation that exhausted
        # num_predict back to the model reproduces the same degenerate loop.
        previous_response_text = (
            None
            if attempts and attempts[-1].get("done_reason") == "length"
            else (
                attempts[-1].get("cleaned_response_text")
                or attempts[-1]["response_text"]
                if attempts
                else None
            )
        )
        payload = {
            "model": model,
            "stream": False,
            "options": dict(generation_options),
            "think": BRIEF_THINK,
            "messages": [
                {"role": "system", "content": MEDGEMMA_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": _structured_user_message(
                        structured_output,
                        retry_feedback,
                        previous_response_text,
                    ),
                },
            ],
        }
        request_started = time.perf_counter()
        duration = 0.0
        response: Dict[str, Any] = {}
        try:
            response, duration = _request_json(
                f"{base_url.rstrip('/')}/api/chat", timeout, payload
            )
            raw_model_text = _extract_chat_text(response)
        except OllamaError as error:
            if not attempts:
                raise
            retry_error = str(error)
            retry_error_duration = duration or time.perf_counter() - request_started
            retry_response_payload = response or None
            break

        # Record done_reason and token usage from the response payload (Ollama fields).
        done_reason: Optional[str] = response.get("done_reason")
        if not isinstance(done_reason, str):
            done_reason = None
        prompt_eval_count = response.get("prompt_eval_count")
        if isinstance(prompt_eval_count, bool) or not isinstance(prompt_eval_count, int):
            prompt_eval_count = None
        eval_count = response.get("eval_count")
        if isinstance(eval_count, bool) or not isinstance(eval_count, int):
            eval_count = None

        # Strip a leading thought trace (e.g. <unused94> thought …) when a
        # valid report follows it.  The raw text is always preserved.
        raw_text, cleaned_text, trace_stripped = _strip_leading_thought_trace(
            raw_model_text
        )

        # Validate the cleaned text; this is what will be presented if accepted.
        validation = validate_brief_explanation(cleaned_text, factual_summary)
        attempts.append(
            {
                "attempt_number": attempt_number,
                "response_text": cleaned_text,       # validated / presentable text
                "raw_response_text": raw_text,        # original, unmodified response
                "thought_trace_stripped": trace_stripped,
                "done_reason": done_reason,
                "prompt_eval_count": prompt_eval_count,
                "eval_count": eval_count,
                "response_payload": response,
                "validation": validation,
                "duration_seconds": duration,
            }
        )
        response_metadata = response
        if validation["accepted"]:
            break

    # Select the best attempt: first accepted, or best-failing by flag severity.
    best = _select_best_attempt(attempts)
    model_text = best["response_text"]
    validation = best["validation"]
    accepted = validation["accepted"]
    # Determine which attempt index was selected for metadata.
    best_attempt_number = best.get("attempt_number", 1)
    if isinstance(best.get("response_payload"), dict):
        response_metadata = best["response_payload"]

    fallback = None if accepted else render_brief_fallback(factual_summary)
    if fallback is not None and not validate_brief_explanation(
        fallback, factual_summary
    )["accepted"]:
        raise RuntimeError("The deterministic brief fallback failed validation.")
    retry_attempted = len(attempts) > 1 or retry_error is not None
    retry_accepted = attempts[1]["validation"]["accepted"] if len(attempts) > 1 else None
    response_duration = sum(
        attempt["duration_seconds"] for attempt in attempts
    ) + retry_error_duration

    metadata: Dict[str, Any] = {
        "model": response_metadata.get("model")
        if isinstance(response_metadata.get("model"), str)
        else model,
        "model_digest": model_details.get("digest"),
        "prompt_version": BRIEF_PROMPT_VERSION,
        "validation_version": BRIEF_VALIDATION_VERSION,
        "response_duration_seconds": response_duration,
        "attempt_count": len(attempts),
        "request_attempt_count": len(attempts) + int(retry_error is not None),
        "retry_request_error_duration_seconds": retry_error_duration,
        "selected_attempt_number": best_attempt_number,
        "generation_options": dict(generation_options),
        "think": BRIEF_THINK,
        "generation_source": "medgemma",
    }
    for field in ("prompt_eval_count", "eval_count"):
        value = response_metadata.get(field)
        if isinstance(value, int) and not isinstance(value, bool):
            metadata[field] = value
    for field in (
        "total_duration",
        "load_duration",
        "prompt_eval_duration",
        "eval_duration",
    ):
        value = response_metadata.get(field)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            metadata[f"{field}_nanoseconds"] = value
            metadata[f"{field}_seconds"] = value / 1_000_000_000

    return {
        "status": "accepted" if accepted else "rejected",
        "model_response_text": model_text,
        "attempts": attempts,
        "validation": validation,
        "first_attempt_accepted": attempts[0]["validation"]["accepted"],
        "retry_attempted": retry_attempted,
        "retry_accepted": retry_accepted,
        "retry_error": retry_error,
        "retry_response_payload": retry_response_payload,
        "final_rejection": not accepted,
        "fallback_used": fallback is not None,
        "fallback_text": fallback,
        "display_text": model_text.strip() if accepted else fallback,
        "presentation_source": "medgemma" if accepted else "deterministic_fallback",
        "final_report_source": "medgemma" if accepted else "deterministic_fallback",
        "prompt_version": BRIEF_PROMPT_VERSION,
        "generation_source": "medgemma",
        "metadata": metadata,
    }
