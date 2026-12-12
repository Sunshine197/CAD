"""Gradio dashboard for the ophthalmic CAD classifier and MedGemma report.

This module is a presentation layer only.  Classification, factual-summary
construction, report generation, validation, retry, and deterministic fallback
all happen in :class:`src.inference_service.InferenceService`; the GUI never
re-implements that pipeline and never lets the language model produce markup.

Report provenance is read from the pipeline's own metadata
(``presentation_source``, ``llm_status``, ``retry_attempted``, ...), never
inferred from the wording of the report.

The interface is English-only.  The validated report and its PDF export are
English too, so the deterministic validator stays reproducible.
"""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import html
import logging
import re
import tempfile
import threading
import time
import xml.sax.saxutils
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import gradio as gr
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.inference_service import InferenceService
from src.llm_evaluator import CLASS_ORDER, OLLAMA_MODEL

logger = logging.getLogger(__name__)

APP_TITLE = "Ophthalmic CAD Assistant"
DEFAULT_PORT = 7860
SUPPORTED_SUFFIXES = frozenset(
    {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
)
SEPARATION_BADGES = {
    "close": ("sep-close", "Close scores — uncertain prediction"),
    "moderate": ("sep-moderate", "Moderate separation"),
    "clear": ("sep-clear", "Clearly separated scores"),
}
SEPARATION_NOTES = {
    "close": (
        "The leading classes are nearly tied, so treat this prediction as "
        "uncertain rather than as a firm call."
    ),
    "moderate": "There is a moderate margin between the leading classes.",
    "clear": "The highest-scoring class stands clearly apart from the others.",
}
# Display names for the three classifier outputs.  The report itself uses the
# raw class names, so the PDF and the validated text stay identical.
CLASS_DISPLAY = {"cataract": "cataract", "glaucoma": "glaucoma", "normal": "normal"}
ERROR_MESSAGES = {
    "no_image": "Upload a retinal fundus image before selecting Analyze image.",
    "unsupported_format": (
        "That file type is not supported. Upload a PNG, JPEG, TIFF, BMP, or "
        "WebP image."
    ),
    "invalid_image": (
        "That file could not be read as an image. Upload a PNG, JPEG, TIFF, "
        "BMP, or WebP fundus photograph."
    ),
    "checkpoint_unavailable": (
        "The classifier checkpoint (best_eye_disease_model.pth) was not "
        "found, so classification is unavailable."
    ),
    "checkpoint_incompatible": (
        "The classifier checkpoint is incompatible with the expected model, "
        "so classification is unavailable."
    ),
    "classifier_unavailable": (
        "The classifier could not be loaded on this machine, so "
        "classification is unavailable."
    ),
    "inference_failed": (
        "The classifier could not produce a valid prediction for this image. "
        "Try a different fundus photograph."
    ),
}
DEFAULT_ERROR_MESSAGE = (
    "The analysis could not be completed. Please try again with a different "
    "image."
)

SUBTITLE = (
    "Upload a retinal fundus photograph to run the trained classifier and "
    "receive a MedGemma-written, automatically validated report."
)
# Gradio's Soft theme ships Montserrat, which renders thin at UI sizes.  This
# system stack is the readable font the upload hint already used; the theme is
# given the same stack so every section that inherits it matches.
UI_FONT_STACK = (
    "-apple-system",
    "Segoe UI",
    "Roboto",
    "Helvetica Neue",
    "Arial",
    "sans-serif",
)
UI_FONT_CSS = (
    '-apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'
)
DISCLAIMER = (
    "> **Not a confirmed medical diagnosis.** This application provides "
    "AI-generated decision-support information only. It is not a medical "
    "device and must not be used for clinical diagnosis or treatment decisions."
)
UPLOAD_HINT = (
    "Accepted formats: PNG, JPEG, TIFF, BMP, WebP. Images are preprocessed "
    "exactly as during training (224x224, ImageNet normalization)."
)
INITIAL_PREDICTED = (
    "### No analysis yet\n\nUpload a retinal fundus image and select "
    "**Analyze image**."
)
PREDICTED_CAPTION = (
    "Algorithm-generated predicted class from the trained classifier."
)
SCORE_CAPTION = (
    "Scores are the classifier's raw output values, shown at three decimal "
    "places."
)
INITIAL_REPORT = "_The generated report will appear here after analysis._"
VALIDATION_CAVEAT = (
    "_Deterministic validation checks report structure, numerical fidelity, "
    "and wording against a closed rule set. Passing it is not proof of "
    "clinical correctness._"
)
DOWNLOAD_LABEL = "Download report (PDF)"
ABOUT_LABEL = "About the pipeline"
ABOUT_MD = (
    "**Pipeline.** A ResNet50 classifier trained on retinal fundus photographs "
    "processes the uploaded image and produces one predicted class and three "
    "class scores. Those scores are converted into a structured factual summary "
    "in Python and passed to MedGemma (`medgemma1.5:4b`, served locally through "
    "Ollama), which writes the four-section narrative report (result, score "
    "interpretation, limitations, and next steps). For the Next Steps section "
    "MedGemma proposes its own clinical suggestions for the predicted class and "
    "for any competing class, with a reference-based guide (American Academy of "
    "Ophthalmology, National Eye Institute, and NICE sources) passed alongside "
    "as optional reference material. MedGemma receives the structured summary "
    "only and never examines the image itself, and its draft is checked by a "
    "deterministic validator for unsupported diagnoses, treatments, and invented "
    "findings before it is shown. The whole report is unverified clinical "
    "decision-support information that requires professional judgment; if the "
    "model cannot produce a valid report, a predefined Python-rendered fallback "
    "is displayed instead and labelled as such."
)

CSS = """
.gradio-container { max-width: 1240px !important; margin: 0 auto; }
.cad-hero { padding: 4px 2px 0; }
.cad-hero h1 { margin-bottom: 4px; }
.cad-disclaimer { margin: 6px 0 14px; }
.panel-card { border: 1px solid #e5e7eb; border-radius: 12px; padding: 6px 14px 12px;
  background: #ffffff; }
.upload-hint { font-family: __UI_FONT__;
  font-size: 0.95rem; font-style: normal; font-weight: 400; color: #4b5563;
  line-height: 1.55; margin: 8px 2px 0; }
.score-panel { padding: 4px 2px 2px; }
.score-row { display: flex; align-items: center; gap: 12px; margin: 10px 0; }
.score-name { width: 150px; font-weight: 600; }
.score-name.predicted { color: #0f766e; }
.score-track { flex: 1; height: 14px; background: #e5e7eb; border-radius: 7px;
  overflow: hidden; }
.score-fill { display: block; height: 100%; border-radius: 7px; background: #0f766e; }
.score-fill.predicted { background: #115e59; }
.score-value { width: 62px; text-align: right; font-variant-numeric: tabular-nums;
  font-weight: 600; }
.score-caption { color: #6b7280; font-size: 0.95rem; line-height: 1.55; margin: 8px 0 0; }
.sep-badge { display: inline-block; padding: 4px 12px; border-radius: 999px;
  font-weight: 600; font-size: 0.95rem; }
.sep-close { background: #fee2e2; color: #991b1b; }
.sep-moderate { background: #fef3c7; color: #92400e; }
.sep-clear { background: #dcfce7; color: #166534; }
.sep-note { margin: 8px 0 0; color: #374151; font-size: 0.95rem; line-height: 1.55; }
.source-badge { padding: 12px 16px; border-radius: 10px; border: 1px solid;
  margin-bottom: 6px; }
.source-ok { background: #ecfdf5; border-color: #34d399; }
.source-warn { background: #fffbeb; border-color: #f59e0b; }
.source-title { font-weight: 700; }
.source-detail { font-size: 0.95rem; line-height: 1.55; color: #374151; margin-top: 2px; }
.readable-text :is(p, li, td, th) { font-size: 0.95rem; line-height: 1.6; }
.readable-text .prose { font-size: 0.95rem; }
""".replace("__UI_FONT__", UI_FONT_CSS)

_SERVICE: Optional[InferenceService] = None
_SERVICE_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()

_SECTION_HEADING = re.compile(
    r"(?m)^[ \t]*\*\*(CAD Result|Score Interpretation|Limitations|Next Steps):\*\*[ \t]*"
)
# Sub-headings that label the clinical parts of a section (for example the
# assessment, differential, follow-up, limitation, and reference parts of
# Next Steps).  Matched only after the four main headings are converted.
# A sub-heading may sit on its own line or inside a Markdown bullet, which is
# how the language model sometimes formats it.
_SUBSECTION_HEADING = re.compile(
    r"(?m)^[ \t]*(?:[*+-][ \t]+)?\*\*([^*\n:]{3,60}):\*\*[ \t]*"
)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------
def friendly_error(code: Optional[str]) -> str:
    """Return the user-facing message for an error code."""
    return ERROR_MESSAGES.get(str(code), DEFAULT_ERROR_MESSAGE)


def class_label(name: object) -> str:
    """Return the display name of a classifier class."""
    value = str(name)
    return CLASS_DISPLAY.get(value, value)


def upload_hint_html() -> str:
    return f'<p class="upload-hint">{html.escape(UPLOAD_HINT)}</p>'


def initial_view() -> Dict[str, Any]:
    return {
        "predicted": INITIAL_PREDICTED,
        "separation": "",
        "scores": "",
        "source_badge": "",
        "report": INITIAL_REPORT,
        "validation": "",
        "download": None,
    }


# ---------------------------------------------------------------------------
# Service lifecycle
# ---------------------------------------------------------------------------
def get_service() -> InferenceService:
    """Return the process-wide service, creating it on first use."""
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            checkpoint = os.environ.get("CAD_CHECKPOINT_PATH") or None
            _SERVICE = InferenceService(checkpoint_path=checkpoint)
        return _SERVICE


def classification_status(
    service: Optional[InferenceService] = None,
) -> Dict[str, Any]:
    """Load the classifier once and return its readiness as a small dict."""
    service = service or get_service()
    failure = service.warm_up()
    if failure is None:
        return {"ok": True, "error_code": None}
    return {"ok": False, "error_code": failure["error"]["code"]}


def status_markdown(status: Optional[Mapping[str, Any]]) -> str:
    status = status or {"ok": True, "error_code": None}
    if status.get("ok"):
        return "**Model status:** classifier loaded and ready."
    return "**Model status:** unavailable — {}".format(
        friendly_error(status.get("error_code"))
    )


def startup_status(service: Optional[InferenceService] = None) -> str:
    """Load the classifier and report readiness."""
    return status_markdown(classification_status(service))


# ---------------------------------------------------------------------------
# Pipeline invocation
# ---------------------------------------------------------------------------
def analyze_image(
    image_path: Optional[str],
    service: Optional[InferenceService] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Run the real classifier/report pipeline for one uploaded image.

    Returns a plain dict so the Gradio callbacks stay a formatting layer:
    ``{"ok", "error_code", "error_message", "result", "elapsed_seconds"}``.
    """
    if image_path is None or not str(image_path).strip():
        return _analysis_failure("no_image", 0.0)

    suffix = Path(str(image_path)).suffix.lower()
    if suffix and suffix not in SUPPORTED_SUFFIXES:
        return _analysis_failure("unsupported_format", 0.0)

    service = service or get_service()
    started = time.perf_counter()
    with _INFERENCE_LOCK:
        result = service.infer(image_path, use_llm=use_llm)
    elapsed = time.perf_counter() - started

    if result.get("status") != "success":
        code = (result.get("error") or {}).get("code", "unknown_error")
        return {
            "ok": False,
            "error_code": code,
            "error_message": friendly_error(code),
            "result": result,
            "elapsed_seconds": elapsed,
        }
    return {
        "ok": True,
        "error_code": None,
        "error_message": None,
        "result": result,
        "elapsed_seconds": elapsed,
    }


def _analysis_failure(code: str, elapsed: float) -> Dict[str, Any]:
    return {
        "ok": False,
        "error_code": code,
        "error_message": friendly_error(code),
        "result": None,
        "elapsed_seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# Report provenance and validation summaries
# ---------------------------------------------------------------------------
def describe_report_source(explanation: Mapping[str, Any]) -> Dict[str, str]:
    """Describe where the displayed report came from, using pipeline metadata."""
    presentation = explanation.get("presentation_source") or explanation.get("source")
    status = explanation.get("llm_status")
    model = explanation.get("model") or OLLAMA_MODEL

    if presentation == "medgemma":
        return {
            "tone": "ok",
            "title": "MedGemma-generated report",
            "detail": (
                "Generated by {} and accepted by the deterministic validator "
                "before display.".format(model)
            ),
        }

    reason = {
        "unavailable": (
            "MedGemma could not be reached through the local Ollama service"
        ),
        "disabled": "MedGemma report generation was disabled for this request",
    }.get(
        status,
        "MedGemma's drafts did not pass the deterministic validator after the "
        "allowed retry",
    )
    return {
        "tone": "warn",
        "title": "Deterministic fallback report",
        "detail": (
            "{}, so the system generated a predefined fallback report instead. "
            "The text below is not MedGemma-generated.".format(reason)
        ),
    }


def _retry_summary(explanation: Mapping[str, Any]) -> str:
    status = explanation.get("llm_status")
    first = explanation.get("first_attempt_accepted")
    if status in ("unavailable", "disabled") or first is None:
        return "Not attempted"
    if first:
        return "Not required — first attempt passed"
    if explanation.get("retry_attempted"):
        if explanation.get("retry_accepted"):
            return "Used — recovered on the second attempt"
        return "Used — the second attempt also failed"
    return "Not performed — the failure was wording-only"


def validation_markdown(
    explanation: Mapping[str, Any], elapsed_seconds: float
) -> str:
    presentation = explanation.get("presentation_source") or explanation.get("source")
    status = explanation.get("llm_status")
    flags = explanation.get("validation_flags") or []
    rows: List[Tuple[str, str]] = []

    source = (
        "MedGemma-generated"
        if presentation == "medgemma"
        else "Deterministic fallback renderer"
    )
    rows.append(("Report source", source))
    rows.append(
        (
            "Deterministic validation",
            "Passed — zero flags"
            if presentation == "medgemma"
            else "Not applicable to the displayed fallback text",
        )
    )

    if status == "unavailable":
        draft = "Not attempted — Ollama unavailable"
    elif status == "disabled":
        draft = "Not attempted — report generation disabled"
    elif status == "accepted":
        draft = "Passed deterministic validation"
    else:
        shown = ", ".join(f"`{flag}`" for flag in flags[:5])
        more = " …" if len(flags) > 5 else ""
        draft = "Rejected — {} validation flag(s): {}{}".format(
            len(flags), shown, more
        )
    rows.append(("MedGemma draft", draft))
    rows.append(("Retry", _retry_summary(explanation)))

    duration = (explanation.get("metadata") or {}).get("response_duration_seconds")
    rows.append(
        (
            "MedGemma generation time",
            f"{duration:.1f} s" if isinstance(duration, (int, float)) else "-",
        )
    )
    rows.append(("Total analysis time", f"{elapsed_seconds:.1f} s"))
    rows.append(
        (
            "Model / prompt",
            "`{}` · `{}`".format(
                explanation.get("model") or "-",
                explanation.get("prompt_version") or "-",
            ),
        )
    )

    table = "| Check | Result |\n| --- | --- |\n" + "\n".join(
        f"| {key} | {value} |" for key, value in rows
    )
    return table + "\n\n" + VALIDATION_CAVEAT


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def report_to_markdown(text: str) -> str:
    """Convert the report headings and sub-headings into Markdown headings."""
    if not isinstance(text, str) or not text.strip():
        return ""
    converted = _SECTION_HEADING.sub(
        lambda match: f"\n### {match.group(1)}\n\n", text.strip()
    )
    converted = _SUBSECTION_HEADING.sub(
        lambda match: f"\n#### {match.group(1)}\n\n", converted
    )
    return converted.strip()


def score_panel_html(classifier: Mapping[str, Any]) -> str:
    predicted = classifier.get("predicted_class")
    rows = []
    for item in classifier.get("ranking") or []:
        name = str(item.get("class", ""))
        score = float(item.get("score", 0.0))
        width = max(0.0, min(100.0, score * 100.0))
        name_class = (
            "score-name predicted" if name == predicted else "score-name"
        )
        fill = "score-fill predicted" if name == predicted else "score-fill"
        rows.append(
            '<div class="score-row">'
            f'<span class="{name_class}">{html.escape(class_label(name))}</span>'
            '<span class="score-track">'
            f'<span class="{fill}" style="width:{width:.1f}%"></span></span>'
            f'<span class="score-value">{score:.3f}</span>'
            "</div>"
        )
    return (
        '<div class="score-panel">'
        + "".join(rows)
        + f'<p class="score-caption">{html.escape(SCORE_CAPTION)}</p></div>'
    )


def separation_html(classifier: Mapping[str, Any]) -> str:
    separation = classifier.get("score_separation") or ""
    css_class, label = SEPARATION_BADGES.get(
        separation, ("sep-moderate", "Separation unavailable")
    )
    notes = []
    if separation in SEPARATION_NOTES:
        notes.append(SEPARATION_NOTES[separation])
    if (classifier.get("uncertainty") or {}).get("near_even_distribution"):
        notes.append("The score distribution is near-even.")
    if (classifier.get("label_score_inconsistency") or {}).get("detected"):
        notes.append(
            "The predicted label conflicts with the highest-scoring class."
        )
    note_html = " ".join(html.escape(note) for note in notes)
    return (
        f'<div><span class="sep-badge {css_class}">{html.escape(label)}</span>'
        f'<p class="sep-note">{note_html}</p></div>'
    )


def source_badge_html(explanation: Mapping[str, Any]) -> str:
    source = describe_report_source(explanation)
    return (
        f'<div class="source-badge source-{source["tone"]}">'
        f'<div class="source-title">{html.escape(source["title"])}</div>'
        f'<div class="source-detail">{html.escape(source["detail"])}</div>'
        "</div>"
    )


def build_view(analysis: Mapping[str, Any]) -> Dict[str, Any]:
    """Map one pipeline result to the GUI component values."""
    if not analysis.get("ok"):
        message = friendly_error(analysis.get("error_code"))
        return {
            "predicted": f"### Analysis failed\n\n{html.escape(message)}",
            "separation": "",
            "scores": "",
            "source_badge": "",
            "report": "",
            "validation": (
                "No report was generated because the analysis did not complete."
            ),
            "download": None,
        }

    result = analysis["result"]
    classifier = result["classifier"]
    explanation = result["explanation"]
    predicted = str(classifier.get("predicted_class", ""))
    report_text = explanation.get("text") or ""
    return {
        "predicted": (
            f"### {class_label(predicted)}\n\n{PREDICTED_CAPTION}"
        ),
        "separation": separation_html(classifier),
        "scores": score_panel_html(classifier),
        "source_badge": source_badge_html(explanation),
        "report": report_to_markdown(report_text),
        "validation": validation_markdown(
            explanation, analysis.get("elapsed_seconds", 0.0)
        ),
        "download": write_report_pdf(analysis),
    }


# ---------------------------------------------------------------------------
# PDF export (English, matching the validated report text)
# ---------------------------------------------------------------------------
_PDF_CHAR_MAP = {
    "\u2014": "-",
    "\u2013": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2026": "...",
    "\u00d7": "x",
}


def _pdf_safe(text: object) -> str:
    value = str(text if text is not None else "")
    for source, target in _PDF_CHAR_MAP.items():
        value = value.replace(source, target)
    return value.encode("cp1252", "replace").decode("cp1252")


def _pdf_paragraph(text: object, style: ParagraphStyle) -> Paragraph:
    return Paragraph(xml.sax.saxutils.escape(_pdf_safe(text)), style)


def _pdf_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "CadTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            alignment=0,
            spaceAfter=6,
            textColor=colors.HexColor("#0f172a"),
        ),
        "disclaimer": ParagraphStyle(
            "CadDisclaimer",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=13,
            spaceAfter=2,
            textColor=colors.HexColor("#991b1b"),
        ),
        "cell": ParagraphStyle(
            "CadCell",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#374151"),
        ),
        "cell_value": ParagraphStyle(
            "CadCellValue",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#111827"),
        ),
        "heading": ParagraphStyle(
            "CadHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            spaceBefore=6,
            spaceAfter=3,
            textColor=colors.HexColor("#115e59"),
        ),
        "subheading": ParagraphStyle(
            "CadSubheading",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13.5,
            spaceBefore=5,
            spaceAfter=2,
            textColor=colors.HexColor("#1f2937"),
        ),
        "body": ParagraphStyle(
            "CadBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14.5,
            spaceAfter=4,
        ),
        "footnote": ParagraphStyle(
            "CadFootnote",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            spaceAfter=2,
            textColor=colors.HexColor("#4b5563"),
        ),
    }


def _report_sections(text: str) -> List[Tuple[str, str]]:
    """Split a report into ``(heading, body)`` pairs for the PDF.

    The body keeps its line structure so sub-headings inside a section can be
    found; :func:`_section_blocks` collapses the text for rendering.
    """
    text = text or ""
    matches = list(_SECTION_HEADING.finditer(text))
    if not matches:
        return [("Report", text)] if text.strip() else []
    return [
        (
            match.group(1),
            text[match.end() : matches[index + 1].start()]
            if index + 1 < len(matches)
            else text[match.end() :],
        )
        for index, match in enumerate(matches)
    ]


def _section_blocks(body: str) -> List[Tuple[Optional[str], str]]:
    """Split one section body into ``(sub-heading, paragraph)`` blocks."""
    body = (body or "").strip()
    if not body:
        return []
    matches = list(_SUBSECTION_HEADING.finditer(body))
    if not matches:
        return [(None, " ".join(body.split()))]
    blocks: List[Tuple[Optional[str], str]] = []
    preamble = " ".join(body[: matches[0].start()].split())
    if preamble:
        blocks.append((None, preamble))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        paragraph = " ".join(body[match.end() : end].split())
        if paragraph:
            blocks.append((match.group(1), paragraph))
    return blocks


def write_report_pdf(analysis: Mapping[str, Any]) -> Optional[str]:
    """Write the displayed report and its metadata to a temporary PDF file."""
    if not analysis.get("ok"):
        return None
    result = analysis["result"]
    classifier = result["classifier"]
    explanation = result["explanation"]
    source = describe_report_source(explanation)
    styles = _pdf_styles()

    score_line = ", ".join(
        f"{class_label(item['class'])} {float(item['score']):.3f}"
        for item in classifier.get("ranking") or []
    )
    meta_rows = (
        ("Generated at", datetime.now().isoformat(timespec="seconds")),
        ("Report source", source["title"]),
        ("Predicted class", class_label(classifier.get("predicted_class"))),
        ("Class scores", score_line),
        ("Score separation", str(classifier.get("score_separation"))),
    )

    handle, path = tempfile.mkstemp(prefix="cad_report_", suffix=".pdf")
    os.close(handle)
    document = SimpleDocTemplate(
        path,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title="Ophthalmic CAD Assistant - Analysis Report",
        author="Ophthalmic CAD Assistant",
        pageCompression=0,
    )
    story: List[Any] = [
        _pdf_paragraph(
            "Ophthalmic CAD Assistant - Analysis Report", styles["title"]
        ),
        _pdf_paragraph(
            "This report is not a confirmed medical diagnosis. It is "
            "AI-generated decision support and not a medical device.",
            styles["disclaimer"],
        ),
        Spacer(1, 4 * mm),
        Table(
            [
                [
                    _pdf_paragraph(key, styles["cell"]),
                    _pdf_paragraph(value, styles["cell_value"]),
                ]
                for key, value in meta_rows
            ],
            colWidths=[44 * mm, 130 * mm],
            style=TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e7eb")),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            ),
        ),
        Spacer(1, 4 * mm),
        HRFlowable(
            width="100%", thickness=0.6, color=colors.HexColor("#d1d5db")
        ),
        Spacer(1, 3 * mm),
    ]
    for heading, body in _report_sections(explanation.get("text") or ""):
        story.append(_pdf_paragraph(heading, styles["heading"]))
        for subheading, paragraph in _section_blocks(body):
            if subheading:
                story.append(_pdf_paragraph(subheading, styles["subheading"]))
            story.append(_pdf_paragraph(paragraph, styles["body"]))
        story.append(Spacer(1, 2 * mm))
    story.extend(
        [
            Spacer(1, 2 * mm),
            HRFlowable(
                width="100%", thickness=0.6, color=colors.HexColor("#d1d5db")
            ),
            _pdf_paragraph(source["detail"], styles["footnote"]),
            _pdf_paragraph(
                "Deterministic validation checks format and fidelity; it is "
                "not proof of clinical correctness.",
                styles["footnote"],
            ),
        ]
    )

    def _footer(canvas, doc_) -> None:  # noqa: ANN001 - reportlab callback
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(
            18 * mm,
            10 * mm,
            "AI-generated decision support - not a medical device.",
        )
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc_.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return path


# ---------------------------------------------------------------------------
# Gradio callbacks
# ---------------------------------------------------------------------------
def handle_analyze(image_path: Optional[str]) -> Tuple[Any, ...]:
    try:
        analysis = analyze_image(image_path)
    except Exception:  # pragma: no cover - last-resort GUI guard
        logger.exception("Unexpected GUI analysis failure")
        analysis = _analysis_failure("unknown_error", 0.0)
    view = build_view(analysis)
    if not analysis.get("ok"):
        gr.Warning(friendly_error(analysis.get("error_code")))
    return (
        analysis,
        view["predicted"],
        view["separation"],
        view["scores"],
        view["source_badge"],
        view["report"],
        view["validation"],
        view["download"],
    )


def handle_clear() -> Tuple[Any, ...]:
    view = initial_view()
    return (
        None,  # uploaded image, so a finished image is cleared too
        None,
        view["predicted"],
        view["separation"],
        view["scores"],
        view["source_badge"],
        view["report"],
        view["validation"],
        view["download"],
    )


def handle_startup(service: Optional[InferenceService] = None) -> str:
    try:
        return startup_status(service)
    except Exception:  # pragma: no cover - last-resort GUI guard
        logger.exception("Unexpected GUI startup failure")
        return status_markdown({"ok": False, "error_code": "classifier_unavailable"})


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
def theme_for_launch() -> "gr.themes.Base":
    """Return the dashboard theme (Gradio 6 applies themes at launch time)."""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        font=list(UI_FONT_STACK),
    )


def build_app(service: Optional[InferenceService] = None) -> "gr.Blocks":
    if service is not None:
        global _SERVICE
        with _SERVICE_LOCK:
            _SERVICE = service

    with gr.Blocks(title=APP_TITLE, analytics_enabled=False) as demo:
        last_analysis = gr.State(None)

        with gr.Column(elem_classes="cad-hero"):
            gr.Markdown(f"# {APP_TITLE}")
            gr.Markdown(SUBTITLE)
            gr.Markdown(
                DISCLAIMER,
                elem_classes="cad-disclaimer readable-text",
            )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=340):
                image = gr.Image(
                    type="filepath",
                    label="Retinal fundus image",
                    sources=["upload"],
                    height=340,
                )
                with gr.Row():
                    analyze_button = gr.Button(
                        "Analyze image", variant="primary", scale=2
                    )
                    clear_button = gr.Button("Clear", scale=1)
                hint = gr.HTML(upload_hint_html())
            with gr.Column(scale=7):
                gr.Markdown("## Classification results")
                predicted = gr.Markdown(INITIAL_PREDICTED)
                separation = gr.HTML()
                scores = gr.HTML()
                gr.Markdown("## Generated report")
                source_badge = gr.HTML()
                report = gr.Markdown(INITIAL_REPORT)
                gr.Markdown("## Validation details")
                validation = gr.Markdown(elem_classes="readable-text")
                download = gr.File(
                    label=DOWNLOAD_LABEL,
                    file_count="single",
                    interactive=False,
                )

        with gr.Accordion(ABOUT_LABEL, open=False):
            gr.Markdown(ABOUT_MD, elem_classes="readable-text")
        engine_status = gr.Markdown(
            "_Model status: loading..._", elem_classes="readable-text"
        )

        view_outputs = [
            predicted,
            separation,
            scores,
            source_badge,
            report,
            validation,
            download,
        ]
        analyze_button.click(
            handle_analyze,
            inputs=[image],
            outputs=[last_analysis, *view_outputs],
            show_progress="full",
        )
        clear_button.click(
            handle_clear,
            inputs=[],
            outputs=[image, last_analysis, *view_outputs],
        )
        demo.load(handle_startup, outputs=[engine_status])

    return demo


def main() -> None:
    demo = build_app()
    demo.queue()
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("CAD_GRADIO_PORT", DEFAULT_PORT)),
        theme=theme_for_launch(),
        css=CSS,
    )


if __name__ == "__main__":
    main()
