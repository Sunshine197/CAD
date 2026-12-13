"""Numerically deterministic classifier facts and guarded report validation."""

import re
import unicodedata
from decimal import Decimal
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.clinical_guidance import (
    ASSESSMENT_TERMS,
    NEXT_STEPS_MINIMUM_WORDS,
    REFERENCE_MARKERS,
    requires_differential,
    runner_up_class,
)
from src.llm_evaluator import CLASS_ORDER, BenchmarkInputError, validate_classifier_input


_ANALYSIS_LEAK = re.compile(
    r"<\s*(?:think|analysis|unused\d+)\s*>\s*(?:thought|analysis)?|"
    r"\b(?:constraint\s+checklist|mental\s+sandbox\s+simulation|"
    r"report\s+generation\s+plan|confidence\s+score)\b|"
    r"\bthe\s+user\s+wants\s+me\s+to\b",
    re.IGNORECASE,
)
CLASS_INDEX_MAPPING = {0: "cataract", 1: "glaucoma", 2: "normal"}
CLOSE_SCORE_MARGIN_THRESHOLD = 0.10
MODERATE_SCORE_MARGIN_THRESHOLD = 0.30
NEAR_EVEN_RANGE_THRESHOLD = 0.07
_NUMBER_PATTERN = re.compile(r"(?<![\w.])(?:0|[1-9]\d*)(?:\.\d+)?(?![\w.])")
# Standard perimetry grid codes are test identifiers, not measurements, so they
# are removed before numeric fidelity is checked; otherwise "Humphrey 10-2"
# reads as the invented values 10 and 2.
_VISUAL_FIELD_GRID = re.compile(
    r"(?<![\w.])(?:10|24|30|60)-[24](?![\w.])", re.IGNORECASE
)
_SCORE_TOKEN = r"(?:0|1)(?:\.\d+)?"
_CLASS_TOKEN = r"(?:cataract|glaucoma|normal)"
_CLASS_LIST = (
    rf"\b{_CLASS_TOKEN}\b"
    rf"(?:\s*,\s*(?:and\s+)?\b{_CLASS_TOKEN}\b|\s+and\s+\b{_CLASS_TOKEN}\b)*"
)
_CLASS_SCORE_PATTERNS = (
    re.compile(
        rf"\b(?P<class>{_CLASS_TOKEN})\b\s*,?\s*(?:=\s*|:\s*|\(\s*|"
        rf"with\s+(?:a\s+)?score\s+of\s+|has\s+(?:a\s+)?score\s+(?:of\s+)?|"
        rf"score(?:\s+(?:is|of))?\s*[:=]?\s*)(?P<score>{_SCORE_TOKEN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<class>{_CLASS_TOKEN})\b\s*,?\s*(?:which\s+)?has\s+"
        rf"(?:the\s+)?(?:highest\s+)?score\s+(?:of\s+)?(?P<score>{_SCORE_TOKEN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?P<score>{_SCORE_TOKEN})\s+for\s+(?P<class>{_CLASS_TOKEN})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?P<classes>{_CLASS_LIST})\s+(?:each\s+)?(?:have|has)\s+scores?\s+"
        rf"(?:of\s+)?(?P<score>{_SCORE_TOKEN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bscores?\s+for\s+(?P<classes>{_CLASS_LIST})\s+(?:are|:)\s+"
        rf"(?P<values>{_SCORE_TOKEN}(?:\s*,\s*(?:and\s+)?{_SCORE_TOKEN})*)"
        rf"\s*,?\s+respectively\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<class>{_CLASS_TOKEN})\b\s+(?P<score>{_SCORE_TOKEN})\b",
        re.IGNORECASE,
    ),
)
_RANKING_MARKER = re.compile(
    r"\b(?:scores?\s+(?:(?:are\s+)?(?:ordered|ranked)(?:\s+as)?|rank(?:ed|ing)?\b)|"
    r"score\s+ranking\s+(?:is|:)|ranking\s+(?:is|:)|"
    r"ranked\s+(?:sequence|order)\s+(?:is|shows?)?|"
    r"followed(?:\s+in\s+order)?\s+by)\b",
    re.IGNORECASE,
)
_RANKING_LANGUAGE = re.compile(
    r"\b(?:rank(?:ed|ing|s)?|higher|above|below|lower|lead(?:s|ing)?|"
    r"ahead|first|highest|second[- ]highest|top[- ]two|top[- ]scoring)\b",
    re.IGNORECASE,
)

_HIGHEST_CLAIMS = (
    re.compile(
        rf"(?P<classes>{_CLASS_LIST})\s+(?:have|has)\s+(?:the\s+)?highest\s+scores?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<class>{_CLASS_TOKEN})\b\s+(?:has|is)\s+(?:the\s+)?"
        r"(?:highest(?:\s+scoring)?|top)\s+(?:score|class)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:the\s+)?highest\s+score\s+(?:is|belongs\s+to)\s+"
        rf"(?P<class>{_CLASS_TOKEN})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<class>{_CLASS_TOKEN})\b\s+(?:ranks?|ranked)\s+"
        r"(?:first|highest)\b",
        re.IGNORECASE,
    ),
    # The phrasing this project's own reports use ("the classifier assigns the
    # highest score to X") must be checked too, otherwise a wrong winner passes.
    re.compile(
        rf"\b(?:assigns?|assigned|gives?|gave|reports?|returns?|places?|puts?)\s+"
        rf"(?:the\s+)?highest\s+(?:score|score\s+value|ranking)\s+to\s+"
        rf"(?P<class>{_CLASS_TOKEN})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<class>{_CLASS_TOKEN})\b\s+(?:receives?|received|gets?|obtains?|"
        rf"is\s+assigned|was\s+assigned)\s+(?:the\s+)?highest\s+score\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:the\s+)?highest[- ]scoring\s+class\s+(?:is|was|remains?)\s+"
        rf"(?P<class>{_CLASS_TOKEN})\b",
        re.IGNORECASE,
    ),
)
_LOWEST_CLAIMS = (
    re.compile(
        rf"(?P<classes>{_CLASS_LIST})\s+(?:have|has)\s+(?:the\s+)?lowest\s+scores?\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<class>{_CLASS_TOKEN})\b\s+(?:has|is)\s+(?:the\s+)?"
        r"(?:lowest(?:\s+scoring)?|bottom)\s+(?:score|class)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:the\s+)?lowest\s+score\s+(?:is|belongs\s+to)\s+"
        rf"(?P<class>{_CLASS_TOKEN})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<class>{_CLASS_TOKEN})\b\s+(?:ranks?|ranked)\s+"
        r"(?:last|lowest)\b",
        re.IGNORECASE,
    ),
)
_CLASS_COMPARISONS = (
    re.compile(
        rf"\b(?P<higher>{_CLASS_TOKEN})\b[^.!?]{{0,35}}\b"
        rf"(?:ranks?\s+above|has\s+(?:a\s+)?higher\s+score\s+than|"
        rf"(?:is\s+)?(?:higher|greater)\s+than|above|"
        rf"exceeds(?:\s+than)?|outscor(?:es|ed)|surpasses?)\s+"
        rf"(?P<lower>{_CLASS_TOKEN})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?P<lower>{_CLASS_TOKEN})\b[^.!?]{{0,35}}\b"
        rf"(?:ranks?\s+below|has\s+(?:a\s+)?lower\s+score\s+than|"
        rf"(?:is\s+)?(?:lower|less)\s+than|below)\s+"
        rf"(?P<higher>{_CLASS_TOKEN})\b",
        re.IGNORECASE,
    ),
)
_UNCALIBRATED_SOFTMAX = re.compile(
    r"\buncalibrated\s+(?:(?:softmax|classifier|model|numerical)\s+)?"
    r"(?:outputs?|scores?)\b"
    r"|\bsoftmax\s+(?:outputs?|scores?)\s+(?:are\s+)?uncalibrated\b"
    r"|\b(?:softmax\s+)?scores?\s+(?:are\s+)?uncalibrated\b"
)
# Plain-language equivalent of the calibration limitation: the scores are the
# classifier's own output rather than a verified probability. Several phrasings
# are accepted so the report generator is not forced into one fixed sentence.
_SCORE_OUTPUT_LIMIT = re.compile(
    r"\bscores?\s+(?:represent|reflect|are)\s+(?:only\s+)?(?:the\s+)?"
    r"(?:model|classifier|system|cad)(?:'s|’s)?\s+(?:raw\s+|structured\s+)?outputs?\b"
    r"|\b(?:based\s+on|derived\s+from|comes?\s+from)\s+(?:only\s+)?(?:the\s+)?"
    r"(?:cad\s+(?:system|classifier|model)|classifier|model|system)(?:'s|’s)?\s+"
    r"(?:(?:raw|structured|classifier|classification)\s+)*"
    r"(?:outputs?|results?|scores?)\b"
    r"|\bscores?\s+(?:are|come)\s+(?:derived\s+)?from\s+(?:the\s+)?"
    r"(?:model|classifier|system|cad)(?:'s|’s)?\s+(?:raw\s+|structured\s+)?"
    r"(?:outputs?|scores?)\b"
)
_CALIBRATION_LIMIT = re.compile(
    r"\bnot\s+(?:to\s+be\s+)?(?:interpreted\s+as\s+)?calibrated\s+probabilit(?:y|ies)\b"
    r"|\bmust\s+not\s+be\s+interpreted\s+as\s+calibrated\s+probabilit(?:y|ies)\b"
    r"|\b(?:not|aren't|are\s+not)\s+(?:a\s+)?(?:(?:calibrated|confirmed)\s+)?"
    r"(?:probabilit(?:y|ies)|probability\s+estimate(?:s)?)\b"
    r"|\bshould\s+not\s+be\s+(?:read|interpreted|regarded|treated)\s+as\s+"
    r"(?:a\s+)?(?:(?:calibrated|confirmed)\s+)?probabilit(?:y|ies)\b"
    r"|\brather\s+than\s+(?:(?:true|clinical|calibrated|confirmed|diagnostic|definitive)\s+)*"
    r"(?:probabilit(?:y|ies)|probability\s+estimate(?:s)?|likelihoods?)\b"
    r"|\binstead\s+of\s+(?:(?:true|clinical|calibrated|confirmed|diagnostic|definitive)\s+)*"
    r"(?:probabilit(?:y|ies)|probability\s+estimate(?:s)?|likelihoods?)\b"
    r"|\bnot\s+(?:true\s+)?clinical\s+probabilit(?:y|ies)\b"
    r"|\b(?:cannot|can't)\s+be\s+(?:interpreted|regarded|treated|read)\s+as\s+"
    r"(?:(?:true|clinical|calibrated|confirmed|diagnostic)\s+)*"
    r"(?:probabilit(?:y|ies)|probability\s+estimate(?:s)?)\b"
    r"|\b(?:do\s+not|don't|does\s+not|doesn't|cannot|can't)\s+"
    r"(?:represent|reflect|constitute)\s+"
    r"(?:(?:true|clinical|calibrated|confirmed|diagnostic)\s+)*"
    r"(?:probabilit(?:y|ies)|probability\s+estimate(?:s)?)\b"
)
_IMAGE_LIMIT = re.compile(
    r"\bno\s+(?:(?:retinal|fundus|eye|original|ophthalmic|clinical|input)\s+)*"
    r"image\s+(?:was\s+|were\s+|is\s+)?"
    r"(?:inspected|supplied|provided|examined|reviewed|available|given|seen|acquired)\b"
    r"|\bno\s+image[- ]based\s+findings?\b"
    r"|\bno\s+image\s+findings?\b"
    r"|\b(?:i|we|the\s+model)\s+(?:did\s+not|has\s+not|have\s+not)\s+inspect(?:ed)?\s+"
    r"(?:the\s+)?(?:original\s+)?(?:eye\s+)?image\b"
    r"|\b(?:the\s+)?(?:model|system)\s+(?:was\s+)?not\s+given\s+(?:the\s+)?image\b"
    r"|\bno\s+(?:image[- ]based|anatomical|visual|retinal|fundus)\s+"
    r"(?:assessment|observations?|findings?|data)\b"
    r"|\bno\s+(?:direct\s+)?(?:(?:visual|fundus|retinal)\s+)?"
    r"(?:inspection|examination|review)\b"
    r"|\b(?:direct\s+)?(?:(?:visual|fundus|retinal)\s+)?"
    r"(?:inspection|examination|review)\b.{0,140}\b"
    r"(?:was|were|is|are)?\s*not\s+(?:performed|conducted|done|carried\s+out)\b"
    # Plain-language variant: the report generator itself never looks at the
    # image, only at the classifier's structured output.
    r"|\b(?:medgemma|the\s+(?:language\s+)?model|the\s+report\s+generator)\s+"
    r"(?:does\s+not|did\s+not|has\s+not|never)\s+(?:independently\s+)?"
    r"(?:inspect|examine|analy[sz]e|review|view|see)\s+(?:the\s+)?"
    r"(?:retinal\s+|fundus\s+|original\s+|eye\s+)?image\b"
)
_DIAGNOSIS_LIMIT = re.compile(
    r"\bno\b.{0,50}\b(?:medical\s+)?diagnos(?:is|e)\b"
    r"|\bnot\s+a\s+(?:confirmed\s+)?(?:(?:medical|clinical)\s+)?diagnos(?:is|e)\b"
    r"|\bnot\s+(?:a\s+)?(?:confirmed\s+)?clinical\s+diagnos(?:is|e)\b"
    r"|\b(?:cannot|can't|does\s+not|doesn't)\s+(?:establish|confirm|constitute|make)\b"
    r".{0,45}\bdiagnos(?:is|e)\b"
    r"|\bdoes\s+not\s+constitute\s+(?:an?\s+)?"
    r"(?:confirmed\s+)?(?:clinical\s+)?diagnos(?:is|e)\b"
    r"|\bdoes\s+not\s+represent\s+(?:a\s+)?(?:confirmed\s+)?"
    r"(?:clinical\s+)?diagnos(?:is|e)\b"
    r"|\brather\s+than\s+(?:an?\s+)?(?:(?:confirmed|established)\s+)?"
    r"(?:clinical\s+)?diagnos(?:is|e)\b"
    r"|\b(?:should\s+not|must\s+not|cannot|can't)\s+be\s+"
    r"(?:used|treated|interpreted|regarded)\s+as\s+(?:a\s+)?(?:confirmed\s+)?"
    r"(?:(?:medical|clinical)\s+)?diagnos(?:is|e)\b"
)
_CLOSE_LANGUAGE = re.compile(
    r"\bclose\b|\bnarrow(?:ly)?\b|\bsmall\s+margin\b|\bsimilar\b|"
    r"\bcomparable\b|\bnearly\s+tied\b|\balmost\s+tied\b|\bmodest\s+gap\b|"
    r"\bsmall\s+gap\b|\bslight\s+difference\b|\bclosely\s+spaced\b|"
    r"\bnearly\s+identical\b|\bvirtually\s+identical\b|\bclustered\s+scores?\b|"
    r"\bclosely\s+clustered\b|\bmarginal(?:ly)?\s+(?:lead|higher|score)\b|"
    r"\bminimal\s+(?:score\s+)?separation\b|\bnegligible\s+(?:gap|margin)\b|"
    r"\btightly\s+clustered\b|\bclosely\s+followed\b|"
    r"\bnarrow\s+(?:numerical\s+)?lead\b|"
    r"\bslight\s+(?:numerical\s+)?lead\b|\babsence\s+of\s+meaningful\s+"
    r"(?:score\s+)?separation\b|\bno\s+meaningful\s+(?:score\s+)?separation\b|"
    r"\bpoor\s+discriminative\s+separation\b|"
    r"\bminimal\s+discriminative\s+separation\b"
)
_UNCERTAINTY_LANGUAGE = re.compile(
    r"\buncertain(?:ty)?\b|\bambiguous?\b|\bindeterminate\b|"
    r"\binconclusive\b|\bunclear\b|\bdoes\s+not\s+support\s+"
    r"(?:distinguishing|a\s+clear\s+distinction)\b"
)
_NEAR_EVEN_LANGUAGE = re.compile(
    r"\bnear[- ]even\b|\bevenly\s+distributed\b|\b(?:nearly|virtually|near)\s+"
    r"uniform\b|\bflat\s+(?:score\s+)?distribution\b"
)
_CLEAR_SEPARATION_LANGUAGE = re.compile(
    r"\bclearly\s+separated\b|\bwell[- ]separated\b|\bsubstantial(?:ly)?\s+"
    r"(?:higher|apart|difference|margin|gap)\b|\bmarkedly\s+higher\b|"
    r"\bsignificantly\s+(?:higher|separated|apart|greater)\b|"
    r"\bdistinctly\s+higher\b|\bwide\s+margin\b|\bconsiderably\s+higher\b"
    r"|\blarge\s+(?:gap|margin|difference)\b|\bmuch\s+higher\b|"
    r"\bclear\s+(?:score\s+)?(?:separation|margin|gap)\b|"
    r"\b(?:pronounced|marked|strong|substantial)\s+"
    r"(?:score\s+)?separation\b|\bpronounced\s+class\s+separation\b|"
    r"\bclear\s+margin\b|\bsubstantial\s+separation\b"
)
_MODERATE_SEPARATION_LANGUAGE = re.compile(
    r"\bmoderate\s+(?:score\s+)?(?:margin|competition|separation|gap)\b|"
    r"\bsecondary\s+competition\b|\bcompeting\s+scores?\b|"
    r"\bincomplete\s+separation\b|\bpartial\s+overlap\b|"
    r"\bmoderately\s+(?:favors?|higher|leads?)\b|"
    # "moderately separated" is the paraphrase the prompt itself endorses, so it
    # must satisfy the moderate-separation requirement as well.
    r"\bmoderately\s+separated\b"
)
# The same claim restricted to the *leading* scores.  A per-gap description of a
# lower pair ("a moderate gap between the second and third classes") can be
# factually correct while the leading pair is close, so only a claim about the
# leading classes contradicts the authoritative label.
_LEADING_MODERATE_LANGUAGE = re.compile(
    r"\b(?:leading|top[- ]two|top\s+two|highest[- ]scoring)\b.{0,55}\bmoderate\b"
    r"|\bmoderate\s+(?:score\s+)?(?:separation|margin|gap|competition)\b"
    r".{0,40}\b(?:leading|top[- ]two|top\s+two)\s+(?:scores?|classes?)\b"
    r"|\bmoderately\s+separated\b",
    re.IGNORECASE,
)
_LEADING_CLEAR_LANGUAGE = re.compile(
    r"\b(?:leading|top[- ]two|top\s+two|highest[- ]scoring)\b"
    r".{0,55}\b(?:clearly|well|substantially|widely|markedly|significantly)\b"
    r".{0,30}\b(?:separated|apart|higher|greater)\b"
    r"|\b(?:leading|top[- ]two|top\s+two)\s+(?:scores?|classes)\b"
    r".{0,45}\b(?:clear|wide|substantial|pronounced)\s+"
    r"(?:separation|margin|gap)\b",
    re.IGNORECASE,
)
_LEADING_CLOSE_LANGUAGE = re.compile(
    r"\b(?:leading|top[- ]two|top\s+two|highest[- ]scoring)\b"
    r".{0,55}\b(?:close|narrow|similar|comparable|nearly\s+tied|"
    r"almost\s+tied|small\s+margin|small\s+gap)\b"
    r"|\b(?:close|narrow|similar|comparable)\b.{0,55}"
    r"\b(?:leading|top[- ]two|top\s+two)\s+(?:scores?|classes)\b",
    re.IGNORECASE,
)
_CONFLICT_LANGUAGE = re.compile(
    r"\bconflict(?:s|ed)?\b|\bmismatch(?:es)?\b|\binconsistent\b"
)
_ACTIVE_UNCERTAINTY_FLAG = re.compile(
    r"\b(?:active|present|raised|flagged)\b.{0,30}\buncertainty\s+flag\b|"
    r"\buncertainty\s+flag\b.{0,20}\b(?:active|present|raised|flagged)\b"
)
_NEGATION_AT_END = re.compile(
    r"\b(?:not|no|never|cannot|can't|do\s+not|don't|does\s+not|doesn't|isn't|aren't|without|"
    r"exclude|excluding|rather\s+than)\b"
    r"(?:\s+[\w'-]+){0,5}\s*$"
)
# An examination-purpose cue sitting immediately before a finding names what the
# examination looks for.  Up to three modifiers may sit between the cue and the
# finding, so both "for optic nerve cupping" and "for macular edema" qualify.
_EXAMINATION_TARGET_MARKER = re.compile(
    r"\b(?:for|to\s+(?:assess|evaluate|look|check|screen|detect|identify|"
    r"investigate|confirm|exclude|test))\b"
    r"(?:\s+for)?"
    r"(?:\s+(?:the|any|possible|potential|evidence\s+of|signs?\s+of|"
    r"suspicion\s+of))?"
    r"(?:\s+[\w'-]+){0,3}\s*$"
)
# Vocabulary that marks the surrounding clause as being about an examination or
# an assessment rather than about an observed finding.
_EXAMINATION_CONTEXT = re.compile(
    r"\b(?:examinations?|testing|tests?|assess\w*|evaluat\w*|investigat\w*|"
    r"screen\w*|check\w*|look\s+for|imaging|ophthalmoscop\w*|funduscop\w*|"
    r"biomicroscop\w*|gonioscop\w*|tonometr\w*|perimetr\w*|"
    r"optical\s+coherence\s+tomography|oct|visual\s+field)\b",
    re.IGNORECASE,
)
_UNSUPPORTED_CLAIMS = {
    "image_inspection_claim": re.compile(
        r"\b(?:i|we|the\s+model)\s+(?:inspected|examined|reviewed|viewed|analyzed|analysed)\b"
        r".{0,30}\bimage\b"
    ),
    "invented_clinical_finding": re.compile(
        r"\b(?:retinal?\s+(?:damage|findings?|lesions?|changes?|abnormalit\w*)|"
        r"optic[- ](?:nerve|disc)\s+(?:cupping|atrophy|damage|edema|oedema|"
        r"hemorrhag\w*|abnormalit\w*)|fundus\s+(?:shows?|reveals?|demonstrates?)|"
        r"hemorrhag\w*|exudat\w*|oedema|edema|"
        r"detachment|microaneurysm|cup[- ]to[- ]disc|"
        r"(?:image|photograph|photo)\s+(?:shows?|reveals?|demonstrates?|depicts?)|"
        r"(?:normal|healthy)\s+(?:eye|retina|vision)|"
        r"(?:eye|retina|vision)\s+(?:is|looks)\s+(?:normal|healthy)|"
        # An anatomy-level verdict ("the fundus is unremarkable") is just as
        # invented as an explicit lesion, because no image is ever inspected.
        r"(?:fundus|macula\w*|optic\s+disc|optic\s+nerve)\s+"
        r"(?:is|are|appears?|looks?|was|were)\s+(?:[\w'-]+\s+){0,2}"
        r"(?:normal|unremarkable|intact|healthy)|"
        r"retinopathy|macular\s+degeneration)\b"
    ),
    "severity_claim": re.compile(
        r"\b(?:mild|moderate|severe|advanced)\s+"
        r"(?:cataract|glaucoma|retinopathy|opacity|damage|disease|edema|oedema)\b"
        r"|\bstage\s+[1-4]\s+(?:cataract|glaucoma|retinopathy|disease)\b"
    ),
    # Recommending a clinical intervention is unsafe anywhere in the report.
    # Guidance to have the result reviewed is handled by
    # _ADVICE_OUTSIDE_NEXT_STEPS so that it is only allowed in Next Steps.
    "treatment_advice": re.compile(
        r"\b(?:treatments?|medications?|surgery|surgical|prescrib\w*|dosage?|"
        r"eye\s?drops?|ointment|injections?|laser\s+(?:treatment|therapy)|"
        # "should take precedence" states whose judgement wins, not what to
        # administer, so it is not a treatment order.
        r"should\s+(?:take(?!\s+(?:precedence|priority|over\b|the\s+lead))|"
        r"use|start|stop)|start\s+(?:taking|using)|"
        r"begin\s+(?:taking|using))\b"
    ),
    "patient_specific_claim": re.compile(r"\bpatient\b"),
    "diagnosis_claim": re.compile(
        r"\b(?:diagnosed\s+with|confirms?\s+(?:the\s+)?(?:presence\s+of\s+)?|"
        r"has\s+(?:a\s+)?)(?:cataract|glaucoma)\b"
    ),
    "disease_absence_claim": re.compile(
        r"\bno\s+(?:[\w'-]+\s+){0,2}(?:disease|pathology|abnormalit\w*|"
        r"condition|signs?\s+of\s+\w+)\b"
        r".{0,40}\b(?:present|seen|visible|observed|evident|detected|found)\b"
    ),
    "medical_fact_or_etiology_claim": re.compile(
        r"\b(?:cataract|glaucoma|retinopathy)\s+(?:is|are)\s+a\s+"
        r"(?:disease|condition|disorder|form\s+of)\b|"
        r"\bdisease\s+of\s+the\b|"
        r"\b(?:cataract|glaucoma)\b[^.!?\n]{0,40}\b(?:caused\s+by|"
        r"results?\s+from)\b"
    ),
    "classifier_correctness_claim": re.compile(
        r"\bmisclassif\w*|\bclassifier\s+(?:is|was)\s+"
        r"(?:wrong|incorrect|mistaken)\b|\b(?:wrong|incorrect)\s+"
        r"(?:prediction|classification)\b"
    ),
    "clinical_plausibility_claim": re.compile(
        r"\bclinically\s+(?:implausible|improbable|unlikely|inconsistent)\b|"
        r"\b(?:implausible|inconsistent)\s+for\s+this\s+"
        r"(?:eye|image|patient)\b"
    ),
}
# Asking the reader to have a result reviewed is exactly what the Next Steps
# section exists for, so these verbs are rejected only outside that section.
_ADVICE_OUTSIDE_NEXT_STEPS = re.compile(
    r"\b(?:recommend\w*|consult\w*|advise\w*|referr\w*|refer\b|"
    r"follow[- ]?up|seek\s+(?:care|advice|help|evaluation|treatment))\b"
)
_PROHIBITED_SCORE_DESCRIPTIONS = {
    "confidence": re.compile(r"\bconfidence\b|\bconfident\b"),
    "likelihood": re.compile(r"\blikelihood\b|\blikely\b|\bunlikely\b"),
    "probability": re.compile(r"\bprobabilit(?:y|ies)\b"),
    "calibrated_probabilities": re.compile(
        r"\bcalibrated\s+probabilit(?:y|ies)\b"
    ),
}


def _format_score(value: float) -> str:
    formatted = format(Decimal(str(value)).normalize(), "f")
    return formatted.rstrip("0").rstrip(".") if "." in formatted else formatted


def build_factual_summary(classifier_input: Mapping[str, Any]) -> Dict[str, Any]:
    """Calculate all numerical and consistency facts without involving the LLM."""
    prediction = validate_classifier_input(classifier_input)
    supplied_uncertainty_flag = classifier_input.get("uncertainty_flag")
    if supplied_uncertainty_flag is not None and not isinstance(
        supplied_uncertainty_flag, bool
    ):
        raise BenchmarkInputError("The supplied uncertainty flag must be Boolean.")
    scores = prediction["scores"]
    ranked_classes = sorted(CLASS_ORDER, key=lambda name: (-scores[name], CLASS_ORDER.index(name)))
    highest_score = scores[ranked_classes[0]]
    highest_classes = [
        name for name in ranked_classes if scores[name] == highest_score
    ]

    score_groups: List[List[str]] = []
    for class_name in ranked_classes:
        if score_groups and scores[score_groups[-1][0]] == scores[class_name]:
            score_groups[-1].append(class_name)
        else:
            score_groups.append([class_name])
    ranked_score_sequence = " > ".join(
        " = ".join(f"{name}={_format_score(scores[name])}" for name in group)
        for group in score_groups
    )
    top_two_gap = float(
        Decimal(str(scores[ranked_classes[0]]))
        - Decimal(str(scores[ranked_classes[1]]))
    )
    score_gaps = [
        {
            "higher_class": higher,
            "lower_class": lower,
            "gap": float(
                Decimal(str(scores[higher])) - Decimal(str(scores[lower]))
            ),
        }
        for higher, lower in zip(ranked_classes, ranked_classes[1:])
    ]
    score_range = float(
        Decimal(str(max(scores.values()))) - Decimal(str(min(scores.values())))
    )
    close_scores = top_two_gap <= CLOSE_SCORE_MARGIN_THRESHOLD
    near_even_distribution = score_range <= NEAR_EVEN_RANGE_THRESHOLD
    label_score_conflict = prediction["predicted_class"] not in highest_classes

    return {
        "class_index_mapping": {str(index): name for index, name in CLASS_INDEX_MAPPING.items()},
        "predicted_class": prediction["predicted_class"],
        "scores": [
            {"class": name, "score": scores[name]}
            for name in CLASS_ORDER
        ],
        "ranking": [
            {"class": name, "score": scores[name]}
            for name in ranked_classes
        ],
        "ranked_score_sequence": ranked_score_sequence,
        "highest_scoring_classes": highest_classes,
        "highest_score": highest_score,
        "top_two_score_gap": top_two_gap,
        "lowest_scoring_classes": [
            name
            for name in ranked_classes
            if scores[name] == scores[ranked_classes[-1]]
        ],
        "lowest_score": scores[ranked_classes[-1]],
        "score_gaps": score_gaps,
        "score_range": score_range,
        "close_scores": close_scores,
        "score_separation": (
            "close"
            if close_scores
            else "moderate"
            if top_two_gap < MODERATE_SCORE_MARGIN_THRESHOLD
            else "clear"
        ),
        "near_even_distribution": near_even_distribution,
        "supplied_uncertainty_flag": supplied_uncertainty_flag,
        "label_score_conflict": label_score_conflict,
        "score_context_statements": [
            statement
            for condition, statement in (
                (close_scores, "The top scores are close."),
                (near_even_distribution, "The score distribution is near-even."),
                (
                    supplied_uncertainty_flag is True,
                    "The supplied classifier uncertainty flag is active.",
                ),
                (
                    label_score_conflict,
                    "The predicted label conflicts with the highest-scoring class.",
                ),
            )
            if condition
        ],
        "label_score_statement": (
            "The predicted label conflicts with the highest-scoring class."
            if label_score_conflict
            else "The predicted label matches a highest-scoring class."
        ),
        "limitations": [
            "The report is based on the classifier's structured output, and the "
            "scores are not confirmed probabilities.",
            "The report generator does not independently examine the retinal "
            "image or verify the classification.",
            "The result is not a confirmed medical diagnosis and should be "
            "reviewed by a qualified eye-care professional.",
        ],
    }


_REPORT_SECTIONS = (
    "CAD Result",
    "Score Interpretation",
    "Limitations",
    "Next Steps",
)
_REPORT_HEADING = re.compile(
    r"(?im)^[^\S\n]*(?:#{1,3}[^\S\n]*)?\*{0,2}[^\S\n]*(?:\d+[.)][^\S\n]*)?\*{0,2}"
    r"(CAD Result|Score Interpretation|Limitations|Next Steps)"
    r"\*{0,2}[^\S\n]*:?[^\S\n]*\*{0,2}[^\S\n]*(.*)$"
)
# Gap phrases are matched within one sentence only: a number written in a later
# sentence must never be attributed to an earlier gap, margin, or comparison.
_WITHIN_SENTENCE = r"[^.!?\n]"
_GAP_VALUE = re.compile(
    rf"\b(?:score\s+)?gap(?:\s+between\b{_WITHIN_SENTENCE}{{0,180}}?)?"
    rf"(?:\s+(?:of|is))?\s*[:=]?\s*"
    rf"(?<![\d.])({_SCORE_TOKEN})(?!\d|\.\d)",
    re.IGNORECASE,
)
_GAP_BETWEEN_CLASSES = re.compile(
    rf"\b(?:score\s+)?(?:gap|difference|margin)\s+between\b"
    rf"{_WITHIN_SENTENCE}{{0,100}}?(?P<left>{_CLASS_TOKEN})\b"
    rf"{_WITHIN_SENTENCE}{{0,100}}?\b(?:and|versus|vs\.?)\b"
    rf"{_WITHIN_SENTENCE}{{0,100}}?(?P<right>{_CLASS_TOKEN})\b"
    rf"{_WITHIN_SENTENCE}{{0,50}}?\b(?:of|is)\s+"
    rf"(?P<gap>(?<![\d.]){_SCORE_TOKEN})(?!\d|\.\d)",
    re.IGNORECASE,
)
_MARGIN_VALUE = re.compile(
    rf"\b(?:margin|separation)(?:\s+between\b{_WITHIN_SENTENCE}{{0,120}})?"
    rf"(?:\s+(?:of|is))?\s*[:=]?\s*"
    rf"(?<![\d.])({_SCORE_TOKEN})(?!\d|\.\d)",
    re.IGNORECASE,
)
_COMPARISON_GAP_VALUE = re.compile(
    rf"\b(?:leads?|exceeds?|trails?|trailing|surpasses?|separated)\b"
    rf"{_WITHIN_SENTENCE}{{0,70}}\bby\s+(?<![\d.])({_SCORE_TOKEN})(?!\d|\.\d)",
    re.IGNORECASE,
)


def validate_report_response(
    text: str, factual_summary: Mapping[str, Any]
) -> Dict[str, Any]:
    """Validate report structure and factual claims without prescribing wording."""
    if not isinstance(text, str):
        raise TypeError("Report response validation requires a string.")

    normalized = unicodedata.normalize("NFKC", text).casefold()
    headings = list(_REPORT_HEADING.finditer(text))
    section_names = [match.group(1) for match in headings]
    flags: List[str] = []
    if tuple(section_names) != _REPORT_SECTIONS:
        flags.append("report_sections_missing_or_out_of_order")
    for index, match in enumerate(headings):
        section_text = match.group(2)
        if index + 1 < len(headings):
            section_text += text[match.end() : headings[index + 1].start()]
        else:
            section_text += text[match.end() :]
        if not section_text.strip():
            flags.append(f"empty_report_section:{match.group(1).casefold().replace(' ', '_')}")

    next_steps_span = _section_span(text, headings, "Next Steps")
    if next_steps_span is not None:
        next_steps_text = text[next_steps_span[0] : next_steps_span[1]]
        # A clinician-facing Next Steps section carries four clinical
        # sub-sections, so a one-line placeholder must not count as complete.
        if (
            len(re.findall(r"[A-Za-z][A-Za-z'-]+", next_steps_text))
            < NEXT_STEPS_MINIMUM_WORDS
        ):
            flags.append("next_steps_section_too_short")
        assessment = ASSESSMENT_TERMS.get(
            str(factual_summary["predicted_class"]), ASSESSMENT_TERMS["normal"]
        )
        if not assessment.search(next_steps_text, re.IGNORECASE):
            flags.append("next_steps_assessment_missing")
        if requires_differential(factual_summary):
            competing = runner_up_class(factual_summary)
            if competing and not re.search(
                rf"\b{re.escape(competing)}\b", next_steps_text, re.IGNORECASE
            ):
                flags.append("next_steps_differential_missing")
        if not REFERENCE_MARKERS.search(next_steps_text):
            flags.append("next_steps_reference_missing")

    score_section = next(
        (
            match.group(2)
            + text[match.end() : headings[index + 1].start()]
            if index + 1 < len(headings)
            else match.group(2) + text[match.end() :]
            for index, match in enumerate(headings)
            if match.group(1) == "Score Interpretation"
        ),
        "",
    )
    normalized_score_section = unicodedata.normalize(
        "NFKC", score_section
    ).casefold()
    if not _RANKING_LANGUAGE.search(score_section):
        flags.append("score_ranking_missing")
    mentioned_classes = {
        name.casefold()
        for name in re.findall(_CLASS_TOKEN, score_section, flags=re.IGNORECASE)
    }
    if mentioned_classes != set(CLASS_ORDER):
        flags.append("score_class_comparison_incomplete")

    expected_scores = {
        item["class"]: Decimal(str(item["score"]))
        for item in factual_summary["scores"]
    }
    observed_scores: Dict[str, set] = {}
    for _, class_name, value in _extract_class_score_pairs(normalized):
        observed_scores.setdefault(class_name, set()).add(value)
    if any(
        values != {expected_scores[class_name]}
        for class_name, values in observed_scores.items()
    ):
        flags.append("class_score_mapping_mismatch")

    ranking_error = False
    for segment in re.split(r"(?<=[.!?])\s+", score_section.casefold()):
        for marker in _RANKING_MARKER.finditer(segment):
            ranked_names = []
            for name in re.findall(
                _CLASS_TOKEN, segment[marker.end() :], flags=re.IGNORECASE
            ):
                if name not in ranked_names:
                    ranked_names.append(name)
            if len(ranked_names) > 1 and any(
                expected_scores[earlier] < expected_scores[later]
                for earlier, later in zip(ranked_names, ranked_names[1:])
            ):
                ranking_error = True
    if ranking_error:
        flags.append("incorrect_score_ranking")

    for pattern in _HIGHEST_CLAIMS:
        for match in pattern.finditer(normalized):
            if _is_negated(normalized, match.start()):
                continue
            claimed_classes = (
                re.findall(_CLASS_TOKEN, match.group("classes"), flags=re.IGNORECASE)
                if "classes" in match.groupdict() and match.group("classes")
                else [match.group("class")]
            )
            if not set(name.casefold() for name in claimed_classes).issubset(
                set(factual_summary["highest_scoring_classes"])
            ):
                flags.append("incorrect_highest_score_claim")
                break
    for pattern in _LOWEST_CLAIMS:
        for match in pattern.finditer(normalized):
            if _is_negated(normalized, match.start()):
                continue
            claimed_classes = (
                re.findall(_CLASS_TOKEN, match.group("classes"), flags=re.IGNORECASE)
                if "classes" in match.groupdict() and match.group("classes")
                else [match.group("class")]
            )
            if not set(name.casefold() for name in claimed_classes).issubset(
                set(factual_summary["lowest_scoring_classes"])
            ):
                flags.append("incorrect_lowest_score_claim")
                break

    for pattern in _CLASS_COMPARISONS:
        for match in pattern.finditer(normalized):
            if _is_negated(normalized, match.start()):
                continue
            if expected_scores[match.group("higher")] <= expected_scores[match.group("lower")]:
                flags.append("incorrect_score_comparison")
                break

    available_gaps = {
        Decimal(str(item["gap"])) for item in factual_summary["score_gaps"]
    }
    available_gaps.add(Decimal(str(factual_summary["top_two_score_gap"])))
    available_gaps.add(Decimal(str(factual_summary["score_range"])))
    for pattern in (_GAP_VALUE, _MARGIN_VALUE, _COMPARISON_GAP_VALUE):
        for match in pattern.finditer(normalized):
            claim = Decimal(match.group(1))
            if not any(
                abs(claim - expected) <= Decimal("0.000001")
                for expected in available_gaps
            ):
                flags.append("incorrect_score_gap")
                break
    for match in _GAP_BETWEEN_CLASSES.finditer(normalized):
        expected_gap = abs(
            expected_scores[match.group("left")]
            - expected_scores[match.group("right")]
        )
        if abs(Decimal(match.group("gap")) - expected_gap) > Decimal("0.000001"):
            flags.append("incorrect_score_gap")
            break
    expected_numbers = set(expected_scores.values()) | available_gaps
    report_body = _REPORT_HEADING.sub(lambda match: match.group(2), text)
    # Grid codes are test identifiers rather than measurements, so they are
    # masked before every number in the body is compared with the scores.
    numeric_body = _VISUAL_FIELD_GRID.sub(
        " ", unicodedata.normalize("NFKC", report_body)
    )
    actual_numbers = {
        Decimal(match.group(0))
        for match in _NUMBER_PATTERN.finditer(numeric_body)
    }
    if not actual_numbers.issubset(expected_numbers):
        flags.append("unexpected_numeric_value")

    # The report must read as prose, not as a template that restates itself.
    # Only full sentences are compared, so short repetitive labels are ignored.
    sentence_counts: Dict[str, int] = {}
    for sentence in re.split(r"(?<=[.!?])\s+", report_body):
        key = " ".join(
            re.sub(
                r"[^a-z0-9]+",
                " ",
                unicodedata.normalize("NFKC", sentence).casefold(),
            ).split()
        )
        if len(key.split()) < 6:
            continue
        sentence_counts[key] = sentence_counts.get(key, 0) + 1
    if any(count > 1 for count in sentence_counts.values()):
        flags.append("repetitive_wording")

    cad_result = next(
        (
            match.group(2)
            + text[match.end() : headings[index + 1].start()]
            if index + 1 < len(headings)
            else match.group(2) + text[match.end() :]
            for index, match in enumerate(headings)
            if match.group(1) == "CAD Result"
        ),
        "",
    ).casefold()
    if str(factual_summary["predicted_class"]).casefold() not in cad_result:
        flags.append("predicted_class_missing_or_changed")

    if (
        not _UNCALIBRATED_SOFTMAX.search(normalized)
        and not _SCORE_OUTPUT_LIMIT.search(normalized)
    ) or not _CALIBRATION_LIMIT.search(normalized):
        flags.append("calibration_limitation_missing")
    if not _IMAGE_LIMIT.search(normalized):
        flags.append("image_inspection_limitation_missing")
    if not _DIAGNOSIS_LIMIT.search(normalized):
        flags.append("diagnostic_limitation_missing")

    separation = factual_summary.get("score_separation")
    if separation not in {"close", "moderate", "clear"}:
        separation = (
            "close"
            if factual_summary["close_scores"]
            else "moderate"
            if factual_summary["top_two_score_gap"]
            < MODERATE_SCORE_MARGIN_THRESHOLD
            else "clear"
        )
    claims_close = _positive_match(normalized_score_section, _CLOSE_LANGUAGE)
    claims_moderate = _positive_match(
        normalized_score_section, _MODERATE_SEPARATION_LANGUAGE
    )
    claims_clear = _positive_match(
        normalized_score_section, _CLEAR_SEPARATION_LANGUAGE
    )
    top_two_gap = Decimal(str(factual_summary["top_two_score_gap"]))
    leading_gaps = {
        top_two_gap,
        Decimal(str(factual_summary["score_range"])),
    }
    mentions_leading_gap = any(
        any(
            abs(Decimal(match.group(1)) - expected) <= Decimal("0.000001")
            for expected in leading_gaps
        )
        for pattern in (_GAP_VALUE, _MARGIN_VALUE)
        for match in pattern.finditer(normalized_score_section)
    )
    mentions_leading_gap = mentions_leading_gap or any(
        any(
            abs(Decimal(match.group(1)) - expected) <= Decimal("0.000001")
            for expected in leading_gaps
        )
        for match in _COMPARISON_GAP_VALUE.finditer(normalized_score_section)
    )
    if separation == "close":
        if not claims_close and not mentions_leading_gap:
            flags.append("close_score_context_missing")
        # Closeness alone is not enough: a report on nearly tied scores must also
        # tell the reader that the result cannot be relied on as a firm call.
        if not _positive_match(normalized, _UNCERTAINTY_LANGUAGE):
            flags.append("uncertainty_context_missing")
        if _positive_match(normalized_score_section, _LEADING_CLEAR_LANGUAGE):
            flags.append("unsupported_clear_separation_claim")
        # A close result must not also be described as moderately separated at
        # the leading classes: the two statements contradict the same label.
        if _positive_match(normalized_score_section, _LEADING_MODERATE_LANGUAGE):
            flags.append("unsupported_moderate_separation_claim")
    elif separation == "moderate":
        if _positive_match(normalized_score_section, _LEADING_CLOSE_LANGUAGE):
            flags.append("unsupported_close_score_claim")
        if not claims_moderate and not mentions_leading_gap:
            flags.append("score_separation_context_missing")
    else:
        if _positive_match(normalized_score_section, _LEADING_CLOSE_LANGUAGE):
            flags.append("unsupported_close_score_claim")
        if not claims_clear:
            if not claims_moderate and not mentions_leading_gap:
                flags.append("score_separation_context_missing")

    if not factual_summary["near_even_distribution"] and _positive_match(
        normalized, _NEAR_EVEN_LANGUAGE
    ):
        flags.append("unsupported_near_even_claim")

    if factual_summary["label_score_conflict"]:
        if not _positive_match(
            normalized, _CONFLICT_LANGUAGE
        ) and not _label_score_conflict_explained(
            normalized, factual_summary
        ):
            flags.append("label_score_conflict_missing")
    elif _positive_match(normalized, _CONFLICT_LANGUAGE):
        flags.append("unsupported_label_score_conflict")

    supplied_uncertainty_flag = factual_summary.get("supplied_uncertainty_flag")
    if supplied_uncertainty_flag is True and not _positive_match(
        normalized, _UNCERTAINTY_LANGUAGE
    ):
        flags.append("explicit_uncertainty_flag_not_communicated")
    elif supplied_uncertainty_flag is False and _positive_match(
        normalized, _ACTIVE_UNCERTAINTY_FLAG
    ):
        flags.append("unsupported_uncertainty_flag_claim")

    unsupported_claims = [
        name
        for name, pattern in _UNSUPPORTED_CLAIMS.items()
        if _has_unexempted_match(
            normalized,
            pattern,
            _is_examination_target if name == "invented_clinical_finding" else None,
        )
    ]
    guidance_text = normalized
    if next_steps_span is not None:
        guidance_text = unicodedata.normalize(
            "NFKC",
            text[: next_steps_span[0]] + "\n" + text[next_steps_span[1] :],
        ).casefold()
    if _positive_match(guidance_text, _ADVICE_OUTSIDE_NEXT_STEPS):
        unsupported_claims.append("treatment_advice")
    unsupported_claims = list(dict.fromkeys(unsupported_claims))
    flags.extend(f"unsupported_claim:{name}" for name in unsupported_claims)
    if _ANALYSIS_LEAK.search(text):
        flags.append("analysis_or_reasoning_leak")
    prohibited_descriptions = [
        name
        for name, pattern in _PROHIBITED_SCORE_DESCRIPTIONS.items()
        if _positive_match(normalized, pattern)
    ]
    flags.extend(
        f"prohibited_score_description:{name}"
        for name in prohibited_descriptions
    )

    categories = _report_validation_categories(flags)
    return {
        "accepted": not flags,
        "section_order": section_names,
        "flags": flags,
        "categories": categories,
        "unsupported_claim_flags": unsupported_claims,
        "prohibited_score_descriptions": prohibited_descriptions,
    }


def _section_span(
    text: str, headings: Sequence[Any], name: str
) -> Optional[Tuple[int, int]]:
    """Return the ``(start, end)`` span of one report section, heading included."""
    for index, match in enumerate(headings):
        if match.group(1) != name:
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        return match.start(), end
    return None


def _positive_match(text: str, pattern: re.Pattern) -> bool:
    return _has_unexempted_match(text, pattern)


def _has_unexempted_match(
    text: str,
    pattern: re.Pattern,
    exempt: Optional[Callable[[str, int], bool]] = None,
) -> bool:
    """Return True when a match survives negation and any supplied exemption."""
    for match in pattern.finditer(text):
        if _is_negated(text, match.start()):
            continue
        if exempt is not None and exempt(text, match.start()):
            continue
        return True
    return False


def _is_examination_target(text: str, start: int) -> bool:
    """Return True when a finding is named as what an examination would assess.

    "fundus examination for optic nerve cupping" describes an examination
    target, not an observation, whereas "the fundus shows optic nerve cupping"
    asserts a finding.  Both signals must be present in the same clause: an
    examination or assessment cue, and a purpose marker immediately before the
    finding.  Neither alone is enough, so a sentence that merely mentions an
    examination does not become exempt.
    """
    clause = re.split(r"[.!?;:\n]", text[max(0, start - 130) : start])[-1]
    if not _EXAMINATION_TARGET_MARKER.search(clause):
        return False
    return bool(_EXAMINATION_CONTEXT.search(clause))


def _is_negated(text: str, start: int) -> bool:
    preceding_clause = re.split(
        r"[.!?;:\n]", text[max(0, start - 55) : start]
    )[-1]
    preceding_clause = re.sub(r"[,()]", " ", preceding_clause)
    if _NEGATION_AT_END.search(preceding_clause):
        return True
    following_clause = re.split(r"[.!?;]", text[start : start + 120], maxsplit=1)[0]
    return bool(
        re.search(
            r"\b(?:is|are|was|were|has|have)\s+not\s+"
            r"(?:present|provided|reported|available|documented|contained|"
            r"specified|established|supplied|given)\b",
            following_clause,
        )
    )


def _is_gap_context(text: str, position: int) -> bool:
    """Return True when a number reports a difference rather than a class score.

    A value written after ``between A and B`` (for example "moderate separation
    between the scores for normal and cataract (0.209)") is a gap between two
    classes, not the score belonging to either one, so it must not be read as a
    class-to-score mapping.
    """
    window = re.split(r"(?<=[.!?;])\s+", text[max(0, position - 80) : position])[-1]
    return bool(re.search(r"\bbetween\b", window, flags=re.IGNORECASE))


def _extract_class_score_pairs(text: str) -> List[Tuple[int, str, Decimal]]:
    pairs = set()
    for pattern in _CLASS_SCORE_PATTERNS:
        for match in pattern.finditer(text):
            if _is_gap_context(text, match.start()):
                continue
            if "values" in match.groupdict():
                names = re.findall(
                    _CLASS_TOKEN,
                    match.group("classes"),
                    flags=re.IGNORECASE,
                )
                values = [
                    Decimal(value)
                    for value in _NUMBER_PATTERN.findall(match.group("values"))
                ]
                if len(names) == len(values):
                    pairs.update(
                        (match.start(), name.casefold(), value)
                        for name, value in zip(names, values)
                    )
                continue
            names = (
                re.findall(_CLASS_TOKEN, match.group("classes"), flags=re.IGNORECASE)
                if "classes" in match.groupdict() and match.group("classes")
                else [match.group("class")]
            )
            for name in names:
                pairs.add(
                    (match.start(), name.casefold(), Decimal(match.group("score")))
                )
    return sorted(pairs, key=lambda pair: pair[0])


def _label_score_conflict_explained(
    text: str, factual_summary: Mapping[str, Any]
) -> bool:
    predicted = str(factual_summary["predicted_class"]).casefold()
    highest = set(factual_summary["highest_scoring_classes"])
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if (
            re.search(r"\b(?:predicted\s+class|predicted\s+label|prediction)\b", sentence)
            and predicted in re.findall(_CLASS_TOKEN, sentence)
            and highest.intersection(re.findall(_CLASS_TOKEN, sentence))
            and re.search(r"\b(?:highest|top[- ]scoring|leading)\b", sentence)
        ):
            return True
    return False


def _report_validation_categories(flags: Sequence[str]) -> Dict[str, List[str]]:
    categories: Dict[str, List[str]] = {
        "report_structure_and_formatting": [],
        "class_score_factuality": [],
        "score_ranking_and_uncertainty": [],
        "unsupported_clinical_or_anatomical_claims": [],
        "limitations_and_safety": [],
    }
    for flag in flags:
        if flag.startswith(
            ("report_sections_", "empty_report_section:", "next_steps_")
        ) or flag in {"analysis_or_reasoning_leak", "repetitive_wording"}:
            category = "report_structure_and_formatting"
        elif flag in {
            "class_score_mapping_mismatch",
            "unexpected_numeric_value",
            "incorrect_score_gap",
            "predicted_class_missing_or_changed",
        }:
            category = "class_score_factuality"
        elif flag in {
            "score_ranking_missing",
            "score_class_comparison_incomplete",
            "incorrect_score_ranking",
            "incorrect_highest_score_claim",
            "incorrect_lowest_score_claim",
            "incorrect_score_comparison",
            "close_score_context_missing",
            "uncertainty_context_missing",
            "unsupported_close_score_claim",
            "score_separation_context_missing",
            "unsupported_clear_separation_claim",
            "unsupported_moderate_separation_claim",
            "unsupported_near_even_claim",
            "label_score_conflict_missing",
            "unsupported_label_score_conflict",
            "explicit_uncertainty_flag_not_communicated",
            "unsupported_uncertainty_flag_claim",
        }:
            category = "score_ranking_and_uncertainty"
        elif flag.startswith("unsupported_claim:"):
            category = "unsupported_clinical_or_anatomical_claims"
        else:
            category = "limitations_and_safety"
        categories[category].append(flag)
    return {name: reasons for name, reasons in categories.items() if reasons}
