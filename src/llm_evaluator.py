"""Local Ollama transport, classifier-input contract, and append-only run logging."""

import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


CLASS_ORDER = ("cataract", "glaucoma", "normal")
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "medgemma1.5:4b"
REQUEST_TIMEOUT_SECONDS = 120
# Reports quote class scores at this precision.  Raw softmax values carry up to
# seventeen significant digits, which no language model reproduces reliably and
# which no reader needs; three decimals is the precision the report contract
# is written and validated against.
SCORE_DECIMALS = 3
_MAX_SCORE_DECIMALS = 6
# A frequency penalty is required: without it the model falls into a
# sentence-repetition loop that exhausts num_predict and truncates the report
# before the later sections (and the mandatory limitations) are written.
GENERATION_OPTIONS = {
    "temperature": 0.2,
    "seed": 42,
    "num_predict": 1024,
    "frequency_penalty": 0.4,
}


class BenchmarkInputError(ValueError):
    """Raised when a classifier-output object is malformed."""


class OllamaError(RuntimeError):
    """Raised for a user-actionable local Ollama failure."""


def _round_to_units(values: Sequence[float], decimals: int) -> List[float]:
    """Round *values* to *decimals* places while keeping their total fixed."""
    scale = 10**decimals
    units = [int(math.floor(value * scale)) for value in values]
    target = int(round(sum(values) * scale))
    remainder_order = sorted(
        range(len(values)),
        key=lambda index: (-(values[index] * scale - units[index]), index),
    )
    surplus = target - sum(units)
    if surplus > 0:
        for index in remainder_order[:surplus]:
            units[index] += 1
    elif surplus < 0:
        for index in remainder_order[surplus:]:
            units[index] -= 1
    return [unit / scale for unit in units]


def _preserves_order(raw: Sequence[float], rounded: Sequence[float]) -> bool:
    """Return True when rounding leaves every comparison between scores intact."""
    for left in range(len(raw)):
        for right in range(len(raw)):
            if (raw[left] > raw[right]) != (rounded[left] > rounded[right]):
                return False
    return True


def quantize_scores(scores: Mapping[str, float]) -> Dict[str, float]:
    """Return scores at report precision without changing their ordering.

    Scores are rounded to :data:`SCORE_DECIMALS` places, keeping the three
    values summing to the same total so the distribution stays valid.  Extra
    decimals are used when rounding that coarsely would create or destroy an
    ordering between classes; if no precision up to ``_MAX_SCORE_DECIMALS``
    preserves the comparisons, the original values are returned unchanged.
    """
    names = list(CLASS_ORDER)
    raw = [float(scores[name]) for name in names]
    for decimals in range(SCORE_DECIMALS, _MAX_SCORE_DECIMALS + 1):
        rounded = _round_to_units(raw, decimals)
        if _preserves_order(raw, rounded):
            return {name: value for name, value in zip(names, rounded)}
    return {name: value for name, value in zip(names, raw)}


def validate_classifier_input(value: Any) -> Dict[str, Any]:
    """Validate a prediction object, normalizing class order and score precision.

    Contradictory labels are preserved rather than reconciled: the predicted
    class is never recomputed from the scores.
    """
    if not isinstance(value, dict):
        raise BenchmarkInputError("Classifier input must be an object.")

    predicted_class = value.get("predicted_class")
    if predicted_class not in CLASS_ORDER:
        raise BenchmarkInputError("Predicted class must be cataract, glaucoma, or normal.")

    supplied_order = value.get("class_order")
    if not isinstance(supplied_order, list) or tuple(supplied_order) != CLASS_ORDER:
        raise BenchmarkInputError("Class order must be cataract, glaucoma, normal.")

    scores = value.get("scores")
    if not isinstance(scores, dict) or set(scores) != set(CLASS_ORDER):
        raise BenchmarkInputError("Scores must contain exactly the three configured classes.")

    clean_scores: Dict[str, float] = {}
    for class_name in CLASS_ORDER:
        score = scores[class_name]
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise BenchmarkInputError("Each class score must be a finite number from 0 to 1.")
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise BenchmarkInputError("Each class score must be a finite number from 0 to 1.")
        clean_scores[class_name] = float(score)
    if not math.isclose(sum(clean_scores.values()), 1.0, rel_tol=0.0, abs_tol=1e-3):
        raise BenchmarkInputError("The softmax scores must sum to approximately 1.")

    return {
        "predicted_class": predicted_class,
        "scores": quantize_scores(clean_scores),
        "class_order": list(CLASS_ORDER),
    }


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def _request_json(
    url: str, timeout: int, payload: Optional[Mapping[str, Any]] = None
) -> Tuple[Dict[str, Any], float]:
    """POST JSON (or GET when payload is None) and return the decoded body plus duration."""
    request_data = None if payload is None else _json_bytes(payload)
    headers = {"Accept": "application/json"}
    if request_data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=request_data, headers=headers)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as error:
        raise OllamaError(f"Ollama returned HTTP status {error.code}.") from error
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            message = "The local Ollama request timed out."
        else:
            message = "Could not connect to the local Ollama service."
        raise OllamaError(message) from error
    except TimeoutError as error:
        raise OllamaError("The local Ollama request timed out.") from error
    except OSError as error:
        raise OllamaError("Could not connect to the local Ollama service.") from error
    duration = time.perf_counter() - started
    try:
        result = json.loads(body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeError) as error:
        raise OllamaError("Ollama returned an unreadable response.") from error
    if not isinstance(result, dict):
        raise OllamaError("Ollama returned an unexpected response structure.")
    return result, duration


def get_model_details(
    base_url: str = OLLAMA_BASE_URL,
    model_name: str = OLLAMA_MODEL,
    timeout: int = 5,
) -> Dict[str, Optional[str]]:
    """Confirm the local model exists and capture its digest when available."""
    result, _ = _request_json(f"{base_url.rstrip('/')}/api/tags", timeout)
    models = result.get("models")
    if not isinstance(models, list):
        raise OllamaError("Ollama returned an unexpected model list.")
    model = next(
        (
            entry
            for entry in models
            if isinstance(entry, dict) and entry.get("name") == model_name
        ),
        None,
    )
    if model is None:
        raise OllamaError(
            f"Model {model_name} is not available locally; pull it with Ollama first."
        )
    digest = model.get("digest")
    return {
        "model": model_name,
        "digest": digest if isinstance(digest, str) else None,
    }


def _read_raw_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Malformed raw-response JSONL line {line_number}.") from error
            if not isinstance(record, dict):
                raise ValueError(f"Raw-response line {line_number} is not an object.")
            records.append(record)
    return records


def _append_raw_record(path: Path, record: Mapping[str, Any]) -> None:
    """Append one durable JSONL record so an interrupted run can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as destination:
        destination.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        destination.flush()
        os.fsync(destination.fileno())


def _atomic_write_json(path: Path, value: Any) -> None:
    """Write JSON through a temporary file so readers never see a partial document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=str(path.parent), suffix=".tmp", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(value, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
