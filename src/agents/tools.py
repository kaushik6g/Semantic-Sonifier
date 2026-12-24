"""Only request-scoped facts and fixed local operations can be selected."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter

from pydantic import TypeAdapter, ValidationError

from src.evaluation.metrics import coverage, evaluate
from src.llm.schemas import Document, Preferences, Score, Strict, Text

POOL = ThreadPoolExecutor(max_workers=2)


class Empty(Strict):
    pass


class Query(Strict):
    query: Text


class AudioFeatures(Strict):
    sample_rate: int
    seconds: float
    rms: float
    peak: float


def analyze_existing_audio(samples, sample_rate):
    """Only accepts a caller-provided mono buffer. No paths or decoding."""
    import numpy as np

    x = np.asarray(samples)
    if (
        type(sample_rate) is not int
        or not 8000 <= sample_rate <= 192000
        or x.ndim != 1
        or not 0 < x.size <= sample_rate * 60
        or x.dtype.kind != "f"
        or not np.isfinite(x).all()
        or np.max(np.abs(x)) > 1
    ):
        raise ValueError("Expected up to one minute of normalized mono samples")
    return AudioFeatures(
        sample_rate=sample_rate,
        seconds=x.size / sample_rate,
        rms=float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))),
        peak=float(np.max(np.abs(x))),
    )


class Moods(Strict):
    scores: dict[str, Score]


@dataclass
class Tool:
    description: str
    args: type
    output: object
    run: object
    timeout: float = 2


def registry(req, retrieve, audio=None):
    tools = {
        "analyze_scene": Tool(
            "Read the original BLIP caption", Empty, Text, lambda: req.caption
        ),
        "detect_mood": Tool(
            "Read CLIP mood probabilities",
            Empty,
            Moods,
            lambda: Moods(scores=req.mood_scores),
        ),
        "get_user_preferences": Tool(
            "Inspect active session preferences",
            Empty,
            Preferences,
            lambda: req.preferences,
        ),
        "compare_semantic_alignment": Tool(
            "Measure caption term coverage of a proposed description",
            Query,
            Score,
            lambda query: coverage(req.caption, query),
        ),
    }
    if audio is not None:
        tools["analyze_existing_audio"] = Tool(
            "Measure duration, peak and RMS of the supplied recording",
            Empty,
            AudioFeatures,
            lambda: analyze_existing_audio(*audio),
        )
    if retrieve:
        tools["retrieve_knowledge"] = Tool(
            "Find relevant local reference passages",
            Query,
            list[Document],
            retrieve,
            15,
        )
    if req.previous:
        tools["evaluate_scene_interpretation"] = Tool(
            "Score prior interpretation against evidence",
            Empty,
            Score,
            lambda: evaluate(req, req.previous)["score"],
        )
        tools["refine_scene_interpretation"] = Tool(
            "Select issues to correct during the next interpretation",
            Empty,
            list[str],
            lambda: evaluate(req, req.previous)["feedback"],
        )
    return tools


def declarations(tools):
    return [
        {
            "name": k,
            "description": t.description,
            "parameters": t.args.model_json_schema(),
        }
        for k, t in tools.items()
    ]


def execute(tools, name, args, history):
    start = perf_counter()
    event = {"name": name if name in tools else "rejected", "success": False}
    try:
        tool = tools[name]
        fields = tool.args.model_validate(args)
        future = POOL.submit(tool.run, **fields.model_dump())
        result = future.result(timeout=tool.timeout)
        adapter = TypeAdapter(tool.output)
        value = adapter.dump_python(
            adapter.validate_python(result, strict=True), mode="json"
        )
        event["success"] = True
        return value
    except (KeyError, ValidationError, TypeError):
        event["error"] = "invalid_call"
    except Exception:  # noqa: BLE001 - keep tool errors private
        event["error"] = "tool_unavailable"
    finally:
        history.append(dict(event, ms=round((perf_counter() - start) * 1000, 2)))
