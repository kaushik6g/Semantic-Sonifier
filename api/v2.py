"""Analysis-only API. Session keys are high-entropy bearer capabilities."""

import asyncio
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Annotated

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from PIL import Image
from pydantic import ValidationError
from src.evaluation.metrics import evaluate

from src.agents.orchestrator import interpret
from src.llm.providers import provider
from src.llm.schemas import Preferences, Request, Result, Scene, Strict
from src.llm.settings import Settings
from src.memory.session import Sessions, update

router = APIRouter(prefix="/api/v2")
sessions = Sessions()

slots = BoundedSemaphore(4)
LIMIT = 8 * 1024 * 1024


def settings():
    try:
        return Settings.load()
    except ValidationError:
        raise HTTPException(503, "Invalid analysis configuration") from None


def analyze_bytes(data):
    from .app import sonifier_service, vision_lock

    with TemporaryDirectory() as directory:
        path = Path(directory) / "input.png"
        try:
            with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as image:
                if image.width * image.height > 16000000:
                    raise HTTPException(413, "Image exceeds 16 megapixels")
                image.convert("RGB").save(path)
        except (ValueError, OSError, Image.DecompressionBombError):
            raise HTTPException(422, "Invalid JPEG or PNG") from None
        with vision_lock:
            pipeline = sonifier_service.get_sonifier()
            try:
                facts = pipeline.image_analyzer.process(str(path))
                facts["rule_prompt"] = (
                    pipeline.music_orchestrator._create_intelligent_prompt(
                        facts["caption"], facts["primary_mood"], facts["mood_scores"]
                    )
                )
                return facts
            except Exception:
                pipeline.image_analyzer.unload_models()
                from src.models.sonifier import ImageAnalyzer

                pipeline.image_analyzer = ImageAnalyzer()
                raise


async def bounded(fn, c):
    if not slots.acquire(False):
        raise HTTPException(503, "Analysis queue full")

    def worker():
        try:
            return fn()
        finally:
            slots.release()

    try:
        return await asyncio.wait_for(
            asyncio.shield(asyncio.to_thread(worker)), c.request_timeout
        )
    except asyncio.TimeoutError:
        raise HTTPException(504, "Analysis timed out") from None
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001 - hide model and network details at the API boundary
        raise HTTPException(
            503, "Analysis unavailable. Check model installation."
        ) from None


async def run(req, key, c):
    prefs, history = (
        sessions.read(key) if c.memory_enabled and key else (Preferences(), [])
    )
    req.preferences = update(prefs, req.preferences, req.instruction)
    result = await bounded(partial(interpret, req, c, history=history), c)
    if c.memory_enabled and key and result.scene:
        sessions.save(
            key,
            req.preferences,
            history + [result.scene.scene_summary[:180]],
            c.memory_ttl,
        )
    return result


Session = Header(None, alias="X-Session-Key", pattern=r"^[a-f0-9]{64}$")


@router.get("/health")
def health():
    c = settings()
    return dict(
        status="ok",
        **{k: getattr(c, k) for k in type(c).model_fields if k.endswith("_enabled")},
        external_context=c.allow_external_context,
    )


@router.get("/models")
def models(probe: bool = False):
    c = settings()
    out = {}
    for name in ("gemini", "ollama"):
        item = {"model": c.model_for(name), "configured": False, "healthy": None}
        try:
            if c.llm_enabled:
                client = provider(name, c)
                item["configured"] = True
                if probe:
                    try:
                        item["healthy"] = client.health()
                    finally:
                        if hasattr(client, "close"):
                            client.close()
        except Exception:  # noqa: BLE001 - SDK-specific health failures are isolated
            if probe:
                item["healthy"] = False
        out[name] = item
    return out


@router.post("/interpret", response_model=Result)
async def interpretation(req: Request, key: str | None = Session):
    return await run(req, key, settings())


@router.post("/refine", response_model=Result)
async def refine(req: Request, key: str | None = Session):
    if not req.previous or not req.instruction:
        raise HTTPException(422, "Provide previous scene and instruction")
    req.mode = "intelligent"
    return await run(req, key, settings())


class Evaluation(Strict):
    request: Request
    scene: Scene


@router.post("/evaluate")
def evaluate_scene(body: Evaluation):
    if not settings().evaluation_enabled:
        raise HTTPException(403, "Evaluation disabled")
    return evaluate(body.request, body.scene)


@router.post("/analyze", response_model=Result)
async def analyze(
    image: Annotated[UploadFile, File()],
    options: str = Form("{}", max_length=6000),
    key: str | None = Session,
):
    from time import perf_counter

    start = perf_counter()
    c = settings()
    try:
        if image.content_type not in ("image/jpeg", "image/jpg", "image/png"):
            raise HTTPException(415, "Use JPEG or PNG")
        data = await image.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise HTTPException(413, "Maximum upload is 8 MiB")
        import json

        try:
            fields = json.loads(options)
            if (
                not isinstance(fields, dict)
                or {"caption", "mood_scores"} & fields.keys()
            ):
                raise ValueError
            req = Request(caption="pending", mood_scores={"pending": 0}, **fields)
        except (ValueError, TypeError):
            raise HTTPException(422, "Invalid analysis options") from None
        facts = await bounded(partial(analyze_bytes, data), c)
        try:
            req = Request(
                **fields, caption=facts["caption"], mood_scores=facts["mood_scores"]
            )
        except ValidationError:
            raise HTTPException(502, "Vision model returned invalid evidence") from None
        result = await run(req, key, c)
        result.rule_prompt = facts["rule_prompt"]
        result.metrics["end_to_end_ms"] = (perf_counter() - start) * 1000
        return result
    finally:
        await image.close()


def require_session(key):
    c = settings()
    if not c.memory_enabled:
        raise HTTPException(403, "Session memory disabled")
    if not key:
        raise HTTPException(400, "Session key required")
    return c


@router.get("/preferences", response_model=Preferences)
def preferences(key: str | None = Session):
    require_session(key)
    return sessions.read(key)[0]


@router.put("/preferences", response_model=Preferences)
def change(prefs: Preferences, key: str | None = Session):
    c = require_session(key)
    old, history = sessions.read(key)
    merged = update(old, prefs, None)
    sessions.save(key, merged, history, c.memory_ttl)
    return merged


@router.delete("/memory")
def reset(key: str | None = Session):
    require_session(key)
    sessions.clear(key)
    return {"cleared": True}
