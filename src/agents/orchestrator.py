"""Bounded scene analysis. No audio model is invoked by this module."""

import json
import logging
import time
import uuid
from datetime import datetime, timezone

from src.evaluation.metrics import evaluate
from src.llm.prompts import PLANNER, ContextManager, render
from src.llm.providers import invoke, provider
from src.llm.schemas import Request, Result, Scene

from .tools import declarations, execute, registry

log = logging.getLogger("semantic_sonifier.analysis")


def ground_labels(scene, preferences, metrics):
    """Only display preference claims that name an actual supplied value."""
    allowed = {
        str(v).strip().casefold()
        for field in preferences.model_dump(exclude_none=True).values()
        for v in (field if isinstance(field, list) else [field])
    }
    applied = list(
        dict.fromkeys(
            v for v in scene.user_preferences_applied if v.casefold() in allowed
        )
    )
    secondary = list(
        dict.fromkeys(
            v
            for v in scene.secondary_emotions
            if v.casefold() != scene.primary_emotion.casefold()
        )
    )
    removed = (
        len(scene.user_preferences_applied)
        + len(scene.secondary_emotions)
        - len(applied)
        - len(secondary)
    )
    metrics["filtered_labels"] = metrics.get("filtered_labels", 0) + removed
    return scene.model_copy(
        update={"user_preferences_applied": applied, "secondary_emotions": secondary}
    )


def interpret(req: Request, c, client=None, history=(), retriever=None, audio=None):
    start = time.perf_counter()
    name = req.provider or c.llm_provider
    mood = max(req.mood_scores, key=req.mood_scores.get)
    result = Result(caption=req.caption, mood_scores=req.mood_scores, primary_mood=mood)
    m = result.metrics
    m.update(
        request_id=uuid.uuid4().hex,
        timestamp=datetime.now(timezone.utc).isoformat(),
        provider=name,
        model=c.model_for(name),
        prompt=c.prompt_version,
        stage="legacy",
        retries=0,
        validation_failures=0,
        llm_ms=0.0,
        retrieval_ms=0.0,
        steps=0,
    )
    if req.mode == "legacy":
        return finish(result, start, c)
    if not c.llm_enabled:
        result.warnings.append("Intelligent mode disabled. Showing legacy analysis.")
        return finish(result, start, c)
    context = ContextManager(c.context_tokens)
    use_rag = c.rag_enabled and req.rag is not False
    if req.rag and not use_rag:
        result.warnings.append("Retrieval disabled on server.")
    evidence = []

    def retrieve(query):
        then = time.perf_counter()
        try:
            if retriever:
                return retriever(query, c)
            from src.rag.index import search

            return search(query, c)
        finally:
            m["retrieval_ms"] += (time.perf_counter() - then) * 1000

    def assemble(system, feedback=None, prior=None):
        image = {
            "caption": req.caption,
            "moods": dict(sorted(req.mood_scores.items(), key=lambda x: -x[1])[:5]),
        }
        if c.prompt_version == "baseline_v1":
            image = req.caption
        data, m["context"] = context.build(
            system,
            request=req.instruction,
            image=image,
            preferences=req.preferences.model_dump(exclude_defaults=True),
            knowledge=[d.text for d in result.sources],
            feedback=feedback,
            previous=prior or (req.previous.model_dump() if req.previous else None),
            tool_results=evidence,
            history=list(history)[::-1],
        )
        return data

    def ask(system, data, **options):
        if m["steps"] >= c.max_agent_steps:
            raise RuntimeError("Step limit")
        m["steps"] += 1
        m.setdefault("stages", []).append(m["stage"])
        return invoke(client, c, m, system, data, **options)

    def direct(version, feedback=None, prior=None):
        m.setdefault("prompt_history", []).append(version)
        m["stage"] = "interpret" if not feedback else "refine"
        invalid = None
        for repair in (False, True):
            system = render(version, repair)
            data = assemble(system, feedback, invalid or prior)
            raw = ask(system, data, schema=Scene.model_json_schema()).text
            try:
                if not isinstance(raw, str) or len(raw) > 12000:
                    raise ValueError
                return ground_labels(Scene.model_validate_json(raw), req.preferences, m)
            except ValueError:
                m["validation_failures"] += 1
                invalid = raw[:1500] if isinstance(raw, str) else None
        raise ValueError("Invalid scene")

    owned = client is None
    try:
        m["stage"] = "provider"
        client = client or provider(name, c)
        if c.agent_enabled and c.max_tool_calls and c.max_agent_steps > 1:
            m["stage"] = "tools"
            tools = registry(req, retrieve if use_rag else None, audio)
            if name == "ollama":
                # Small models repeat already supplied facts as invalid tool arguments.
                for redundant in (
                    "analyze_scene",
                    "detect_mood",
                    "get_user_preferences",
                ):
                    tools.pop(redundant, None)
            while (
                tools
                and len(result.tools) < c.max_tool_calls
                and m["steps"] < c.max_agent_steps - 1
            ):
                try:
                    plan = ask(PLANNER, assemble(PLANNER), tools=declarations(tools))
                except Exception:  # noqa: BLE001 - unsupported provider tools are optional
                    result.warnings.append(
                        "Tool planning unavailable. Using deterministic context."
                    )
                    break
                if not plan.calls:
                    break
                tool, args = plan.calls[0]
                value = execute(tools, tool, args, result.tools)
                tools.pop(tool, None)
                if value is None:
                    result.warnings.append(
                        "Tool call failed. Using deterministic context."
                    )
                    break
                if tool == "retrieve_knowledge":
                    from src.llm.schemas import Document

                    result.sources = [Document.model_validate(d) for d in value]
                else:
                    evidence.append({tool: value})
        if use_rag and not result.sources:
            m["stage"] = "retrieval"
            try:
                result.sources = retrieve(req.caption + " " + mood)
            except Exception:  # noqa: BLE001 - optional index or model unavailable
                result.warnings.append(
                    "Knowledge unavailable. Continuing without retrieval."
                )
        version = c.prompt_version
        if req.previous and req.instruction:
            version = "refinement_v1"
        elif version == "structured_v1" and result.sources:
            version = "rag_v1"
        m["prompt"] = version
        result.scene = direct(version)
        result.mode = "intelligent"
        if c.evaluation_enabled or c.refinement_enabled:
            m["stage"] = "evaluate"
            result.evaluation = evaluate(req, result.scene)
            m["initial_score"] = result.evaluation["score"]
            for _ in range(c.max_refinement_steps):
                score = result.evaluation["score"]
                if (
                    not c.refinement_enabled
                    or score >= c.quality_threshold
                    or m["steps"] >= c.max_agent_steps
                ):
                    break
                feedback = result.evaluation["feedback"] or [
                    "Improve evidence coverage"
                ]
                revised = direct("refinement_v1", feedback, result.scene.model_dump())
                new = evaluate(req, revised)
                better = new["score"] > score
                result.refinements.append(
                    {
                        "initial": score,
                        "feedback": feedback,
                        "revised": new["score"],
                        "improved": better,
                    }
                )
                if better:
                    result.scene, result.evaluation = revised, new
        m["stage"] = "complete"
    except Exception as exc:  # noqa: BLE001 - isolate provider failures from legacy mode
        m["error"] = type(exc).__name__
        result.warnings.append(
            "Refinement unavailable. Keeping best valid scene."
            if result.scene
            else "Intelligent analysis unavailable. Showing legacy analysis."
        )
    finally:
        if owned and hasattr(client, "close"):
            client.close()
    return finish(result, start, c)


def finish(result, start, c):
    m = result.metrics
    m.update(
        total_ms=(time.perf_counter() - start) * 1000,
        tool_count=len(result.tools),
        fallback=result.mode == "legacy" and bool(result.warnings),
        score=result.evaluation.get("score"),
    )
    event = dict(m, tools=result.tools)
    log.info("%s", json.dumps(event) if c.json_logs else event)
    return result
