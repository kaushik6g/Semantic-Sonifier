import pytest

from src.agents.orchestrator import interpret
from src.llm.providers import Reply
from src.llm.schemas import Preferences, Request, Scene
from src.llm.settings import Settings
from src.memory.session import Sessions, update

req = Request(mode="intelligent", caption="lake", mood_scores={"calm": 0.8})
scene = Scene(
    scene_summary="lake",
    primary_emotion="calm",
    secondary_emotions=[],
    environment="lake",
    visual_elements=["lake"],
    energy_level=0.2,
    user_preferences_applied=[],
    contextual_tags=[],
    confidence=0.6,
    brief_explanation="Still water",
)
ok = Reply(scene.model_dump_json(), inputs=10, outputs=8)


class Fake:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []

    def generate(self, system, data, **kwargs):
        self.calls.append((system, data, kwargs))
        return next(self.answers)


def test_fallback():
    assert interpret(req, Settings()).metrics["fallback"]
    assert interpret(req, Settings(llm_enabled=True)).mode == "legacy"
    r = interpret(req, Settings(llm_enabled=True), Fake(Reply(), Reply("oops")))
    assert r.metrics["validation_failures"] == 2 and r.scene is None


def test_native_selection():
    f = Fake(Reply(calls=(("detect_mood", {}),)), ok)
    r = interpret(
        req, Settings(llm_enabled=True, agent_enabled=True, max_tool_calls=1), f
    )
    assert (
        r.tools[0]["success"] and r.scene == scene and "detect_mood" in f.calls[-1][1]
    )
    assert r.metrics["input_tokens"] == 10


@pytest.mark.parametrize("name,args", [("shell", {}), ("detect_mood", {"url": "x"})])
def test_reject(name, args):
    r = interpret(
        req,
        Settings(llm_enabled=True, agent_enabled=True),
        Fake(Reply(calls=((name, args),)), ok),
    )
    assert r.tools[0]["error"] == "invalid_call" and r.scene


def test_best():
    bad = Reply(scene.model_copy(update={"primary_emotion": "sad"}).model_dump_json())
    r = interpret(
        req,
        Settings(llm_enabled=True, refinement_enabled=True, quality_threshold=0.99),
        Fake(bad, bad, ok),
    )
    assert (
        r.scene == scene
        and len(r.refinements) == 2
        and not r.refinements[0]["improved"]
    )


def test_repair_and_rag_failure():
    r = interpret(
        req,
        Settings(llm_enabled=True, rag_enabled=True),
        Fake(Reply("bad"), ok),
        retriever=lambda *_: 1 / 0,
    )
    assert r.scene and r.warnings and r.metrics["validation_failures"] == 1


def test_memory():
    store = Sessions()
    p = update(Preferences(), Preferences(), "more peaceful")
    store.save("a", p, ["one"], 60)
    assert store.read("a")[0].atmosphere == "peaceful" and not store.read("b")[1]
    store.clear("a")
    assert not store.read("a")[1]


@pytest.mark.parametrize(
    "field,value",
    [
        ("confidence", 1.1),
        ("energy_level", True),
        ("environment", " "),
        ("visual_elements", []),
        ("extra", 1),
    ],
)
def test_strict(field, value):
    with pytest.raises(ValueError):
        Scene.model_validate({**scene.model_dump(), field: value})


def test_agent_bounds():
    r = interpret(
        req,
        Settings(llm_enabled=True, agent_enabled=True, max_agent_steps=2),
        Fake(Reply(calls=(("detect_mood", {}),)), ok),
    )
    assert r.metrics["steps"] == 2 and r.scene
    r = interpret(
        req, Settings(llm_enabled=True, max_agent_steps=1), Fake(Reply("bad"), ok)
    )
    assert r.metrics["steps"] == 1 and r.metrics["fallback"]


def test_audio_scope():
    import numpy as np

    from src.agents.tools import execute, registry

    assert "analyze_existing_audio" not in registry(req, None)
    tools = registry(req, None, (np.zeros(8000, dtype=float), 8000))
    assert execute(tools, "analyze_existing_audio", {}, [])["rms"] == 0


def test_rag_off():
    calls = []
    r = interpret(
        req, Settings(llm_enabled=True), Fake(ok), retriever=lambda *_: calls.append(1)
    )
    assert not calls and r.scene


def test_history_expiry(monkeypatch):
    from src.memory import session

    store = Sessions()
    monkeypatch.setattr(session, "monotonic", lambda: 0)
    store.save("a", Preferences(), ["old"], 10)
    monkeypatch.setattr(session, "monotonic", lambda: 11)
    assert not store.read("a")[1]


def test_unrequested_preferences_and_repeated_moods():
    invalid_claims = scene.model_copy(
        update={
            "user_preferences_applied": ["serene"],
            "secondary_emotions": ["Calm", "happy", "happy"],
        }
    )
    r = interpret(
        req, Settings(llm_enabled=True), Fake(Reply(invalid_claims.model_dump_json()))
    )
    assert r.scene.user_preferences_applied == [] and r.scene.secondary_emotions == [
        "happy"
    ]
    assert r.metrics["filtered_labels"] == 3


def test_ollama_menu_and_validation():
    client = Fake(Reply(calls=(("compare_semantic_alignment", {"query": "lake"}),)), ok)
    c = Settings(
        llm_enabled=True, llm_provider="ollama", agent_enabled=True, max_tool_calls=1
    )
    result = interpret(req, c, client)
    assert [t["name"] for t in client.calls[0][2]["tools"]] == [
        "compare_semantic_alignment"
    ]
    assert result.tools[0]["success"]
    forged = Fake(Reply(calls=(("analyze_scene", {"caption": "lake"}),)), ok)
    result = interpret(req, c, forged)
    assert result.tools[0]["error"] == "invalid_call" and result.scene
