import subprocess
import sys
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from src.api.app import app, sonifier_service

client = TestClient(app)
url = "/api/v2"


def test_legacy():
    assert client.get("/health").json()["status"] == "healthy"
    assert (
        client.post("/process", files={"image": ("x", b"x", "text/plain")}).status_code
        == 400
    )
    assert client.get("/audio/missing").status_code == 404
    assert "--duration" in subprocess.check_output(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "demo.py"),
            "--help",
        ],
        text=True,
    )


def test_api(monkeypatch):
    monkeypatch.setenv("LLM_ENABLED", "false")
    data = {"caption": "a lake", "mood_scores": {"calm": 0.9}}
    assert client.post(url + "/interpret", json=data).json()["mode"] == "legacy"
    assert client.post(url + "/interpret", json=dict(data, mode="intelligent")).json()[
        "warnings"
    ]
    assert (
        client.post(
            url + "/analyze", files={"image": ("x", b"bad", "image/png")}
        ).status_code
        == 422
    )
    assert (
        client.post(
            url + "/analyze", files={"image": ("x", b"bad", "text/plain")}
        ).status_code
        == 415
    )

    class Vision:
        def process(self, path):
            return dict(data, primary_mood="calm")

    from types import SimpleNamespace

    stub = SimpleNamespace(
        image_analyzer=Vision(),
        music_orchestrator=SimpleNamespace(
            _create_intelligent_prompt=lambda *a: "test"
        ),
    )
    monkeypatch.setattr(sonifier_service, "sonifier", stub)
    buf = BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "PNG")
    assert (
        client.post(
            url + "/analyze", files={"image": ("x", buf.getvalue(), "image/png")}
        ).json()["caption"]
        == "a lake"
    )


def test_preferences(monkeypatch):
    monkeypatch.setenv("MEMORY_ENABLED", "true")
    a = {"X-Session-Key": "a" * 64}
    b = {"X-Session-Key": "b" * 64}
    assert (
        client.put(url + "/preferences", headers=a, json={"energy": 0.5}).status_code
        == 200
    )
    assert client.get(url + "/preferences", headers=b).json()["energy"] is None
    assert client.delete(url + "/memory", headers=a).status_code == 200
    assert client.get(url + "/preferences", headers=a).json()["energy"] is None


def test_intelligent_api(monkeypatch):
    import json
    from types import SimpleNamespace

    from src.agents import orchestrator
    from src.llm.providers import Reply
    from src.llm.schemas import Document
    from src.rag import index

    for flag in ("LLM", "AGENT", "RAG", "MEMORY", "EVALUATION", "REFINEMENT"):
        monkeypatch.setenv(flag + "_ENABLED", "true")
    calls = []
    scene = {
        "scene_summary": "lake",
        "environment": "lake",
        "primary_emotion": "calm",
        "secondary_emotions": [],
        "visual_elements": ["lake"],
        "energy_level": 0.3,
        "user_preferences_applied": [],
        "contextual_tags": [],
        "confidence": 0.6,
        "brief_explanation": "Still reflection",
    }

    class Stub:
        def generate(self, system, data, **kwargs):
            calls.append(data)
            if kwargs.get("tools"):
                return Reply("DONE")
            return Reply(json.dumps(scene))

    monkeypatch.setattr(orchestrator, "provider", lambda *_: Stub())
    monkeypatch.setattr(
        index,
        "search",
        lambda *_: [
            Document(
                id="a", source="lake.md", text="Reflections", metadata={}, score=0.8
            )
        ],
    )

    def analyze(path):
        assert Path(path).exists()
        return {"caption": "lake", "primary_mood": "calm", "mood_scores": {"calm": 0.7}}

    monkeypatch.setattr(
        sonifier_service,
        "sonifier",
        SimpleNamespace(
            image_analyzer=SimpleNamespace(process=analyze),
            music_orchestrator=SimpleNamespace(
                _create_intelligent_prompt=lambda *args: "rule"
            ),
        ),
    )
    buf = BytesIO()
    Image.new("RGB", (2, 2)).save(buf, "PNG")
    response = client.post(
        url + "/analyze",
        files={"image": ("lake.png", buf.getvalue(), "image/png")},
        data={"options": '{"mode":"intelligent"}'},
        headers={"X-Session-Key": "c" * 64},
    )
    result = response.json()
    assert result["scene"] == scene and result["evaluation"]["score"] == 1
    assert "Reflections" in calls[-1] and result["rule_prompt"] == "rule"
    assert result["metrics"]["prompt"] == "rag_v1"
    assert client.get(url + "/health").json()["agent_enabled"]
    assert client.get(url + "/models").status_code == 200
    req = {"caption": "lake", "mood_scores": {"calm": 0.7}}
    assert (
        client.post(url + "/evaluate", json={"request": req, "scene": scene}).json()[
            "score"
        ]
        == 1
    )
    assert (
        client.post(
            url + "/refine", json=dict(req, previous=scene, instruction="why calm?")
        ).json()["metrics"]["prompt"]
        == "refinement_v1"
    )


def test_upload_limits():
    response = client.post(
        url + "/analyze", files={"image": ("x", b"x" * (8 * 1024**2 + 1), "image/png")}
    )
    assert response.status_code == 413
    assert (
        client.post(
            url + "/interpret", json={"caption": "x", "mood_scores": {"happy": 2}}
        ).status_code
        == 422
    )
