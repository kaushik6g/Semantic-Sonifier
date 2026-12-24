"""Exercise real SDK serialization, intercepting every HTTP request."""

import json

import httpx
import pytest

from src.agents.tools import declarations, registry
from src.llm.providers import provider
from src.llm.schemas import Request, Scene
from src.llm.settings import Settings


@pytest.mark.parametrize("name", ["ollama", "gemini"])
def test_sdk(monkeypatch, name):
    def send(self, request, **kwargs):
        payload = json.loads(request.content)
        tool = bool(payload.get("tools"))
        if name == "gemini":
            if not tool:
                assert "responseJsonSchema" in payload["generationConfig"]
            part = (
                {"functionCall": {"name": "detect_mood", "args": {}}}
                if tool
                else {"text": "{}"}
            )
            data = {
                "candidates": [{"content": {"parts": [part], "role": "model"}}],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
            }
        else:
            if not tool:
                assert payload["format"]["type"] == "object"
            msg = {"role": "assistant", "content": "{}"}
            if tool:
                msg["tool_calls"] = [
                    {"function": {"name": "detect_mood", "arguments": {}}}
                ]
            data = {"message": msg, "prompt_eval_count": 4, "eval_count": 2}
        return httpx.Response(200, json=data, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    c = Settings(
        llm_model="test",
        ollama_model="test",
        allow_external_context=True,
        gemini_api_key="test-only",
    )
    client = provider(name, c)
    r = client.generate("role", "input", schema=Scene.model_json_schema())
    assert r.text == "{}" and r.inputs == 4
    tools = declarations(
        registry(Request(caption="lake", mood_scores={"calm": 1}), None)
    )
    assert client.generate("role", "input", tools=tools).calls == (("detect_mood", {}),)
