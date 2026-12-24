import pytest

from src.llm.prompts import TASKS, ContextManager, render
from src.llm.providers import invoke, provider
from src.llm.schemas import Scene
from src.llm.settings import Settings


@pytest.mark.parametrize("version", TASKS)
def test_budget(version):
    data, s = ContextManager(1500).build(
        render(version), image="forest", history=["x" * 5000]
    )
    assert s["estimated_tokens"] <= 1500 and s["truncated"] and "forest" in data


def test_provider_guards():
    with pytest.raises(ValueError):
        provider("gemini", Settings())
    with pytest.raises(ValueError):
        provider(
            "ollama", Settings(ollama_model="x", ollama_base_url="https://example.com")
        )


def test_retry():
    class Slow:
        def generate(self):
            raise TimeoutError

    m = {"llm_ms": 0, "retries": 0}
    with pytest.raises(TimeoutError):
        invoke(Slow(), Settings(llm_max_retries=1), m)
    assert m["retries"] == 1


@pytest.mark.parametrize("bad", ["", "{}", "null", "invalid"])
def test_invalid(bad):
    with pytest.raises(ValueError):
        Scene.model_validate_json(bad)


def test_rate_limit(monkeypatch):
    from src.llm.providers import Reply

    class RateLimit(Exception):
        status_code = 429

    class Flaky:
        count = 0

        def generate(self):
            self.count += 1
            if self.count < 3:
                raise RateLimit()
            return Reply("ok")

    delays = []
    monkeypatch.setattr("src.llm.providers.time.sleep", delays.append)
    m = {"llm_ms": 0, "retries": 0}
    assert invoke(Flaky(), Settings(), m).text == "ok"
    assert delays == [0.25, 0.5] and m["retries"] == 2
