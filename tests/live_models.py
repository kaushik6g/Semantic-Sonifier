"""Opt-in local integration checks. Run with python -m pytest -qs tests/live_models.py."""

import os
from pathlib import Path

import pytest


def weights(name):
    root = os.getenv("SONIFIER_MODEL_DIR")
    if not root:
        pytest.skip("Set SONIFIER_MODEL_DIR to a directory of downloaded checkpoints")
    path = Path(root) / name
    assert path.is_dir(), f"Missing checkpoint {name}"
    return str(path.resolve())


def photo():
    path = os.getenv("SONIFIER_TEST_IMAGE")
    if not path:
        pytest.skip("Set SONIFIER_TEST_IMAGE to a local JPEG or PNG")
    assert Path(path).is_file()
    return path


def test_clip(monkeypatch):
    from src.models.clip_mood_analyzer import CLIPMoodAnalyzer
    from src.utils.config import config

    monkeypatch.setattr(config.models, "clip_model", weights("clip-vit-base-patch32"))
    with CLIPMoodAnalyzer(device=os.getenv("SONIFIER_TEST_DEVICE", "cpu")) as model:
        mood, scores = model.process(photo())
    assert len(scores) == 3 and mood == max(scores, key=scores.get)
    assert 0 < sum(scores.values()) <= 1.0001


def test_blip(monkeypatch):
    from src.models.blip2_wrapper import BLIP2Model
    from src.utils.config import config

    monkeypatch.setattr(config.models, "blip2_model", weights("blip2-opt-2.7b"))
    with BLIP2Model(device=os.getenv("SONIFIER_TEST_DEVICE", "cpu")) as model:
        caption = model.process(photo(), max_length=24).strip()
        assert caption and caption.casefold() != "an image", (
            "BLIP-2 returned fallback text"
        )


def test_musicgen_forward(monkeypatch):
    """Check the real conditional model without generating, saving or playing music."""
    import torch
    from src.models.music_generator import MusicGenerator
    from src.utils.config import config

    monkeypatch.setattr(config.models, "musicgen_model", weights("musicgen-small"))
    with (
        MusicGenerator(device=os.getenv("SONIFIER_TEST_DEVICE", "cpu")) as wrapper,
        torch.inference_mode(),
    ):
        model = wrapper.model
        inputs = wrapper.processor(
            text=["A flower in a garden"], return_tensors="pt", padding=True
        )
        decoder = model.config.decoder
        ids = torch.full(
            (decoder.num_codebooks, 1), decoder.pad_token_id, dtype=torch.long
        )
        logits = model(
            **inputs.to(model.device), decoder_input_ids=ids.to(model.device)
        ).logits
        assert logits.shape[0] == decoder.num_codebooks and torch.isfinite(logits).all()


def test_retrieval(tmp_path):
    from src.llm.settings import Settings
    from src.rag.index import search

    c = Settings(embedding_model=weights("all-MiniLM-L6-v2"))
    for query, topic in [
        ("reverberation", "Acoustics"),
        ("instrument piano", "Instruments"),
        ("rain at night", "Environment"),
    ]:
        hits = search(query, c, cache=tmp_path / "index.npz")
        assert hits and hits[0].metadata["topic"] == topic


def test_local_provider():
    from src.agents.orchestrator import interpret
    from src.llm.providers import provider
    from src.llm.schemas import Request
    from src.llm.settings import Settings

    c = Settings.load()
    if not c.llm_enabled or c.llm_provider != "ollama":
        pytest.skip("Explicitly enable local Ollama")
    assert provider("ollama", c).health()
    r = interpret(
        Request(
            mode="intelligent",
            caption="Rain on an empty street at night",
            mood_scores={"calm": 0.53, "dark": 0.42},
        ),
        c,
    )
    assert r.mode == "intelligent" and r.scene and not r.metrics["fallback"]
    if c.rag_enabled:
        assert r.sources
    if c.evaluation_enabled:
        assert r.evaluation


def test_selected_tool():
    """A live choice between retrieval and comparison, with no forced function."""
    from src.agents.tools import declarations, execute, registry
    from src.llm.providers import provider
    from src.llm.schemas import Request
    from src.llm.settings import Settings
    from src.rag.index import search

    c = Settings.load()
    if not (c.llm_enabled and c.llm_provider == "ollama" and c.rag_enabled):
        pytest.skip("Requires Ollama and local retrieval")
    req = Request(caption="Rain on a street", mood_scores={"calm": 0.61})
    candidates = registry(req, lambda query: search(query, c))
    tools = {
        name: candidates[name]
        for name in ("compare_semantic_alignment", "retrieve_knowledge")
    }
    client = provider("ollama", c)
    history = []
    reply = client.generate(
        "Choose one function for this request. Supply the required query string only.",
        "Find a reference passage explaining reverberation.",
        tools=declarations(tools),
    )
    assert reply.calls, "No function selected"
    name, args = reply.calls[0]
    result = execute(tools, name, args, history)
    print("Tool history", history)
    assert history[0]["success"] and name == "retrieve_knowledge"
    assert result and any(d["metadata"]["topic"] == "Acoustics" for d in result)
