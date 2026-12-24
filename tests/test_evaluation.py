from src.evaluation.benchmark import benchmark

from src.llm.settings import Settings


def test_benchmark(tmp_path):
    case = {
        "id": "a",
        "kind": "synthetic",
        "request": {"caption": "lake", "mood_scores": {"calm": 0.8}},
    }
    rows = benchmark([case], Settings(), tmp_path)
    assert "mood_accuracy" not in rows[0]
    assert {p.suffix for p in tmp_path.iterdir()} == {".json", ".md", ".csv"}


def test_all_strategies(monkeypatch, tmp_path):
    from src.agents import orchestrator
    from src.llm.providers import Reply
    from src.llm.schemas import Document, Scene
    from src.rag import index

    scene = Scene(
        scene_summary="lake",
        primary_emotion="calm",
        secondary_emotions=[],
        visual_elements=["lake"],
        environment="lake",
        energy_level=0.5,
        user_preferences_applied=[],
        contextual_tags=[],
        confidence=0.6,
        brief_explanation="Still water",
    )

    class Model:
        def generate(self, *args, **kwargs):
            return Reply(scene.model_dump_json(), inputs=15, outputs=30)

    monkeypatch.setattr(orchestrator, "provider", lambda *_: Model())
    monkeypatch.setattr(
        index,
        "search",
        lambda *_: [
            Document(id="one", source="s", text="water", score=0.8, metadata={})
        ],
    )
    c = Settings(
        llm_enabled=True,
        rag_enabled=True,
        rag_top_k=2,
        llm_model="example",
        pricing_model="example",
        price_input_per_million=1,
        price_output_per_million=1,
    )
    rows = benchmark(
        [
            {
                "id": "one",
                "kind": "synthetic",
                "request": {"caption": "lake", "mood_scores": {"calm": 0.7}},
                "labels": {"mood": "calm", "relevant_ids": ["one"]},
            }
        ],
        c,
        tmp_path,
        True,
    )
    assert len(rows) == 6 and rows[-1]["precision_at_k"] == 0.5
    assert rows[-1]["recall_at_k"] == 1 and rows[-1]["estimated_cost"] == 45 / 1_000_000
    assert all(r["mood_accuracy"] == 1 and not r["error"] for r in rows)
