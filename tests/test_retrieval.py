import pytest

from src.llm.settings import Settings


def test_index(tmp_path):
    pytest.importorskip("faiss")
    from src.rag.index import search

    class Encoder:
        def __init__(self):
            self.seen = []

        def encode(self, strings):
            self.seen.extend(strings)
            return [[1, 0] if "rain" in s else [0, 1] for s in strings]

    e = Encoder()
    path = tmp_path / "guide.md"
    path.write_text("## Sky\nrain\n## Ground\nsand")

    def run():
        return search("rain", Settings(), tmp_path, tmp_path / "cache.npz", e)

    assert [d.id for d in run()] == ["guide-sky-0"]
    run()
    assert len(e.seen) == 4
    path.write_text("## Sky\nrain storm\n## Ground\nsand")
    assert run()[0].text == "rain storm" and len(e.seen) == 6
