from pathlib import Path

import pytest


def test_switch(monkeypatch):
    app = pytest.importorskip("streamlit.testing.v1")
    path = Path(__file__).resolve().parents[1] / "web"
    monkeypatch.syspath_prepend(str(path))
    page = app.AppTest.from_file(str(path / "app.py")).run(timeout=15)
    assert not page.exception and page.radio[0].value == "Legacy"
    page.radio[0].set_value("Intelligent").run(timeout=15)
    assert not page.exception and page.selectbox[0].value == "ollama"
