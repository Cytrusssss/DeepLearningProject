from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT, needs_model

TIMEOUT = 180


def run(page: str) -> AppTest:
    return AppTest.from_file(str(ROOT / "views" / page), default_timeout=TIMEOUT).run()


@needs_model
def test_diagnose_empty_state():
    at = run("diagnose.py")
    assert not at.exception
    assert any("Choose a photo" in i.value for i in at.info)
    assert at.button[0].disabled


def test_insights_renders_with_builtin_values():
    at = run("insights.py")
    assert not at.exception
    assert len(at.metric) == 4


def test_about_renders():
    at = run("about.py")
    assert not at.exception
    assert any("Limitations" in s.value for s in at.subheader)


@needs_model
def test_diagnose_sample_flow_shows_result_and_cam(tmp_path, monkeypatch):
    from cassava_demo import config
    from conftest import make_image

    folder = tmp_path / config.CLASS_FOLDERS[3]
    folder.mkdir()
    make_image((500, 400), seed=3).save(folder / "a.jpg")
    monkeypatch.setattr(config, "SAMPLES_DIR", tmp_path)

    at = run("diagnose.py")
    assert not at.exception
    use = [b for b in at.button if b.key and b.key.startswith("sample_")]
    assert len(use) == 1
    use[0].click()
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert any("Confidence" in m.label for m in at.metric)
    assert any("Ground truth" in (s.value or "") for s in list(at.success) + list(at.warning))

    next(t for t in at.toggle if t.key == "show_cam").set_value(True)
    at.run(timeout=TIMEOUT)
    assert not at.exception

    next(t for t in at.toggle if t.key == "tta").set_value(False)
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert at.session_state["prediction"].tta is False

    next(b for b in at.button if b.label.startswith("Clear")).click()
    at.run(timeout=TIMEOUT)
    assert at.session_state["image"] is None and at.session_state["prediction"] is None
