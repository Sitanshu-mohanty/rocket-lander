"""Every page of the app renders without errors."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import rocket_lander.app

MAIN = Path(rocket_lander.app.__file__).with_name("main.py")
PAGES = ["home", "playground", "watch", "compare", "fly"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    app = AppTest.from_file(str(MAIN), default_timeout=120)
    if page != "home":
        app.switch_page(f"views/{page}.py")
    app.run()
    assert not app.exception, [e.value for e in app.exception]


def test_playground_shows_theory_notes_for_the_hover_hack():
    app = AppTest.from_file(str(MAIN), default_timeout=120)
    app.switch_page("views/playground.py")
    app.run()
    app.button_group(key="preset").set_value("hover_hack").run()
    assert any("reward hacking" in info.value for info in app.info)
