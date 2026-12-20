"""Start the Streamlit server with the app's theme."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from rocket_lander.app.theme import STREAMLIT_THEME

MAIN = Path(__file__).with_name("main.py")


def launch(port: int = 8501, open_browser: bool = True) -> None:
    options = {
        **STREAMLIT_THEME,
        "server.port": str(port),
        "server.headless": str(not open_browser).lower(),
        "browser.gatherUsageStats": "false",
        "server.address": "localhost",
    }
    args = [f"--{key}={value}" for key, value in options.items()]
    print(f"Rocket Lander Playground on http://localhost:{port}  (Ctrl+C to stop)")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(MAIN), *args], check=False)
