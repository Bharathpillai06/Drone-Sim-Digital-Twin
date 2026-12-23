"""Exercise the local viewer from a directory outside the checkout."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener


def test_headless_viewer(tmp_path):
    launcher = Path(__file__).resolve().parents[2] / "app" / "sim_launcher.py"
    log = tmp_path / "viewer.log"
    client = build_opener(ProxyHandler({}))
    with log.open("wb") as stream:
        server = subprocess.Popen(
            [sys.executable, "-u", str(launcher), "--no-browser", "--port", "0"],
            cwd=tmp_path,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                output = log.read_text(encoding="utf-8", errors="replace")
                url = re.search(r"http://127\.0\.0\.1:\d+", output)
                if url:
                    break
                assert server.poll() is None, output
                time.sleep(0.05)
            else:
                raise TimeoutError(output)

            def get(path):
                with client.open(url.group() + path, timeout=5) as response:
                    return response.read()

            assert b"/vendor/three.module.js" in get("/")
            assert "tuttle-park" in json.loads(get("/scenes/index.json"))
            assert "origin" in json.loads(get("/scenes/tuttle-park/scene_meta.json"))
            assert json.loads(get("/api/pose")) is None
        finally:
            server.terminate()
            server.wait(timeout=5)
