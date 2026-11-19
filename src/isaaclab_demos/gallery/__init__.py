# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build a portable gallery from the installed demo manifests."""

import json
import shlex
import shutil
from contextlib import suppress
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from isaaclab_demos.catalog import Demo


def _media_url(demo_id: str, value: str, output: Path) -> str:
    """Resolve an HTTPS recording or copy a media file packaged beside the manifest."""
    url = urlsplit(value)
    if url.scheme == "https" and url.netloc:
        return value
    if not value or value in {".", ".."} or any(c in value for c in "/\\:?#"):
        raise ValueError(f"Expected an HTTPS URL or sibling media filename for {demo_id}, got {value!r}")
    source = files("isaaclab_demos") / demo_id.replace("-", "_") / value
    relative = Path("media", demo_id, value)
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return relative.as_posix()


def build(demos: list[Demo], output: Path) -> None:
    """Write static HTML, scripts, styles and local media into the requested directory."""
    output.mkdir(parents=True, exist_ok=True)
    cards = []
    for demo in demos:
        card = {key: demo[key] for key in ("id", "title", "description", "tags", "isaaclab_commit")}
        card["command"] = shlex.join(
            ["uv", "run", "--locked", "isaaclab-demos", "run", demo["id"], *demo.get("launch_args", [])]
        )
        for key in ("video", "poster"):
            if key in demo:
                card[key] = _media_url(demo["id"], demo[key], output)
        cards.append(card)

    assets = files(__package__)
    for name in ("gallery.css", "gallery.js"):
        (output / name).write_bytes((assets / name).read_bytes())
    # Escape the HTML raw-text delimiter even when a future description contains </script>.
    data = json.dumps(cards, ensure_ascii=False).replace("<", r"\u003c")
    template = (assets / "index.html").read_text(encoding="utf-8")
    marker = '<script type="application/json" id="demo-catalog">[]</script>'
    if template.count(marker) != 1:
        raise ValueError("Gallery template must contain one demo-catalog data element")
    (output / "index.html").write_text(template.replace(marker, marker.replace("[]", data)), encoding="utf-8")


def serve(demos: list[Demo], port: int) -> None:
    """Serve only the generated site on the local loopback interface."""
    with TemporaryDirectory(prefix="isaaclab-gallery-") as directory:
        build(demos, Path(directory))
        handler = partial(SimpleHTTPRequestHandler, directory=directory)
        with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
            print(f"Open http://127.0.0.1:{server.server_port}/ to browse the demos. Press Ctrl+C to stop.", flush=True)
            with suppress(KeyboardInterrupt):
                server.serve_forever()
