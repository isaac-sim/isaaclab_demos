# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Both frozen-encoder loaders name the DINOv3 License before they download anything. No download, no simulator."""

import pytest

pytest.importorskip("isaaclab_fovi", reason="needs the fovi extra")
pytest.importorskip("fovi.models.dinov3", reason="The encoder needs the fovi library's model dependencies.")

import huggingface_hub  # noqa: E402
from isaaclab_fovi.sensors import FoveatedCameraCfg  # noqa: E402

from isaaclab_demos.foveated_camera.dinov3_license import DINOV3_LICENSE_URL  # noqa: E402
from isaaclab_demos.foveated_camera.encoder import (  # noqa: E402
    FOVI_DINOV3_CHECKPOINT,
    FOVI_DINOV3_REVISION,
    load_fovi_dinov3,
)
from isaaclab_demos.foveated_camera.so101_place_vial.learning.dino import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_REVISION,
    load_backbone,
)


class Downloaded(Exception):
    pass


def _refuse_download(repo_id: str, *, revision: str) -> str:
    raise Downloaded(repo_id, revision)


@pytest.mark.parametrize(
    ("load", "checkpoint", "revision"),
    [
        (
            lambda: load_fovi_dinov3(FoveatedCameraCfg(prim_path="/World/Camera", foveated_res=128), "cpu"),
            FOVI_DINOV3_CHECKPOINT,
            FOVI_DINOV3_REVISION,
        ),
        (lambda: load_backbone(DEFAULT_CHECKPOINT, DEFAULT_REVISION), DEFAULT_CHECKPOINT, DEFAULT_REVISION),
    ],
    ids=["microduck", "so101"],
)
def test_a_load_names_the_dinov3_license_before_it_downloads(monkeypatch, capsys, load, checkpoint, revision):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _refuse_download)
    with pytest.raises(Downloaded):
        load()
    notice = capsys.readouterr().out
    assert f"{checkpoint}@{revision} is built on Meta's DINOv3" in notice
    assert DINOV3_LICENSE_URL in notice
