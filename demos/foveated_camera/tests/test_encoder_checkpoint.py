# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Where the frozen encoder's checkpoint comes from: a pinned repository or a FOVI run folder. No download."""

import httpx
import huggingface_hub
import pytest
from huggingface_hub.errors import RepositoryNotFoundError

from isaaclab_demos.foveated_camera.encoder_checkpoint import encoder_folder

REPOSITORY = "fovi-pytorch/fovi-dinov3"
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _refuse_download(repo_id: str, *, revision: str) -> str:
    raise AssertionError("a run folder must not be downloaded")


def test_a_run_folder_is_read_where_it_is(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _refuse_download)
    assert encoder_folder(str(tmp_path), None) == tmp_path
    assert f"{tmp_path} is built on Meta's DINOv3" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("checkpoint", "revision"),
    [
        # A repository without its commit would follow the repository's branch.
        (REPOSITORY, None),
        # A run folder has no commit; one given with it is a mistake.
        ("/runs/fovi-dinov3", COMMIT),
        # A relative folder would depend on where the run starts.
        ("runs/fovi-dinov3", None),
    ],
)
def test_a_source_and_its_revision_must_agree(checkpoint, revision):
    with pytest.raises(ValueError, match="revision=null"):
        encoder_folder(checkpoint, revision)


def test_a_missing_run_folder_is_refused_without_a_download(monkeypatch, tmp_path):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _refuse_download)
    with pytest.raises(FileNotFoundError, match="is not a FOVI training run's folder"):
        encoder_folder(str(tmp_path / "no-run"), None)


def test_an_unreadable_repository_points_to_pretraining_with_fovi(monkeypatch):
    """A private or unreleased repository answers 401 to an account that cannot read it."""

    def snapshot_download(repo_id: str, *, revision: str) -> str:
        request = httpx.Request("GET", f"https://huggingface.co/api/models/{repo_id}")
        raise RepositoryNotFoundError("401", response=httpx.Response(401, request=request))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    with pytest.raises(RuntimeError, match="not public yet.*pretrain one with FOVI"):
        encoder_folder(REPOSITORY, COMMIT)
