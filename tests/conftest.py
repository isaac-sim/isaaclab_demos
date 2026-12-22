# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Test identities for the neural bridge."""

import subprocess

import pytest


@pytest.fixture(scope="session")
def bridge_identity(tmp_path_factory):
    return _identity(tmp_path_factory.mktemp("bridge"))


@pytest.fixture
def unrelated_certificate(tmp_path):
    return _identity(tmp_path)[0]


def _identity(directory):
    cert, key = directory / "localhost.crt", directory / "localhost.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=localhost",
            "-addext",
            "subjectAltName=IP:127.0.0.1,DNS:localhost",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ],
        check=True,
        capture_output=True,
    )
    return cert, key


@pytest.fixture
def bridge_tls(bridge_identity, monkeypatch):
    cert, key = bridge_identity
    monkeypatch.setenv("ISAACLAB_BRIDGE_CA", str(cert))
    monkeypatch.setenv("ISAACLAB_BRIDGE_CERT", str(cert))
    monkeypatch.setenv("ISAACLAB_BRIDGE_KEY", str(key))
