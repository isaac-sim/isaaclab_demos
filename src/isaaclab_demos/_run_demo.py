# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the installed demo package inside its isolated Isaac Lab interpreter."""

import runpy
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


if __name__ == "__main__":
    # Load only this package from the catalog installation. All other imports use the pinned environment.
    spec = spec_from_file_location("isaaclab_demos", Path(__file__).with_name("__init__.py"))
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)

    module = sys.argv.pop(1)
    runpy.run_module(module, run_name="__main__", alter_sys=True)
