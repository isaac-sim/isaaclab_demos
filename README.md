# Isaac Lab integrations

This repository contains Python projects built on Isaac Lab. Each project owns its `pyproject.toml`, source package, and documentation. The repository root is a uv workspace and does not build a Python package.

| Project | Contents |
| --- | --- |
| [demos/](demos/README.md) | The `isaaclab-demos` package: coffee, RJ45 insertion, water pouring, shared robot helpers, and the demo catalog and gallery. |

Future integrations, including Cosmos, can live in sibling project folders with their own `pyproject.toml` and package. Add each folder to `tool.uv.workspace.members` in the root `pyproject.toml`. Dependencies used only by an integration belong in that project's metadata. Add a project to the root `dev` dependency group only if it should be installed by default from the workspace root.

## Run the demos

The existing commands work from the repository root or from `demos/`:

```bash
uv run --locked isaaclab-demos list
uv run --locked isaaclab-demos gallery
uv run --locked isaaclab-demos run coffee --water
```

See the [demo guide](demos/README.md) for requirements, pinned Isaac Lab versions, renderer options, gallery downloads, and how to add a demo.

## Use the demos from an Isaac Lab checkout

The package name and imports remain `isaaclab_demos`. From the main Isaac Lab repository, run an example with that checkout's dependencies and source revision:

```bash
uv run --with-editable ../isaaclab_demos/demos python -m isaaclab_demos.coffee --water
```

Adjust the path if the repositories are not siblings. The same environment can import modules such as `isaaclab_demos.coffee` and `isaaclab_demos.robots`. Launch the simulator before imports that require simulator startup, following Isaac Lab's normal lifecycle.

For a persistent editable installation in an existing Isaac Lab environment:

```bash
uv pip install -e ../isaaclab_demos/demos
uv run --no-sync python -m isaaclab_demos.coffee --water
```

Use `--no-sync` to keep uv from removing the manually installed package. Running a module directly uses the current Isaac Lab checkout, which must support the demo's APIs. The `isaaclab-demos run` launcher instead continues to fetch and run the exact Isaac Lab commit in each demo's manifest.

## Build and check

```bash
uv lock --check
uv build --package isaaclab-demos --wheel
uv run --locked python demos/tools/check_demos.py
uv run --locked python demos/tools/test_pins.py
```

The source is [BSD-licensed](LICENSE). Asset licensing and release requirements are documented in the [demo guide](demos/README.md#assets-and-licensing).
