# Isaac Lab demos

Runnable robotics showcases built with Isaac Lab. Each directory under `demos/` is an installable Python project. Related demos share a robot or scene, an Isaac Lab revision, and a Python environment. Each project can upgrade Isaac Lab on its own schedule.

| Project | What you can run |
| --- | --- |
| [Sharpa](demos/sharpa/) | A Flexiv arm with a Sharpa hand scoops and stirs coffee, inserts and removes an RJ45 plug, and pours water from a teapot. |

## Run a demo

Start in the repository root on a Linux machine with uv, an NVIDIA GPU, and a CUDA 13-compatible driver.

```bash
git submodule update --init demos/sharpa/IsaacLab
cd demos/sharpa
uv run --locked sharpa-coffee --water
```

Git checks out the tested Isaac Lab commit. uv installs the versions from the project's `uv.lock` and starts the demo. The first launch fetches the scene assets. [All three Sharpa commands and startup checks](demos/sharpa/README.md)

## Add a demo to Sharpa

Add the demo under `demos/sharpa/src/isaaclab_sharpa/`, register its launch command in `[project.scripts]`, and add a one-step GPU check to the Sharpa workflow. For example, `sharpa-coffee` calls `main()` in `coffee/__main__.py`. A fourth Sharpa demo can reuse the existing robot configuration, Isaac Lab submodule, and lockfile. [Command definitions](demos/sharpa/pyproject.toml) · [GPU workflow](.github/workflows/sharpa.yml)

## Start a new showcase project

Use the Isaac Lab template generator once when a showcase needs its own package or dependencies.

1. From the Isaac Lab checkout you want to use, run `uv run isaaclab --new`. Select **External**, choose a temporary parent directory, enter a Python package name and author, and select **Blank** for the initial content. The generator creates an installable `src/` package, a `pyproject.toml`, an empty task package, and development tooling.
2. Bring the package, license, and packaging files into `demos/<showcase>/`. The generator initializes its own Git repository, so leave its `.git/` in the temporary directory. Add Isaac Lab as a submodule in the new project and check out the commit you intend to support. Update the generated `[tool.uv.sources]` paths to point to that local `IsaacLab/` directory and its packages.
3. For a standalone demo, define the launch command in `[project.scripts]`. Sharpa omits the generated task-discovery entry point because its commands launch directly. Add the demo code, run `uv lock`, and commit the lockfile and submodule pin. Add a GPU startup check that invokes each command, advances one real simulation step, and checks for finite state. When changing the motion or success criteria, validate the full sequence as well.

Submit changes by pull request. An event such as GTC can link to an existing showcase or add a project for new demos. [Upstream template generator guide](https://github.com/isaac-sim/IsaacLab/blob/892354c283df78fabf2ff4661902a3a1504b3c82/docs/source/developer-tools/template_generator.rst)

This repository is internal. The first public release requires OSRB review. The BSD license covers the source code. Referenced simulation assets retain their original licenses.
