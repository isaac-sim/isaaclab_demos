# Water pouring

A Rizon 4s arm with a Sharpa hand grasps the Utah teapot by its handle and pours simulated MPM water into a bowl during a 25 cm rise. The grasp and motion are scripted; the complete sequence checks how much water the bowl keeps. A full run takes about 12 minutes on an RTX PRO 6000 and prints nothing while it simulates; `--max_steps` shortens it.

```bash
uv run --locked isaaclab-demos run water-pouring
uv run --locked isaaclab-demos run water-pouring --fill_level 1.0 --fluid_render_mode surface
```

The robot USD and its textures download and are verified the first time the demo runs. To use a bundle you already have, set `ISAACLAB_FABRICS_SIM_RIZON_SHARPA_ROOT` to its directory.

The teapot is based on the historic Utah Teapot developed at the University of Utah. [Model terms and attribution](licenses/utah-teapot-license.txt)

## Options

Pass options after the demo ID; `--help` lists them all.

| Option | Default | What it does |
| --- | --- | --- |
| `--max_steps N` | the full sequence | Stop after `N` simulation steps; a negative value runs forever. |
| `--fill_level F` | `0.7` | Water line as a fraction of the teapot height; `1.0` fills it to the brim. |
| `--fluid_render_mode` | `particles` | Show the water as `particles`, a reconstructed `surface`, or `both`. |
| `--voxel_size M` | `0.003` | MPM grid voxel size in meters. |
| `--grid_type` | `sparse` | `sparse` is the fastest and can be captured in a CUDA graph; `fixed` preallocates a padded grid. |
| `--disable_cuda_graph` | off | Turn off Newton CUDA graph capture. |
| `--container_usd PATH` | the Utah teapot | USD asset of the container the hand pours from. |

The demo uses the Newton GL visualizer.
