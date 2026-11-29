# Isaac Lab neural backend (world models)

The `isaaclab_neural` package lets a learned **world model** replace the physics engine. A task keeps its ordinary
articulation and cameras; the world model supplies the joint state and the camera frames through the same interfaces.

```text
Policy / trainer  ->  Task  ->  Isaac Lab  ->  NeuralManager  ->  WorldModel
```

The world model only generates images. The manager keeps each environment's joint state itself (the reset record's
state at reset, then the last joint target), so joint observations and actions behave as on a physics backend.

Isaac Lab loads a physics backend's assets from the package `isaaclab_<backend name>`, so this one is
`isaaclab_neural`. Isaac Lab and its dependencies come from the Isaac Lab environment the demo pins.

## Components

| Component | Role |
| --- | --- |
| `NeuralCfg` | `PhysicsCfg` selected as the task's `physics=` preset. Holds the model configuration and the reset records. |
| `NeuralManager` | Physics backend (`backend_name = "neural"`). Buffers one joint target per step, calls the model once per chunk, and keeps the predicted frames of each view. |
| `WorldModel` | Abstract model: `spec()`, `reset()`, `write()`, `step()`, `close()`. |
| `NeuralRendererCfg` | Selected as a camera's `renderer_cfg`, with the model view the camera shows. Copies that view's frames into the camera, including its frame history. |
| `FrameHistoryCameraCfg` | Isaac Lab's camera with a frame history: its data also keeps the last `frame_history_length` frames of each output, which the world-model renderer fills with each chunk. |
| `Articulation` | Virtual articulation. Shares the manager's joint state and targets, so the task's joint observation and action terms work unchanged. Its reset starts an episode from a reset record. Everything that needs a body raises. |
| `at_chunk_boundary` | Termination term that lets a condition fire only where environments can reset. |
| `Cosmos3Cfg`, `Cosmos3Model` | Client of the Cosmos3 world-model service (`isaaclab_neural.models.cosmos3`). |
| `HydraModelCfg`, `HydraWorldModel` | Optional adapter of the standalone `hydra-sim` package, consuming simulated masks/tracks and predicting RGB-D. |

## Use a model beside physical simulation

`NeuralManager` can manage a model while the scene keeps its physical backend. Construct
it with a `NeuralCfg` and reset manifest, then call
`manager.bind(num_envs, num_joints, device="cuda:0", inputs=buffers)` without attaching
it to a simulation context. It advances on its model's frame clock. The physical
simulation keeps its own timestep and lifecycle.

`buffers` names additional tensor inputs declared by `WorldModelSpec.inputs`. Each
tensor has one row per environment on the manager's device. Fill these buffers in
place before the final step of each chunk; the manager passes them through
`WorldModel.write` before prediction. Built-in joint inputs remain manager-owned,
and missing, unused or incompatible external buffers are rejected at binding.
Read generated chunks through `manager.frames(view, output).frames` and close the
manager when finished. This standalone use does not select a new scene backend.

The [Hydra drawer demo](../../demos/hydra_sim/README.md) uses this path with
`HydraWorldModel(WorldModel)`, while Newton advances Franka at 400 Hz. The optional
`hydra-sim` lightweight client is installed separately; its model worker runs in
the pinned inference environment. `condition_buffers` allocates fixed anchor/chunk
inputs, and `write_condition` fills validated 16-frame chunks. The adapter supports
one environment/view, 24 Hz, 480×832, and RGB plus metric depth. It uses the existing
reset/seed interface and preserves weights across episode resets. The neural
renderer still binds to a scene using `NeuralCfg`; this demo reads frame buffers
directly beside its Newton backend.

## Using a task's configuration

The task declares an `ArticulationCfg` and a `FrameHistoryCameraCfg` (`isaaclab_neural.sensors`) as it would declare
a camera for a physics backend, and selects the world model with `NeuralCfg(model_cfg=..., reset_manifest=...)` and
`NeuralRendererCfg()`. The camera needs `frame_history_length` equal to the model's chunk length and the model's
image size.

- **Views**: a model predicts one or more named camera views (`WorldModelSpec.views`). Each world-model camera shows
  one of them, set with `NeuralRendererCfg(view=...)`; for a model with one view, `view` can stay `None`. Several
  cameras of a multi-view model each select their own view.
- **Outputs**: a model predicts one or more camera outputs per view (`WorldModelSpec.outputs`, default `("rgb",)`),
  named as camera data types. A camera requests them in `data_types`, and `NeuralRendererCfg.outputs` declares their
  layout, RGB by default; for depth, for example, add `RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32)`.
- **Joints and limits** come from the spawned USD asset (a URDF spawner converts to USD): the movable joints in
  traversal order, or in the order of `ArticulationCfg.joint_ordering`, which must match the reset records. Joint
  limits are read from the USD, and `soft_joint_pos_limit_factor` applies as usual. Movable joints are revolute or
  prismatic; a joint with several axes, such as a spherical or D6 joint, raises.
- **Observations and actions**: `joint_pos` terms read the joint state and `JointPositionAction` writes the target.
  Velocity and effort targets, poses, forces and physical properties raise `NotImplementedError`.
- **Resets**: `Articulation.reset`, which the scene calls before the reset events, samples a reset record (`image`,
  `state`, `prompt`, `split` in the JSON manifest) and starts the episode from it: the record's start image becomes
  the camera's frames (`image` is a path, `{view: path}`, or `{view: {output: path}}` with `.npy` arrays for outputs
  other than RGB), and its joint state the joint state and the default joint position. The model restarts the
  environment from the record's image and prompt at the end of the next chunk, before it predicts that chunk.

  The standard `reset_joints_by_offset` and `reset_joints_by_scale` events therefore start from the record; a non-zero
  range moves the joints away from the start image the model sees, so randomize through the records instead.
  `reset_scene_to_default`, the default reset event, also resets the root pose, which the world model does not have,
  so a task replaces the default event configuration. Training samples records at random; other splits visit them in
  order. `envs_per_reset_record` consecutive environments share a record (default 1); a group-relative algorithm such
  as GRPO sets it to its group size so that a group compares rollouts of one scene.
- **Device**: joint state, targets, frames and the start images of the split's records stay on the simulation device.
  Resets and the steps inside a chunk read nothing back to the host. The step that ends a chunk, which waits for the
  model anyway, reads which environments reset, since the records' prompts are host strings.

## Timing

A model predicts `chunk_length` frames from `chunk_length` joint targets. Use `sim.dt = 1 / fps` and a `decimation`
that divides the chunk length; with `decimation = 1`, one environment step is one frame. The model runs on the step
that completes a chunk, and the frames of a chunk arrive together, so a reward on them is paid in that step.

Isaac Lab resets an environment in any step in which a termination fires, but the model can only restart between
chunks, so a reset in the middle of a chunk raises when the chunk ends. Run every termination, the time-out too,
through `at_chunk_boundary`, with the condition and its parameters as the term's parameters:

```python
done = DoneTerm(func=at_chunk_boundary, params={"term": my_condition, "term_params": {...}})
time_out = DoneTerm(func=at_chunk_boundary, params={"term": mdp.time_out}, time_out=True)
```

- The condition is judged on the step that completes a chunk. A condition that stays true, such as a success, a
  failure or the time limit, is caught at the next boundary, at most one chunk late; one that holds only briefly
  inside a chunk is missed.
- Episodes can therefore have any length, including the random first episode lengths some trainers use (rsl_rl's
  `init_at_random_ep_len`).
- Each environment resets at its own next boundary; it does not wait for the others.

## Add a world model

Implement the `WorldModel` interface, subclass `ModelCfg` and set its `class_type`. The manager builds the model as
`class_type(cfg, num_envs, device)` with the simulation device, and the model keeps what it needs of those:

| Method | Responsibility |
| --- | --- |
| `spec()` | Chunk length, frame rate, image size, the largest number of environments, the inputs it needs, and the names of the views and outputs. |
| `reset(env_ids, images, prompts, seeds)` | Restart the selected environments (host lists) from their start frames, `{view: {output: (K, H, W, C)}}`. Called right before `step()`, for the environments that reset since the last chunk. |
| `write(name, value)` | Set one of the inputs the spec lists, named by `WorldModelAttribute`: the chunk's joint targets `(N, T, J)` (`JOINT_TARGETS`) or the joint state before the chunk `(N, J)` (`START_JOINT_STATE`). Called before every `step()`. |
| `step()` | Predict the next chunk from the inputs written, as frames `{view: {output: (N, T, H, W, C)}}`. |
| `close()` | Release resources. |

Frames and inputs are torch tensors on the device. Each written input is the manager's buffer, reused for the next
chunk, so a model that keeps it copies it. A new input needs the backend to provide it as a `WorldModelAttribute`;
the manager rejects a model whose spec needs one it does not provide. Construction is cheap; load the weights on the
first call.

## Cosmos3

Cosmos3 runs in its own process, in the Cosmos Framework's environment, so the Isaac Lab environment does not install
the Framework. `Cosmos3Model` is the client: it reads the chunk length, frame rate and image size from the service,
sends start images and controls, and receives frames. Both connect through the
[neural bridge](../neural_bridge/README.md), which also serves Cosmos Transfer: the service is a bridge model whose
views are the environments and whose controls are float32 actions.

The service is `isaaclab-cosmos-world-model-server` of [`isaaclab_cosmos_server`](../cosmos_server/README.md). In a
server terminal, create the Framework environment at commit `3a84cd3b67f60520f523e184fa7b82011bc75cb4` of
[cosmos-framework](https://github.com/NVIDIA/cosmos-framework), install the server package into it, which brings the
neural bridge, and start the service with a `unified_v1` checkpoint. The Framework commands run uv 0.11.29 through
`uvx`, which this Framework commit needs:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uvx --from uv==0.11.29 uv sync --locked --all-extras --group=cu130-train
uvx --from uv==0.11.29 uv run --no-sync uv pip install --editable "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
export LD_LIBRARY_PATH=
uvx --from uv==0.11.29 uv run --no-sync isaaclab-cosmos-world-model-server --checkpoint "$COSMOS3_CHECKPOINT"
```

Wait for `Cosmos3 world model ready at ...`, then run the task in the Isaac Lab environment. A task selects the model
with `NeuralCfg(model_cfg=Cosmos3Cfg(joint_mapping=...))`. `Cosmos3Model.step` converts joint targets to 59
normalized controls with the task's `JointMappingCfg`, so the robot description and the normalization stay with the
task.

The service's `--mode window` (default) serves any number of environments, one after the other; `--mode session`
serves one. With the service on the same machine and a GPU this process can access directly, chunks stay on the GPU
(CUDA IPC, Linux); otherwise they go through the socket, which carries at most 16 environments. `Cosmos3Cfg.transport`
forces either one.

## Tests

The tests in `tests/neural/` use a fake model, with no weights, GPU or simulation app:

```bash
uv run --locked python tools/run_tests.py cube-reorient tests/neural -q
```
