# Isaac Lab Cosmos server

The `isaaclab-cosmos-server` command serves Cosmos3-Nano-Sim-Transfer to Isaac Lab cameras. It runs in the public
Cosmos Framework's own environment, which has its own Python (3.13), Torch and CUDA, so it does not import Isaac Lab.
The camera client, [`isaaclab_cosmos_transfer`](../cosmos_transfer/README.md), connects to it through
[`isaaclab_neural_bridge`](../neural_bridge/README.md), over a Unix socket or TCP.

- `framework.py`: checkpoint loading and inference through Cosmos Framework, and the checks of Cosmos's settings.
- `worker.py`: the `isaaclab-cosmos-server` command, which serves the model with the neural bridge.
- `cli.py`: `python -m isaaclab_cosmos_server.cli status`, `offload` and `activate`, which inspect a running service
  or move its weights between host and GPU memory.
- `world_model.py`: the `isaaclab-cosmos-world-model-server` command, which serves a Cosmos3 `unified_v1` world model
  to [`isaaclab_neural`](../neural/README.md#cosmos3): each environment is a view, whose step resets it from a start
  image and prompt when its episode starts and predicts a chunk of frames from a chunk of normalized controls.

Install it into the Framework environment from a checkout of this repository; the neural bridge comes with it:

```bash
cd "$COSMOS_FRAMEWORK_ROOT"
uv run --no-sync uv pip install -e "$ISAACLAB_DEMOS_ROOT/packages/cosmos_server"
```

Installing and starting the server is described in the
[Cosmos Transfer camera integration guide](../cosmos_transfer/README.md#serve-cosmos), and for the world model in
[Cosmos3](../neural/README.md#cosmos3).
