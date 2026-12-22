# Isaac Lab neural bridge

Connects Isaac Lab to a model that runs in its own process and Python environment, for example a model that needs
another Torch version. Both processes install this package; it imports neither Isaac Lab nor a model framework. It
uses NumPy, lazy-loader and Warp, which the pinned Isaac Lab environment provides on one side and the model's server
package lists on the other.

On Linux, run the client and model service under the same user account when using a Unix socket. The client checks
the service's user ID before sending data.

- `protocol.py`: bounded messages, endpoints (`unix:///path` or `tcp://host:port`), and one-shot requests.
- `ipc.py`: GPU buffers and events shared between the two processes on one Linux machine, through Warp's CUDA IPC.
- `client.py`: `BridgeSession`, one generation session from the Isaac Lab side: it connects, chooses CUDA IPC or
  the socket, sends each step's controls and returns the generated images on the controls' device.
- `server.py`: `serve(model, endpoint)`, the resident service loop. It keeps the model loaded between sessions, runs
  it on one inference thread, and passes each session's model settings to the model, which checks them.

A served model has a `capabilities` dictionary, which clients read with `status` (the service reads `device`,
`max_chunk_frames` and `control` from it), and `warmup()`, `open_stream(num_views=, seeds=, height=, width=, **settings)`
and `close()`. Its stream has `step(controls, reset_rows, seeds, **episode)` and `close()`. Controls are uint8 images
unless the model declares the shape and type of a control frame in `capabilities["control"]`, such as a world model's
float32 actions; a world model also receives the start images of the views that reset as `reset_images`.

The Cosmos Transfer model and the Cosmos3 world model are served through it by
[`isaaclab_cosmos_server`](../cosmos_server/README.md); see the
[Cosmos Transfer camera integration guide](../cosmos_transfer/README.md) and [Cosmos3](../neural/README.md#cosmos3).

## TCP setup

All TCP endpoints require mutual TLS, including loopback and forwarded ports. Upgrade both ends together.
In each process (including the status CLI), set these environment variables to PEM file paths.

- `ISAACLAB_BRIDGE_CA` trusts the issuer of the **peer's** certificate. Use a dedicated CA limited to this
  service and authorized clients. Every trusted client can control the service, including shutdown.
- `ISAACLAB_BRIDGE_CERT` contains this process's certificate and intermediate chain.
- `ISAACLAB_BRIDGE_KEY` contains its matching private key. Restrict read access to the process owner.

Use distinct client and server identities with the appropriate TLS usage. The server certificate must match
the endpoint host, including an IP subject alternative name for an IP endpoint such as `127.0.0.1`.
Keep listeners on loopback. A TCP tunnel must terminate at a TLS listener. Private Unix sockets need no TLS setup.
The TCP tests use the OpenSSL command line to generate temporary credentials.
