# Isaac Lab demos

Event and showcase demos built with Isaac Lab. Each directory in `batches/` is independently installable and pins the Isaac Lab revision used for that batch.

[Run the Sharpa demos](batches/sharpa/README.md) for coffee preparation, RJ45 insertion and water pouring.

## Contributing a batch

Start from the Isaac Lab template generator's **External → Blank** project. Keep the demos, their shared assets and controllers, and their startup checks in the batch. Add a Git submodule for the validated upstream Isaac Lab commit, use its relative path for the generated uv sources, and commit the batch's lockfile. A future GTC or holiday batch can then use a different Isaac Lab revision.

Submit changes by pull request. Each demo should start through its documented entry point and advance one real simulation step on its supported backend. Record full-sequence validation separately when changing choreography or success criteria.

This repository is internal. The first public release requires OSRB review. The BSD license covers the source code. Referenced simulation assets retain their respective licenses.
