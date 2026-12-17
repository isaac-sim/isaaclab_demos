# Asset licenses and notices

The root [asset inventory](../../../ASSET_NOTICES.md) maps every listed asset to
its source path, referring files and applicable terms. This directory follows
[Isaac Lab's asset-license layout](https://github.com/isaac-sim/IsaacLab/tree/25445280125c35743b1b5762c72d872c27c744db/docs/licenses/assets).
It records existing terms; it does not license unresolved content.

## License texts

The following six texts are copied verbatim from Isaac Lab revision
`25445280125c35743b1b5762c72d872c27c744db`:

| File | License / covered component |
| --- | --- |
| [franka-license.txt](franka-license.txt) | Apache-2.0 — Franka models |
| [shadow-hand-license.txt](shadow-hand-license.txt) | Apache-2.0 — Shadow Robot Company |
| [unitree-license.txt](unitree-license.txt) | BSD-3-Clause — Unitree G1 source |
| [unitree-h2-license.txt](unitree-h2-license.txt) | BSD-3-Clause — Unitree H2 source |
| [sharpa-wave-license.txt](sharpa-wave-license.txt) | Apache-2.0 — Sharpa Wave source |
| [utah-teapot-license.txt](utah-teapot-license.txt) | University of Utah model terms and attribution |

Additional texts retain their original content from package-local notices or the
sources below. Package-local copies are intentionally retained for package use.

| File | Source / scope |
| --- | --- |
| [conveyor-belt-license.txt](conveyor-belt-license.txt) | CC BY 4.0; same as `packages/conveyor_franka/licenses/`; hosted Isaac Sim 6.1 `Props/Conveyors/LICENSE` |
| [simready-kitchen-assets-license.txt](simready-kitchen-assets-license.txt) | CC BY 4.0; same as `demos/water_pouring/licenses/`; hosted island/bowl notices |
| [microduck-models-license.md](microduck-models-license.md) | Pollen Robotics mesh license/attribution; source and legal-code links inside; Apache text remains in the package |
| [cc-by-nc-sa-4.0-license.txt](cc-by-nc-sa-4.0-license.txt) | Full CC BY-NC-SA 4.0 legal code from [Creative Commons](https://github.com/creativecommons/legalcode/blob/4d2de083a6dcc5095ed1a30885bc48f868b9bb55/by-nc-sa_4.0.txt); applies where the source notice identifies that license; trailing whitespace normalized, wording unchanged |
| [openmdw-license.txt](openmdw-license.txt) | [OpenMDW-1.1](https://github.com/OpenMDW/openmdw/blob/b26b32b34ad2edcc29a7707abb68dcfb25a538c1/1.1/LICENSE.OpenMDW-1.1), as declared by the pinned Cosmos model card |
| [coffee-props-license.txt](coffee-props-license.txt) | BSD-3-Clause; [coffee bundle LICENSE](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Environments/RizonSharpaCoffee/LICENSE); excludes separately noticed robot/kitchen |
| [newton-license.txt](newton-license.txt) | Apache-2.0; [Newton license at the connector revision](https://github.com/newton-physics/newton/blob/c2ca70bec5998062b0b2d35869865cbe3a49feee/LICENSE.md); connector has no embedded file notice |
| [dinov3-license.txt](dinov3-license.txt) | [Foveated encoder LICENSE.md](https://huggingface.co/fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k/blob/086795d40fe1c1ef8ecb973946f057183d537ec8/LICENSE.md) |
| [gr00t-license.txt](gr00t-license.txt) | [Apple policy LICENSE](https://huggingface.co/nvidia/GR00T-N1.7-AppleToPlate-cosine40k-checkpoint-15000/blob/main/LICENSE); current guide has no revision pin |

## Component notices and unresolved terms

| Notice | Scope |
| --- | --- |
| [fabrics-sim-notice.txt](fabrics-sim-notice.txt) | Proprietary robot source, digest and original-example approval limits |
| [fabrics-sim-coffee-notice.txt](fabrics-sim-coffee-notice.txt) | Verbatim [coffee robot NOTICE](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Environments/RizonSharpaCoffee/Robot/NOTICE) |
| [replicator-kitchen-notice.txt](replicator-kitchen-notice.txt) | Verbatim [collected kitchen NOTICE](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Environments/RizonSharpaCoffee/Kitchen/NOTICE) |
| [nvidia-scenery-notice.txt](nvidia-scenery-notice.txt) | Scenery, props, scans and material payloads without established individual terms |
| [apple-plate-notice.txt](apple-plate-notice.txt) | Apple source-mesh evidence and modified HOT3D plate terms |
| [ycb-notice.txt](ycb-notice.txt) | YCB source-model attribution; hosted conversion gap |
| [gb300-notice.txt](gb300-notice.txt) | NVIDIA attribution, CC BY 4.0 declaration and precise revision caveat |
| [models-notice.txt](models-notice.txt) | Cosmos, GR00T, VAE, encoder, walking policy and user-supplied checkpoints |
| [media-notice.txt](media-notice.txt) | Recordings, posters, guide images and unresolved input/output rights |

Keep exact upstream license texts unchanged. Record interpretation, provenance and
scope in this index or a separate notice. Changes to assets require updating the
root inventory and any package-local copies of the affected license.
