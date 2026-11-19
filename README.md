# Isaac Lab demos

Showcase projects built with Isaac Lab. Browse them under `demos/`.

| Project | Demos |
| --- | --- |
| [Sharpa](demos/sharpa/) | Coffee preparation, RJ45 insertion and water pouring on a Flexiv arm with a Sharpa hand |

## Adding a project

Choose a name people will recognize, such as the robot or the name of the showcase. Keep demos together when they share a scene, robot configuration, or release schedule. An event can link to existing demos.

Start a new project under `demos/` with the Isaac Lab template generator's **External → Blank** option. Give it its own Isaac Lab commit, Python lockfile, and startup checks. Updating one project's dependencies leaves the others reproducible.

Submit changes by pull request. A startup check launches the documented entry point, advances one real simulation step, and checks the result. Validate the full sequence separately when changing choreography or success criteria.

This repository is internal. The first public release requires OSRB review. The BSD license covers the source code. Referenced simulation assets retain their respective licenses.
