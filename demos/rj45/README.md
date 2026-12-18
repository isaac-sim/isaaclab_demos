# Sharpa RJ45

Non-RL manager-based environment with a Rizon 4s / Sharpa hand, two sockets,
a spring-clip connector and a VBD cable. One end is fixed; the loose end starts
physically grasped. The example inserts, releases, regrasps, presses the clip and
extracts in one continuous simulation.
NewtonGL shows one rack. Kit and Newton RTX show the full data center.

```bash
uv run --locked isaaclab-demos run rj45
uv run --locked isaaclab-demos run rj45 --smoke
uv run --locked isaaclab-demos run --extra ovrtx rj45 --viz newton_rtx
uv run --locked isaaclab-demos run --extra isaacsim --extra video rj45 --viz kit --video
```

The default run succeeds after the complete insertion and extraction. `--smoke`
starts the same scene and succeeds after one controller step with finite observations.

## Recording

`--video` uses the standard recorder. `--failure_tail_s 8` keeps recording after
a controller fault without bypassing its guards. The demo runs the complete
sequence without teleporting the robot or connector or resetting the handoff.
