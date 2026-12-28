# How we build Image to Lottie

A designer has approved an illustration. They want the camera to drift gently, the house to stay still and the result to play in their app. They should be able to try a different camera move without redrawing the house or starting the project again.

**Our goal is to make motion a reproducible operation on existing artwork.** A person should be able to describe a change, inspect what happened and reproduce it from a script.

This guide describes how we make engineering decisions. The [README](README.md) lists what you can run today.

## One engine, several ways to use it

Put a decision in the engine whenever two clients need to agree on its outcome. Leave presentation and interaction with the client.

| Decision | Where it belongs |
| --- | --- |
| Which layer stays pinned, how far a part can move and what to do with an invalid spec | Shared motion logic (moves/, spec.py) |
| What a model is asked and how its reply is read | writer.py, the same for every provider |
| Whether to show a slider, accept a flag or suggest a preset | Interface |
| Which regions need filling after the camera moves | Scene and geometry code |
| How to encode a transform or embed a PNG | Exporter |
| When to open a browser or ask before overwriting a file | Calling application |

Today the CLI and Python API share one engine. A future GUI or agent should call the same operations. A useful design test is whether a bug fixed in a slider-driven preview would also be fixed for someone running a batch job.

Keep the short path short. A first-time user can run `itl demo`. A developer can use `Scene`, `compile_spec` and `animate` independently. Keep both paths working as we add options.

## Respect the artwork and the limits of inference

Keep the input intact. Make it clear what came from the artist, what the engine inferred and what it filled in. A single photograph cannot tell us exactly what was behind the subject.

For example, the current fallback assumes lower pixels are nearer. It may split a tall tree across several layers. If the tree tears during a pan, inspect the disparity and layer boundaries before adjusting the easing. A technically valid file can still look wrong.

Keep the core usable offline. A model's spec passes through the same validation as one written by hand, and any spec can be replayed without the model (`--spec`). Keep model downloads and remote processing explicit. Never silently send someone's artwork to a service.

## Make changes reproducible

Given the same prepared scene, motion settings and engine version, aim for the same sampled transforms. Compare those transforms directly when changing the maths. PNG encoders can produce different bytes for identical pixels, so compare decoded images when testing visual equivalence.

Preserve the meaning of existing flags and defaults. When changing behaviour intentionally, show an example of the old and new results and explain how existing scripts can migrate. If an input is clamped, expose the effective value so the result can be reproduced.

Lottie is our first export format. Keep the motion data usable outside it. A second exporter should be able to read the sampled animation without decoding a Lottie file.

## Spend time where users feel it

Measure the complete operation a user waits for. For a CLI, time a fresh process through the saved output. For a future editor, also time the next change after the scene is ready. Record the input dimensions, layer count, frame count, machine, peak memory and output size when relevant.

A lesson from this project is that the clustering solver sees at most 256 weighted bins at the default setting. On our sample, PNG encoding took much longer than clustering. A faster solver only helps if it preserves the weights and improves a workload people actually run.

When proposing a dependency, explain which measured problem it solves, what it adds to installation and startup, and how users can run without it if the feature is optional.

## Worked decision — adding an intensity slider

Suppose a designer wants half as much motion.

1. Define what half means. For lateral movement, halve the maximum relative displacement in pixels. Keep the duration, subject and layer assignments fixed.
2. Convert the slider value into the existing motion request. Let shared code validate the pixel budget.
3. Reuse the prepared scene. Recompute the camera tracks, newly exposed regions and zoom because they depend on movement.
4. Test the request through the Python API. Check the pinned layer, relative motion and loop closure. Compare the same request from the interface.
5. Preview the edges of the subject. A smaller displacement changes the zoom, so compare motion in source coordinates.

This is a design example for a future control. It also explains why a GUI can stay small while the engine remains useful on its own.

## How we work together

Review the change and its evidence. When disagreeing, say which assumption differs and suggest the smallest example that could settle it. Welcome bug reports from people who can describe a visual problem even if they cannot identify the algorithm responsible.

Use generated or permissioned artwork in shared tests. Ask before publishing a contributor's input or preview. When a private image exposes a problem, try to reproduce it with a small synthetic scene.

## Before merging

- Can someone reproduce the change with a command or a small Python example?
- Does it preserve existing behaviour, or is the difference intentional and documented?
- Does the test match the claim? Identity reconstruction, frame coverage, player compatibility and visual quality are separate checks.
- For a performance claim, what changed in elapsed time, memory, file size or quality?
- Could another interface reuse this work without copying the implementation?

Run `python -m unittest discover -v` from an installed checkout. For visible changes, run `itl demo --open` and examine at least one scene that stresses the change. Use the [player checks](docs/validation.md) when claiming playback compatibility. Say which player and version you tried.

A small change with a clear example and a stated limitation is easier to build on than a broad promise.
