# Working on Image to Lottie

These instructions apply throughout the repository. Read PHILOSOPHY.md for the design principles and README.md for the public workflow. Treat planned features as proposals.

## Start here

- Inspect the checkout and local changes. Preserve unrelated edits and original artwork. Keep the change focused on the requested behaviour.
- Use Python 3.10+ and an isolated environment. From the repository root, run `python -m pip install -e .`. For independent player tests use `python -m pip install -e ".[preview]"`. MP4 encoding also requires FFmpeg with libx264. The writers need `.[anthropic]` or `.[openai]`; MobileSAM, Depth Anything and LaMa need `.[models]` and files under `models/`.
- Keep the core usable offline with NumPy and Pillow. Make model downloads, remote processing and additional renderers explicit choices. Never send private images to a service without permission: remote writers refuse to run without `allow_upload=True`, and only choosing `--writer anthropic|openai` on the command line sets it. Tests use fake clients and never call a live service. tests/test_models.py runs the real ONNX models when `models/` holds them and skips otherwise; tools/export_mobilesam_onnx.py builds the MobileSAM files.

## Choose the right module

Follow `animate()` in `src/image_lottie/engine.py` from input to output; docs/architecture.drawio shows the same flow. Use the smallest existing extension point.

| Change | Location under src/image_lottie |
| --- | --- |
| A new kind of motion, or a move's parameters and limits | moves/ (one file per move; the schema and writer instructions are generated from it) |
| Spec validation, clamping, notes and the JSON schema | spec.py |
| What the writer is sent, providers and reply parsing | writer.py |
| Cutting parts (cut modes, exclude points, box room, the tinted overlay), depth sources | parts.py, depth.py |
| What moving parts uncover (smooth fill, LaMa) | fill.py |
| Depth layers, reveal bands, band fills | layers.py |
| Part tree, depth groups, zoom, layer plan | compose.py, plan.py |
| Lottie fields, keyframe thinning, embedded assets | export.py |
| Independent checks and reference renderer | check.py (must not import the engine modules) |
| Previews; the `itl` command | preview.py, cli.py |

Keep shared decisions in the engine. CLI code handles parsing, paths and presentation. Python callers should never need a shell, browser or temporary JSON file to compute motion. Preserve the existing command names, public imports and machine-readable generator report. Document intentional compatibility changes.

## Protect these invariants

- The input becomes opaque RGB. White in a disparity map means near. White in a relative depth map means far. Without a map, depth is inferred from row position only.
- Quantisation weights each occupied bin by pixel count. Preserve the weights and test uneven histograms. Keep labels dense, nearest first, after empty masks disappear.
- Reuse a `Scene` when changing motion: it cuts each part and estimates depth once. Recalculate the reveal bands, fills and zoom for each spec. Subject pinning applies to lateral camera paths.
- Every move is at rest at frame 0 and frame N. Frame 0 reproduces the input exactly (rest error 0), the canvas stays the input's size, and the camera zooms instead of cropping. Render frames in [ip, op); the loop check compares world matrices at ip and op.
- A part rides on one depth layer (its median) so it never tears. A part with at least 90% of its pixels inside another hangs from it. The hole a moving part leaves is filled.
- A writer's reply is untrusted input: `normalise` clamps or drops anything out of range and records a note. Never let a spec reach the compiler without it. Writers see the picture at `view_size()`; `rescale` maps their coordinates back.
- Keep the export within the supported 2D image- and null-layer subset. If extending it, update the independent checker (`check.py`) and tests. Never silently ignore unsupported transforms.

## Verify the change

Run `python -m unittest discover -v` from the installed checkout. Add a regression test for a bug or new behaviour. For motion or rendering changes run a relevant preset and a second input that stresses the change.

```sh
itl demo -p float --frames 30
itl animate "path/to/another image.jpg" -p swing --frames 30
```

Replace the example path with a local, permissioned image. For part or writer work, use `--spec SPEC` (or `--writer cmd:PROGRAM`) so the run is reproducible without a model. For depth-sensitive work, also supply an aligned map with `--disparity` or `--depth`. Use the fresh output path printed by the command. Omit `--open` in automated runs. Keep generated outputs out of commits unless requested.

Check for edge tearing, exposed backgrounds and loop jumps. PASS covers structure, reconstruction and reference opacity. It does not certify visual quality or cross-player playback. Follow docs/validation.md for independent player tests. Report skips and any alpha differences. Keep the reference evaluator independent of the production motion maths.

For performance claims, record the workload, environment, fresh process time, repeated timings and relevant memory or file-size tradeoffs. Compare decoded pixels and transforms if the encoder changes.

## Hand off

Summarise the behaviour changed, give a reproducible command, list tests actually run and state remaining limitations. Update the README when commands or defaults change.
