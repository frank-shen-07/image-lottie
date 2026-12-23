# Working on Image to Lottie

These instructions apply throughout the repository. Read PHILOSOPHY.md for the design principles and README.md for the public workflow. Treat planned features as proposals.

## Start here

- Inspect the checkout and local changes. Preserve unrelated edits and original artwork. Keep the change focused on the requested behaviour.
- Use Python 3.10+ and an isolated environment. From the repository root, run `python -m pip install -e .`. For independent player tests use `python -m pip install -e ".[preview]"`. MP4 encoding also requires FFmpeg with libx264.
- Keep the core usable offline with NumPy and Pillow. Make model downloads, remote processing and additional renderers explicit choices. Never send private images to a service without permission.

## Choose the right module

Follow `src/image_lottie/pipeline.py` from input to output. Use the smallest existing extension point.

| Change | Location under src/image_lottie |
| --- | --- |
| Scene preparation, relative maps, masks, visibility and crop | scene/ |
| Motion parameters, camera paths, easing and keyframe selection | motion/ |
| Lottie fields and embedded assets | exporters/lottie.py |
| Independent checks, player comparison and previews | validation/ |
| Quick commands, detailed generator and checker | cli/quick.py, cli/generate.py, cli/check.py |

Keep shared decisions in the engine. CLI code handles parsing, paths and presentation. Python callers should never need a shell, browser or temporary JSON file to compute motion. Preserve the existing command names, public imports and machine-readable generator report. Document intentional compatibility changes.

## Protect these invariants

- The input becomes opaque RGB. White in a disparity map means near. White in a relative depth map means far. Without a map, depth is inferred from row position only.
- Quantisation weights each occupied bin by pixel count. Preserve the weights and test uneven histograms. Keep labels dense, nearest first, after empty masks disappear.
- Reuse a prepared scene when changing motion. Recalculate the reveal bands, fill and crop for the new path. Subject pinning applies to lateral motion.
- Preserve loop closure at the exclusive end frame. Render frames in [ip, op). Test identity reconstruction separately from the first displayed frame.
- Keep the default export within the supported 2D image-layer subset. If extending it, update the independent reference evaluator and tests. Never silently ignore unsupported transforms.

## Verify the change

Run `python -m unittest discover -v` from the installed checkout. Add a regression test for a bug or new behaviour. For motion or rendering changes run a relevant preset and a second input that stresses the change.

```sh
itl demo -p float --frames 30
itl animate "path/to/another image.jpg" -p swing --frames 30
```

Replace the example path with a local, permissioned image. For depth-sensitive work, also supply an aligned map with `--disparity` or `--depth`. Use the fresh output path printed by the command. Omit `--open` in automated runs. Keep generated outputs out of commits unless requested.

Check for edge tearing, exposed backgrounds and loop jumps. PASS covers structure, reconstruction and reference opacity. It does not certify visual quality or cross-player playback. Follow docs/validation.md for independent player tests. Report skips and any alpha differences. Keep the reference evaluator independent of the production motion maths.

For performance claims, record the workload, environment, fresh process time, repeated timings and relevant memory or file-size tradeoffs. Compare decoded pixels and transforms if the encoder changes.

## Hand off

Summarise the behaviour changed, give a reproducible command, list tests actually run and state remaining limitations. Update the README when commands or defaults change.
