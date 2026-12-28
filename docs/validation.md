# Validation and rendering

Run the [demo](../README.md#quick-start-on-macos-or-linux) first. The reference check uses only the base dependencies.
For comparisons with rlottie and preview generation, install the preview extra.
MP4 encoding requires FFmpeg with libx264 on your PATH.

```sh
python -m pip install -e ".[preview]"
itl demo -o outputs/out.json
itl check outputs/out.json outputs/sample.png --player
itl check outputs/out.json outputs/sample.png --player --previews outputs/preview
```

The last command writes `out.mp4`, `out.gif` and `out_frames.png` under `outputs/preview/`. Without `--player`, `--previews` encodes the reference frames instead and needs only FFmpeg.
The checker compares one frame at a time and removes its temporary frames when it finishes.

## What the checks mean

- **Structure.** Every key in the document must be on an allowlist: image layers (`ty` 2), null layers (`ty` 3), parenting, anchor/position/scale/rotation/opacity, linear keyframes and embedded PNGs. Masks, mattes, effects, skew, hold keys, expressions, 3D layers and blend modes are errors, never ignored. So are broken references, parent cycles and keyframe times that don't increase.
- **Rest error.** The largest 8-bit difference between frame 0 and the input. It must be 0.
- **Loop error.** The largest difference between every layer's world matrix at `ip` and at `op`. It must be below 1e-6, so the loop has no jump.
- **Minimum alpha.** The lowest alpha over every displayed frame in [ip, op). It must be 255, so no background shows through.
- **Player** (`--player`): rlottie's minimum alpha and its per-frame RGB PSNR against the reference renderer. These are diagnostic unless you set `--min-player-alpha` or `--min-psnr`.

`check.py` imports none of the engine modules and reimplements the transform maths, so a bug in the engine's maths is not repeated in the check. Exit 0 means the requested checks passed. Exit 1 means one failed. Invalid input or a missing tool gives exit 2.

PASS does not certify visual quality. Look at the GIF for blocky fills behind moving parts, rough cut edges (especially with the colour cutter on photographs) and depth layers that split one object.

## Behaviour and limits

- Input becomes opaque RGB. `--disparity` maps are white-near, `--depth` maps are white-far. Without a map or Depth Anything, lower in the frame is treated as nearer. Convert metric Z to inverse depth before supplying a disparity map.
- Depth labels run from 0 (nearest) to the back plate. The layer count is an upper bound: empty and speckle layers are removed. A flat map gives one layer and a still camera.
- Float follows a loop, swing moves side to side and push_in moves forward and back. Only the lateral paths pin the subject layer. Parallax is at most 3% of the width. Frames must be 30-300.
- Keyframe tolerance (`--tau`, in pixels) applies to the sampled tracks, separately from reconstruction and playback error.

## Demo verification

Measured on 2026-12-27 with the generated 960 × 540 landscape and its disparity map, at 90 frames and default settings, on macOS (Apple silicon) with Python 3.12.3, NumPy 2.5.5, Pillow 13.0.0 and rlottie-python 1.3.8. Times are for one `itl demo` process, from start through the saved file, GIF and check.

| Path | JSON bytes | Canvas | Max zoom | Rest error | Loop error | Reference min alpha | rlottie min alpha | Worst-frame PSNR | Time |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| float | 394110 | 960 × 540 | 1.083 | 0 | 0.0 | 255 | 251 | 33.93 dB | 5.4 s |
| swing | 392750 | 960 × 540 | 1.045 | 0 | 0.0 | 255 | 251 | 33.83 dB | 5.2 s |
| push_in | 388029 | 960 × 540 | 1.000 | 0 | 0.0 | 255 | 251 | 32.15 dB | 5.2 s |

The 0.2 engine produced 561883-566639 bytes and cropped the canvas to 918 × 498 for float and swing.

rlottie's minimum alpha of 251 matches what it returned on a single opaque static layer in 0.2, so it reflects the player, not gaps in the file. Strict player opacity (`--min-player-alpha 255`) therefore fails in this environment.

The table uses the demo's own disparity map, so Depth Anything was not involved.

## Models

On the v2 birthday card (744 × 1080) with boxes only (no points), MobileSAM's cuts scored these IoUs against v2's saved masks: bottom-left flowers 0.87, top-right flowers 0.65, top-right leaves 0.37. The leaves box also contains a white flower, which MobileSAM took too. The saved masks are a few pixels wider than the parts, so they are a reference, not the truth. With Depth Anything instead of the row guess, the horizontal steps that the row guess put through the card's border and lettering were gone. That run passed every check, and the whole process took 6.4 s.

On a photographed figure (`anime.jpg`, 750 × 912, MobileSAM and Depth Anything, head and bottle turning under a camera float), two artefacts showed up in moving frames: a doubled outline of the horns where the head turned away, and ragged streaks along the hair and skirt. The outline came from the hole fill picking up colour from the pixels just outside a part's cut, which still carried the part's colours. Each part's mask is now grown by `edge_px` (0.4% of the short side, at least 2 px), and reveal bands are filled without the strip next to the nearer layer. The streaks were a thin depth layer tracing the figure's outline, where Depth Anything's map is soft. `drop_slivers` now hands layer pieces thinner than that width to their neighbours. Both artefacts are gone. A few faint streaks remain at the left hair tuft.

Its cut-outs had problems too: the head was cut off in a straight line where the box ended, the side hair tufts were clipped, and the bottle turned without the hand holding it. Three changes addressed those:
- **Box room:** the box now has 25% room around it, and a cut that spills beyond that is noted.
- **Part options:** parts can list `exclude` points and choose `cut: "largest"` or `"each"`.
- **Writer instructions:** the writer is now told to box whole parts and to include attached things like a holding hand.

With a spec written to those instructions, the head took all the hair (174,002 px against 150,942) with no seam, and the bottle included the hand. The `--look` pass was tested end to end with a stand-in writer, but not with a live model.

The remaining artefacts were horn tips and rims left behind as the head turned, and a floating outline of the skirt's edge:
- **Horns:** MobileSAM's edge ran several pixels inside the real one. Cuts are now snapped outward to the nearest colour edge (`snap_to_colour`, up to 0.8% of the short side).
- **Skirt:** the depth map's edge sat inside the skirt, leaving its rim in the background layer. Nearer depth layers now reach `edge_px` into the layers behind them (`grow_nearer`).

Both artefacts are gone, except for one small dark dot at the sharpest point of the black horn in some frames. On the birthday card, snapping left the cut scores essentially unchanged (IoU 0.65, 0.87, 0.35 against 0.65, 0.87, 0.37), so it does not over-grow onto a plain background.

## Filling what moving parts uncover

With LaMa (`--fill lama`, 512 × 512, about 3 s per hole on this machine), the spot behind a part is painted from a crop around it:
- **Figure:** under the head it painted a clean grey wall where the smooth fill smeared the black clothing into a dark blob. There are faint pink smudges at the shoulders, where it guesses hair continues behind the body.
- **Demo landscape:** behind a tree sliding 40 px, it continued the mountain ridge, sky and grass texture, where the smooth fill left a blurry patch.
- **Test:** on a striped test pattern, LaMa's fill is closer to the true stripes than the smooth fill (tests/test_models.py).

The figure run also showed cut misses that no fill can hide: the hair clip and the tip of a horn were left out of the head cut, so they stay on the wall as the head turns.

Not validated: other players, and the Anthropic and OpenAI writers against the live services. Their tests use fake clients and a local stub server.
