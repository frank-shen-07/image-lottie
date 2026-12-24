# Validation and rendering

Run the [demo](../README.md#run-the-demo) first. The reference check uses only the base dependencies.
For comparisons with rlottie and preview generation, install the preview extra.
MP4 encoding requires FFmpeg with libx264 on your PATH.

```sh
python -m pip install -e ".[preview]"
itl demo --save outputs/out.json
itl check outputs/out.json outputs/sample.png --player
itl check outputs/out.json outputs/sample.png --player --previews outputs/preview
```

The last command writes `out.mp4`, `out.gif` and `out_frames.png` under `outputs/preview/`. Without `--player`, `--previews` encodes the reference frames instead and needs only FFmpeg.
The checker compares one frame at a time and removes its temporary frames when it finishes.
GIF encoding may retain resized frames in memory.

## Behaviour and limits

- Input is converted to opaque RGB. The sample includes a generated disparity map. Without a map the engine assumes lower pixels are closer. The depth flag reverses relative grayscale intensity. Convert metric Z to inverse depth before supplying a disparity map.
- Use one of --depth and --disparity. Labels run from zero (nearest) to the back plate. The layer count is an upper bound. Disappearing speckles are removed together with their unused depth entries. A single depth produces an identity animation for every preset.
- The preset determines easing. Float follows a circle, swing moves horizontally and push_in moves forward and back. Only the lateral presets pin the selected layer. Requests clamp to 30–300 frames and at most 3% of image width for parallax. Keyframe tolerance applies at integer samples before rounding, independently of image reconstruction and playback error.
- The checker supports the generated image-layer subset. The identity check reassembles the uncropped source. Float and swing can start away from identity. A closing key at op completes the loop while displayed frames cover [0, op).
- Exit 0 indicates the requested checks passed. Exit 1 indicates identity, reference opacity or configured player threshold failure. Invalid inputs or missing tools produce exit 2. Player metrics are diagnostic by default. Use --player with --min-player-alpha 255 or --min-psnr 30 to enforce thresholds. These settings compare rendered pixels, separately from keyframe tolerance.
- The optional player test skips when rlottie-python is absent. `itl check --player` requires that package.

## Demo verification

The previous and reorganised packages produced byte-identical JSON for all three 90-frame presets using the same generated 960 × 540 landscape, map and default settings. Byte equality is specific to the same image encoder and runtime. Tested with Python 3.12, NumPy 2.3.5, Pillow 13.0 and rlottie-python 1.3.8.

| Preset | JSON bytes | Canvas | Reference minimum alpha | Player minimum alpha | Worst-frame RGB PSNR |
| --- | ---: | --- | ---: | ---: | ---: |
| float | 566639 | 918 × 498 | 255 | 251 | 33.94 dB |
| swing | 561883 | 918 × 498 | 255 | 251 | 37.44 dB |
| push_in | 565054 | 960 × 540 | 255 | 251 | 32.20 dB |

The uncropped identity reconstruction was exact in all three cases. The installed player also returned alpha 253 on a single opaque static layer. Strict player opacity therefore fails in this environment. Other players and natural photographs have not been validated.
