# Image to Lottie

A small Python engine for turning an opaque image and optional relative disparity map into a 2.5D camera loop. The exporter bakes position and scale into ordinary 2D Lottie image layers with embedded PNGs. There is no network service, model download or API key.

## Quick start on macOS or Linux

Open a terminal inside the extracted project folder. Use Python 3.10 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
itl demo --open
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1`. In a new terminal reactivate the environment before running itl. See examples/preview.gif for a pre-rendered example.

```sh
itl demo -p swing --open
itl demo -p push_in --open
itl animate "photo.jpg" --open
itl animate "photo.jpg" --disparity "near-white.png" --open
itl check outputs/demo-float/animation.json outputs/demo-float/sample.png
python -m unittest discover -v
```

Each generation creates a fresh directory under outputs with animation.json and preview.gif. Use -o to select the parent and --frames 30 for a shorter test. Omit --open on a headless machine. PASS covers structure, exact reconstruction at identity and full reference opacity at every displayed frame. Check the GIF for edge artefacts and natural motion yourself. The GIF uses the Pillow reference renderer. To test an independent player follow docs/validation.md. Without a map, lower pixels are treated as nearer.

## Scripting and advanced options

`itl` is the only command you need. `itl animate` and `itl demo` also accept `--fps`, `--tau` (keyframe tolerance in pixels) and `--motion` (a complete motion object). Use `--save PATH` to write the animation to an exact file instead of a run folder. The GIF goes beside it. `--json` prints the generator report on stdout and sends progress to stderr.

```sh
itl demo -p swing --save outputs/out.json --json
itl check outputs/out.json outputs/sample.png
```

Each run folder also contains `report.json`. Without `--save`, `itl demo` writes `sample.png` and `sample_disparity.png` to the run folder; with `--save`, it writes them beside the animation. Every `itl` command exits 0 when its checks pass, 1 when they fail and 2 for invalid input. For player comparisons and MP4 and GIF previews,
see [validation and rendering](docs/validation.md).

## Project layout

| Path | What lives here |
| --- | --- |
| [src/image_lottie/](src/image_lottie/) | Public Python API and the compilation pipeline |
| [examples/](examples/) | Reproducible landscape and disparity generator |
| [tests/](tests/) | Algorithm, pipeline, command and validation tests |
| [docs/](docs/) | Rendering instructions, behaviour, limits and reference results |

Start with [pipeline.py](src/image_lottie/pipeline.py) to follow an image through the engine.
Each stage has its own package under `src/image_lottie/`.

| Package | Files and responsibilities |
| --- | --- |
| [scene/](src/image_lottie/scene/) | `models.py` defines Scene and Animation. `builder.py` prepares them using depth, layers and occlusion. |
| [motion/](src/image_lottie/motion/) | `spec.py` chooses presets and validates requests. Camera, easing and keyframes implement the motion. |
| [exporters/](src/image_lottie/exporters/) | `lottie.py` encodes the image assets and transform tracks. |
| [validation/](src/image_lottie/validation/) | Structure checks, reference rendering, player comparisons and previews |
| [cli.py](src/image_lottie/cli.py) | `main` implements `itl`, which `python -m image_lottie` also runs. |

## Python API

Generate an animation in memory, inspect its diagnostics and save the document when ready.

```python
from image_lottie import compile_image

result = compile_image(
    "outputs/sample.png",
    disparity="outputs/sample_disparity.png",
    preset="float",
    layers=5,
    frames=90,
    fps=30,
    tau=0.25,
)
print(result.report)
result.save("outputs/out.json")
```

Prepare one scene for several camera moves. The scene holds RGB data, pixel labels and layer disparities. Treat the arrays as read-only. Visibility bands, fill and crop depend on the camera path, so each animation rebuilds them.

```python
from image_lottie import prepare_scene, animate_scene, export_lottie

scene = prepare_scene("outputs/sample.png", disparity="outputs/sample_disparity.png")
for preset in ("float", "swing", "push_in"):
    animation = animate_scene(scene, preset=preset, frames=90)
    document, stats = export_lottie(animation, fps=30, tau=0.25)
    print(preset, document["w"], document["h"], stats)
```

For scripted control, supply a complete motion request via `motion=` or `itl --motion`. This replaces automatic subject selection and the separate preset and frame arguments.

```sh
itl animate outputs/sample.png --disparity outputs/sample_disparity.png \
  --motion '{"preset":"swing","subject_layer":1,"parallax_px":20,"frames":90}' --save outputs/swing.json --json
```

## Development

Run `python -m unittest discover -v` from the project root after installing the package.
The optional player test skips when the preview extra is absent.

To add a preset, update `motion/spec.py` and `motion/camera.py` and test loop closure and coverage.
A new exporter can consume `Animation` directly. The geometry assumes fronto-parallel layers,
translation and positive uniform scale.

## Migrating from the previous layout

`itl` replaces the `image-to-lottie` and `image-to-lottie-check` commands, which have been removed. `python -m image_lottie`, `python src/image_to_lottie.py` and `python src/check_and_preview.py` now run `itl` and take its arguments.

| Removed command | Replacement |
| --- | --- |
| `image-to-lottie IMAGE -o OUT [--motion-json M]` | `itl animate IMAGE --save OUT --json [--motion M]` |
| `image-to-lottie-check ANIM --input SRC --reference-only` | `itl check ANIM SRC` |
| `image-to-lottie-check ANIM --input SRC --no-preview` | `itl check ANIM SRC --player` |
| `image-to-lottie-check ANIM --input SRC [--outdir DIR]` | `itl check ANIM SRC --player --previews DIR` |

Note that `itl animate` also runs the reference check and writes a GIF. Its `--frames` accepts only 30 to 300, while the old generator silently clamped other values. `itl check` uses the player only when `--player` is given.

The report from `compile_image` no longer has a `seconds` entry, so the same input always gives the same report. `animate_scene` no longer accepts `timings=`. The CLI's JSON report keeps only `seconds.total`, the time to compile and save. The per-stage timings were removed, so time the stages yourself when profiling. The rest of the public `image_lottie` API is unchanged.

Reinstall editable checkouts with `python -m pip install -e .` to register the new source path and remove the old console scripts.
If running without installing, with NumPy and Pillow available, use `python src/image_to_lottie.py` followed by
the `itl` arguments, for example `python src/image_to_lottie.py demo`. The sample generator moved to `examples/make_sample.py`.

If you imported internal modules directly, update these paths relative to `image_lottie`.

| Previous import | New import |
| --- | --- |
| `depth`, `layers`, `occlusion` | `scene.depth`, `scene.layers`, `scene.occlusion` |
| `keyframes` | `motion.keyframes` |
| `cli.quick.main` | `cli.main` |
| `cli.main` (the old generator), `cli.generate.main`, `validation.cli.main`, `cli.check.main` | Removed. `cli.main` now runs `itl`, so pass `itl` arguments, or use `compile_image` and `validation.player.inspect_animation` |
