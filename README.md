# Image to Lottie

Turn a picture into a small looping 2D Lottie animation. With no prompt it runs a depth-parallax camera move that needs no model and no network. With a prompt ("make the tree sway and the sun pulse"), a model of your choice writes a short motion spec and the engine compiles it into ordinary Lottie image layers, null layers and keyframes.

The model only decides *what* moves and how much. The code makes every frame. It checks frame 0 against your picture pixel for pixel and confirms the loop closes, so a bad model reply gives a clumsy animation rather than a broken file.

## Quick start on macOS or Linux

Open a terminal inside the project folder. Use Python 3.10 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
itl demo --open
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. See examples/preview.gif for a pre-rendered example.

```sh
itl demo -p swing --open                     # camera paths: float (default), swing, push_in
itl animate "photo.jpg" --open               # camera move, depth guessed from row position
itl animate "photo.jpg" --disparity "near-white.png" --open
itl check outputs/demo-float/animation.json outputs/demo-float/sample.png
python -m unittest discover -v
```

Each run makes a fresh folder under `outputs/` containing `animation.json`, `spec.json`, `preview.gif` and `report.json`, plus `parts.png` (the cut parts, tinted) when the spec names parts. Use `-o DIR` to choose the parent folder, or `-o FILE.json` to write the animation to an exact path, with the other files saved beside it (`FILE.spec.json`, `FILE.report.json`, `FILE.gif`, `FILE.parts.png`). `--frames 30` gives a quick test. `itl animate -h` lists the everyday options; `--help-all` adds the tuning ones (`--cutout`, `--fill`, `--models`, `--fps`, `--tau`, `--show-request`). Omit `--open` on a headless machine.

PASS means three things: the file uses only the supported subset, frame 0 reproduces the input exactly, and every frame is fully opaque in the reference renderer. Judge the GIF yourself for edge artefacts and natural motion. To test an independent player, follow [docs/validation.md](docs/validation.md).

## Prompts: pick a writer

A *writer* turns your prompt into a motion spec. Choose one with `--writer KIND[:ARG]`.

| Writer | What it is | Setup |
| --- | --- | --- |
| `--writer anthropic` | Claude via the official `anthropic` SDK. Default model `claude-opus-5-5`; choose another with `--writer anthropic:MODEL`. | `pip install -e ".[anthropic]"`, then `ant auth login   # or set ANTHROPIC_API_KEY` |
| `--writer openai:MODEL` | The `openai` SDK's chat completions; the model is required. With `OPENAI_BASE_URL` set it talks to any OpenAI-compatible service, including local servers such as Ollama, vLLM or LM Studio. | `pip install -e ".[openai]"`, key in `OPENAI_API_KEY` (local servers need none) |
| `--writer "cmd:PROGRAM ARGS"` | Your own program. It gets the request as JSON on stdin (`system`, `user`, `schema`, `size`, `image_png_base64`) and prints its reply on stdout. | e.g. `--writer "cmd:python my_writer.py"` |
| `--spec SPEC` | A spec you wrote yourself, as JSON text or a `.json` file. No model. | none |

```sh
itl animate photo.jpg "make the tree sway and the sun pulse" --writer anthropic
itl animate photo.jpg "gentle float" --writer openai:MODEL
OPENAI_BASE_URL=http://localhost:11434/v1 itl animate photo.jpg "gentle float" --writer openai:LOCAL_VISION_MODEL
itl animate photo.jpg "calmer, and the sun shouldn't move" --writer anthropic --revise outputs/photo-prompt/spec.json
itl animate photo.jpg "make it float" --writer anthropic --show-request    # print what would be sent, send nothing
```

**Privacy.** `anthropic` and `openai` send your picture and prompt to that service. Naming one on the command line is your permission to do so. In Python, pass `allow_upload=True`. `cmd:` sends the picture to whatever your program does with it. `--spec` and runs without a prompt send nothing anywhere.

The Anthropic writer enables server-side refusal fallbacks (`fallbacks="default"` with the `server-side-fallback-2026-07-01` beta). If Claude declines a request, the API retries it on another model instead of returning nothing. To turn that off, remove those two arguments from `AnthropicWriter.write` in `src/image_lottie/writer.py`. Effort is `high`; pass `effort=` to `AnthropicWriter` to change it.

Each `anthropic` or `openai` run records the tokens it used, as the provider reports them. They're printed (`Tokens (claude-opus-5-5): 2,171 in, 412 out`) and saved under `writer.usage` in `report.json`, along with the model that actually answered. In Python they're in `result.writer`. `cmd:` and `--spec` runs record no usage.

With `--revise`, the earlier spec goes back to the writer with your new request. If the reply leaves out `parts`, the earlier parts are kept.

With `--look`, the writer gets one more call: it sees its parts as they were cut, tinted, with a legend ("head red, bottle blue"), and fixes any part that misses something or takes in too much. The spec from before it looked is saved as `spec-first.json`. This roughly doubles the tokens a run uses, and the token line shows both calls together. In v2's tests one look like this raised cut quality from about 0.4-0.6 to about 0.85 IoU on hard parts like hair.

## The motion spec

```json
{
  "duration_s": 3,
  "parts": [
    {"name": "tree", "box": [528, 248, 618, 414], "points": [[573, 297], [573, 380]]}
  ],
  "moves": [
    {"target": "all", "type": "camera", "path": "swing"},
    {"target": "tree", "type": "turn", "deg": 4, "pivot": "bottom", "cycles": 2}
  ]
}
```

A *part* is a piece of the picture that moves: a name, a box `[x0, y0, x1, y1]` in picture pixels round the whole part, and points inside it. Two optional fields steer the cut. `exclude` lists points on things inside the box to leave out. `cut` is `"best"` (the default: one cut from all points), `"largest"` (the biggest plausible cut, for a whole head of hair or a whole figure) or `"each"` (one cut per point, joined, for parts in separate pieces or long and thin). The box guides the cut but isn't a hard edge: a cut may reach 25% of the box's size past it, and anything further out is dropped with a note suggesting a bigger box. `"front": true` draws a part above the other parts, and gives it the pixels they share, even when no move targets it. Use it for what a moving part passes behind: in a hooded portrait, mark the hood and the face front, then all of the hair can sway behind them, with single locks inside it moving on their own. A front part with no move stays still, and nothing is filled behind it. It never hangs from a part that isn't front, so a generous hair cut can't carry the face along. A *move* targets a part or `"all"`. Every move starts at rest and returns to rest, so frame 0 is your picture as drawn and the loop closes. Anything out of range is clamped, and unknown fields, parts or moves are dropped. Each change is recorded under `notes` in the report.

| Move | Targets | Parameters (defaults) |
| --- | --- | --- |
| `move` | all, part | `dx`, `dy` px (0); `shape` sine; `cycles` 1; `phase` 0. At most 8% of the short side. |
| `turn` | all, part | `deg` (3), `pivot` centre/top/bottom/left/right; sine |
| `scale` | all, part | `amount` −0.2…0.5 (0.04), `pivot`; pulse |
| `blink` | part | `amount` 0.1…0.97 (0.9) of the height squashed away, `pivot` bottom/centre/top, `drop` px down at the peak (0), `length` 0.03…0.5 of a cycle (0.1), `cycles`, `phase` (0.5). Quick, at rest the rest of the time. |
| `fade` | part | `amount` 0…1 (0.5); pulse. The area behind is filled in. |
| `camera` | all | `path` float/swing/push_in; `parallax_px` (auto: 3% of width, the maximum); `layers` 2…8 (5) |

For an eye, blink the eyeball with `pivot` bottom, and give the upper lid line and lashes, as their own part, the same timing with `drop` set to the eye's height: the lid comes down onto the lower lid while the eyeball squashes flat under it.

Moves combine. A part inside another part (≥90% of its pixels) hangs from it, so a window turns with its house and can still fade on its own. With a camera move, each part rides on one depth layer, its median, so it never tears. Whole-picture moves zoom in just enough that the picture's edge never shows. The canvas stays the size of your picture.

## Parts and depth

Three optional models make this much better than the fallbacks. All are Apache-2.0, all run on the CPU with ONNX Runtime, and none is in the repository (`models/` is git-ignored).

```sh
python -m pip install -e ".[models]"          # onnxruntime

# Depth Anything V2 Small (99 MB; model_int8.onnx, 27 MB, also works)
mkdir -p models/depth_anything
curl -L -o models/depth_anything/model.onnx \
  https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx

# LaMa (208 MB): paints what moving parts uncover
mkdir -p models/lama
curl -L -o models/lama/lama_fp32.onnx \
  https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx

# MobileSAM: no ready-made ONNX download, so export it once (PyTorch is needed only for this)
git clone https://github.com/ChaoningZhang/MobileSAM /tmp/MobileSAM
python -m pip install torch timm onnx
python tools/export_mobilesam_onnx.py --source /tmp/MobileSAM --out models/mobilesam
```

The export writes `encoder.onnx` (28 MB), `decoder.onnx` (16.5 MB) and MobileSAM's licence. If you already have those files, copy them into `models/mobilesam/` instead. With the files in place, `itl` uses all three automatically. `python -m unittest tests.test_models` runs them on a small test picture.

Parts are cut from their box and points, using the first of these that is available:

| `--cutout` | How | Needs |
| --- | --- | --- |
| `mobilesam` | MobileSAM through ONNX Runtime, from the part's box and points | the files above |
| `colour` | Flood fill from the points within the box | nothing (fallback). Rough on photographs. |
| `--cutout DIR` | Your own `DIR/<part>.png` masks, the size of the picture | nothing |

When a part moves, the spot it covered shows through. `--fill` chooses what's painted there:
- `lama`: LaMa continues textures, edges and plain surfaces, such as a mountain ridge behind a tree. It adds about 3 s per hole.
- `smooth`: a blurred blend of the surrounding colours, NumPy only. Fine on plain backgrounds, smeary on textured ones.
- `auto` (the default): LaMa when it's installed, otherwise `smooth` with a note.

Whatever is painted is hidden at rest, so frame 0 stays exact either way.

`auto` (the default) for `--cutout` uses MobileSAM when it is installed and says so when it falls back. MobileSAM's masks often stop a few pixels inside the true edge, so its cuts are grown up to 0.8% of the picture's short side to meet the nearest colour edge, which recovers tips and rims. Small enclosed gaps in a cut are filled, so a house keeps its windows. Large openings, like the middle of a ring, are kept.

Depth for the camera comes from `--disparity MAP` (white is near), `--depth MAP` (white is far), or Depth Anything V2 Small if `models/depth_anything/model.onnx` (or `model_int8.onnx`) exists. Failing those, the engine assumes lower in the frame is nearer. Convert metric Z to inverse depth before passing it as a disparity map. `--models DIR` changes where models are looked for (default `./models`).

## Python API

```python
from image_lottie import AnthropicWriter, DepthMap, Scene, animate, compile_spec, default_spec, run_folder

# no model: a camera move
result = animate("outputs/demo-float/sample.png", frames=90)
print(result.check["passed"], result.report["notes"])
result.save("outputs/out.json")                                     # the Lottie file alone
result = animate("outputs/demo-float/sample.png", frames=90, preview=540)
result.save_run(run_folder("outputs", "sample-float"))               # or everything itl writes

# a spec you wrote, compiled on a scene you reuse (parts are cut and depth estimated once)
scene = Scene("photo.jpg", depth=DepthMap("near-white.png"))
for path in ("float", "swing", "push_in"):
    print(path, compile_spec(scene, default_spec(path), frames=90).report["zoom_max"])

# a prompt
result = animate("photo.jpg", "make the tree sway", writer=AnthropicWriter(allow_upload=True), scene=scene)
result = animate("photo.jpg", "calmer", writer=AnthropicWriter(allow_upload=True), previous=result.reply, scene=scene)
```

`Result` holds `document` (the Lottie dict), `report` (deterministic, with no timings), `spec` (as compiled), `reply` (the writer's spec, for revisions), `check`, `regions` (the cut masks) and `seconds`. `save_run(target)` writes the same files as `itl`, into a folder or beside a `.json` path, and returns their paths; `run_report()` is what goes in `report.json`. Pass `preview=` (the long side in pixels) to keep the frames for its GIF. `run_folder(parent, name)` makes a fresh folder, never reusing one. `schema()` returns the JSON schema writers answer in. `normalise(spec, w, h)` validates a spec without compiling it. `inspect(doc, rgb)` is the independent checker.

## Project layout

Everything lives flat in `src/image_lottie/`. [docs/architecture.drawio](docs/architecture.drawio) shows the flow.

| File | What it does |
| --- | --- |
| [engine.py](src/image_lottie/engine.py) | `Scene`, `compile_spec`, `animate`, and the run folder (`save_run`): start here |
| [writer.py](src/image_lottie/writer.py) | The request, the writers and reply parsing |
| [spec.py](src/image_lottie/spec.py) | Validates, clamps and rescales specs; builds the schema |
| [moves/](src/image_lottie/moves/) | One file per move; the registry generates the schema, instructions and clamps |
| [parts.py](src/image_lottie/parts.py) · [depth.py](src/image_lottie/depth.py) · [fill.py](src/image_lottie/fill.py) · [layers.py](src/image_lottie/layers.py) | Cutters, depth sources, hole fillers, depth layers |
| [compose.py](src/image_lottie/compose.py) → [plan.py](src/image_lottie/plan.py) → [export.py](src/image_lottie/export.py) | Spec and scene → layer plan → Lottie |
| [check.py](src/image_lottie/check.py) | Independent checker and reference renderer (imports none of the above) |
| [preview.py](src/image_lottie/preview.py) · [cli.py](src/image_lottie/cli.py) | GIF/MP4 previews; the `itl` command |

To add a move, add a file in `moves/` that subclasses `Move`, declares its `params` and returns `Tracks`. Its tracks must be zero (at rest) at frame 0 and frame N, and a test checks that for every registered move. The schema and the writer's instructions pick it up automatically.

## Changes from 0.2

This layout replaces the `scene/`, `motion/`, `exporters/` and `validation/` packages. Breaking changes:

- `compile_image`, `prepare_scene`, `animate_scene` and `export_lottie` are replaced by `animate`, `Scene` and `compile_spec`. `itl --motion` is replaced by `--spec`, which takes a spec.
- `--save PATH` and `--outdir DIR` are merged into `-o/--out`: a path ending in `.json` is the animation file, anything else is the parent folder, and a `.json` path now also gets `FILE.report.json` beside it. `--tau` and `--fps` still work but are listed only by `--help-all`.
- `python src/image_to_lottie.py`, `python src/check_and_preview.py` and `examples/make_sample.py` are removed. Use `itl` or `python -m image_lottie`; `itl demo` writes the sample picture and its depth map.
- The camera no longer crops: the canvas stays the size of the picture and the camera zooms instead. Files are about a third smaller on the demo (388-394 KB vs 562-567 KB).
- The `preview` extra is unchanged. New extras: `anthropic`, `openai`, `models`.
