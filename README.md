# LikenessForge

![LikenessForge logo](docs/branding/logo.svg)

**Repair facial likeness while keeping the composition you chose.**

By [Kieran Simkin](https://kieransimkin.co.uk/) · Part of [DanceFlow](https://kieransimkin.co.uk/danceflow/) · [Kieran's music](https://kieransimkin.co.uk/my-songs/)

Use a local CLI or Qt desktop GUI to select a face, train or apply an identity LoRA, and compare repaired candidates. LikenessForge owns face detection, segmentation, crops and the final feathered composite. **RasterMoves performs all built-in image generation and LoRA training**, including repair-wizard candidates and training-wizard validation images. Both frontends use the same plugins and workflows.

The 0.6.0 source update adds **multiple structural guides and independent identity-reference images** through RasterMoves 0.9.0's Python API. It pins [RasterMoves source commit `e9bdd607e2c1d3bedfdd52635dc44eae2faea924`](https://github.com/kieransimkin/RasterMoves/commit/e9bdd607e2c1d3bedfdd52635dc44eae2faea924), including the archive's SHA-256 in `uv.lock`. At integration time, 0.8.1 remained RasterMoves' latest stable release; these features require the pinned development source. Source installation needs no separate Git checkout of RasterMoves. See [migration](#migration-from-05x) for the update from 0.5.0 and [older configurations](#migration-from-04x) for 0.4.x. Results depend on the model, reference photographs and settings; likeness quality requires human review.

## Find your route

[Requirements](#requirements-and-scope) · [Start the GUI](#start-the-desktop-gui-recommended) · [Built-in plugins](#built-in-plugins) · [Repair a face](#repair-a-face) · [References and ControlNet](#reference-images-and-controlnet-guides) · [Repair wizard](#repair-wizard) · [Train a LoRA](#train-a-lora) · [Training wizard](#training-wizard) · [Model storage](#model-storage-and-progress) · [Migration](#migration-from-05x)

## Requirements and scope

Python 3.10 or later is required for a manual installation. The desktop launchers install the pinned Python through `uv` automatically. Qt is optional for CLI use. Image generation requires the `diffusion` extra; training requires the `training` extra and a suitable NVIDIA CUDA runtime. The `all` extra includes the complete GUI and model runtime. SD repair supports RasterMoves' CPU/CUDA paths; the supplied Klein GGUF recipe requires CUDA in the Diffusers backend. GUI availability on an operating system does not establish support for every model there.

LikenessForge's source is MIT-licensed. RasterMoves is GPL-3.0-only, and downloaded model weights retain their own terms. Install from a [tested GitHub release](https://github.com/kieransimkin/LikenessForge/releases) or a reviewed source checkout; a version in this README does not establish publication of a LikenessForge release.

The application prepares still-image candidates. It does not identify people or certify an accurate likeness. RasterMoves is an implemented Python dependency for inference and training. Further handoffs to PixelCue, ThumbMoves, DanceMoves or other DanceFlow tools remain explicit file workflows; see [DanceFlow handoffs](docs/DANCEFLOW.md).

## Start the desktop GUI (recommended)

Python does not need to be installed first. From the source checkout, run:

```powershell
.\start-gui.ps1
```

Windows also provides `start-gui.bat`. On Linux/macOS:

```bash
sh ./start-gui.sh
```

The launchers bootstrap Astral `uv` when needed, install the Python version in `.python-version`, sync the `all` extra, and open the GUI. First start can download Python and Python packages. Model weights are separate: use the model setup panel or let the selected workflow acquire them on first use. Modifier setup prepares the **base model**; ControlNet and IP-Adapter components are acquired by RasterMoves when a conditioned generation first uses them. A cached base model does not mean every selected conditioning component is available offline.

The GUI has four workflows:

1. **Train likeness LoRA:** prepare face-focused crops from several authorised photographs and train an identity adapter through RasterMoves.
2. **Training wizard:** compare several trainings on the same holdout photograph with fixed repair settings.
3. **Repair photograph:** select the target face and tune one repair's inference and blending settings.
4. **Repair wizard:** compare a bounded Quick/Balanced/Thorough sweep and retain every candidate and its settings.

Training-reference lists accept multiple files, and source, validation and LoRA fields support file pickers and drag-and-drop. Repair and repair-wizard tabs accept up to eight ordered identity references alongside an optional LoRA. Their conditioning editor adds, edits, removes and reorders ControlNet guides and configures SD reference adapters. The training wizard has separate conditioning and reference selections for its validation photograph. Model selection determines which controls apply; incompatible existing selections report an error instead of being silently discarded.

### Manual install

Install the core CLI or the GUI without the inference runtime:

```bash
python -m pip install -e .
python -m pip install -e '.[gui]'
```

For the complete setup:

```bash
uv python install
uv sync --extra all
uv run --no-sync likenessforge-gui
```

Or use `python -m pip install -e '.[all]'`. For CLI repair with the default detector, use `.[faces,diffusion]`; add `sam` to use SAM segmentation. Inference extras include RasterMoves' `controlnet` extra, including OpenCV for Canny. Its pinned inference requirements select Diffusers 0.38 and Transformers below 5. Do not restore the old LikenessForge Diffusers 0.41/Transformers 5 requirements in the same environment. Use the appropriate PyTorch/CUDA package source for the actual machine when the default wheel is unsuitable.

## Built-in plugins

Existing plugin names remain valid in CLI commands and configuration files.

| Type | Plugin | Execution/model route | Use |
|---|---|---|---|
| detector | `opencv-yunet` | OpenCV YuNet ONNX | Default detector; five landmarks, CPU execution |
| detector | `opencv-haar` | Bundled OpenCV cascade | No model download |
| detector | `mtcnn` | Compatibility alias for YuNet | Existing configurations |
| segmenter | `soft-face` | Geometric elliptical mask | Default; no model download |
| segmenter | `sam2-tiny` | SAM 2.1 Tiny | Learned segmentation |
| modifier | `sd15-inpaint-lowvram` | RasterMoves `sd15` / `repaint` | 512px starting point with CUDA CPU offload |
| modifier | `sdxl-inpaint` | RasterMoves `sdxl` / `repaint` | 1024px inpainting with CPU offload |
| modifier | `flux2-klein-4b` | RasterMoves `flux2-klein-4b-q5-k-s` / `edit` | Distilled Klein 4B GGUF, guidance 1 |
| modifier | `flux2-klein-4b-lowvram` | Same Klein recipe with group offload | Smaller 768px crop and explicit offload |
| trainer | `sd15-lora` | RasterMoves `sd15` / `repaint` | Identity training for the matching inpainting model |
| trainer | `sdxl-lora` | RasterMoves `sdxl` / `repaint` | Identity training for the matching SDXL inpainting model |
| trainer | `flux2-klein-lora` | RasterMoves distilled Klein 4B GGUF | Identity adapter for the same Klein inference recipe |

The SD routes use the dedicated `stable-diffusion-v1-5/stable-diffusion-inpainting` and `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` models. RasterMoves owns their pinned revisions, selected files, checksums and loading. Klein uses RasterMoves' pinned Q5_K_S transformer and matching auxiliary components; it no longer requests bitsandbytes four-bit pipeline quantisation.

YuNet detection uses an aspect-preserving input bounded to 640 pixels on its longest side, then maps face boxes and landmarks back to the original resolution. Set detector option `max_input_size: 0` for native-resolution detection. Training crops and repaired outputs retain source coordinates.

### Memory profiles

Start with `sd15-inpaint-lowvram` on an 8 GB-class GPU. Its name describes a configuration, not a guarantee that every workload fits. SDXL requires more memory and CPU offload can be slow. Klein's quantised transformer still needs memory for its text encoder, activations and other components; training has different requirements from inference. Keep a practical amount of system RAM free and choose smaller crops when appropriate.

`auto` selects the adapter's supported low-memory configuration; `off` disables offload. Ordinary SD repair uses model CPU offload on CUDA; adding ControlNet or an IP-Adapter switches Auto to **sequential CPU offload**. Explicit model/sequential profiles remain selectable. CPU/MPS do not receive CUDA offload hooks. Klein uses RasterMoves group offload. The obsolete `bnb4` option raises a migration error rather than silently selecting a different quantisation method. Inference memory settings do not alter the training runtime.

Each ControlNet and the IP-Adapter image encoder add memory and processing costs. On an 8 GB RTX 4060 Ti, qualify a 512-pixel SD 1.5 repair with one guide first. Multiple guides, SDXL, reference encoders and training require their own measurement; this integration has no real-GPU memory-fit benchmark.

## Inspect plugins and models

```bash
likenessforge plugins
likenessforge models list
likenessforge models download sam2-tiny
likenessforge models download sd15-inpaint-lowvram
likenessforge controlnet-models --json
likenessforge reference-adapters --json
```

Catalogue commands use RasterMoves' canonical model records and do not download weights or import neural frameworks. Model setup and readiness refer to the base model only; selected guidance components are acquired on use through the same project cache and progress callbacks. Readiness is a cache check, not proof that inference fits the GPU or produces a good likeness.

## Identify the face index

```bash
likenessforge faces photo.jpg --detector opencv-yunet --preview faces.png
```

Use the numbered preview to select `--face 0`, another index, or `--face largest`. The repair workflow detects the face, segments it, prepares a square context crop, passes that crop and its mask to the selected RasterMoves modifier, then resizes and composites through the face mask with dilation and Gaussian feathering. It does not paste a rectangular crop into the photograph.

## Repair a face

A lower-memory SD 1.5 starting point:

```bash
likenessforge repair input.png repaired.png \
  --detector opencv-yunet --segmenter soft-face \
  --modifier sd15-inpaint-lowvram --face 0 \
  --lora ./loras/person.safetensors --lora-scale 0.9 \
  --seed 42 -v
```

SDXL:

```bash
likenessforge repair input.png repaired.png \
  --detector opencv-yunet --segmenter sam2-tiny \
  --modifier sdxl-inpaint --face 0 \
  --lora ./loras/person.safetensors --strength 0.52
```

Klein, using an adapter produced by the new training route:

```bash
likenessforge repair input.png repaired.png \
  --detector opencv-yunet --segmenter soft-face \
  --modifier flux2-klein-4b-lowvram --face 0 \
  --lora ./outputs/person-klein/lora/adapter.safetensors \
  --steps 4 --guidance 1 --seed 42 -v
```

Keep the generated LoRA sidecar and its original RasterMoves training run with that adapter. Klein uses the source crop and optional ordered extra references as image conditioning; it has no inpaint-strength, reference-strength or text negative-prompt option in this recipe. CLI defaults and GUI controls reflect that; explicitly supplying unsupported settings reports an error.

You can also select a completed native RasterMoves adapter as `--lora "training:<dataset>/<run>"` or by its actual adapter path within the current project. The backend verifies its exact target and checksum.

Compatible external SD 1.5/SDXL `.safetensors` files remain supported, including files resolved from a Hugging Face LoRA repository. They are staged into the project model cache for RasterMoves to inspect and load. An arbitrary checkpoint or a differently targeted adapter is not made compatible by renaming it. External Klein adapters from the old Diffusers trainer cannot be loaded by the pinned RasterMoves recipe; retrain through the new Klein trainer.

## Reference images and ControlNet guides

These inputs serve different purposes and can accompany a compatible identity LoRA:

| Modifier family | Independent reference photographs | Structural guides |
|---|---|---|
| SD 1.5 | Matching IP-Adapter Plus Face (default) or Plus | Any combination of the 11 SD 1.5 ControlNet presets |
| SDXL | Matching IP-Adapter Plus Face (default) or Plus | Any combination of the five SDXL ControlNet presets |
| Klein 4B, including low-VRAM | Native ordered images; source crop is first | Unsupported; choose SD 1.5/SDXL for ControlNet |

Reference photographs keep their own framing and order. They are never cropped using the target face's coordinates or combined into a contact sheet. RasterMoves bounds each reference's working size while preserving its aspect ratio. `--reference` may be repeated up to eight times. SD selects `sd15-plus-face` or `sdxl-plus-face` automatically when references are present; `--reference-adapter` can choose the matching Plus variant. `--reference-scale` accepts 0–2 and defaults to 0.6. Plus Face is image guidance, not FaceID/InsightFace embedding recognition. Klein has no separate adapter or reference-scale setting.

An SD 1.5 repair with two references and source-derived Canny guidance:

```bash
likenessforge repair scene.png candidate.png \
  --modifier sd15-inpaint-lowvram --face largest \
  --reference front.jpg --reference profile.jpg --reference-scale 0.6 \
  --controlnet sd15-canny source --control-preprocessor canny \
  --control-scale 0.45 --control-end 0.8 --seed 42
```

`source` in a guide entry means the full input photograph; use `./source` to refer to an actual file with that name. A separate guide image must have the same **EXIF-oriented full-image dimensions** as the source. Each guide receives the exact selected face crop and fit used for the photograph. Prepared maps use nearest-neighbour sampling to preserve labels; photographs selected for Canny use Lanczos. RasterMoves performs Canny after its own working resize. Repair-wizard candidates re-crop the unchanged full-scene guide for every crop-margin variant.

Two prepared SDXL guides with different strengths:

```bash
likenessforge repair scene.png candidate.png --modifier sdxl-inpaint \
  --reference front.jpg --reference-adapter sdxl-plus-face \
  --controlnet sdxl-openpose pose.png --controlnet sdxl-depth depth.png \
  --control-scale 0.7 --control-scale 0.4 --control-end 0.85
```

The SD 1.5 catalogue includes canny, depth, openpose, lineart, lineart-anime, softedge, normal, scribble, segmentation, mlsd and tile. SDXL includes canny, depth, openpose, scribble and tile. Canonical publisher revisions and licences are available through `controlnet-models --json`.

`--control-preprocessor none` is the default for a prepared map. Canny is supported by Canny presets and SDXL Scribble; set thresholds with `--canny-low` and `--canny-high` (defaults 100/200, integers satisfying `0 <= low < high <= 255`). Pose, depth, segmentation and other maps must already use their publisher's expected convention; LikenessForge does not infer or download another preprocessor. Maps must be single-frame, opaque, eight-bit images.

Each repeated guide setting accepts one value for all guides or exactly one value per guide. Scale is 0–2; timing is the normalized denoising interval `0 <= start < end <= 1`, not seconds. Missing guides, mixed model families, orphan settings and invalid input geometry fail before generation. New conditioning uses Diffusers; native VRAM-budget/backend options remain unsupported in LikenessForge's identity routes.

Klein receives the source crop first, followed by references in the selected order:

```bash
likenessforge repair scene.png candidate.png --modifier flux2-klein-4b-lowvram \
  --reference front.jpg --reference profile.jpg --steps 4 --guidance 1
```

The same flags work with `repair-wizard` and with `train-wizard` validation. For the latter, guide dimensions refer to the validation photograph, and `--reference` supplies explicit validation references separately from the training `images` directory. Training photos are not automatically reused as validation guidance. Keep evaluation references separate when assessing how well an identity LoRA generalizes.

## Repair wizard

```bash
likenessforge repair-wizard input.png ./outputs/wizard-results \
  --detector opencv-yunet --segmenter soft-face \
  --modifier sd15-inpaint-lowvram --face largest \
  --lora ./loras/person.safetensors --preset balanced
```

| Preset | Candidates | Coverage |
|---|---:|---|
| Quick | 4 | Representative crop, identity and blend choices |
| Balanced | 6 | Adds softer and more original-preserving blends |
| Thorough | 10 | Adds wider crop/merge choices and alternate seeds |

SD variants change crop margin, strength, guidance, step count, LoRA scale, seed, mask feather/dilation and merge opacity. Klein variants keep guidance fixed at 1 and omit strength; they vary the supported settings. Lower merge opacity retains more of the original face texture and expression.

The output directory contains every candidate PNG, `comparison-face.png`, `comparison-full.png` and `wizard-results.json`. Compare both the enlarged face and the full photograph before selecting a result. The manifest records the settings and effective seed for each candidate; the GUI previews the face comparison when the sweep finishes.

## Train a LoRA

The selected detector and segmenter turn each source photograph into a face-focused square at the trainer's preferred resolution. Background blur is the default. Inspect the crops before spending GPU time:

```bash
likenessforge prepare-training ./authorised-photos ./outputs/prepared \
  --detector opencv-yunet --segmenter soft-face --trainer sd15-lora \
  --trigger lf_person -v
```

Then train:

```bash
likenessforge train-lora ./authorised-photos ./outputs/person \
  --detector opencv-yunet --segmenter soft-face \
  --trainer sd15-lora --trigger lf_person \
  --steps 800 --rank 16 --low-vram -v
```

LikenessForge imports the prepared crops into a private RasterMoves dataset, assigns captions from the instance prompt, and calls RasterMoves' training API. SD identity training targets the dedicated repaint model so validation and later repair use the same base. Klein training targets the distilled 4B GGUF recipe, replacing the old Klein Base DreamBooth route. No trainer script is downloaded or launched by LikenessForge.

A successful run retains the prepared dataset, `likenessforge-training.json`, and `lora/adapter.safetensors` with an adjacent `adapter.safetensors.rastermoves.json`. The sidecar binds the exported weights to the authentic RasterMoves adapter reference and cache location. The complete RasterMoves dataset/run also remains under the owning project's `training/` directory. Keep those records together: copying the Klein weight file alone does not provide the verified run needed for inference. These exported sidecars are bound to the originating project cache. Use the native RasterMoves reference in a correctly restored project instead of editing a sidecar to force compatibility. Repeated training must use a fresh output directory; existing exported adapters are preserved.

Training settings such as steps, rank, learning rate and gradient accumulation are passed to RasterMoves. The old free-form Diffusers `--extra-arg` interface is not used by built-in trainers; unsupported arguments report an actionable error. Training requires CUDA, and low-memory mode remains workload dependent.

For Klein:

```bash
likenessforge train-lora ./authorised-photos ./outputs/person-klein \
  --detector opencv-yunet --segmenter soft-face \
  --trainer flux2-klein-lora --trigger lf_person \
  --steps 1000 --low-vram
```

## Training wizard

Keep the validation photograph outside the training-reference set. The wizard trains several candidates and repairs the same holdout photograph with the same validation recipe for each one:

```bash
likenessforge train-wizard ./authorised-photos validation.jpg ./outputs/training-wizard \
  --detector opencv-yunet --segmenter soft-face \
  --trainer sd15-lora --modifier sd15-inpaint-lowvram \
  --trigger lf_person --preset quick --low-vram
```

Trainer and validation modifier must match: `sd15-lora` with `sd15-inpaint-lowvram`, `sdxl-lora` with `sdxl-inpaint`, or `flux2-klein-lora` with either Klein modifier. Matching the family is an initial check; RasterMoves also verifies the adapter's exact target and run provenance.

Quick runs 3 trainings, Balanced 5 and Thorough 8. Variants change training length, rank, learning rate, face crop and background treatment. Every candidate gets its own prepared dataset, exported adapter and sidecar, metadata, and `validation-repair.png`. The root contains `training-comparison-face.png`, `training-comparison-full.png` and `training-wizard-results.json`. Training sweeps can consume substantial GPU time and disk; start with Quick.

## Model storage and progress

![LikenessForge and RasterMoves project-local model and training storage](docs/model-storage.svg)

This diagram explains storage; it is not a screenshot or training-result claim.

Set `LIKENESSFORGE_PROJECT_ROOT` to the owning project before starting an installed wheel. LikenessForge passes that project's `models/` path explicitly to RasterMoves. The integrated backend uses `models/diffusion-hub/` for its selected pipeline snapshots and project-local directories for GGUF and staged LoRA assets. Detector/segmenter and legacy Hugging Face assets remain under `models/huggingface/`. RasterMoves datasets, checkpoints and completed runs live in the sibling `training/` directory. Both `models/` and `training/` are private, ignored paths.

RasterMoves owns generation/training model acquisition, immutable revisions and integrity checks. LikenessForge forwards its progress messages through the shared `ModelProgress` callback and GUI log. Detector and segmenter downloads continue through `ModelStore`. CLI setup commands, GUI setup and runtime use those same owners. Status refreshes do not perform generation or download weights.

Keep framework caches under the same project, as the launchers and `examples/project-local-models.ps1` do. Existing model caches are preserved on upgrade. RasterMoves' file layout and pinned revisions differ from the old backend, so it may need another download; a pre-existing unrelated snapshot is not assumed equivalent. Keep private output directories beneath ignored `outputs/` or another deliberately private location.

Review cache and training contents before cleanup. Removing `models/` requires reacquiring models and can break sidecar-bound adapters until the corresponding cache is restored. Removing `training/` removes private source copies, checkpoint state and the authentic run records required for trained-adapter validation. The migration does not delete either location.

On Windows, `scripts/prepare_windows_runtime.py` retains the existing narrowly scoped repair for Torch wheels missing `top_level.txt`. Run it without `--apply` to inspect the proposed module-name metadata; it does not modify model code or download weights.

## Migration from 0.5.x

Run `uv sync --extra all` or the usual desktop launcher after applying this source update. The lock replaces the released RasterMoves 0.8.1 wheel with an immutable 0.9.0 source archive; ordinary repairs, existing RasterMoves-trained LoRAs and their sidecars keep the same contracts. No training-format migration is required.

`--reference` is now enabled for every built-in modifier. SD reference photographs choose matching Plus Face automatically; Klein uses its native ordered images. New guide/reference settings are optional and ordinary unconditioned repair retains its defaults. The automatic SD memory profile uses sequential CUDA CPU offload when guidance is selected. Model setup and cache labels now explicitly refer to base assets; extra conditioning components download when used, subject to offline mode.

Guide/reference filenames remain private inputs. CLI and GUI output checks prevent final repair and wizard outputs from overwriting those inputs, including existing hardlink aliases. Debug traces and wizard manifests include conditioning settings and image dimensions; retain these outputs privately.

## Migration from 0.4.x

| Existing configuration or asset | Current behaviour |
|---|---|
| Built-in modifier/trainer names and old import paths | Kept as compatibility entry points; implementation delegates to RasterMoves |
| Detector, segmenter, face selection, crops and final blend | Continue through the shared LikenessForge workflows |
| Direct Diffusers inference and downloaded DreamBooth scripts | Removed from built-in routes; RasterMoves owns inference and training |
| SD 1.5/SDXL identity LoRA | Compatible external safetensors are staged and validated; new trainings target repaint |
| Old Klein Base/standard Diffusers LoRA | Not automatically converted; retrain with the matching RasterMoves Klein recipe |
| Klein `guidance: 4`, strength, or text negative prompt | Use fixed guidance 1; omit strength and negative prompt |
| Klein `bnb4` memory profile | Use `auto`/supported offload; the transformer is RasterMoves' Q5_K_S GGUF |
| Extra identity references during repair | Supported since 0.6.0: matching SD IP-Adapter or native Klein images |
| Trainer `--extra-arg` | No free-form Diffusers script invocation; configure supported RasterMoves settings |
| Existing models, training data and output files | Preserved; no automatic deletion or weight conversion |

Update the environment with `uv sync --extra all` after applying the source update. The dependency lock changes with the backend so GUI bootstrap, CLI and training install a compatible runtime together. Revisit old YAML options; the sample configuration pairs the SD 1.5 trainer and modifier and demonstrates the supported defaults.

The full migration is source work until a matching LikenessForge release is published. Synthetic regression tests and offscreen GUI checks establish routing and validation behaviour. They do not establish GPU memory fit, real model inference or likeness quality.

## Configuration file

```bash
likenessforge repair input.png output.png \
  --config examples/likenessforge.yaml --face 1 \
  --lora person.safetensors -v
```

Plugin selections may be strings or mappings with `name` and `options`. Existing custom plugin entry-point groups and `some.module:ClassName` loading remain available. Implement the relevant class in `likenessforge.plugins.base`. Built-in generation is routed through RasterMoves; explicitly installed third-party plugins retain responsibility for their own runtime and data handling.

The same ordered ControlNet entries can be configured in YAML/JSON/TOML under `plugins.modifier.options.controlnets`. Each entry requires `model` and `image`, with optional `scale`, `start`, `end`, `preprocessor`, `canny_low` and `canny_high`. `reference_adapter` and `reference_scale` are modifier options and require explicit reference images. See [the conditioned configuration](examples/conditioned-repair.yaml). Relative guide paths are resolved against the command's current working directory. Explicit CLI guide entries replace the configuration's guide list; omitted CLI conditioning options retain configured values.

## Debugging

`-v/--verbose` records the original, numbered face preview, full mask, face crop, crop mask, generated face and final composite, plus `trace.json`. Use `--debug-dir ./outputs/debug` to choose the trace root. The trace records plugin/model identity, face coordinates, crop size, seed, LoRA, inference and blending settings; RasterMoves diagnostics are attached where available. These files can contain complete portraits and local paths.

## Before every new workflow

Check the latest stable official releases and the actual installed/imported versions. Do not infer runtime identity from a directory name or mutable development checkout. Read the selected versions' model requirements and current limitations. Follow the [DanceFlow release preflight](https://github.com/kieransimkin/DanceFlow/blob/main/docs/workflows/release-preflight.md), [capability references](https://github.com/kieransimkin/DanceFlow/blob/main/docs/capabilities/index.md) and [ecosystem guide](docs/ECOSYSTEM.md). Use applicable supported capabilities without expanding a task into unrelated downloads, training or publication.

## Tests and GitHub CI

The test/build workflow exercises the supported Python matrix, synthetic unit tests, offscreen Qt construction, Ruff, launcher checks, and wheel/source distribution validation. Tests must not download model weights or start the VibeFlow tray. Run:

```bash
uv sync --extra gui --extra dev
QT_QPA_PLATFORM=offscreen VIBEFLOW_AUTOSTART=0 uv run pytest -q
uv run ruff check src tests scripts
uv build
uv run twine check --strict dist/*.whl dist/*.tar.gz
uv run python scripts/validate_distribution.py dist
```

Before test/build commands, probe the intended temporary directory for create, read, atomic rename and cleanup access as described in `AGENTS.md`. On Windows, focused tests can use `pwsh ./scripts/Invoke-Tests.ps1 <test-path> [...]`; the wrapper isolates its temporary state and rejects an omitted test selection. GitHub Actions owns the complete platform matrix. Model-backed GPU checks and physical desktop acceptance are separate evidence.

Repository text uses LF through `.gitattributes`; declared binary media, archives, fonts and model formats remain byte-exact.

## Privacy and responsible use

Built-in workflows process images locally. First-use model downloads contact their upstream sources. RasterMoves emits local VibeFlow bitmap events for generated working/inference/final crop stages; a connected tray can display or retain them in its history. These are RasterMoves face-crop results, not an independently reviewed final LikenessForge composite. `VIBEFLOW_AUTOSTART=0` prevents automatic tray launch but does not disable bitmap publication. Custom plugins may have different handling. Keep authorised portraits, identity weights, training runs, trace files and model tokens out of source and release artifacts. Review generated candidates before use and respect each model's terms. Preparing a repair does not approve publication.

## Contribute

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md), use the existing plugin/workflow owners, include synthetic regression coverage and update the README for every behaviour change. Contribute via [LikenessForge pull requests](https://github.com/kieransimkin/LikenessForge/pulls). Shared inference/training engine changes belong in [RasterMoves](https://github.com/kieransimkin/RasterMoves), rather than a copied engine inside LikenessForge.

Tagged releases run validation before publishing immutable distributions and checksums to GitHub. Registry publication is separate. No model weights, trained identity LoRAs or private examples belong in those distributions.

### Operation progress

The desktop status bar reports the number of active tasks and oldest elapsed time even while a model backend is quiet; existing model/step progress remains visible. The timer stops when the final worker finishes.
