# LikenessForge

![LikenessForge logo](docs/branding/logo.svg)

**Repair facial likeness while keeping the composition you chose.**

By [Kieran Simkin](https://kieransimkin.co.uk/) · Part of [DanceFlow](https://kieransimkin.co.uk/danceflow/) · [Kieran's music](https://kieransimkin.co.uk/my-songs/)

Use a local CLI or Qt desktop GUI to select a face, train or apply an identity LoRA, and compare repaired candidates. LikenessForge owns face detection, segmentation, crops and the final feathered composite. **RasterMoves performs all built-in image generation and LoRA training**, including repair-wizard candidates and training-wizard validation images. Both frontends use the same plugins and workflows.

The 0.5.0 source update uses the released [RasterMoves 0.8.1](https://github.com/kieransimkin/RasterMoves/releases/tag/v0.8.1) Python API. It removes LikenessForge's separate Diffusers pipelines and downloaded DreamBooth scripts. See [migration from 0.4.x](#migration-from-04x) before reusing FLUX settings or identity weights. Results depend on the model, training data and settings; likeness quality requires human review.

## Find your route

[Requirements](#requirements-and-scope) · [Start the GUI](#start-the-desktop-gui-recommended) · [Built-in plugins](#built-in-plugins) · [Repair a face](#repair-a-face) · [Repair wizard](#repair-wizard) · [Train a LoRA](#train-a-lora) · [Training wizard](#training-wizard) · [Model storage](#model-storage-and-progress) · [Migration](#migration-from-04x)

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

The launchers bootstrap Astral `uv` when needed, install the Python version in `.python-version`, sync the `all` extra, and open the GUI. First start can download Python and Python packages. Model weights are separate: use **Download / install selected model weights**, or let the selected workflow acquire them on first use. The model panel and live status report the shared model setup path.

The GUI has four workflows:

1. **Train likeness LoRA:** prepare face-focused crops from several authorised photographs and train an identity adapter through RasterMoves.
2. **Training wizard:** compare several trainings on the same holdout photograph with fixed repair settings.
3. **Repair photograph:** select the target face and tune one repair's inference and blending settings.
4. **Repair wizard:** compare a bounded Quick/Balanced/Thorough sweep and retain every candidate and its settings.

Training-reference lists accept multiple files, and source, validation and LoRA fields support file pickers and drag-and-drop. Built-in repair models use the source crop and optional identity LoRA. Additional identity-reference images at inference time are unavailable in RasterMoves 0.8.1; the GUI explains this and disables those controls. Use the training tabs to learn an identity from several references.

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

Or use `python -m pip install -e '.[all]'`. For CLI repair with the default detector, use `.[faces,diffusion]`; add `sam` to use SAM segmentation. RasterMoves' released inference requirements select Diffusers 0.38 and Transformers below 5. Do not restore the old LikenessForge Diffusers 0.41/Transformers 5 requirements in the same environment. Use the appropriate PyTorch/CUDA package source for the actual machine when the default wheel is unsuitable.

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

`auto` selects the adapter's supported low-memory configuration; `off` disables offload. SD models support model or sequential CPU offload on CUDA. Klein uses RasterMoves group offload. The obsolete `bnb4` option raises a migration error rather than silently selecting a different quantisation method. Inference memory settings do not alter the training runtime.

## Inspect plugins and models

```bash
likenessforge plugins
likenessforge models list
likenessforge models download sam2-tiny
likenessforge models download sd15-inpaint-lowvram
```

Model setup, readiness reporting and actual execution share the same backend acquisition policy. Model readiness is a cache check, not proof that inference fits the GPU or produces a good likeness.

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

Keep the generated LoRA sidecar and its original RasterMoves training run with that adapter. Klein uses the source crop as image conditioning and has no inpaint-strength or text negative-prompt option in this recipe. CLI defaults and GUI controls reflect that; explicitly supplying unsupported settings reports an error. `--reference` is retained for compatible custom modifiers, but the built-in RasterMoves adapters reject extra images before rendering. They do not ignore the images or invent a substitute reference workflow.

You can also select a completed native RasterMoves adapter as `--lora "training:<dataset>/<run>"` or by its actual adapter path within the current project. The backend verifies its exact target and checksum.

Compatible external SD 1.5/SDXL `.safetensors` files remain supported, including files resolved from a Hugging Face LoRA repository. They are staged into the project model cache for RasterMoves to inspect and load. An arbitrary checkpoint or a differently targeted adapter is not made compatible by renaming it. External Klein adapters from the old Diffusers trainer cannot be loaded by the pinned RasterMoves recipe; retrain through the new Klein trainer.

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

## Migration from 0.4.x

| Existing configuration or asset | 0.5.0 behaviour |
|---|---|
| Built-in modifier/trainer names and old import paths | Kept as compatibility entry points; implementation delegates to RasterMoves |
| Detector, segmenter, face selection, crops and final blend | Continue through the shared LikenessForge workflows |
| Direct Diffusers inference and downloaded DreamBooth scripts | Removed from built-in routes; RasterMoves owns inference and training |
| SD 1.5/SDXL identity LoRA | Compatible external safetensors are staged and validated; new trainings target repaint |
| Old Klein Base/standard Diffusers LoRA | Not automatically converted; retrain with the matching RasterMoves Klein recipe |
| Klein `guidance: 4`, strength, or text negative prompt | Use fixed guidance 1; omit strength and negative prompt |
| Klein `bnb4` memory profile | Use `auto`/supported offload; the transformer is RasterMoves' Q5_K_S GGUF |
| Extra identity references during repair | Unsupported by RasterMoves 0.8.1; use reference photos for training instead |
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
