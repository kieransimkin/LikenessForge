# Architecture

LikenessForge separates face preparation and composition from generation. Its four plugin families remain selectable through the shared CLI/configuration/Qt GUI registry:

1. **Detector:** returns numbered face boxes and landmarks. OpenCV YuNet is the default.
2. **Segmenter:** turns the chosen face into a mask. The geometric fallback and SAM 2.1 Tiny remain independent of inference.
3. **Modifier:** receives the prepared RGB crop, mask, prompt, identity adapter, seed and settings. Every built-in modifier delegates generation to `rastermoves.diffusion.render`.
4. **Trainer:** receives prepared face crops and the training request. Every built-in trainer uses RasterMoves' dataset and training APIs.

The integration targets released RasterMoves 0.8.1. LikenessForge contains no parallel built-in Diffusers inference engine or downloaded DreamBooth trainer. Existing plugin names and old modifier/trainer module imports remain compatibility routes to the new adapters.

## Repair data flow

`RepairWorkflow` owns detection, face selection, segmentation, a square context crop and the final masked composite. The modifier maps the request to RasterMoves `DiffusionOptions` and calls the public `render` API with the explicit project model-cache path. SD 1.5/SDXL use `repaint` with the crop mask. Klein uses its supported `edit` recipe; LikenessForge still limits the final full-image composite to the chosen face mask.

RasterMoves owns model selection, pinned acquisition, LoRA compatibility checks, precision/offload, diffusion sampling and generated image reconstruction. LikenessForge maps RasterMoves progress into shared status events and retains diagnostics alongside its verbose trace. It resizes the returned crop into source coordinates and applies dilation, Gaussian feathering and merge opacity. The crop is never pasted as a rectangle.

The released Klein recipe has fixed guidance 1, no strength or text negative prompt, and no additional reference-image argument. The frontends select supported defaults; an explicitly unsupported request fails before rendering. Extra reference images are not flattened into an invented contact sheet or silently ignored. The request type retains that field for third-party plugins which support it.

## Identity LoRA data flow

`TrainingWorkflow` detects and segments each authorised photograph, tightens the crop around the mask, chooses the trainer's resolution and suppresses background detail. The RasterMoves trainer adapter imports those prepared crops into a private dataset, supplies instance captions and invokes `train_dataset`.

SD training selects the `repaint` target so a completed adapter matches the dedicated inpainting model used in validation. Klein training selects the same distilled `flux2-klein-4b-q5-k-s` recipe used in repair. The prior Klein Base DreamBooth weights are not automatically converted.

RasterMoves returns an immutable `training:<dataset>/<run>` reference after its own checks succeed. LikenessForge exports the weights to the requested output directory and writes an adjacent `.rastermoves.json` sidecar containing the adapter reference, model/mode, cache location and digest. Repair resolves that provenance back to the authentic run and validates the exported weights. The original dataset/run must be retained; a sidecar does not replace it or grant compatibility to arbitrary external weights.

Native `training:<dataset>/<run>` selectors and actual adapter paths in the current project are also resolved through RasterMoves. Compatible external SD `.safetensors` files can be staged into RasterMoves' local LoRA cache for inspection/loading. External Klein adapters lack the required RasterMoves training format and target provenance and are rejected with retraining guidance.

Both wizards reuse these same owners. Repair sweeps call the modifier for every candidate. Training sweeps train each candidate, then validate it through the ordinary repair workflow with a fixed holdout image and settings. No frontend implements another sampling path.

## Storage and progress

`ModelStore` resolves the owning LikenessForge project. The integration passes `models/` explicitly to RasterMoves, whose pipeline downloads use `models/diffusion-hub/`; detector/segmenter and legacy Hugging Face assets remain in `models/huggingface/`. RasterMoves places imported datasets, checkpoint state and completed run records in the sibling `training/` directory. Both locations and the output/debug paths must remain private and excluded from distributions.

The setup command, GUI model setup and runtime call the same acquisition owner. RasterMoves validates selected pinned files and GGUF assets. Readiness checks inspect cached evidence without starting inference or downloading weights. `ModelProgress` stays independent of Qt; it carries model/file lifecycle and RasterMoves progress messages to the frontends.

## Desktop GUI

`likenessforge.gui` constructs plugins and invokes `RepairWorkflow`/`TrainingWorkflow` in `TaskThread` workers. The four tabs are Train likeness LoRA, Training wizard, Repair photograph and Repair wizard. Selection changes update supported inference controls, matching trainer/modifier hints and model status. Training references remain available; additional inference references are disabled for the built-in RasterMoves routes.

RasterMoves render calls retain its local VibeFlow bitmap events for working/inference/final crop stages. Those events are distinct from LikenessForge's final composited image and may be displayed or archived by the connected tray. `VIBEFLOW_AUTOSTART=0` prevents automatic tray launch; it does not disable publication.

The GUI uses the same preparation, training, download, inference and composition methods as the CLI. `DebugSink`'s event callback adds live reporting while preserving its persisted stage records and intermediate images.

## Extensions

Third-party entry-point groups remain:

- `likenessforge.detectors`
- `likenessforge.segmenters`
- `likenessforge.modifiers`
- `likenessforge.trainers`

A CLI/config plugin name can also be `some.module:ClassName`. External plugins retain their public interfaces and responsibility for their execution and data handling. The guarantee that all image generation uses RasterMoves applies to the supplied built-in workflows; explicitly installed external implementations are not rewritten or intercepted.

## Bootstrap and verification

`.python-version` pins the default interpreter. The shell, PowerShell and batch launchers bootstrap `uv`, install Python, sync the `all` extra and launch the GUI. RasterMoves' released refinement dependency set owns the Diffusers/Transformers versions for both generation and training; the conflicting former LikenessForge pins are removed together.

Synthetic tests exercise adapter delegation, model and LoRA validation, progress, wizard routing and masked composition. Offscreen Qt tests cover frontends without models. Packaging checks exclude private assets and validate installed entry points. These checks do not establish GPU memory fit, physical GUI behaviour or likeness quality.
