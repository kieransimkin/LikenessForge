# Changelog

## 0.6.0 — unreleased

### Structural guidance and independent identity references

- Pin RasterMoves 0.9.0 source commit `e9bdd607e2c1d3bedfdd52635dc44eae2faea924` and its archive checksum. The verified stable release at integration time is still 0.8.1; the dependency explicitly selects the newer source.
- Enable ordered reference photographs on all built-in modifiers: matching IP-Adapter Plus Face/Plus for SD 1.5 and SDXL, and native source-first references for Klein. Enforce the upstream eight-reference limit and model-specific scale/adapter rules.
- Add multiple ControlNet guides from RasterMoves's canonical 16-preset catalogue, with individual strength, denoising interval, prepared-map/Canny selection and thresholds.
- Align each full-scene guide with LikenessForge's exact face crop and fit. Preserve discrete prepared-map values, EXIF orientation, independent reference framing, and input ownership. Re-crop guides for each repair-wizard candidate.
- Expose the same inputs through CLI, YAML/JSON/TOML, Qt conditioning editors, repair sweeps and training-wizard validation. Keep training references separate from explicitly selected validation guidance. Add framework-free catalogue commands.
- Use sequential CUDA offload automatically for conditioned SD requests while retaining ordinary repair defaults and explicit profiles. Label base-model cache/setup status accurately; guidance components are acquired on use.
- Record conditioning in wizard/debug metadata and protect guide/reference inputs from output-path and hardlink collisions. Preserve the existing RasterMoves training and LoRA sidecar contracts.

Verification uses synthetic images, mocked numerical generation, the real RasterMoves input planner and offscreen Qt. GPU inference/training, physical Windows GUI behavior and likeness quality remain separate acceptance checks.

## 0.5.0 — unreleased

### RasterMoves generation and training

- Route all built-in SD 1.5, SDXL and FLUX.2 Klein generation through the released RasterMoves 0.8.1 Python API. Repairs, repair sweeps and training validation share that route.
- Delegate built-in LoRA training to RasterMoves, with matching SD repaint targets and the distilled Klein 4B Q5_K_S recipe. Remove the separate Diffusers pipelines and downloaded DreamBooth scripts.
- Retain public plugin names and legacy import paths, detector/segmenter interfaces, face preparation, masked blending, comparison sheets and verbose intermediates.
- Integrate backend model setup, cache checks, progress, local VibeFlow crop events, supported memory profiles and adapter provenance. Export trained weights with an adjacent RasterMoves sidecar and retain the authentic private training run.
- Align inference and training dependencies and the environment lock with RasterMoves' released runtime.

### Migration requirements

- Klein uses fixed guidance 1 and RasterMoves' Q5_K_S/group-offload path. It does not accept the former bnb4 profile, strength or text negative prompt.
- Additional identity-reference images during repair are unsupported in RasterMoves 0.8.1. Built-in requests fail explicitly, and GUI controls explain the limitation. Multi-image identity training remains available.
- Existing compatible SD safetensors remain usable after backend validation. Standard external Klein/Diffusers LoRAs require retraining; they are not converted or relabelled as RasterMoves adapters.
- Free-form Diffusers trainer arguments are no longer passed to built-in trainers.
- Existing models, photographs and output files are preserved. The new model cache may require its own pinned files. Keep exported LoRA sidecars and original RasterMoves run directories with their weights.

This is a source migration, not a published-release or GPU-quality claim. See the README for installation, supported routes, examples and verification limits.
