# Agent instructions for LikenessForge

- LikenessForge is the DanceFlow ecosystem's modular facial-likeness repair and identity-LoRA tool. Preserve the separation between face detectors, face segmenters, image modifiers and LoRA trainers.
- Do not hard-code a model into the repair workflow. New inference and training backends must implement the plugin interfaces and remain selectable by CLI/config/GUI.
- The Qt GUI is an orchestration frontend over the same `ModelStore`, plugin registry, `RepairWorkflow` and `TrainingWorkflow` used by the CLI. Do not duplicate model download, crop/segment, training, inference or compositing logic in GUI-only code.
- Model-backed plugins must acquire weights through their canonical Hugging Face/PyTorch-compatible source and cache them through `ModelStore` or the underlying framework cache. Preserve structured `ModelProgress` reporting so frontends can show live downloads. Never commit model weights.
- Keep low-VRAM behaviour explicit. A backend marked low-VRAM should either fit an 8 GB-class GPU in its documented mode, or clearly state the hardware-specific limitation and use offload/quantisation rather than silently OOMing.
- Keep private training images, generated portraits, model tokens and LoRA weights out of fixtures, logs, packages and source control. Tests must use synthetic images and mocked model adapters.
- Every feature change must update README.md and add/adjust tests. GUI tests should use `QT_QPA_PLATFORM=offscreen` and must not download model weights. Keep the uv bootstrap launchers working without a preinstalled Python.
- The verbose trace is a compatibility feature: it should continue to expose each stage and save every intermediate image when enabled. GUI live logging is additive to this persisted trace.
- Website: https://kieransimkin.co.uk/danceflow/

## Marketing, documentation and handoff

- Keep README.md and package metadata current for every capability, command, default or integration change. Lead with the user benefit, shortest setup path, supported environments and material current limitations; do not copy internal incident histories into adopter-facing copy.
- Include canonical website and repository/contribution links in README and supported metadata fields. Keep discoverability phrases truthful; local phrase counts are not external search demand. Avoid guaranteed likeness or universal VRAM claims.
- Inspect capabilities fully and identify a concrete reusable improvement where justified; use the existing plugin/workflow owners. Submit improvements with documentation, synthetic tests and a reproducible example to https://github.com/kieransimkin/LikenessForge/pulls. See CONTRIBUTING.md for checks and privacy requirements.
- Keep DanceFlow membership and explicit file handoffs distinct from implemented automatic integrations. Preserve canonical artwork, private reference/LoRA provenance and human review of each candidate; preparing a repair does not approve public use.
- Validate built wheel/source metadata, links, source/version identity and private-file exclusions before publishing a fresh matching immutable release. Verify each configured registry separately; do not infer a registry listing from GitHub.

## Full ecosystem and release preflight

Before every new workflow run, check the latest stable official release and observe the actual runtime used by the job. Follow [the shared preflight](https://github.com/kieransimkin/DanceFlow/blob/main/docs/workflows/release-preflight.md) and this project's [people-and-agent guide](docs/ECOSYSTEM.md). Review the complete relevant capability inventory rather than only a familiar command. Consider every DanceFlow component against the actual task; use and compose all applicable supported capabilities, and improve a concrete reusable gap in its canonical repository. Record why existing capabilities suffice when no change is justified. No catalogue checklist expands the task, authorises model downloads/training, or proves integration. Preserve exact source/package identity, clocks, model-local storage, privacy, costs, immutable releases and separate deployment gates.

## Preflight temporary-directory access

Before any long, costly, model-backed, media-rendering, build, test, packaging or release command that creates private or atomic temporary directories, run a disposable preflight with the exact runtime, user or sandbox, and intended output parent. The probe must create a unique directory, write and read a file, atomically rename it, then remove the file and directory.

Keep temporary data and caches under the owning project on `Z:`; model weights and model-specific caches remain under that project's ignored `models/`. If the probe returns `WinError 5`, access denied, a rename failure or a cleanup failure, stop before the expensive command. Preserve the exact error and use the documented narrowly approved unrestricted recovery from the outset only when the task requires it. Use a fresh output directory and do not repeat the already-failing full job in the restricted shell.

After any unrestricted recovery, verify that the final output is readable and writable from the normal managed environment. If it is not, copy the completed bytes into a pre-created project-local directory that passed the probe, verify hashes, and retain the original failure and recovery evidence. Do not edit global ACLs, switch caches to `C:`, terminate unrelated processes or claim the underlying permission problem is fixed. Repositories that own temporary-directory creation should provide and test a reusable preflight helper rather than relying only on this instruction.

## Observable long-running operations (shared DanceFlow standard)

- Treat every remote-host operation (including loopback services), model load/download/inference, CPU/GPU-heavy task, large disk scan/copy/hash/archive, subprocess, and retry/polling wait as potentially slow. Announce the actual phase before starting; emit elapsed-time heartbeats during indeterminate waits (aim for 10–15 seconds), and real byte/item/frame/step counts when known. Do not fabricate percentages, ETAs, or completion.
- Preserve existing native progress callbacks and job IDs. CLI progress belongs on stderr (or the documented opt-in diagnostic stream); MCP/JSON stdout remains protocol-only. GUI work must stay off the UI thread, marshal progress safely to the UI, display a meaningful phase and elapsed time, and expose cancellation only where supported. Stop heartbeat/timers on success, failure and cancellation.
- Report the safe service/operation, retry attempt, reason/status, remaining deadline and next delay when applicable. Never log credentials, signed URLs, request bodies, private input names or raw sensitive upstream errors. Preserve explicit network/model/paid-use consent, bounded retry/timeouts and cancellation; never add an automatic retry of a billable or non-idempotent request merely to report progress.
- Keep durable artifacts, exact source/runtime identity, review and registry gates distinct from progress. Reuse the canonical component APIs and project-local ignored model caches. Before expensive temporary-file work, verify create/write/read/rename/delete in the intended parent under the actual runtime; do not weaken security settings or move existing caches silently.
- Update README and relevant tests for behavior changes. Use synthetic/mocked slow operations to verify early progress, monotonic elapsed time, clean machine-readable output, and truthful success/failure/cancellation. For GUI changes verify real rendered feedback and responsiveness where the host is available; distinguish unverified host acceptance from passing unit tests.
