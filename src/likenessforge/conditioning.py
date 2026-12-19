"""Shared structural-guide geometry and image-input ownership for repair.

RasterMoves owns the conditioning catalogue, validation and preprocessing. This
module applies LikenessForge's face crop to full-scene guides before handing
them to that engine; independent reference portraits never receive that crop.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path

from PIL import Image, ImageOps


def controlnet_selections(options):
    """Read serializable guide settings without opening images or model files."""
    entries = (options or {}).get("controlnets", ())
    if not isinstance(entries, (list, tuple)):
        raise TypeError("controlnets must be an ordered list of guide mappings.")
    if not entries:
        return ()
    from rastermoves.conditioning import ControlNetSelection
    from rastermoves.errors import UpscaleError

    allowed = {"model", "image", "scale", "start", "end", "preprocessor", "canny_low", "canny_high"}
    selections = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, Mapping):
            raise TypeError(f"ControlNet guide {index} must be a mapping.")
        unknown = set(entry) - allowed
        if unknown:
            raise ValueError(f"Unknown ControlNet settings: {', '.join(sorted(unknown))}")
        if "model" not in entry or "image" not in entry:
            raise ValueError("Each ControlNet guide requires model and image; use image: source for the source image.")
        image = entry["image"]
        if not isinstance(image, (str, Path)) or not str(image).strip():
            raise ValueError("A ControlNet image must be a file path or the literal 'source'.")
        selection = ControlNetSelection(**{key: value for key, value in entry.items() if key != "image"})
        try:
            selections.append(selection.validate())
        except UpscaleError as exc:
            raise ValueError(str(exc)) from exc
    return tuple(selections)


def conditioning_input_paths(options):
    """Return guide paths in selection order, excluding source-image shortcuts."""
    controlnet_selections(options)
    return tuple(Path(entry["image"]).expanduser() for entry in (options or {}).get("controlnets", ())
                 if entry["image"] != "source")


def _image_path(image):
    if isinstance(image, (str, Path)):
        return Path(image).expanduser()
    filename = getattr(image, "filename", None)
    return Path(filename).expanduser() if filename else None


def validate_output_paths(outputs, *, source=None, reference_images=(), options=None):
    """Protect source/reference/guide files, including existing hardlink aliases."""
    outputs = (outputs,) if isinstance(outputs, (str, Path)) else tuple(outputs)
    inputs = [_image_path(source), *(_image_path(value) for value in (reference_images or ())),
              *conditioning_input_paths(options)]
    for output in outputs:
        destination = Path(output).expanduser()
        for original in filter(None, inputs):
            same = destination.resolve() == original.resolve()
            if not same and destination.exists() and original.exists():
                same = destination.samefile(original)
            if same:
                raise ValueError("An output would overwrite a source, reference or ControlNet image. Choose another destination.")


def load_rgb_image(value):
    """Return a detached, oriented sRGB image while preserving caller ownership."""
    from rastermoves.pipeline import _prepare
    from rastermoves.resolution import check_source_size

    context = nullcontext(value) if isinstance(value, Image.Image) else Image.open(value)
    with context as opened:
        check_source_size(*opened.size)
        color, alpha, _ = _prepare(opened)
        if alpha is not None:
            alpha.close()
    filename = _image_path(value)
    if filename is not None:
        color.filename = str(filename)
    return color


def validate_control_image(image):
    """Reject map formats that would lose semantics when converted to RGB."""
    from rastermoves.pipeline import _high_bit_depth
    from rastermoves.resolution import check_source_size

    if not isinstance(image, Image.Image):
        raise TypeError("Control images must be decoded Pillow images.")
    check_source_size(*image.size)
    if (getattr(image, "n_frames", 1) != 1 or _high_bit_depth(image)
            or "A" in image.getbands() or "transparency" in image.info):
        raise ValueError("Control images must be single opaque 8-bit maps or photographs.")
    return image


def load_control_images(options, source):
    """Decode full-scene maps once, rejecting lossy conversions before cropping.

    The returned images are owned by the caller. Use ``control_image_inputs`` in
    workflows so both successful and failed jobs close these copies.
    """
    selections = controlnet_selections(options)
    if not selections:
        return []
    with ImageOps.exif_transpose(source) as oriented:
        source_size = oriented.size
    images = []
    try:
        for entry in options["controlnets"]:
            value = source if entry["image"] == "source" else Path(entry["image"]).expanduser()
            context = nullcontext(value) if isinstance(value, Image.Image) else Image.open(value)
            with context as opened:
                validate_control_image(opened)
                # Semantic depth/normal/segmentation maps must not be colour-managed.
                with ImageOps.exif_transpose(opened) as oriented:
                    image = oriented.convert("RGB")
            images.append(image)
            if image.size != source_size:
                raise ValueError(
                    "Control image dimensions must match the oriented full source image; "
                    "LikenessForge applies the face crop automatically."
                )
        return images
    except BaseException:
        for image in images:
            image.close()
        raise


@contextmanager
def control_image_inputs(options, source):
    images = load_control_images(options, source)
    try:
        yield images
    finally:
        for image in images:
            image.close()


def crop_control_images(options, images, crop_box, size):
    """Match prepare_face_crop's crop and fit without blending semantic labels."""
    selections = controlnet_selections(options)
    if len(images) != len(selections):
        raise ValueError("Provide exactly one full-scene guide per ControlNet selection.")
    box = crop_box.as_tuple() if hasattr(crop_box, "as_tuple") else crop_box
    size = (size, size) if isinstance(size, int) else tuple(size)
    cropped = []
    try:
        for image, selection in zip(images, selections):
            method = Image.Resampling.LANCZOS if selection.preprocessor == "canny" else Image.Resampling.NEAREST
            with image.crop(box) as region:
                cropped.append(ImageOps.fit(region, size, method=method))
        return cropped
    except BaseException:
        for image in cropped:
            image.close()
        raise


def conditioning_metadata(options, references=()):
    """Record geometry/settings without embedding private image bytes or paths."""
    selections = controlnet_selections(options)
    entries = (options or {}).get("controlnets", ())
    return {
        "controlnets": [dict(selection.to_dict(), image="source" if entry["image"] == "source" else "file")
                        for selection, entry in zip(selections, entries)],
        "reference_adapter": (options or {}).get("reference_adapter", "auto" if references else None),
        "reference_scale": (options or {}).get("reference_scale", 0.6),
        "reference_count": len(references or ()),
        "reference_sizes": [list(image.size) if isinstance(image, Image.Image) else None
                            for image in (references or ())],
    }
