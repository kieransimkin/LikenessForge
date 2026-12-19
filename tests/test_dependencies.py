from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def test_default_dependency_graph_does_not_include_facenet_pytorch():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "facenet-pytorch" not in pyproject
    assert '"opencv-python-headless>=4.10"' in pyproject


def test_yunet_is_documented_as_default_detector():
    from likenessforge.config import ForgeConfig

    assert ForgeConfig().detector.name == "opencv-yunet"


def test_platform_cache_dependency_removed():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "platformdirs" not in pyproject


def test_sam_segmentation_installs_the_fast_processor_image_runtime():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    # Transformers 4.57's Sam2Processor requires Sam2ImageProcessorFast.
    for extra in ("sam", "all"):
        assert any(requirement.startswith("torchvision>=") for requirement in extras[extra])
    assert any(requirement == "transformers>=4.57.1,<5" for requirement in extras["sam"])


def test_image_and_training_extras_pin_the_same_conditioning_source():
    from likenessforge.raster_backend import RASTERMOVES_SOURCE, RASTERMOVES_VERSION

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    archive = f"https://github.com/kieransimkin/RasterMoves/archive/{RASTERMOVES_SOURCE}.tar.gz"
    assert f"rastermoves @ {archive}" in project["dependencies"]
    assert RASTERMOVES_VERSION == "0.9.0" and len(RASTERMOVES_SOURCE) == 40
    for extra in ("diffusion", "training", "lowvram", "all"):
        feature = "refine" if extra == "training" else "controlnet"
        assert f"rastermoves[{feature}] @ {archive}" in extras[extra]
        assert not any(requirement.startswith(("diffusers", "bitsandbytes")) for requirement in extras[extra])


def test_lock_records_source_archive_and_integrity():
    from likenessforge.raster_backend import RASTERMOVES_SOURCE

    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    package = next(item for item in lock["package"] if item["name"] == "rastermoves")
    assert package["version"] == "0.9.0"
    assert RASTERMOVES_SOURCE in package["source"]["url"]
    assert package["sdist"]["hash"].startswith("sha256:")


def test_toml_configuration_preserves_rastermoves_options(tmp_path):
    from likenessforge.config import load_config
    config = tmp_path / "config.toml"
    config.write_text('[plugins.modifier]\nname="sd15-inpaint-lowvram"\n'
                      '[plugins.modifier.options]\noffline=true\nworking_edge=512\n', encoding="utf-8")
    parsed = load_config(config)
    assert parsed.modifier.options == {"offline": True, "working_edge": 512}
