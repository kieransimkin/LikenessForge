"""Compatibility imports; RasterMoves owns every built-in inpainting operation."""
from likenessforge.plugins.modifiers.rastermoves import SD15InpaintModifier, SDXLInpaintModifier

__all__ = ["SD15InpaintModifier", "SDXLInpaintModifier"]
