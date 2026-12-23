"""Compatibility entry point for the sample checker and preview renderer."""

from image_lottie.cli.check import main
from image_lottie.validation.reference import check_rest, ease, reference_frame, value_at
from image_lottie.validation.structure import check_structure, decode_asset

__all__ = [
    "check_rest",
    "check_structure",
    "decode_asset",
    "ease",
    "main",
    "reference_frame",
    "value_at",
]
if __name__ == "__main__":
    raise SystemExit(main())
