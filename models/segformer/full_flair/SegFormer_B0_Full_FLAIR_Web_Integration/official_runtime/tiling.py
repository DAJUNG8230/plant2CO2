"""Extracted unchanged from formal Dataset.generate_tile_coordinates."""
from __future__ import annotations

def generate_tile_coordinates(
    height: int, width: int, tile_size: int = 512, stride: int = 256
) -> list[tuple[int, int, int, int]]:
    """Row-major windows, aligned to the last edge, with no duplicate windows.

    Dimensions below tile_size describe a bottom/right-padded canvas. Strides
    larger than a tile are rejected because they would leave uncovered pixels.
    """
    if min(height, width, tile_size, stride) <= 0 or stride > tile_size:
        raise ValueError("Require positive dimensions and 0 < stride <= tile_size")

    def starts(length: int) -> list[int]:
        end = max(length, tile_size) - tile_size
        result = list(range(0, end + 1, stride))
        if result[-1] != end:
            result.append(end)
        return result

    return [
        (y, x, y + tile_size, x + tile_size)
        for y in starts(height)
        for x in starts(width)
    ]
