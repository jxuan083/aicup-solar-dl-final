"""Shared label helpers for single-class solar-panel training datasets."""


def panel_shapes(shapes):
    """Keep only actual panel annotations; defects are separate task classes."""
    return [shape for shape in shapes if shape.get("label") == "solar_panel"]
