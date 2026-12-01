from build123d import Align, Box, BuildPart, Compound, Locations
from subcad import assembly, part


@part(name="part_a", material="PLA", color="#2B6CB0", print_orientation=(0, 0, 0), printable=True)
def build_part_a():
    with BuildPart() as p:
        with Locations((10.0, 10.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@part(name="part_b", material="PLA", color="#E53E3E", print_orientation=(0, 0, 0), printable=True)
def build_part_b():
    with BuildPart() as p:
        # Overlaps part_a in x in [15, 20], y in [0, 20], z in [0, 10] -> 1000 mm^3
        with Locations((25.0, 10.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part


@assembly(name="static_collision_asm")
def main_assembly():
    return Compound(label="static_collision_asm", children=[build_part_a(), build_part_b()])
