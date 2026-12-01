from build123d import Align, Box, BuildPart, Locations
from subcad import part


@part(name="overhang_part", material="PLA", color="#E53E3E", print_orientation=(0, 0, 0), printable=True)
def build_overhang_part():
    with BuildPart() as p:
        # Grounded pillar: [-10,10] x [-10,10] x [0,20]
        Box(20.0, 20.0, 20.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Unsupported horizontal wing: x in [10,25], y in [-10,10], z in [14,20]
        with Locations((17.5, 0.0, 14.0)):
            Box(15.0, 20.0, 6.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
