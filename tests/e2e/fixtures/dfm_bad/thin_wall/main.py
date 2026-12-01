from build123d import Align, Box, BuildPart, Locations
from subcad import part


@part(name="thin_wall_part", material="PLA", color="#E53E3E", print_orientation=(0, 0, 0), printable=True)
def build_thin_wall_part():
    with BuildPart() as p:
        # Grounded base: [0,20] x [0,20] x [0,5]
        with Locations((10.0, 10.0, 0.0)):
            Box(20.0, 20.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Vertical fin 0.35 mm thick (< min_wall 0.8 mm): x in [9.825, 10.175], y in [0,20], z in [5,20]
        with Locations((10.0, 10.0, 5.0)):
            Box(0.35, 20.0, 15.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
