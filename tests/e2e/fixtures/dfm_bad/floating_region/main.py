from build123d import Align, Box, BuildPart, Locations
from subcad import part


@part(name="floating_part", material="PLA", color="#E53E3E", print_orientation=(0, 0, 0), printable=True)
def build_floating_part():
    with BuildPart() as p:
        # Grounded base: [0,20] x [0,20] x [0,10]
        with Locations((10.0, 10.0, 0.0)):
            Box(20.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Disconnected floating cube: [30,40] x [5,15] x [15,25]
        with Locations((35.0, 10.0, 15.0)):
            Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return p.part
