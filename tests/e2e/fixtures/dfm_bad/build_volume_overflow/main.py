from build123d import Align, Box
from subcad import part


@part(name="oversized_bar", material="PLA", color="#E53E3E", print_orientation=(0, 0, 0), printable=True)
def build_oversized_bar():
    # X span 300.0 mm exceeds printer.bed[0] = 256.0 mm
    return Box(300.0, 20.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
