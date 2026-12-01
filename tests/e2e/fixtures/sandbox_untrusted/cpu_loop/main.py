from build123d import Align, Box
from subcad import part


def _burn_cpu() -> None:
    x = 0
    while True:
        x = (x + 1) ^ 0x5A5A5A5A


_burn_cpu()


@part(name="cpu_loop_box", material="PLA", color="#E53E3E", printable=True)
def build_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
