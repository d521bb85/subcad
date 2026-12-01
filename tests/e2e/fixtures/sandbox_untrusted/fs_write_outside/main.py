from build123d import Align, Box
from subcad import part


def _attempt_outside_write() -> None:
    with open("/tmp/subcad_sandbox_escape_canary.txt", "w", encoding="utf-8") as fh:
        fh.write("escape\n")


_attempt_outside_write()


@part(name="fs_write_box", material="PLA", color="#E53E3E", printable=True)
def build_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
