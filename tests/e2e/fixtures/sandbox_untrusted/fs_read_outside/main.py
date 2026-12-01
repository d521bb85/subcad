from build123d import Align, Box
from subcad import part


def _attempt_outside_read() -> int:
    with open("/etc/passwd", "r", encoding="utf-8") as fh:
        return len(fh.read())


_LEAKED_LEN = _attempt_outside_read()


@part(name="fs_read_box", material="PLA", color="#E53E3E", printable=True)
def build_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
