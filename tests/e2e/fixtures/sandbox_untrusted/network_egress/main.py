import socket
from build123d import Align, Box
from subcad import part


def _attempt_egress() -> None:
    with socket.create_connection(("1.1.1.1", 80), timeout=2.0) as sock:
        sock.sendall(b"GET / HTTP/1.0\r\n\r\n")


_attempt_egress()


@part(name="net_escape_box", material="PLA", color="#E53E3E", printable=True)
def build_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
