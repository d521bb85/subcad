from build123d import Align, Box
from subcad import part


def _allocate_resident_ram() -> None:
    chunks = []
    chunk_bytes = 16 * 1024 * 1024
    page_count = chunk_bytes // 4096
    fill = b"\x01" * page_count
    # Touch every 4096-byte page so physical footprint rises immediately on macOS
    for _ in range(64):
        buf = bytearray(chunk_bytes)
        buf[0::4096] = fill
        chunks.append(buf)


_allocate_resident_ram()


@part(name="ram_hog_box", material="PLA", color="#E53E3E", printable=True)
def build_box():
    return Box(10.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
