from build123d import BuildPart, BuildSketch, Plane, Rectangle, loft
from subcad import part


@part(name="tiny_contact_part", material="PLA", color="#E53E3E", print_orientation=(0, 0, 0), printable=True)
def build_tiny_contact():
    with BuildPart() as p:
        # 1.5 x 1.5 mm = 2.25 mm^2 bed contact (< 4.0 mm^2), flared steeply (zero overhang >45 deg)
        with BuildSketch(Plane.XY):
            Rectangle(1.5, 1.5)
        with BuildSketch(Plane.XY.offset(15.0)):
            Rectangle(16.0, 16.0)
        loft()
    return p.part
