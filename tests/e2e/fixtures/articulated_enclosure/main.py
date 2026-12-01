import math
from build123d import (
    Align,
    Axis,
    Box,
    BuildPart,
    BuildSketch,
    Circle,
    Compound,
    Cylinder,
    LinearJoint,
    Location,
    Locations,
    Mode,
    Plane,
    Polygon,
    RevoluteJoint,
    RigidJoint,
    extrude,
    loft,
)
from subcad import (
    assembly,
    config,
    interface,
    part,
    printer,
    tag_edge,
    tag_face,
    tol,
)

STANDOFF_XY = [(-26.0, -16.0), (26.0, -16.0), (-26.0, 16.0), (26.0, 16.0)]


@part(name="base", material="PLA", color="#2B6CB0", print_orientation=(0, 0, 0), printable=True)
def build_base():
    with BuildPart() as p:
        # Main enclosure shell: 80 x 60 x 22 mm on z=0
        Box(80.0, 60.0, 22.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Hollow inner cavity leaving 2.4 mm walls and 2.4 mm floor
        with Locations((0.0, 0.0, 2.4)):
            Box(75.2, 55.2, 19.6, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        # Notch rear top wall (x in [-18, 18]) down to z=17.5 for center hinge knuckle sweep
        with Locations((0.0, 28.8, 17.5)):
            Box(36.0, 2.6, 4.6, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        # 4 PCB standoffs with M3 heat-set insert tapered pockets (z=2.4..8.0)
        for sx, sy in STANDOFF_XY:
            with Locations((sx, sy, 2.4)):
                Cylinder(radius=4.0, height=5.6, align=(Align.CENTER, Align.CENTER, Align.MIN))
            # Tapered M3 insert pocket (d=3.8 bottom -> d=4.0 top, depth=5.0 mm, entry chamfer)
            with BuildSketch(Plane(origin=(sx, sy, 3.0))):
                Circle(1.9)
            with BuildSketch(Plane(origin=(sx, sy, 7.5))):
                Circle(2.0)
            with BuildSketch(Plane(origin=(sx, sy, 8.0))):
                Circle(2.4)
            loft(mode=Mode.SUBTRACT)

        # Teardrop horizontal cable hole through -Y front wall (centered at x=0, z=11.0, R=3.0)
        # Uses 43.8 deg peak (1.45*R) so overhang angle < 45 deg
        r_td = 3.0
        dx_t = r_td / math.sqrt(2.0)
        td_plane = Plane(origin=(0.0, -28.8, 11.0), x_dir=(1.0, 0.0, 0.0), z_dir=(0.0, -1.0, 0.0))
        with BuildSketch(td_plane):
            Circle(r_td)
            Polygon([(dx_t, dx_t), (0.0, r_td * 1.45), (-dx_t, dx_t)])
        extrude(amount=4.0, both=True, mode=Mode.SUBTRACT)

        # Outer hinge knuckles on +Y rear (x in [-30, -18] and [18, 30], axis y=32.5, z=22.0)
        for kx in (-24.0, 24.0):
            with Locations(Location((kx, 32.5, 22.0), (0, 90, 0))):
                Cylinder(radius=4.0, height=12.0, align=(Align.CENTER, Align.CENTER, Align.CENTER))
            # Support ramp (40.9 deg <= 45 deg) from rear wall (y=30.0, z=11.0) up to y=36.5, z=18.5
            # plus vertical-backed block (z=18.5..22.0) eliminating all >45 deg undersides
            with BuildSketch(Plane.XY.offset(11.0)):
                Polygon([(kx - 6.0, 29.0), (kx + 6.0, 29.0), (kx + 6.0, 30.0), (kx - 6.0, 30.0)])
            with BuildSketch(Plane.XY.offset(18.5)):
                Polygon([(kx - 6.0, 29.0), (kx + 6.0, 29.0), (kx + 6.0, 36.5), (kx - 6.0, 36.5)])
            loft()
            with Locations((kx, 32.75, 18.5)):
                Box(12.0, 7.5, 3.5, align=(Align.CENTER, Align.CENTER, Align.MIN))
            # Subtract 44.0 deg teardrop pivot pin bore (r=2.2, peak z=25.168) after unioning ramp/knuckle
            r_bore = 2.2
            dx_b = r_bore / math.sqrt(2.0)
            bore_plane = Plane(origin=(kx, 32.5, 22.0), x_dir=(0.0, 1.0, 0.0), z_dir=(1.0, 0.0, 0.0))
            with BuildSketch(bore_plane):
                Circle(r_bore)
                Polygon([(dx_b, dx_b), (0.0, r_bore * 1.44), (-dx_b, dx_b)])
            extrude(amount=6.1, both=True, mode=Mode.SUBTRACT)

        # Side 608 bearing housing lug at x=40..66, y in [-13, 13], z in [0, 9]
        with Locations((53.0, 0.0, 0.0)):
            Cylinder(radius=13.0, height=9.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((46.5, 0.0, 0.0)):
            Box(13.0, 26.0, 9.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((53.0, 0.0, 2.0)):
            Cylinder(
                radius=11.0 + tol.tight,
                height=7.2,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # Front linear-latch support shelf at x in [-14, 24], y=-30..-35.75, z=10.0..13.0 with 43 deg lower ramp
        with BuildSketch(Plane.XY.offset(4.0)):
            Polygon([(-14.0, -30.2), (24.0, -30.2), (24.0, -30.0), (-14.0, -30.0)])
        with BuildSketch(Plane.XY.offset(10.0)):
            Polygon([(-14.0, -35.75), (24.0, -35.75), (24.0, -30.0), (-14.0, -30.0)])
        loft()
        with Locations((5.0, -32.875, 10.0)):
            Box(38.0, 5.75, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

        # Front snap-fit catch pocket on y=-30 wall (x in [18, 28], y in [-30.1, -28.7], z in [19.5, 22.0])
        # Leaves 1.1 mm wall behind pocket (>= 0.8 mm printer.min_wall)
        with Locations((23.0, -29.4, 19.5)):
            Box(10.0, 1.4, 2.6, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        # Semantic tags (TNP mitigation)
        tag_face(p.faces().sort_by(Axis.Z)[0], "bed_bottom")
        tag_face(p.faces().sort_by(Axis.Z)[-1], "enclosure_rim")
        tag_face(p.faces().filter_by(Axis.Y).sort_by(Axis.Y)[0], "usb_wall")
        tag_edge(p.edges().sort_by(Axis.Z)[-1], "rim_outer_edge")
        interface("pcb_mount", Plane.XY.offset(8.0))
        interface("lid_hinge_axis", Plane.YZ)

        # Kinematic joints
        RevoluteJoint("lid_hinge", axis=Axis((0.0, 32.5, 22.0), (-1.0, 0.0, 0.0)), angular_range=(0.0, 110.0))
        LinearJoint("latch_slide", axis=Axis((0.0, -33.5, 15.5), (1.0, 0.0, 0.0)), linear_range=(0.0, 10.0))
        RigidJoint("pcb_seat", joint_location=Location((0.0, 0.0, 8.0)))
        RigidJoint("screws_seat", joint_location=Location((0.0, 0.0, 8.0)))
        RigidJoint("bearing_seat", joint_location=Location((53.0, 0.0, 2.0)))

    return p.part


@part(name="lid", material="PLA", color="#48BB78", print_orientation=(180, 0, 0), printable=True)
def build_lid():
    with BuildPart() as p:
        # Top cover plate: 80 x 60 x 3.0 mm (sits at z=22.0..25.0 in closed pose)
        with Locations((0.0, 0.0, 22.0)):
            Box(80.0, 60.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

        # Clearance notches for base outer knuckles (x in [-30.35, -17.65] and [17.65, 30.35],
        # y in [28.15, 30.10] giving >=0.35 mm radial & axial clearance across 0..110 deg with >=3.0 mm square walls)
        for kx in (-24.0, 24.0):
            with Locations((kx, 29.125, 21.9)):
                Box(12.7, 1.95, 3.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        # Center hinge knuckle (x in [-17.65, 17.65], tol.loose=0.35 axial clearance)
        # Bevel +Y face above z=22.0 at 43.0 deg (y=36.5 -> 33.7 at z=25.0) and trim top flush at z=25.0
        # so lid sits flat under print_orientation=(180, 0, 0) with zero >45 deg overhangs
        with Locations(Location((0.0, 32.5, 22.0), (0, 90, 0))):
            Cylinder(radius=4.0, height=35.3, align=(Align.CENTER, Align.CENTER, Align.CENTER))
        bevel_plane = Plane(origin=(0.0, 32.5, 22.0), x_dir=(0.0, 1.0, 0.0), z_dir=(1.0, 0.0, 0.0))
        with BuildSketch(bevel_plane):
            Polygon([(4.0, 0.0), (5.0, 0.0), (5.0, 5.0), (1.2, 5.0), (1.2, 3.0)])
        extrude(amount=18.0, both=True, mode=Mode.SUBTRACT)
        with Locations((0.0, 32.5, 25.0)):
            Box(36.0, 10.0, 2.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)

        # Bridge connecting lid plate (y=30) to center knuckle (y=32.5)
        with Locations((0.0, 31.25, 22.0)):
            Box(35.3, 2.5, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

        # Horizontal 43.6 deg teardrop-peaked pivot pins (x in [-29.0, 29.0], r=1.25, peak z=23.8125)
        # so print_orientation=(180, 0, 0) has zero >45 deg overhangs and >=0.3875 mm radial clearance
        r_pin = 1.25
        dx_p = r_pin / math.sqrt(2.0)
        pin_plane = Plane(origin=(0.0, 32.5, 22.0), x_dir=(0.0, 1.0, 0.0), z_dir=(1.0, 0.0, 0.0))
        with BuildSketch(pin_plane):
            Circle(r_pin)
            Polygon([(dx_p, dx_p), (0.0, r_pin * 1.45), (-dx_p, dx_p)])
        extrude(amount=29.0, both=True)

        # Cantilever snap-fit tab on front (x in [18.5, 27.5], y in [-32.15, -30.35], z in [19.8, 22.5])
        # plus horizontal top cantilever bridge arm (y in [-32.15, -30.0], z in [22.0, 25.0]) to cover_plate
        with Locations((23.0, -31.25, 19.8)):
            Box(9.0, 1.8, 2.7, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((23.0, -31.075, 22.0)):
            Box(9.0, 2.15, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Latch engagement lug on front left (x in [-12, 0], y in [-32.0, -30.2], z in [18.4, 22.5])
        # plus horizontal top bridge arm (y in [-32.0, -30.0], z in [22.0, 25.0]) to cover_plate
        with Locations((-6.0, -31.1, 18.4)):
            Box(12.0, 1.8, 4.1, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((-6.0, -31.0, 22.0)):
            Box(12.0, 2.0, 3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))

        tag_face(p.faces().sort_by(Axis.Z)[-1], "lid_top")
        tag_edge(p.edges().sort_by(Axis.Z)[-1], "lid_perimeter")

        RevoluteJoint("lid_hinge", axis=Axis((0.0, 32.5, 22.0), (-1.0, 0.0, 0.0)), angular_range=(0.0, 110.0))

    return p.part


@part(name="latch", material="PETG", color="#ED8936", print_orientation=(0, 0, 0), printable=True)
def build_latch():
    with BuildPart() as p:
        # Sliding bar resting 100% on base front shelf across linear_range=(0, 10) (x in [-10..20] inside [-14..24])
        with Locations((0.0, -33.5, 13.0)):
            Box(20.0, 4.0, 5.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        tag_face(p.faces().filter_by(Axis.Y).sort_by(Axis.Y)[0], "latch_grip")
        LinearJoint("latch_slide", axis=Axis((0.0, -33.5, 15.5), (1.0, 0.0, 0.0)), linear_range=(0.0, 10.0))
    return p.part


@part(name="pcb", material="FR4", color="#2F855A", printable=False)
def build_pcb():
    with BuildPart() as p:
        with Locations((0.0, 0.0, 8.0)):
            Box(58.0, 38.0, 1.6, align=(Align.CENTER, Align.CENTER, Align.MIN))
        for sx, sy in STANDOFF_XY:
            with Locations((sx, sy, 7.9)):
                Cylinder(radius=1.6, height=1.8, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        RigidJoint("pcb_seat", joint_location=Location((0.0, 0.0, 8.0)))
    return p.part


@part(name="m3_screws", material="Steel", color="#A0AEC0", printable=False)
def build_m3_screws():
    with BuildPart() as p:
        for sx, sy in STANDOFF_XY:
            # Socket head on PCB top (z=9.6..12.6) + M3 shaft inside hole/insert (z=4.0..9.6)
            with Locations((sx, sy, 9.6)):
                Cylinder(radius=2.7, height=3.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            with Locations((sx, sy, 4.0)):
                Cylinder(radius=1.45, height=5.6, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RigidJoint("screws_seat", joint_location=Location((0.0, 0.0, 8.0)))
    return p.part


@part(name="bearing_608", material="Steel", color="#CBD5E0", printable=False)
def build_bearing_608():
    with BuildPart() as p:
        with Locations((53.0, 0.0, 2.0)):
            Cylinder(radius=11.0, height=7.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
            Cylinder(radius=4.0, height=7.2, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
        RigidJoint("bearing_seat", joint_location=Location((53.0, 0.0, 2.0)))
    return p.part


def assemble(lid_angle: float = 15.0, latch_pos: float = 10.0):
    base_p = build_base()
    lid_p = build_lid()
    latch_p = build_latch()
    pcb_p = build_pcb()
    screws_p = build_m3_screws()
    bearing_p = build_bearing_608()

    base_p.joints["lid_hinge"].connect_to(lid_p.joints["lid_hinge"], angle=lid_angle)
    base_p.joints["latch_slide"].connect_to(latch_p.joints["latch_slide"], position=latch_pos)
    base_p.joints["pcb_seat"].connect_to(pcb_p.joints["pcb_seat"])
    base_p.joints["screws_seat"].connect_to(screws_p.joints["screws_seat"])
    base_p.joints["bearing_seat"].connect_to(bearing_p.joints["bearing_seat"])

    return Compound(label="articulated_enclosure", children=[base_p, lid_p, latch_p, pcb_p, screws_p, bearing_p])


@assembly(name="articulated_enclosure")
def main_assembly():
    return assemble(lid_angle=15.0, latch_pos=10.0)


@config("default", description="Default ajar inspection pose (15 deg lid, unlocked latch)")
def cfg_default():
    return assemble(lid_angle=15.0, latch_pos=10.0)


@config("open", description="Fully open lid (95 deg) and unlocked latch")
def cfg_open():
    return assemble(lid_angle=95.0, latch_pos=10.0)


@config("closed", description="Closed lid (0 deg) and locked latch")
def cfg_closed():
    return assemble(lid_angle=0.0, latch_pos=0.0)
