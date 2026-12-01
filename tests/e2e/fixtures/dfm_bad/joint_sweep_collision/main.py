from build123d import Align, Axis, Box, BuildPart, Compound, Locations, RevoluteJoint
from subcad import assembly, part


@part(name="base_block", material="PLA", color="#2B6CB0", print_orientation=(0, 0, 0), printable=True)
def build_base_block():
    with BuildPart() as p:
        # Base plate [-20,40] x [-25,25] x [0,10]
        with Locations((10.0, 0.0, 0.0)):
            Box(60.0, 50.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Obstacle pillar [5,15] x [-20,-2] x [10,25]
        with Locations((10.0, -11.0, 10.0)):
            Box(10.0, 18.0, 15.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("swing", axis=Axis((10.0, 10.0, 15.0), (0.0, 0.0, 1.0)), angular_range=(0.0, 180.0))
    return p.part


@part(name="arm", material="PLA", color="#E53E3E", print_orientation=(0, 0, 0), printable=True)
def build_arm():
    with BuildPart() as p:
        # Arm [-15,10] x [5,15] x [10,20]: clean at 0 deg (y in [5,15], pillar at y in [-20,-2]), collides around 90 deg
        with Locations((-2.5, 10.0, 10.0)):
            Box(25.0, 10.0, 10.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
        RevoluteJoint("swing", axis=Axis((10.0, 10.0, 15.0), (0.0, 0.0, 1.0)), angular_range=(0.0, 180.0))
    return p.part


@assembly(name="joint_sweep_collision_asm")
def main_assembly():
    base_p = build_base_block()
    arm_p = build_arm()
    base_p.joints["swing"].connect_to(arm_p.joints["swing"], angle=0.0)
    return Compound(label="joint_sweep_collision_asm", children=[base_p, arm_p])
