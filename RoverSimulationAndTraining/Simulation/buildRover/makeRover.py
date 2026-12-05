"""Build the simulation USD from lunabot_2627.urdf and its meshes."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET


BUILD_DIR = Path(__file__).resolve().parent
URDF_PATH = BUILD_DIR / "lunabot_2627.urdf"
USD_DIR = BUILD_DIR.parent / "assets" / "lunabot_2627"
ROVER_USD = USD_DIR / "lunabot_2627.usda"
# The CAD export puts the mining end at +X. The rover drives hopper-first, so the body is turned
# 180 degrees about Z to put the hopper door at +X (forward). The wheel layout is symmetric, so the
# wheels and their front/rear, left/right names stay where they are.
HOPPER_FORWARD = True


def _turn_body_around(robot):
    base = robot.find("link[@name='base_link']")
    for element in base.findall("visual") + base.findall("collision"):
        origin = element.find("origin")
        x, y, z = map(float, origin.attrib["xyz"].split())
        roll, pitch, yaw = map(float, origin.attrib["rpy"].split())
        origin.attrib["xyz"] = f"{-x:g} {-y:g} {z:g}"
        origin.attrib["rpy"] = f"{roll:g} {pitch:g} {yaw + math.pi:.9g}"
    inertial = base.find("inertial")
    origin = inertial.find("origin")
    x, y, z = map(float, origin.attrib["xyz"].split())
    origin.attrib["xyz"] = f"{-x:g} {-y:g} {z:g}"
    inertia = inertial.find("inertia")
    for name in ("ixz", "iyz"):  # A half turn about Z flips the X-Z and Y-Z products of inertia.
        inertia.attrib[name] = f"{-float(inertia.attrib[name]):g}"


def build_rover():
    # Check all inputs before the converter can create an incomplete asset.
    robot = ET.parse(URDF_PATH).getroot()
    missing = sorted({
        mesh.attrib["filename"]
        for mesh in robot.findall(".//mesh")
        if not (BUILD_DIR / mesh.attrib["filename"]).is_file()
    })
    if missing:
        raise FileNotFoundError("Missing URDF meshes relative to " + str(BUILD_DIR) + ":\n" + "\n".join(missing))

    from urdf_usd_converter import Converter
    from pxr import Usd

    with TemporaryDirectory() as folder:
        urdf_path = URDF_PATH
        if HOPPER_FORWARD:
            _turn_body_around(robot)
            for mesh in robot.findall(".//mesh"):
                mesh.attrib["filename"] = (BUILD_DIR / mesh.attrib["filename"]).as_posix()
            urdf_path = Path(folder) / URDF_PATH.name
            ET.ElementTree(robot).write(urdf_path, encoding="utf-8", xml_declaration=True)
        # Isaac Lab supplies the world/physics scene; PreviewSurface works with the CPU renderer.
        asset = Converter(scene=False, openpbr=False).convert(str(urdf_path), str(USD_DIR))
    output = Path(asset.path)
    if output.resolve() != ROVER_USD.resolve() or not output.is_file():
        raise RuntimeError(f"Expected converted rover at {ROVER_USD}, got {output}")

    # The converter anchors the root to the world by default. This rover must drive freely.
    stage = Usd.Stage.Open(str(output))
    root_joint = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendPath("Physics/root_joint"))
    if not root_joint:
        raise RuntimeError("Converted USD is missing the expected root joint")
    root_joint.SetActive(False)
    stage.GetRootLayer().Save()
    return output


def main():
    print(f"Created: {build_rover()}")


if __name__ == "__main__":
    main()
