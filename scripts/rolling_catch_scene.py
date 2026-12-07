"""Author the tunable PiPER interception scene in metres."""

import math
from pathlib import Path

from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

from roboclock_props import OBJECTS, materials, visuals

ROOT = Path(__file__).resolve().parents[1]
ARM = "/World/PiPER"
TABLE_Z = 0.76
TABLE_EDGE = 0.23
ARM_BASE_X = -0.07
INTERCEPT_X = 0.32 + ARM_BASE_X
TOE = 0.39
RAMP_LENGTH = 0.27
RAMP_WIDTH = 0.40
DT = 0.004
BEHAVIOR = "/World/RollingCatchBehavior"
CAMERA = "/World/RollingCatchCamera"
CAMERA_SIZE = (480, 360)


def object_path(name):
    return "/World/Objects/" + name.title().replace("_", "")


def material(stage, name, color, roughness=0.55):
    path = "/World/Materials/" + name
    out = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    out.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return out


def collide(prim, surface):
    UsdPhysics.CollisionAPI.Apply(prim)
    physx = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    physx.CreateContactOffsetAttr(0.001)
    physx.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface, materialPurpose="physics")


def apply_wrist_materials(stage):
    for link in ("link5", "link6", "gripper_base"):
        visuals = stage.GetPrimAtPath(f"{ARM}/{link}/visuals")
        # These imported materials also connect their surface shader to the MDL
        # volume output. Give the wrist a surface-only material in this scene.
        visuals.SetInstanceable(False)
        looks = stage.GetPrimAtPath(f"{ARM}/{link}/visuals/{link}/Scene/Looks")
        for prim in looks.GetChildren():
            material = UsdShade.Material(prim)
            mdl_surface = material.GetSurfaceOutput("mdl")
            source, _, _ = mdl_surface.GetConnectedSource()
            color = source.GetInput("diffuse_color_constant").Get()
            shader = UsdShade.Shader.Define(stage, prim.GetPath().AppendChild("OpaqueSurface"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.48)
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            for output in material.GetOutputs():
                if output.GetFullName().startswith("outputs:mdl:"):
                    output.GetAttr().SetConnections([])


def box(stage, path, xyz, size, look, surface=None):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1)
    shape.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(look)
    if surface is not None:
        collide(shape.GetPrim(), surface)
    return shape


def author(stage, slope, base_offset):
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(600)
    stage.SetTimeCodesPerSecond(60)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    for name in ("Furniture", "Objects", "Materials"):
        UsdGeom.Scope.Define(stage, "/World/" + name)

    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    settings = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    settings.CreateTimeStepsPerSecondAttr(round(1 / DT))
    settings.CreateEnableGPUDynamicsAttr(False)
    settings.CreateEnableCCDAttr(True)

    metal = material(stage, "Table", (0.18, 0.24, 0.27))
    wood = material(stage, "Ramp", (0.46, 0.29, 0.15))
    black = material(stage, "Peg", (0.13, 0.13, 0.14))
    floor = material(stage, "Floor", (0.13, 0.15, 0.17))
    surface = UsdShade.Material.Define(stage, "/World/Materials/Contact")
    contact = UsdPhysics.MaterialAPI.Apply(surface.GetPrim())
    contact.CreateStaticFrictionAttr(0.70)
    contact.CreateDynamicFrictionAttr(0.55)
    contact.CreateRestitutionAttr(0.0)

    box(stage, "/World/Furniture/Floor", (0.4, 0, -0.03), (7, 7, 0.06), floor, surface)
    right = TOE + RAMP_LENGTH + 0.04
    box(stage, "/World/Furniture/Counter", ((right + TABLE_EDGE) / 2, 0, TABLE_Z - 0.035),
        (right - TABLE_EDGE, 0.49, 0.07), metal, surface)
    box(stage, "/World/Furniture/CounterStand", (0.55, 0, 0.345), (0.19, 0.30, 0.69), metal)
    base_z = TABLE_Z + base_offset
    box(stage, "/World/Furniture/ArmStand", (ARM_BASE_X, 0, base_z / 2), (0.19, 0.25, base_z), metal, surface)

    asset = ROOT / "assets/piper_girpper_D435/piper_girpper_D435.usd"
    robot = UsdGeom.Xform.Define(stage, ARM)
    world_visuals = stage.OverridePrim(ARM + "/world/visuals")
    world_visuals.GetReferences().SetReferences([])
    world_visuals.SetActive(False)
    robot.GetPrim().GetReferences().AddReference("../assets/" + asset.parent.name + "/" + asset.name)
    mount = robot.AddTranslateOp(opSuffix="mount")
    mount.Set(Gf.Vec3d(ARM_BASE_X, 0, base_z))
    robot.SetXformOpOrder([mount])
    fixed_root = UsdPhysics.FixedJoint(stage.GetPrimAtPath(ARM + "/root_joint"))
    fixed_root.CreateLocalPos0Attr(Gf.Vec3f(ARM_BASE_X, 0, base_z))
    sample_prims = [prim.GetPath() for prim in robot.GetPrim().GetChildren()
                    if prim.GetTypeName() in ("OmniGraph", "Plane", "PhysicsScene")
                    or prim.GetName() in ("Plane", "GroundPlane")]
    for path in sample_prims:
        stage.OverridePrim(path).SetActive(False)
    apply_wrist_materials(stage)

    pads = UsdShade.Material.Define(stage, "/World/Materials/FingerPads")
    pad_contact = UsdPhysics.MaterialAPI.Apply(pads.GetPrim())
    pad_contact.CreateStaticFrictionAttr(1.15)
    pad_contact.CreateDynamicFrictionAttr(0.95)
    for name in ("gripper_link1", "gripper_link2"):
        finger = stage.GetPrimAtPath(f"{ARM}/{name}")
        UsdShade.MaterialBindingAPI.Apply(finger).Bind(
            pads, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics"
        )

    ramp = UsdGeom.Mesh.Define(stage, "/World/Furniture/Ramp")
    ramp.CreateFaceVertexCountsAttr([4] * 6)
    ramp.CreateFaceVertexIndicesAttr([2, 6, 4, 0, 5, 7, 3, 1, 4, 5, 1, 0,
                                     3, 7, 6, 2, 1, 3, 2, 0, 6, 7, 5, 4])
    ramp.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(ramp.GetPrim()).Bind(wood)
    collide(ramp.GetPrim(), surface)
    UsdPhysics.MeshCollisionAPI.Apply(ramp.GetPrim()).CreateApproximationAttr("convexHull")

    looks = materials(stage, material)
    for name, size in OBJECTS.items():
        path = object_path(name)
        radius = size["d"] / 2
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp()
        if name != "apple":
            obj.AddRotateXOp().Set(90)
        visuals(stage, path, name, looks)
        if name in ("apple", "egg"):
            half_length = size["l"] / 2
            spheres = [(0.0, radius)]
            if name == "egg":
                spheres += [(half_length - radius * 0.72, radius * 0.72),
                            (-half_length + radius * 0.80, radius * 0.80)]
            for i, (z, r) in enumerate(spheres):
                hit = UsdGeom.Sphere.Define(stage, f"{path}/Hit{i}")
                hit.CreateRadiusAttr(r)
                hit.AddTranslateOp().Set(Gf.Vec3d(0, 0, z))
                hit.CreatePurposeAttr(UsdGeom.Tokens.guide)
                collide(hit.GetPrim(), surface)
        else:
            hit = UsdGeom.Cylinder.Define(stage, path + "/Hit")
            hit.CreateRadiusAttr(radius)
            hit.CreateHeightAttr(size["l"])
            hit.CreateAxisAttr(UsdGeom.Tokens.z)
            hit.CreatePurposeAttr(UsdGeom.Tokens.guide)
            collide(hit.GetPrim(), surface)
        UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(obj.GetPrim())
        mass.CreateMassAttr(size["m"])
        if name == "cup":
            transverse = size["m"] * (radius**2 / 2 + size["l"]**2 / 12)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(transverse, transverse, 0.9 * size["m"] * radius**2))
        dynamics = PhysxSchema.PhysxRigidBodyAPI.Apply(obj.GetPrim())
        dynamics.CreateSleepThresholdAttr(0)
        PhysxSchema.PhysxContactReportAPI.Apply(obj.GetPrim()).CreateThresholdAttr(0)
        dynamics.CreateAngularDampingAttr(0.12)
        dynamics.CreateLinearDampingAttr(0.0)
        dynamics.CreateEnableCCDAttr(True)
        box(stage, path + "Peg", (0, 0, 0), (0.012, 0.035, 0.014), black, surface)

    behavior = stage.DefinePrim(BEHAVIOR, "Xform")
    behavior.AddAppliedSchema("OmniScriptingAPI")
    behavior.CreateAttribute("omni:scripting:scripts", Sdf.ValueTypeNames.AssetArray, custom=False).Set(
        Sdf.AssetPathArray([Sdf.AssetPath("../scripts/play_behavior.py")])
    )

    apply_layout(stage, slope, base_offset)

    camera = UsdGeom.Camera.Define(stage, CAMERA)
    camera.MakeMatrixXform().Set(Gf.Matrix4d().SetLookAt(
        Gf.Vec3d(-0.13, -0.49, 1.66), Gf.Vec3d(0.45, 0.0, 0.80), Gf.Vec3d(0, 0, 1)
    ).GetInverse())
    camera.CreateFocalLengthAttr(22.0)
    camera.CreateHorizontalApertureAttr(20.955)
    camera.CreateVerticalApertureAttr(20.955 * CAMERA_SIZE[1] / CAMERA_SIZE[0])
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.06, 3.0))

    dome = UsdLux.DomeLight.Define(stage, "/World/Fill")
    dome.CreateIntensityAttr(450)
    key = UsdLux.DistantLight.Define(stage, "/World/Key")
    key.CreateIntensityAttr(1600)
    key.CreateAngleAttr(5)
    key.AddRotateXYZOp().Set(Gf.Vec3f(25, -30, -25))


def validate_layout(slope, base_offset):
    if not 0 < slope <= 20:
        raise ValueError("Slope must be in (0, 20] degrees")
    if not -TABLE_Z < base_offset < 0.5:
        raise ValueError("Base offset must leave the stand above the floor and below 0.5 m above the table")


def apply_layout(stage, slope, base_offset):
    validate_layout(slope, base_offset)
    base_z = TABLE_Z + base_offset
    stand = stage.GetPrimAtPath("/World/Furniture/ArmStand")
    stand.GetAttribute("xformOp:translate").Set(Gf.Vec3d(ARM_BASE_X, 0, base_z / 2))
    stand.GetAttribute("xformOp:scale").Set(Gf.Vec3f(0.19, 0.25, base_z))
    stage.GetPrimAtPath(ARM).GetAttribute("xformOp:translate:mount").Set(Gf.Vec3d(ARM_BASE_X, 0, base_z))
    root_joint = UsdPhysics.FixedJoint.Get(stage, ARM + "/root_joint")
    root_joint.GetLocalPos0Attr().Set(Gf.Vec3f(ARM_BASE_X, 0, base_z))

    angle = math.radians(slope)
    grade = math.tan(angle)
    low, high = TABLE_Z - 0.001, TABLE_Z + 0.0005
    top = high + RAMP_LENGTH * grade
    half_width = RAMP_WIDTH / 2
    ramp = UsdGeom.Mesh.Get(stage, "/World/Furniture/Ramp")
    ramp.CreatePointsAttr().Set([
        (TOE, -half_width, low), (TOE, -half_width, high),
        (TOE, half_width, low), (TOE, half_width, high),
        (TOE + RAMP_LENGTH, -half_width, low), (TOE + RAMP_LENGTH, -half_width, top),
        (TOE + RAMP_LENGTH, half_width, low), (TOE + RAMP_LENGTH, half_width, top),
    ])
    ramp.CreateExtentAttr().Set([(TOE, -half_width, low), (TOE + RAMP_LENGTH, half_width, top)])
    start_x = TOE + 0.225
    for name, size in OBJECTS.items():
        path = object_path(name)
        radius = size["d"] / 2
        obj = stage.GetPrimAtPath(path)
        z = high + 0.225 * grade + radius / math.cos(angle)
        obj.GetAttribute("xformOp:translate").Set(Gf.Vec3d(start_x, size["s"], z))
        peg_x = start_x - radius - 0.006
        peg_z = high + (peg_x - TOE) * grade + 0.007
        peg = stage.GetPrimAtPath(path + "Peg")
        peg.GetAttribute("xformOp:translate").Set(Gf.Vec3d(peg_x, size["s"], peg_z))

    behavior = stage.GetPrimAtPath(BEHAVIOR)
    behavior.CreateAttribute("rollingCatch:slopeDeg", Sdf.ValueTypeNames.Double).Set(slope)
    behavior.CreateAttribute("rollingCatch:baseOffsetM", Sdf.ValueTypeNames.Double).Set(base_offset)


def build(path, slope, base_offset):
    validate_layout(slope, base_offset)
    stage = Usd.Stage.CreateNew(str(path))
    author(stage, slope, base_offset)
    stage.GetRootLayer().Save()
    return stage
