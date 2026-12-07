"""Build the scene and run one interception episode."""

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--slope-deg", type=float, default=6.0)
parser.add_argument("--base-offset-m", type=float, default=0.0)
parser.add_argument("--seed", type=int)
parser.add_argument("--seconds", type=float, default=9.0)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--build-only", action="store_true")
parser.add_argument("--passive", action="store_true", help="Run the release with no catch motions")
args, kit_args = parser.parse_known_args()

import sys
sys.argv[:] = [sys.argv[0], *kit_args]
from isaacsim import SimulationApp

app = SimulationApp({"headless": args.headless or args.build_only, "width": 1280, "height": 800})


def main():
    import math
    import time
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import Usd

    from rolling_catch_episode import Episode
    from rolling_catch_scene import DT, ROOT, build

    scene_path = ROOT / "scene/RollingObjectCatch.usda"
    build(scene_path, args.slope_deg, args.base_offset_m)
    print(f"SCENE_BUILT {scene_path}", flush=True)
    if args.build_only:
        return

    open_stage(str(scene_path))
    stage = omni.usd.get_context().get_stage()
    # The standalone loop drives the same episode without a second timeline controller.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath("/World/RollingCatchBehavior").SetActive(False)
    world = World(physics_dt=DT, rendering_dt=0.0, stage_units_in_meters=1.0,
                  physics_prim_path="/World/PhysicsScene")
    if not args.headless:
        set_camera_view(eye=[1.08, -1.35, 1.46], target=[0.31, 0, 0.84])
    episode = Episode(stage, seed=args.seed, passive=args.passive, world=world)
    world.reset()
    try:
        episode.initialize()
        tick = 0
        ready = False
        startup_deadline = time.monotonic() + 60
        while True:
            world.step(render=(not args.headless or not args.passive) and tick % 5 == 0)
            if tick >= 50 and not ready:
                ready = episode.arm_ready(tick * DT)
            if args.passive and ready:
                break
            if not args.passive and tick % 5 == 0:
                tracks = episode.vision.step(tick * DT)
                if ready and len(tracks) == len(episode.objects):
                    break
            if not ready and tick * DT >= 4:
                raise RuntimeError("PiPER did not reach the ready pose")
            if time.monotonic() >= startup_deadline:
                raise RuntimeError("Vision could not initialize all four named objects")
            tick += 1
        episode.begin(tick * DT)
        for tick in range(math.ceil(args.seconds / DT)):
            if not app.is_running():
                break
            now = tick * DT
            episode.release(now)
            world.step(render=(not args.headless or not args.passive) and tick % 5 == 0)
            if tick % 5 == 0:
                episode.control(now)
        episode.finish()
    finally:
        episode.close()
    if not args.headless:
        world.pause()
        while app.is_running():
            app.update()


try:
    main()
finally:
    app.close()
