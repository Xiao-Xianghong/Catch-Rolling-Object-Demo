"""Run the rolling catch when the USD is played in Isaac Sim."""

import asyncio
import importlib
import json
from pathlib import Path
import sys
import threading
import time

import carb
import omni.kit.app
from omni.kit.async_engine import run_coroutine
import omni.physx
import omni.ui as ui
from omni.behavior.scripting.core import BehaviorScript
from omni.kit.menu.utils import MenuItemDescription, add_menu_items, remove_menu_items
from pxr import Sdf, Usd


def _load_project_modules():
    scripts = str(Path(__file__).resolve().parent)
    sys.path.insert(0, scripts)
    try:
        # Kit reloads BehaviorScript when a USD is reopened, but its imports stay cached.
        for name in ("roboclock_props", "rolling_catch_scene", "piper_sim_bridge", "rolling_catch_models",
                     "rolling_catch_policy", "rolling_catch_vision", "rolling_catch_episode"):
            if name in sys.modules:
                importlib.reload(sys.modules[name])
            else:
                importlib.import_module(name)
    finally:
        sys.path.remove(scripts)


_load_project_modules()
from rolling_catch_episode import Episode
from rolling_catch_policy import CONTROL_DT
from rolling_catch_scene import BEHAVIOR, CAMERA_SIZE, OBJECTS, ROOT, apply_layout, validate_layout


TITLE = "Rolling-object catch"
OBSERVATION_TITLE = "Rolling-object catch - Live observation"
RELEASE_OPTIONS = (None, *OBJECTS)


class RollingCatchBehavior(BehaviorScript):
    def on_init(self):
        if threading.current_thread() is threading.main_thread():
            self._initialize()
        else:
            run_coroutine(self._initialize_after_reload())

    async def _initialize_after_reload(self):
        # The file watcher invokes lifecycle callbacks from its own thread.
        if self.timeline.is_playing():
            self.timeline.stop()
        self._initialize()

    def _initialize(self):
        self._task = None
        self._episode = None
        self._layer = None
        self._settings_path = ROOT / "config/layout.json"
        prim = self.stage.GetPrimAtPath(BEHAVIOR)
        self._applied = (
            prim.GetAttribute("rollingCatch:slopeDeg").Get() or 6.0,
            prim.GetAttribute("rollingCatch:baseOffsetM").Get() or 0.0,
        )
        status = "Adjust the layout, then save and press Play."
        if self._settings_path.is_file():
            try:
                saved = json.loads(self._settings_path.read_text())
                self._apply_layout(float(saved["slope_deg"]), float(saved["base_offset_m"]))
            except (OSError, ValueError, KeyError, TypeError) as error:
                status = f"Could not load saved layout: {error}"

        self._slope = ui.SimpleFloatModel(self._applied[0])
        self._offset = ui.SimpleFloatModel(self._applied[1])
        self._window = ui.Window(TITLE, width=390, height=243, visible=True,
                                 style={"*": {"font_size": 16}})
        with self._window.frame:
            with ui.VStack(spacing=7, style={"margin": 10}):
                with ui.HStack(height=26, spacing=6):
                    ui.Label("Ramp slope", width=170)
                    self._slope_field = ui.FloatField(self._slope, precision=2, step=0.5)
                    ui.Label("deg", width=45)
                with ui.HStack(height=26, spacing=6):
                    ui.Label("Base height offset", width=170)
                    self._offset_field = ui.FloatField(self._offset, precision=3, step=0.01)
                    ui.Label("m", width=45)
                with ui.HStack(height=26, spacing=6):
                    ui.Label("Release object", width=170)
                    self._release_combo = ui.ComboBox(
                        0, "Random", *(name.replace("_", " ").title() for name in OBJECTS),
                        width=ui.Fraction(1))
                self._save_button = ui.Button("Save settings", clicked_fn=self.save_settings, height=28)
                self._layout_label = ui.Label(self._layout_text(), height=22)
                self._status = ui.Label(status, height=38, word_wrap=True)
        self._slope.add_value_changed_fn(self._layout_edited)
        self._offset.add_value_changed_fn(self._layout_edited)
        self._observation = ui.Window(OBSERVATION_TITLE, width=520, height=440, visible=False)
        # Updating an image provider changes its texture without changing the
        # widget tree. Draw the live feed directly instead of caching the frame.
        self._observation.frame.raster_policy = ui.RasterPolicy.NEVER
        self._camera_image = ui.ByteImageProvider()
        with self._observation.frame:
            with ui.VStack(spacing=4, style={"margin": 6}):
                self._camera_view = ui.ImageWithProvider(
                    self._camera_image, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT, visible=False)
                self._camera_status = ui.Label("Press Play to start the camera.", alignment=ui.Alignment.CENTER)
                with ui.HStack(height=24):
                    ui.Label("Green  Stationary     Red  Moving     Arrow  Direction")
                    self._camera_time = ui.Label("", width=74, alignment=ui.Alignment.RIGHT_CENTER)
        self._menu = [MenuItemDescription(name=TITLE, onclick_fn=self._show_settings),
                      MenuItemDescription(name=OBSERVATION_TITLE, onclick_fn=self._show_observation)]
        add_menu_items(self._menu, "Window")
        print(f"ROLLING_CATCH_UI_READY slope_deg={self._applied[0]:g} base_offset_m={self._applied[1]:+.3f}",
              flush=True)

    def _layout_edited(self, _model):
        self._status.text = "Unsaved edits. Click Save settings to apply them."

    def _show_settings(self):
        self._window.visible = True
        self._window.focus()

    def _show_observation(self):
        self._observation.visible = True
        self._observation.focus()

    def _show_camera_frame(self, vision):
        if not self._observation.visible or vision.preview is None or vision.frames == self._camera_frame:
            return
        self._camera_image.set_data_array(vision.preview, list(CAMERA_SIZE), strict=True)
        self._camera_frame = vision.frames
        self._camera_time.text = f"{vision.preview_time:.2f} s"
        self._camera_status.visible = False
        self._camera_view.visible = True

    def _layout_text(self):
        slope, offset = self._applied
        return f"Applied  {slope:g}°   /   {offset:+.3f} m"

    def _apply_layout(self, slope, offset):
        # PhysX writes simulated transforms to the root layer. A session-layer
        # layout would hide those translations in the viewport.
        with Usd.EditContext(self.stage, self.stage.GetRootLayer()):
            apply_layout(self.stage, slope, offset)
        self._applied = (slope, offset)

    def save_settings(self):
        if self._layer is not None:
            return
        slope, offset = round(self._slope.as_float, 6), round(self._offset.as_float, 6)
        try:
            validate_layout(slope, offset)
            self._settings_path.parent.mkdir(exist_ok=True, parents=True)
            self._settings_path.write_text(json.dumps({"slope_deg": slope, "base_offset_m": offset}, indent=2) + "\n")
            self._apply_layout(slope, offset)
        except (OSError, ValueError) as error:
            self._status.text = f"Could not save settings: {error}"
            return
        self._layout_label.text = self._layout_text()
        self._status.text = "Layout saved. Press Play."

    def _enable_settings(self, enabled):
        self._slope_field.enabled = enabled
        self._offset_field.enabled = enabled
        self._release_combo.enabled = enabled
        self._save_button.enabled = enabled

    def on_play(self):
        if not getattr(self, "_window", None) or self._layer is not None:
            return
        self._layer = Sdf.Layer.CreateAnonymous("rolling_catch_round")
        self._session = self.stage.GetSessionLayer()
        self._session.subLayerPaths.insert(0, self._layer.identifier)
        self._enable_settings(False)
        self._status.text = "Moving PiPER to the ready pose."
        self._camera_frame = 0
        self._camera_status.text = "Waiting for camera frames…"
        self._observation.visible = True
        selection = self._release_combo.model.get_item_value_model().as_int
        self._task = asyncio.ensure_future(self._run(self.stage, self._layer, RELEASE_OPTIONS[selection]))

    def on_stop(self):
        if not getattr(self, "_window", None):
            return
        if self._task is not None:
            self._task.cancel()
            self._task = None
        if self._layer is not None:
            self._session.subLayerPaths.remove(self._layer.identifier)
            self._layer = None
        self._enable_settings(True)
        self._status.text = "Adjust and save the layout, or press Play."
        self._camera_view.visible = False
        self._camera_time.text = ""
        self._camera_status.visible = True
        self._camera_status.text = "Press Play to start the camera."

    def on_destroy(self):
        if threading.current_thread() is threading.main_thread():
            self._destroy()
        else:
            run_coroutine(self._destroy_after_reload())

    async def _destroy_after_reload(self):
        self._destroy()

    def _destroy(self):
        if not getattr(self, "_window", None):
            return
        self.on_stop()
        remove_menu_items(self._menu, "Window")
        self._window.destroy()
        self._observation.destroy()
        self._window = None

    async def _run(self, stage, layer, release_object):
        elapsed = 0.0

        def count(step):
            nonlocal elapsed
            elapsed += step

        app = omni.kit.app.get_app()
        subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(count)
        try:
            while elapsed < 0.04 or not self.timeline.is_playing():
                await app.next_update_async()
            with Usd.EditContext(stage, layer):
                if self._episode is None:
                    self._episode = Episode(stage)
                episode = self._episode
                episode.initialize(release_object=release_object)
            initialized = elapsed
            ready = False
            startup_deadline = time.monotonic() + 60
            next_preview = 0.0
            while True:
                await app.next_update_async()
                if not self.timeline.is_playing():
                    continue
                now = elapsed - initialized
                if not ready and now >= .2:
                    ready = episode.arm_ready(now)
                if not ready and now >= 4.0:
                    raise RuntimeError("PiPER did not reach the ready pose")
                if now >= next_preview:
                    next_preview = now + CONTROL_DT - 1e-6
                    tracks = episode.vision.step(now, self._observation.visible)
                    self._show_camera_frame(episode.vision)
                    if ready and len(tracks) == len(episode.objects):
                        break
                if time.monotonic() >= startup_deadline:
                    raise RuntimeError("Vision could not initialize all four named objects")
            ready_time = elapsed
            episode.begin(ready_time - initialized)
            self._status.text = "Waiting for one object to roll in 2–4 simulation seconds."
            print(f"ROLLING_CATCH_PLAY slope_deg={self._applied[0]:g} base_offset_m={self._applied[1]:+.3f}", flush=True)
            next_control = 0.0
            finished = False
            while True:
                await app.next_update_async()
                now = elapsed - ready_time
                if not self.timeline.is_playing() or now < next_control:
                    continue
                next_control = now + CONTROL_DT - 1e-6
                preview = self._observation.visible
                if finished:
                    if preview:
                        episode.observe(now, preview=True)
                        self._show_camera_frame(episode.vision)
                    continue
                was_released = episode.released
                with Usd.EditContext(stage, layer):
                    episode.release(now)
                if episode.released and not was_released:
                    self._status.text = f"{episode.target.replace('_', ' ').title()} released."
                episode.control(now, preview=preview)
                self._show_camera_frame(episode.vision)
                if episode.policy.phase in ("done", "miss") or now >= 9.0:
                    outcome = episode.finish()
                    self._status.text = f"{outcome.title()}. Press Stop, then Play for a new round."
                    finished = True
        except Exception as error:
            self._status.text = f"Round failed: {error}"
            carb.log_error(f"[Rolling-object catch] {error}")
            raise
        finally:
            subscription = None
            if self._episode is not None:
                self._episode.close()
