"""Offscreen video recording for the MuJoCo soccer experiment.

Uses ``mujoco.Renderer`` (basic OpenGL/Vulkan, NOT RTX/iray) so it works on
Blackwell GPUs where Isaac Sim's RTX renderer crashes. Frames are encoded to
mp4 via ``imageio`` + ``imageio_ffmpeg``.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np


class VideoRecorder:
    """Render MuJoCo frames offscreen and write them to an mp4 file."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        path: str | Path,
        fps: float = 30.0,
        width: int = 960,
        height: int = 540,
        camera_pos: tuple[float, float, float] = (-3.0, -7.0, 3.5),
        camera_lookat: tuple[float, float, float] = (4.0, 0.0, 0.8),
    ) -> None:
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.data = data
        self.fps = float(fps)
        self.width = int(width)
        self.height = int(height)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(
            str(self.path),
            fps=self.fps,
            codec="libx264",
            quality=8,
            macro_block_size=1,
        )
        # Free camera that we reposition each frame to follow the action.
        self._camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self._camera)
        self._lookat = np.array(camera_lookat, dtype=np.float64)
        self._model = model

    def _update_camera(self) -> None:
        # Follow the robot pelvis in x; keep a fixed side-view framing.
        pelvis_x = float(self.data.xpos[self._model.body("pelvis").id][0])
        self._camera.lookat[:] = [pelvis_x + self._lookat[0], self._lookat[1], self._lookat[2]]
        # Free camera is positioned by lookat + distance/azimuth/elevation.
        # azimuth=-90 places the camera on the -y side looking toward +y (side view
        # of a kick toward +x). elevation ~ -8 looks slightly down.
        self._camera.distance = 9.0
        self._camera.azimuth = -90.0
        self._camera.elevation = -8.0

    def capture_frame(self) -> None:
        self._update_camera()
        self.renderer.update_scene(self.data, camera=self._camera)
        pixels = self.renderer.render()
        if pixels.ndim == 3 and pixels.shape[2] == 3:
            # mujoco returns RGB; imageio wants RGB too.
            self._writer.append_data(pixels)
        else:
            self._writer.append_data(pixels[..., :3])

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        self.renderer.close()

    def __enter__(self) -> "VideoRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
