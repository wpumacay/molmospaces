import os
from dataclasses import dataclass, field
from typing import Any, override

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
from mujoco import batch as mjbatch
from mujoco import mjrf
from mujoco.rendering.filament.model_scene import ModelScene as MjFilamentModelScene
from mujoco.rendering.filament.renderer import Renderer as MjFilamentRenderer
from mujoco.rendering.filament.renderer import View as MjFilamentView

from .base import IRenderer, RenderMode, SimData

SCENE_NAME = "main_scene"

GRAPHICS_APIS: dict[str, mjrf.GraphicsApi] = {
    "default": mjrf.GraphicsApi.GRAPHICS_API_DEFAULT,
    "opengl": mjrf.GraphicsApi.GRAPHICS_API_OPENGL,
    "vulkan": mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
}


def make_context_config() -> mjrf.ContextConfig:
    """Builds the filament context config, allowing overrides from the environment.

    `MLSPACES_FILAMENT_API` selects the graphics API (default|opengl|vulkan), and
    `MLSPACES_FILAMENT_SOFTWARE=1` forces software rasterization. Both are useful on
    headless machines (e.g. CI) where no GPU driver is available.
    """
    config = mjrf.ContextConfig()

    api_name = os.environ.get("MLSPACES_FILAMENT_API", "default").lower()
    if api_name not in GRAPHICS_APIS:
        raise ValueError(
            f"Invalid MLSPACES_FILAMENT_API='{api_name}', expected one of {sorted(GRAPHICS_APIS)}"
        )
    config.graphics_api = GRAPHICS_APIS[api_name]
    config.software_rendering = os.environ.get("MLSPACES_FILAMENT_SOFTWARE", "0") == "1"

    return config


RENDER_TARGETS_INFO: dict[RenderMode, tuple[int, mjrf.DrawMode, mjrf.PixelFormat, Any]] = {
    RenderMode.RGB: (
        3,
        mjrf.DrawMode.DRAW_MODE_DEFAULT,
        mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
        np.uint8,
    ),
    RenderMode.DEPTH: (
        1,
        mjrf.DrawMode.DRAW_MODE_DEPTH,
        mjrf.PixelFormat.PIXEL_FORMAT_DEPTH32F,
        np.float32,
    ),
    RenderMode.SEGMENTATION: (
        3,
        mjrf.DrawMode.DRAW_MODE_SEGMENTATION_BY_ID,
        mjrf.PixelFormat.PIXEL_FORMAT_RGB8,
        np.uint8,
    ),
}


@dataclass
class RenderData:
    renderer: MjFilamentRenderer
    model_scene: MjFilamentModelScene
    width: int
    height: int
    views: dict[RenderMode, MjFilamentView] = field(default_factory=dict)
    buffers: dict[RenderMode, np.ndarray] = field(default_factory=dict)
    vcamera: mj.MjvCamera | None = None

    def __post_init__(self) -> None:
        for r_mode, (n_channels, _, _, dtype) in RENDER_TARGETS_INFO.items():
            shape = (self.height, self.width, n_channels)
            self.buffers[r_mode] = np.empty(shape, dtype=dtype)


def get_mjv_camera(model: mj.MjModel, camera: int | str | mj.MjvCamera) -> mj.MjvCamera:
    match camera:
        case int() | str():
            if isinstance(camera, int):
                camera_id = camera
            else:
                camera_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera)
                if camera_id == -1:
                    raise ValueError(f"The requested camera '{camera}' doesn't exist in the model")

            v_camera = mj.MjvCamera()
            v_camera.fixedcamid = camera_id
            if camera_id == -1:
                v_camera.type = mj.mjtCamera.mjCAMERA_FREE
                mj.mjv_defaultFreeCamera(model, v_camera)
            else:
                v_camera.type = mj.mjtCamera.mjCAMERA_FIXED

        case mj.MjvCamera():
            v_camera = camera

    return v_camera


class NativeFilamentRenderer(IRenderer):
    def __init__(
        self,
        model: mj.MjModel,
        viewport_width: int,
        viewport_height: int,
        max_geom: int = 10000,
        device_id: int | str | None = None,
    ) -> None:
        super().__init__(
            model,
            viewport_width,
            viewport_height,
            n_worlds=1,
            max_geom=max_geom,
            device_id=device_id,
        )

        try:
            render_ctx = mjrf.Context(make_context_config())
        except ValueError as exc:
            raise RuntimeError(
                "Couldn't create a filament rendering context. This usually means no usable "
                "graphics driver is available (filament defaults to Vulkan on Linux). Install a "
                "software driver (e.g. `mesa-vulkan-drivers` for lavapipe), or set "
                "MLSPACES_FILAMENT_API=opengl / MLSPACES_FILAMENT_SOFTWARE=1 to pick another backend."
            ) from exc
        render_impl = MjFilamentRenderer(render_ctx)
        model_scene = MjFilamentModelScene(render_ctx, model, render_impl.scene(SCENE_NAME))

        self._rf_data = RenderData(render_impl, model_scene, viewport_width, viewport_height)

        self._simdata: SimData | None = None
        self._mjvoption: mj.MjvOption | None = None

        for r_mode in (RenderMode.RGB, RenderMode.DEPTH, RenderMode.SEGMENTATION):
            pix_format = RENDER_TARGETS_INFO[r_mode][2]
            render_impl.target(r_mode.value, self._rf_data.buffers[r_mode], pixel_format=pix_format)

    @override
    @property
    def scene(self) -> mj.MjvScene:
        raise NotImplementedError(
            "Filament renderer wrapper doesn't expose MjvScene bc it doesn't use it. Make sure your code is not calling this property as it's only supported on the classic wrapper"
        )

    @override
    def reset(self) -> None:
        self._modes.clear()

    @override
    def update(
        self,
        data: SimData,
        camera: int | str | mj.MjvCamera = -1,
        option: mj.MjvOption | None = None,
    ) -> None:
        self._rf_data.vcamera = get_mjv_camera(self._model, camera)
        match data:
            case mj.MjData():
                self._rf_data.model_scene.update(data)
                self._simdata = data
                self._mjvoption = option
            case mjbatch.Batch():
                # TODO(wilbert): same as the case below, we could render only the first world, or
                # a small set of worlds in the batch by asking the user to specify the world ids
                # to render from the batch. Note that we would have to add this new argument as well
                raise NotImplementedError(
                    "Haven't defined yet how to handle update() when using a batch of parallel environments"
                )
            case mjw.Data():
                # TODO(wilbert): we could implement this one by using the first world by default, or
                # asking the user to specify which world he wants to render, bc this renderer is not
                # tiled, so we can only render one world, or maybe a small group of worlds given
                # their world ids. Note that we would have to add this new argument as well
                raise NotImplementedError(
                    "Haven't defined how to handle update() when using mjwarp sim Data"
                )

    @override
    def render(self) -> dict[RenderMode, np.ndarray]:
        if self._rf_data.vcamera is None:
            return {}
        if self._simdata is None:
            return {}

        render_products: dict[RenderMode, np.ndarray] = {}

        views: list[MjFilamentView] = []
        for r_mode in self._modes:
            match self._simdata:
                case mj.MjData():
                    r_view = MjFilamentView(
                        scene=SCENE_NAME,
                        target=r_mode.value,
                        camera=mj.mjv_camera2GLCamera(
                            self._model, self._simdata, self._rf_data.vcamera
                        ),
                        draw_mode=RENDER_TARGETS_INFO[r_mode][1],
                    )
                    views.append(r_view)
                case mjbatch.Batch():
                    raise NotImplementedError()
                case mjw.Data():
                    raise NotImplementedError()

        self._rf_data.renderer.render(views)

        for r_mode in self._modes:
            render_products[r_mode] = self._rf_data.buffers[r_mode].copy()

        return render_products

    @override
    def close(self) -> None:
        # NOTE(wilbert): seems we don't have to clear anything, as it's handled when objects go
        # out of scope
        pass


if __name__ == "__main__":
    from dataclasses import dataclass
    from pathlib import Path

    import tyro
    from PIL import Image

    @dataclass
    class Args:
        model: Path

        width: int = 800
        height: int = 600

        mode: RenderMode = RenderMode.RGB

    args = tyro.cli(Args)

    if not args.model.is_file():
        raise RuntimeError(f"Path to model '{args.model}' isn't a valid file")

    model = mj.MjModel.from_xml_path(args.model.as_posix())
    data = mj.MjData(model)

    with NativeFilamentRenderer(model, args.width, args.height) as renderer:
        mj.mj_forward(model, data)
        renderer.enable_mode(args.mode)
        renderer.update(data)

        render_products = renderer.render()
        r_prod = render_products[args.mode]
        if args.mode in (RenderMode.RGB, RenderMode.SEGMENTATION):
            pil_image = Image.fromarray(r_prod)
            pil_image.save(f"render_filament_{args.mode.value}_{args.model.stem}.png")
