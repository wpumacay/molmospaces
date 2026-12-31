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
    RenderMode.SEGMENTATION_COLOR: (
        3,
        mjrf.DrawMode.DRAW_MODE_SEGMENTATION_BY_COLOR,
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
    glcamera: mj.MjvGLCamera | None = None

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


def convert_segmentation_frame(rgb_buffer: np.ndarray, model: mj.MjModel) -> np.ndarray:
    # Convert 3-channel uint8 to 1-channel uint32.
    image3 = rgb_buffer.astype(np.uint32)
    segimage = image3[:, :, 0] + image3[:, :, 1] * (2**8) + image3[:, :, 2] * (2**16)

    # Find the maximum segment ID in the image to size the output array correctly
    max_segid = np.max(segimage) if segimage.size > 0 else 0

    # Remap segid to 3-channel (object ID, object type, body ID) triplet.
    # Seg ID 0 is background -- will be remapped to (-1, -1).
    segid2output = np.full((max_segid + 1, 3), fill_value=-1, dtype=np.int32)

    visible_geom_ids = [gid for gid in range(model.ngeom)]
    visible_segids = np.array([gid + 1 for gid in visible_geom_ids], np.int32)
    visible_objid = np.array(visible_geom_ids, np.int32)
    visible_objtype = np.full(visible_objid.shape, fill_value=mj.mjtObj.mjOBJ_GEOM, dtype=np.int32)
    visible_bodyid = model.geom_bodyid[visible_geom_ids].astype(np.int32)

    # Only set values for valid segment IDs that are within bounds
    valid_mask = (visible_segids >= 0) & (visible_segids < segid2output.shape[0])
    if np.any(valid_mask):
        segid2output[visible_segids[valid_mask], 0] = visible_objid[valid_mask]
        segid2output[visible_segids[valid_mask], 1] = visible_objtype[valid_mask]
        segid2output[visible_segids[valid_mask], 2] = visible_bodyid[valid_mask]

    return segid2output[segimage]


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

        render_ctx = mjrf.Context(mjrf.ContextConfig())
        render_impl = MjFilamentRenderer(render_ctx)
        model_scene = MjFilamentModelScene(render_ctx, model, render_impl.scene(SCENE_NAME))

        self._rf_data = RenderData(render_impl, model_scene, viewport_width, viewport_height)

        self._simdata: SimData | None = None
        self._mjvoption: mj.MjvOption | None = None

        for r_mode in (
            RenderMode.RGB,
            RenderMode.DEPTH,
            RenderMode.SEGMENTATION,
            RenderMode.SEGMENTATION_COLOR,
        ):
            pix_format = RENDER_TARGETS_INFO[r_mode][2]
            render_impl.target(r_mode.value, self._rf_data.buffers[r_mode], pixel_format=pix_format)

    @override
    @property
    def scene(self) -> mj.MjvScene:
        raise NotImplementedError(
            "Filament renderer wrapper doesn't expose MjvScene bc it doesn't use it. Make sure your code is not calling this property as it's only supported on the classic wrapper"
        )

    @override
    @property
    def camera(self) -> mj.MjvGLCamera:
        assert self._rf_data.glcamera is not None, (
            "Must call renderer.update(...) before requeting an internal GL camera"
        )
        return self._rf_data.glcamera

    @override
    def reset(self) -> None:
        self._modes.clear()

    @override
    def update(
        self,
        data: SimData,
        camera: int | str | mj.MjvCamera = -1,
        option: mj.MjvOption | None = None,
        **kwargs,
    ) -> None:
        v_camera = get_mjv_camera(self._model, camera)

        match data:
            case mj.MjData():
                self._rf_data.model_scene.update(data)
                self._rf_data.glcamera = mj.mjv_camera2GLCamera(self._model, data, v_camera)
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

        if (cam_pos := kwargs.get("cam_pos")) is not None:
            self._rf_data.glcamera.pos = cam_pos
        if (cam_forward := kwargs.get("cam_forward")) is not None:
            self._rf_data.glcamera.forward = cam_forward
        if (cam_up := kwargs.get("cam_up")) is not None:
            self._rf_data.glcamera.up = cam_up
        if (cam_orthographic := kwargs.get("cam_orthographic")) is not None:
            self._rf_data.glcamera.orthographic = int(cam_orthographic)
        if (cam_frustum_bottom := kwargs.get("cam_frustum_bottom")) is not None:
            self._rf_data.glcamera.frustum_bottom = cam_frustum_bottom
        if (cam_frustum_top := kwargs.get("cam_frustum_top")) is not None:
            self._rf_data.glcamera.frustum_top = cam_frustum_top

    @override
    def render(self) -> dict[RenderMode, np.ndarray]:
        if self._rf_data.glcamera is None:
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
                        camera=self._rf_data.glcamera,
                        draw_mode=RENDER_TARGETS_INFO[r_mode][1],
                    )
                    views.append(r_view)
                case mjbatch.Batch():
                    raise NotImplementedError()
                case mjw.Data():
                    raise NotImplementedError()

        self._rf_data.renderer.render(views)

        for r_mode in self._modes:
            if r_mode == RenderMode.SEGMENTATION:
                render_products[r_mode] = convert_segmentation_frame(
                    self._rf_data.buffers[r_mode].copy(), self._model
                )
            else:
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
        if args.mode in (RenderMode.RGB, RenderMode.SEGMENTATION_COLOR):
            pil_image = Image.fromarray(r_prod)
            pil_image.save(f"render_filament_{args.mode.value}_{args.model.stem}.png")
