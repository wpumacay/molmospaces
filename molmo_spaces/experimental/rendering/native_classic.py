from typing import override

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
from mujoco import batch as mjbatch
from mujoco.rendering.classic.renderer import Renderer as MjClassicRenderer

from .base import IRenderer, RenderMode, SimData
from .patches import patched_classic_render

# Monkeypatch the render method to be compatible with our usage for the occupancy maps
MjClassicRenderer.render = patched_classic_render


class NativeClassicRenderer(IRenderer):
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

        # TODO(wilbert): check how to handle the `device_id` argument. The patch we have from
        # robosuite is quite dirty, so it would be better if we check what should be the best
        # option to select a gpu device to use for rendering. Note that for the native classic one
        # we can safely do this bc we could just monkeypatch the EGLContext class being used
        # internally by the canonical mujoco classic rendering API

        self._renderer_impl = MjClassicRenderer(
            model,
            width=viewport_width,
            height=viewport_height,
            max_geom=max_geom,
        )

    @override
    @property
    def scene(self) -> mj.MjvScene:
        return self._renderer_impl.scene

    @override
    @property
    def camera(self) -> mj.MjvGLCamera:
        return self._renderer_impl.scene.camera[0]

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
        match data:
            case mj.MjData():
                self._renderer_impl.update_scene(data, camera, option)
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

        for v_camera in self._renderer_impl.scene.camera:
            assert isinstance(v_camera, mj.MjvGLCamera)
            if (cam_pos := kwargs.get("cam_pos")) is not None:
                v_camera.pos = cam_pos
            if (cam_forward := kwargs.get("cam_forward")) is not None:
                v_camera.forward = cam_forward
            if (cam_up := kwargs.get("cam_up")) is not None:
                v_camera.up = cam_up
            if (cam_orthographic := kwargs.get("cam_orthographic")) is not None:
                v_camera.orthographic = int(cam_orthographic)
            if (cam_frustum_bottom := kwargs.get("cam_frustum_bottom")) is not None:
                v_camera.frustum_bottom = cam_frustum_bottom
            if (cam_frustum_top := kwargs.get("cam_frustum_top")) is not None:
                v_camera.frustum_top = cam_frustum_top

    @override
    def render(self) -> dict[RenderMode, np.ndarray]:
        render_products: dict[RenderMode, np.ndarray] = {}

        for r_mode in self._modes:
            r_product: np.ndarray | None = None
            match r_mode:
                case RenderMode.RGB:
                    self._renderer_impl.disable_depth_rendering()
                    self._renderer_impl.disable_segmentation_rendering()
                    r_product = self._renderer_impl.render()
                case RenderMode.DEPTH:
                    self._renderer_impl.enable_depth_rendering()
                    r_product = self._renderer_impl.render()

                case RenderMode.SEGMENTATION:
                    self._renderer_impl.enable_segmentation_rendering()
                    r_product = self._renderer_impl.render()
                case RenderMode.SEGMENTATION_COLOR:
                    self._renderer_impl.disable_depth_rendering()
                    self._renderer_impl.disable_segmentation_rendering()
                    self._renderer_impl.scene.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
                    self._renderer_impl.scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = False
                    r_product = self._renderer_impl.render()

            if r_product is not None:
                render_products[r_mode] = r_product

        return render_products

    @override
    def close(self) -> None:
        if hasattr(self, "_renderer_impl"):
            self._renderer_impl.close()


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

    with NativeClassicRenderer(model, args.width, args.height) as renderer:
        mj.mj_forward(model, data)
        renderer.enable_mode(args.mode)
        renderer.update(data)

        render_products = renderer.render()
        r_prod = render_products[args.mode]
        if args.mode in (RenderMode.RGB, RenderMode.SEGMENTATION_COLOR):
            pil_image = Image.fromarray(r_prod)
            pil_image.save(f"render_classic_{args.mode.value}_{args.model.stem}.png")
