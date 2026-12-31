import abc
from enum import StrEnum
from typing import Self

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
from mujoco import batch as mjbatch


class RenderMode(StrEnum):
    RGB = "rgb"
    DEPTH = "depth"
    SEGMENTATION = "segmentation"
    SEGMENTATION_COLOR = "segmentation_color"


type SimData = mj.MjData | mjbatch.Batch | mjw.Data


class IRenderer(abc.ABC):
    def __init__(
        self,
        model: mj.MjModel,
        viewport_width: int,
        viewport_height: int,
        n_worlds: int = 1,
        max_geom: int = 10000,
        device_id: int | str | None = None,
    ) -> None:
        self._model = model
        self._v_width = viewport_width
        self._v_height = viewport_height
        self._n_worlds = n_worlds
        self._max_geom = max_geom
        self._device_id = device_id

        self._modes: set[RenderMode] = set()

    @property
    def model(self) -> mj.MjModel:
        return self._model

    @property
    @abc.abstractmethod
    def scene(self) -> mj.MjvScene: ...

    @property
    @abc.abstractmethod
    def camera(self) -> mj.MjvGLCamera: ...

    @abc.abstractmethod
    def reset(self) -> None: ...

    @abc.abstractmethod
    def update(
        self,
        data: SimData,
        camera: int | str | mj.MjvCamera = -1,
        option: mj.MjvOption | None = None,
        **kwargs,
    ) -> None: ...

    @abc.abstractmethod
    def render(self) -> dict[RenderMode, np.ndarray]: ...

    @abc.abstractmethod
    def close(self) -> None: ...

    def enable_mode(self, mode: RenderMode) -> None:
        self._modes.add(mode)

    def disable_mode(self, mode: RenderMode) -> None:
        self._modes.discard(mode)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        del _exc_type, _exc_value, _traceback
        self.close()

    def __del__(self) -> None:
        self.close()
