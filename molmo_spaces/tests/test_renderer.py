import os
import shutil
import warnings
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation as R

from molmo_spaces.molmo_spaces_constants import get_scenes_root
from molmo_spaces.renderer.opengl_rendering import MjOpenGLRenderer
from molmo_spaces.utils.lazy_loading_utils import install_objects_for_scene, install_scene_from_path

TEST_OUTPUT_DIR = Path(__file__).parent / "test_output" / "renderer"

VIEWPORT: tuple[int, int] = (800, 600)

CAMERA_POSES = {
    "ithor-1": dict(
        pos=[0.619, 0.834, 1.993],
        xyaxes=[-0.715, 0.699, 0.000, -0.283, -0.289, 0.915],
    ),
    "ithor-2": dict(
        pos=[-1.161, 2.498, 1.827],
        xyaxes=[-0.850, -0.527, 0.000, 0.201, -0.324, 0.924],
    ),
    "ithor-3": dict(
        pos=[-0.658, 2.171, 2.286],
        xyaxes=[-0.999, 0.042, -0.000, -0.012, -0.293, 0.956],
    ),
}


def xyaxes_to_quat(x_axis: np.ndarray, y_axis: np.ndarray) -> np.ndarray:
    x_axis_n = x_axis / np.linalg.norm(x_axis)
    y_axis_n = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis_n, y_axis_n)
    z_axis_n = z_axis / np.linalg.norm(z_axis)

    rotmat = np.column_stack((x_axis_n, y_axis_n, z_axis_n))
    return R.from_matrix(rotmat).as_quat(scalar_first=True)


@pytest.mark.parametrize(
    ["dataset", "split", "house_idx"],
    [
        ("ithor", "", "1"),
        ("ithor", "", "2"),
        ("ithor", "", "3"),
    ],
)
def test_renderer(dataset: str, split: str, house_idx: int) -> None:
    if dataset == "ithor":
        house_xml: Path = get_scenes_root() / "ithor" / f"FloorPlan{house_idx}_physics.xml"
        house_name = f"ithor-{house_idx}"
    else:
        house_xml: Path = get_scenes_root() / f"{dataset}-{split}" / f"{split}_{house_idx}.xml"
        house_name = f"{dataset}-{split}-{house_idx}"

    install_scene_from_path(house_xml)
    install_objects_for_scene(house_xml, exclude_thor=True)

    cam_pose = CAMERA_POSES[house_name]
    cam_pos = np.array(cam_pose["pos"])
    cam_axis_x = np.array(cam_pose["xyaxes"][:3])
    cam_axis_y = np.array(cam_pose["xyaxes"][3:])
    cam_quat = xyaxes_to_quat(cam_axis_x, cam_axis_y)

    spec = mj.MjSpec.from_file(house_xml.as_posix())
    spec.worldbody.add_camera(
        name="main",
        pos=cam_pos.tolist(),
        quat=cam_quat.tolist(),
        resolution=VIEWPORT,
        proj=mj.mjtProjection.mjPROJ_PERSPECTIVE,
    )

    model: mj.MjModel = spec.compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    renderer = MjOpenGLRenderer(model, width=VIEWPORT[0], height=VIEWPORT[1])

    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "main")

    renderer.update(data, camera=cam)
    pixels = renderer.render()

    img_path = TEST_OUTPUT_DIR / house_name / "render_rgb.png"
    img_path.parent.mkdir(exist_ok=True, parents=True)

    pil_image = Image.fromarray(pixels)
    pil_image.save(img_path)


@pytest.fixture(scope="module", autouse=True)
def setup_fn(pytestconfig):
    capture_manager = pytestconfig.pluginmanager.getplugin("capturemanager")
    push_wandb = pytestconfig.getoption("--push-wandb")
    if push_wandb and not os.environ.get("WANDB_API_KEY"):
        warnings.warn(
            "--push-wandb was given but WANDB_API_KEY is not set (e.g. PR from a fork); "
            "skipping the wandb push",
            stacklevel=1,
        )
        push_wandb = False

    if TEST_OUTPUT_DIR.is_dir():
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)

    yield

    if push_wandb:
        capture_manager.suspend_global_capture(in_=True)

        capture_manager.resume_global_capture()

    print("TEST DONE")
