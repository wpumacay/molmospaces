import os
import shutil
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import msgspec
import mujoco as mj
import numpy as np
import pytest
import wandb
from PIL import Image
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from molmo_spaces.experimental.rendering.base import RenderMode
from molmo_spaces.experimental.rendering.native_classic import NativeClassicRenderer
from molmo_spaces.experimental.rendering.native_filament import NativeFilamentRenderer
from molmo_spaces.molmo_spaces_constants import get_scenes_root
from molmo_spaces.utils.lazy_loading_utils import install_objects_for_scene, install_scene_from_path

from .utils import WANDB_PROJECT_NAME

TEST_OUTPUT_DIR = Path(__file__).parent / "test_output" / "renderer"
TEST_DATA_FOLDER = Path(__file__).parent / "data"
TEST_HOUSES_RENDER_DATA = TEST_DATA_FOLDER / "render_house.yaml"
TEST_GENERATED_DATA = TEST_DATA_FOLDER / "render_house.npz"
TEST_RENDER_MSE_THRESHOLD = 0.1

RGB_CLASSIC_FILENAME = "render_classic_rgb.png"
RGB_FILAMENT_FILENAME = "render_filament_rgb.png"

VIEWPORT: tuple[int, int] = (800, 600)


@dataclass
class CameraPose:
    pos: list[float]
    xyaxes: list[float]


DEFAULT_CAMERA_POSE = CameraPose(
    pos=[0.619, 0.834, 1.993], xyaxes=[-0.715, 0.699, 0.000, -0.283, -0.289, 0.915]
)

with open(TEST_HOUSES_RENDER_DATA) as fhandle:
    CAMERA_POSES = msgspec.yaml.decode(fhandle.read(), type=dict[str, CameraPose])


def xyaxes_to_quat(x_axis: np.ndarray, y_axis: np.ndarray) -> np.ndarray:
    x_axis_n = x_axis / np.linalg.norm(x_axis)
    y_axis_n = y_axis / np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis_n, y_axis_n)
    z_axis_n = z_axis / np.linalg.norm(z_axis)

    rotmat = np.column_stack((x_axis_n, y_axis_n, z_axis_n))
    return R.from_matrix(rotmat).as_quat(scalar_first=True)


def take_render_for_house(
    house_xml: Path, house_name: str, use_filament: bool = False
) -> np.ndarray:
    install_scene_from_path(house_xml)
    install_objects_for_scene(house_xml, exclude_thor=True)

    cam_pose = CAMERA_POSES.get(house_name, DEFAULT_CAMERA_POSE)

    cam_pos = np.array(cam_pose.pos)
    cam_axis_x = np.array(cam_pose.xyaxes[:3])
    cam_axis_y = np.array(cam_pose.xyaxes[3:])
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

    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "main")

    if use_filament:
        renderer = NativeFilamentRenderer(
            model, viewport_width=VIEWPORT[0], viewport_height=VIEWPORT[1]
        )
    else:
        renderer = NativeClassicRenderer(
            model, viewport_width=VIEWPORT[0], viewport_height=VIEWPORT[1]
        )
    renderer.enable_mode(RenderMode.RGB)
    renderer.update(data, camera=cam)
    render_products = renderer.render()
    pixels = render_products[RenderMode.RGB]

    rgb_filename = RGB_FILAMENT_FILENAME if use_filament else RGB_CLASSIC_FILENAME
    img_path = TEST_OUTPUT_DIR / house_name / rgb_filename
    img_path.parent.mkdir(exist_ok=True, parents=True)

    pil_image = Image.fromarray(pixels)
    pil_image.save(img_path)

    return pixels


HOUSE_RENDER_TEST_CASES = [
    ("ithor", "", [1, 2, 3, 4, 5]),
    ("procthor-10k", "train", [1, 11, 21, 31, 41]),
    ("procthor-10k", "val", [1, 11, 21, 31, 41]),
    ("procthor-10k", "test", [1, 11, 21, 31, 41]),
]


@pytest.fixture
def saved_data():
    return np.load(TEST_GENERATED_DATA, allow_pickle=True)


def get_expected_data(
    saved_data: Any, dataset: str, split: str
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    house_type = "ithor" if dataset == "ithor" else f"{dataset}-{split}"
    house_test_data = saved_data[house_type].item()
    house_expected_images_classic = house_test_data.get("images-classic", np.array([]))
    house_expected_images_filament = house_test_data.get("images-filament", np.array([]))
    house_indices_map = {house_idx: i for i, house_idx in enumerate(house_test_data["indices"])}

    return house_expected_images_classic, house_expected_images_filament, house_indices_map


@pytest.mark.parametrize(
    ["dataset", "split", "house_indices"],
    HOUSE_RENDER_TEST_CASES,
)
def test_house_render(
    saved_data: Any,
    dry_run: bool,
    generate_test_data: bool,
    dataset: str,
    split: str,
    house_indices: list[int],
) -> None:
    if dry_run:
        return

    scenes_root: Path = get_scenes_root()
    if dataset == "ithor":
        house_xmls = [
            scenes_root / "ithor" / f"FloorPlan{idx}_physics.xml" for idx in house_indices
        ]
        house_names = [f"ithor-{idx}" for idx in house_indices]
    else:
        house_xmls = [
            scenes_root / f"{dataset}-{split}" / f"{split}_{idx}.xml" for idx in house_indices
        ]
        house_names = [f"{dataset}-{split}-{idx}" for idx in house_indices]

    expected_images_classic, expected_images_filament, indices_reverse_map = get_expected_data(
        saved_data, dataset, split
    )

    with tqdm(zip(house_indices, house_xmls, house_names), total=len(house_xmls)) as pbar:
        for house_idx, house_xml, house_name in pbar:
            for use_filament in (False, True):
                pbar.set_description(house_name)
                new_house_image = take_render_for_house(house_xml, house_name, use_filament)
                if generate_test_data:
                    continue

                if use_filament:
                    exp_house_image = expected_images_filament[indices_reverse_map[house_idx]]
                else:
                    exp_house_image = expected_images_classic[indices_reverse_map[house_idx]]
                new_house_image_f64 = new_house_image.astype(np.float64) / 255.0
                exp_house_image_f64 = exp_house_image.astype(np.float64) / 255.0
                error = np.mean((new_house_image_f64 - exp_house_image_f64) ** 2).item()

                assert error <= TEST_RENDER_MSE_THRESHOLD, (
                    "MSError of images is higher than threshold"
                )


@pytest.fixture(scope="module", autouse=True)
def setup_fn(pytestconfig):
    capture_manager = pytestconfig.pluginmanager.getplugin("capturemanager")
    push_wandb = pytestconfig.getoption("--push-wandb")
    generate_test_data = pytestconfig.getoption("--generate-test-data")
    dry_run = pytestconfig.getoption("--dry-run")

    if push_wandb and not os.environ.get("WANDB_API_KEY"):
        warnings.warn(
            "--push-wandb was given but WANDB_API_KEY is not set (e.g. PR from a fork); "
            "skipping the wandb push",
            stacklevel=1,
        )
        push_wandb = False

    if not dry_run and TEST_OUTPUT_DIR.is_dir():
        shutil.rmtree(TEST_OUTPUT_DIR, ignore_errors=True)

    yield

    if push_wandb and not generate_test_data:
        capture_manager.suspend_global_capture(in_=True)

        saved_data = np.load(TEST_GENERATED_DATA, allow_pickle=True)

        DATETIME_NOW = datetime.now().strftime("%m%d%y-%H:%M:%S")
        run_name = f"datagen-ci-{DATETIME_NOW}-renderer"
        with wandb.init(project=WANDB_PROJECT_NAME, name=run_name) as run:
            for dataset, split, house_indices in HOUSE_RENDER_TEST_CASES:
                expected_images_classic, expected_images_filament, indices_reverse_map = (
                    get_expected_data(saved_data, dataset, split)
                )

                table = wandb.Table(
                    columns=["house-name", "renderer", "new-view", "expected-view", "match"]
                )
                for i in house_indices:
                    for use_filament in (False, True):
                        house_name = (
                            f"ithor-{i}" if dataset == "ithor" else f"{dataset}-{split}-{i}"
                        )
                        rgb_filename = (
                            RGB_FILAMENT_FILENAME if use_filament else RGB_CLASSIC_FILENAME
                        )
                        house_rgb_path = TEST_OUTPUT_DIR / house_name / rgb_filename
                        with Image.open(house_rgb_path) as pil_img:
                            house_rgb = np.array(pil_img)

                        if use_filament:
                            house_rgb_expected = expected_images_filament[indices_reverse_map[i]]
                        else:
                            house_rgb_expected = expected_images_classic[indices_reverse_map[i]]

                        house_rgb_f64 = house_rgb.astype(np.float64) / 255.0
                        house_rgb_expected_f64 = house_rgb_expected.astype(np.float64) / 255.0

                        error = np.mean((house_rgb_f64 - house_rgb_expected_f64) ** 2).item()

                        images_match = error <= TEST_RENDER_MSE_THRESHOLD

                        table.add_data(
                            house_name,
                            "filament" if use_filament else "classic",
                            wandb.Image(house_rgb),
                            wandb.Image(house_rgb_expected),
                            images_match,
                        )
                log_key = "ithor" if dataset == "ithor" else f"{dataset}-{split}"
                run.log({log_key: table})

        capture_manager.resume_global_capture()

    if generate_test_data:
        data: dict[str, Any] = {}
        for dataset, split, house_indices in HOUSE_RENDER_TEST_CASES:
            house_type = "ithor" if dataset == "ithor" else f"{dataset}-{split}"
            frames_classic = []
            frames_filament = []
            for i in house_indices:
                for use_filament in (False, True):
                    house_name = f"{house_type}-{i}"
                    rgb_filename = RGB_FILAMENT_FILENAME if use_filament else RGB_CLASSIC_FILENAME
                    house_rgb_path = TEST_OUTPUT_DIR / house_name / rgb_filename
                    with Image.open(house_rgb_path) as pil_img:
                        house_rgb = np.array(pil_img)
                    if use_filament:
                        frames_filament.append(house_rgb)
                    else:
                        frames_classic.append(house_rgb)

            data[house_type] = {
                "images-classic": np.stack(frames_classic, axis=0),
                "images-filament": np.stack(frames_filament, axis=0),
                "indices": house_indices,
            }

        np.savez_compressed(TEST_GENERATED_DATA, **data)

    print("TEST DONE")
