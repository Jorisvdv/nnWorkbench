"""The parts that use nnU-Net's Python API, against the installed nnU-Net (its API changed in 2.9)."""

import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2
from nnunetv2.utilities.label_handling.label_handling import LabelManager

from nnworkbench.nnunet_trainers.nnUNetTrainer_betterIgnoreSampling import (
    nnUNetDataLoaderBetterIgnoreSampling,
)
from nnworkbench.services.napari_inspector import _read_preprocessed_case

SHAPE = (40, 40, 40)
PATCH = (16, 16, 16)
ANNOTATED = (-1, 0, 1)  # nnU-Net's key for all voxels that are not ignore


@pytest.fixture
def session(tmp_path: Path) -> Path:
    """A preprocessed case as nnU-Net saves it: class 1 at one voxel, two annotated voxels, the rest ignore."""
    locations = {1: np.array([[0, 20, 20, 20]]), ANNOTATED: np.array([[0, 20, 20, 20], [0, 5, 30, 20]])}
    data = np.zeros((1, *SHAPE), np.float32); segmentation = np.full((1, *SHAPE), 2, np.int16)
    segmentation[0, 20, 20, 20] = 1; segmentation[0, 5, 30, 20] = 0
    nnUNetDatasetBlosc2.save_case(data, segmentation, {"class_locations": locations}, str(tmp_path / "case"))
    return tmp_path


def _loader(folder: Path, foreground: float, labels: dict) -> nnUNetDataLoaderBetterIgnoreSampling:
    return nnUNetDataLoaderBetterIgnoreSampling(
        nnUNetDatasetBlosc2(str(folder)), 2, PATCH, PATCH, LabelManager(labels, None),
        oversample_foreground_percent=foreground)


SPARSE = {"background": 0, "cell": 1, "ignore": 2}


def test_foreground_patches_are_centred_on_the_class(session: Path) -> None:
    batch = _loader(session, 1.0, SPARSE).generate_train_batch()
    assert batch["data"].shape == (2, 1, *PATCH)
    assert (np.asarray(batch["target"])[:, 0, 8, 8, 8] == 1).all()


def test_regular_patches_are_shifted_around_annotated_voxels(session: Path) -> None:
    np.random.seed(0)
    loader = _loader(session, 0.0, SPARSE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # "No annotated pixels in image!"
        targets = [np.asarray(loader.generate_train_batch()["target"]) for _ in range(20)]
    # up to half a patch: an annotated voxel at the very edge may just fall outside
    annotated = [bool((target == 0).any() or (target == 1).any()) for batch in targets for target in batch]
    assert np.mean(annotated) > 0.7
    assert len({tuple(np.argwhere(target != 2)[0]) for batch in targets for target in batch if (target != 2).any()}) > 5


def test_dense_labels(session: Path) -> None:
    batch = _loader(session, 0.5, {"background": 0, "cell": 1, "other": 2}).generate_train_batch()
    assert batch["data"].shape == (2, 1, *PATCH)


def test_get_bbox_accepts_both_signatures(session: Path) -> None:
    loader = _loader(session, 1.0, SPARSE)
    expected = ([12, 12, 12], [28, 28, 28])
    assert loader.get_bbox(np.array(SHAPE), True, {1: np.array([[0, 20, 20, 20]])}) == expected  # before 2.9
    loader._data = SimpleNamespace(foreground_locations=SimpleNamespace(
        eligible_classes=lambda case: [1], sample=lambda case, key: np.array([20, 20, 20])))
    assert loader.get_bbox("case", np.array(SHAPE), True) == expected


def test_preprocessed_case_opens_in_napari(session: Path) -> None:
    layers = _read_preprocessed_case(session, "case").layers
    assert [(layer.kind, layer.data.shape) for layer in layers] == [("image", SHAPE), ("labels", SHAPE)]
