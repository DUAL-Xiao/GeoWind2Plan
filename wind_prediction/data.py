"""Urban areas: reads the data and feature files, assembles the model inputs and cuts cubic patches.

All arrays use the grid [Y, Z, X]. Y and X are horizontal, Z is the height, and the inflow blows along +X. Y runs
opposite to the y of data/<id>.nc. Wind arrays have the channels (u, w, v), the velocity components along X, Z and Y.
"""

import json
import math
from pathlib import Path

import netCDF4
import numpy as np
import torch
from torch.utils.data import Dataset

from wind_prediction.config import (HORIZONTAL_MODES, PATCH_SIZE, TARGET_CENTER, TARGET_MIRROR_SIGNS,
                                    TARGET_SCALE, VERTICAL_MODES)


FEATURE_SETTINGS = "settings.json"   # MDDF settings of a feature folder, written with the features


def read_feature_settings(feature_dir):
    """MDDF settings with which the features in feature_dir were computed."""
    path = Path(feature_dir) / FEATURE_SETTINGS
    if not path.exists():
        raise SystemExit(f"{path} not found: compute the features first")
    return json.loads(path.read_text())


def check_ids(data_dir, ids):
    """Stops with a message if data_dir has no <id>.nc for one of the ids."""
    missing = [area_id for area_id in ids if not (Path(data_dir) / f"{area_id}.nc").exists()]
    if missing:
        available = " ".join(sorted(path.stem for path in Path(data_dir).glob("*.nc"))) or "none"
        raise SystemExit(f"{', '.join(missing)}: no such area in {data_dir} (available: {available})")


def model_axes(variable):
    """Converts an array from the axes (z, y, x) of data/<id>.nc to the grid [Y, Z, X]."""
    return np.ascontiguousarray(variable[:, ::-1, :].transpose(1, 0, 2))


def read_area(data_dir, area_id):
    """Building mask and wind (u, w, v) of data/<id>.nc on the grid [Y, Z, X]. The wind is None if the file holds no
    wind. v changes sign because Y runs opposite to the file's y."""
    with netCDF4.Dataset(Path(data_dir) / f"{area_id}.nc") as dataset:
        dataset.set_auto_mask(False)
        dimensions = dataset["building"].dimensions
        if dimensions != ("z", "y", "x"):
            raise SystemExit(f"{area_id}.nc: building has the dimensions {dimensions}, expected ('z', 'y', 'x')")
        if min(dataset["building"].shape) < PATCH_SIZE:
            raise SystemExit(f"{area_id}.nc: the area has {dataset['building'].shape} cells along (z, y, x), "
                             f"at least {PATCH_SIZE} are needed along every axis")
        read = lambda name: model_axes(dataset[name][:])
        building = read("building").astype(bool)
        target = None
        if "u" in dataset.variables:
            target = np.stack((read("u"), read("w"), -read("v")), axis=-1).astype(np.float32)
    return building, target


def load_mddf(path, modes_used):
    """MDDF file [Y, Z, X, 1 + 2M] holding [DC, Re1..ReM, Im1..ImM] -> its DC, Re1..Re_k and Im1..Im_k with
    k = modes_used."""
    array = np.load(path, mmap_mode="r")
    modes = (array.shape[-1] - 1) // 2
    if modes < modes_used:
        raise ValueError(f"{path} has {modes} Fourier modes, the model uses {modes_used}")
    channels = [0] + list(range(1, modes_used + 1)) + list(range(modes + 1, modes + modes_used + 1))
    return np.ascontiguousarray(array[..., channels])


def coordinates(shape):
    """Grid coordinates [Y, Z, X, 3], channels (y, z, x), normalized with fixed constants. With cell indices j (Y),
    k (Z), i (X): y = (j - (ny - 1) / 2) / 200, z = (k - 70) / 70, x = (i - 250) / 250."""
    ny, nz, nx = shape
    y = np.linspace(-(ny - 1) / 400.0, (ny - 1) / 400.0, ny, dtype=np.float32)
    z = np.linspace(-1.0, (nz - 71.0) / 70.0, nz, dtype=np.float32)
    x = np.linspace(-1.0, (nx - 251.0) / 250.0, nx, dtype=np.float32)
    return np.stack(np.meshgrid(y, z, x, indexing="ij"), axis=-1)


class Area:
    """One urban area in memory: inputs and, if available, normalized targets."""

    def __init__(self, data_dir, feature_dir, area_id):
        self.area_id = area_id
        self.building, target = read_area(data_dir, area_id)
        self.shape = self.building.shape
        self.target = None
        if target is not None:
            self.target = (target - np.asarray(TARGET_CENTER, np.float32)) / np.asarray(TARGET_SCALE, np.float32)
        feature_dir = Path(feature_dir)
        if not (feature_dir / "sdf" / f"{area_id}.npy").exists():
            raise SystemExit(f"{area_id}: no features in {feature_dir}; compute them first")
        self.horizontal = load_mddf(feature_dir / "horizontal_mddf" / f"{area_id}.npy", HORIZONTAL_MODES)
        self.vertical = load_mddf(feature_dir / "vertical_mddf" / f"{area_id}.npy", VERTICAL_MODES)
        self.sdf = np.load(feature_dir / "sdf" / f"{area_id}.npy")
        self.coordinates = coordinates(self.shape)

    def inputs(self, corner, size, mirror=False):
        """Model inputs of the cube that starts at `corner`. With `mirror`, the cube is reflected along Y, and the
        imaginary parts of the horizontal MDDF and the Y coordinate change sign."""
        y, z, x = corner
        cells = np.s_[y:y + size, z:z + size, x:x + size]
        horizontal = self.horizontal[cells].astype(np.float32)
        location = self.coordinates[cells].copy()
        if mirror:
            horizontal[..., HORIZONTAL_MODES + 1:] *= -1.0
            location[..., 0] *= -1.0
        inputs = np.concatenate((
            horizontal, self.vertical[cells].astype(np.float32), self.sdf[cells][..., None],
            self.building[cells][..., None].astype(np.float32), location,
        ), axis=-1)
        if mirror:
            inputs = inputs[::-1]
        return torch.from_numpy(np.ascontiguousarray(inputs.transpose(3, 0, 1, 2)))

    def patch(self, corner, size, mirror=False):
        """Model inputs, normalized targets and building mask of a cube, used for training. With `mirror`, the cube is
        reflected along Y, and the v target also changes sign."""
        y, z, x = corner
        cells = np.s_[y:y + size, z:z + size, x:x + size]
        target, building = self.target[cells], self.building[cells]
        if mirror:
            target = target[::-1] * np.asarray(TARGET_MIRROR_SIGNS, np.float32)
            building = building[::-1]
        return (self.inputs(corner, size, mirror),
                torch.from_numpy(np.ascontiguousarray(target.transpose(3, 0, 1, 2))),
                torch.from_numpy(np.ascontiguousarray(building)))


def patch_starts(length, size, overlap):
    """Start indices along one axis of the fewest evenly spread patches that cover it with at least the given
    overlap."""
    if length <= size:
        return [0]
    count = math.ceil((length - size * overlap) / (size * (1 - overlap)))
    shift = np.round(np.arange(count) * (count * size - length) / (count - 1))
    return (np.arange(count) * size - shift).astype(np.int64).tolist()


def patch_corners(shape, size, overlap):
    ys, zs, xs = (patch_starts(length, size, overlap) for length in shape)
    return [(y, z, x) for y in ys for z in zs for x in xs]


class PatchDataset(Dataset):
    """All patches of the given areas. In training, each patch is used as it is and mirrored along Y, with a random
    shift each time it is read. In validation, each patch is used once, without shift or mirror."""

    def __init__(self, areas, size, overlap, train):
        self.areas, self.size, self.train = areas, size, train
        self.items = [(a, corner, mirror) for a, area in enumerate(areas)
                      for mirror in ((False, True) if train else (False,))
                      for corner in patch_corners(area.shape, size, overlap)]
        self.max_shift = int(size * (1 - overlap) / 2)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        a, corner, mirror = self.items[index]
        area = self.areas[a]
        if self.train:
            corner = tuple(
                max(0, min(length - self.size, start + np.random.randint(-self.max_shift, self.max_shift + 1)))
                for start, length in zip(corner, area.shape))
        return area.patch(corner, self.size, mirror)


def load_areas(data_dir, feature_dir, area_ids):
    return [Area(data_dir, feature_dir, area_id) for area_id in area_ids]
