"""Data processing: computes the model inputs of every urban area from `building` of data/<id>.nc and writes them
to data/features/sdf/, data/features/horizontal_mddf/ and data/features/vertical_mddf/, with the MDDF settings in
data/features/settings.json.

    python prepare_wind_features.py                     # every area in data/
    python prepare_wind_features.py --ids hkg13 osa01   # selected areas
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import cuda
from scipy import ndimage

from wind_prediction.config import CELL_SIZE_M, HORIZONTAL_MODES, SDF_CENTER, SDF_SCALE, VERTICAL_MODES
from wind_prediction.data import FEATURE_SETTINGS, check_ids, read_area
from wind_prediction.mddf import mddf

ROOT = Path(__file__).resolve().parent

class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Keeps the layout of the description and shows the default of every option that has one."""

    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def signed_distance(building):
    """Signed distance to the nearest building surface, with the sign changed inside buildings, normalized."""
    structure = ndimage.generate_binary_structure(3, 1)
    surface = building != ndimage.binary_erosion(building, structure=structure, border_value=1)
    distance = ndimage.distance_transform_edt(~surface, sampling=CELL_SIZE_M)
    distance[building] = -distance[building]
    return ((distance - SDF_CENTER) / SDF_SCALE).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="folder with the <id>.nc files")
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "data" / "features", help="folder for the features")
    parser.add_argument("--ids", nargs="+", help="areas to process, named as the <id>.nc files (default: all)")
    parser.add_argument("--direction-k", type=float, default=0.5,
                        help="factor k of the MDDF directions a_i = atan2(k sin t_i, cos t_i); k < 1 puts more "
                             "directions around +X and -X, k = 1 spaces them evenly")
    parser.add_argument("--horizontal-directions", type=int, default=360, help="directions of the horizontal MDDF")
    parser.add_argument("--vertical-directions", type=int, default=360, help="directions of the vertical MDDF")
    parser.add_argument("--horizontal-modes", type=int, default=HORIZONTAL_MODES,
                        help="Fourier modes stored for the horizontal MDDF (at most 16)")
    parser.add_argument("--vertical-modes", type=int, default=VERTICAL_MODES,
                        help="Fourier modes stored for the vertical MDDF (at most 16)")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    args = parser.parse_args()

    settings = {"horizontal_directions": args.horizontal_directions, "vertical_directions": args.vertical_directions,
                "horizontal_modes": args.horizontal_modes, "vertical_modes": args.vertical_modes,
                "direction_k": args.direction_k}
    settings_path = args.feature_dir / FEATURE_SETTINGS
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise SystemExit(f"{args.feature_dir} holds features computed with other settings "
                         f"({settings_path.read_text().strip()}); use another --feature-dir")

    cuda.select_device(args.device)
    ids = args.ids or sorted(path.stem for path in args.data_dir.glob("*.nc"))
    check_ids(args.data_dir, ids)
    for folder in ("sdf", "horizontal_mddf", "vertical_mddf"):
        (args.feature_dir / folder).mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    for count, area_id in enumerate(ids, start=1):
        building, _ = read_area(args.data_dir, area_id)
        np.save(args.feature_dir / "sdf" / f"{area_id}.npy", signed_distance(building))
        np.save(args.feature_dir / "horizontal_mddf" / f"{area_id}.npy",
                mddf(building, vertical=False, modes=args.horizontal_modes, directions=args.horizontal_directions,
                     direction_k=args.direction_k))
        np.save(args.feature_dir / "vertical_mddf" / f"{area_id}.npy",
                mddf(building, vertical=True, modes=args.vertical_modes, directions=args.vertical_directions,
                     direction_k=args.direction_k))
        print(f"{area_id} ({count}/{len(ids)})", flush=True)


if __name__ == "__main__":
    main()
