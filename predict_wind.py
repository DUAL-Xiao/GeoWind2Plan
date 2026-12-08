"""Inference: predicts the wind field of each area with the model runs/<run-name>/best.pt and writes
runs/<run-name>/predictions/<id>.npy (u, w, v on the grid [Y, Z, X], see wind_prediction/README.md). If
data/<id>.nc holds the CFD wind, also writes the error to runs/<run-name>/predictions/<id>.json.

    python predict_wind.py --run-name my_run                      # the test areas in wind_prediction/config.py
    python predict_wind.py --run-name my_run --ids hkg13 osa01    # selected areas
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from wind_prediction.config import INFER_OVERLAP, PATCH_SIZE, SPLIT, TARGET_CENTER, TARGET_CHANNELS, TARGET_SCALE
from wind_prediction.data import Area, check_ids, patch_corners, read_feature_settings
from wind_prediction.model import build_model

ROOT = Path(__file__).resolve().parent

class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Keeps the layout of the description and shows the default of every option that has one."""

    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def blend_window(size, minimum=1.0e-3):
    """Blending weights of a patch: a Hann window along each axis, kept slightly above 0."""
    w = minimum + (1.0 - minimum) * np.hanning(size).astype(np.float32)
    return w[:, None, None] * w[None, :, None] * w[None, None, :]


@torch.inference_mode()
def predict_area(model, area, size, overlap, batch_size, device):
    """Normalized prediction of a whole area: weighted average of the overlapping patches."""
    corners = patch_corners(area.shape, size, overlap)
    window = blend_window(size)
    numerator, denominator = None, np.zeros(area.shape, np.float32)
    model.eval()
    for first in range(0, len(corners), batch_size):
        batch = corners[first:first + batch_size]
        inputs = torch.stack([area.inputs(corner, size) for corner in batch]).to(device)
        prediction = model(inputs).float().cpu().numpy().transpose(0, 2, 3, 4, 1)
        if numerator is None:
            numerator = np.zeros(area.shape + (prediction.shape[-1],), np.float32)
        for field, (y, z, x) in zip(prediction, batch):
            cells = np.s_[y:y + size, z:z + size, x:x + size]
            numerator[cells] += field * window[..., None]
            denominator[cells] += window
    return numerator / denominator[..., None]


def field_metrics(prediction, target, building):
    """RMSE and MAE over the non-building cells: pooled over u, w, v in normalized units, and per variable in m/s.
    The differences are laid out as [channel, cell] so that every mean runs over contiguous memory, which numpy sums
    accurately also in float32."""
    air = ~building
    difference = np.ascontiguousarray((prediction[air] - target[air]).T)
    physical = difference * np.asarray(TARGET_SCALE, np.float32)[:, None]
    rmse = np.sqrt(np.mean(np.square(physical), axis=1))
    mae = np.mean(np.abs(physical), axis=1)
    return {
        "normalized_rmse": float(np.sqrt(np.mean(np.square(difference)))),
        "normalized_mae": float(np.mean(np.abs(difference))),
        "rmse_m_per_s": {name: float(value) for name, value in zip(TARGET_CHANNELS, rmse)},
        "mae_m_per_s": {name: float(value) for name, value in zip(TARGET_CHANNELS, mae)},
    }


def load_checkpoint(path, device):
    """Model of a checkpoint written by train_wind_model.py, in evaluation mode, and the feature settings it was
    trained with."""
    if not path.exists():
        raise SystemExit(f"{path} not found: train the model first with train_wind_model.py")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.eval(), checkpoint["feature_settings"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("--run-name", required=True,
                        help="model runs/<run-name>/best.pt written by train_wind_model.py")
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs", help="folder that holds the runs")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="folder with the <id>.nc files")
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "data" / "features", help="folder with the features")
    parser.add_argument("--ids", nargs="+", default=SPLIT["test"], help="areas to predict, named as the <id>.nc files")
    parser.add_argument("--output-dir", type=Path, default=None, help="folder for the predictions "
                        "(default: runs/<run-name>/predictions)")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--batch-size", type=int, default=16, help="patches per batch")
    parser.add_argument("--overlap", type=float, default=INFER_OVERLAP,
                        help="smallest overlap of neighbouring patches, as a fraction of the patch size")
    args = parser.parse_args()

    device = torch.device("cuda", args.device)
    check_ids(args.data_dir, args.ids)
    model, trained_settings = load_checkpoint(args.run_root / args.run_name / "best.pt", device)
    feature_settings = read_feature_settings(args.feature_dir)
    if feature_settings != trained_settings:
        raise SystemExit(f"the features in {args.feature_dir} were computed with {feature_settings}, but the model "
                         f"was trained with features computed with {trained_settings}")
    if args.output_dir is None:
        args.output_dir = args.run_root / args.run_name / "predictions"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for area_id in args.ids:
        started = perf_counter()
        area = Area(args.data_dir, args.feature_dir, area_id)
        prediction = predict_area(model, area, PATCH_SIZE, args.overlap, args.batch_size, device)
        physical = prediction * np.asarray(TARGET_SCALE, np.float32) + np.asarray(TARGET_CENTER, np.float32)
        physical[area.building] = 0.0
        np.save(args.output_dir / f"{area_id}.npy", physical)
        print(f"{area_id}: predicted in {perf_counter() - started:.0f} s", flush=True)
        if area.target is not None:
            metrics = field_metrics(prediction, area.target, area.building)
            (args.output_dir / f"{area_id}.json").write_text(
                json.dumps({"id": area_id, "overlap": args.overlap, **metrics}, indent=2) + "\n", encoding="utf-8")
            print(f"{area_id}: RMSE (m/s) {metrics['rmse_m_per_s']}", flush=True)
    print(f"predictions saved in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
