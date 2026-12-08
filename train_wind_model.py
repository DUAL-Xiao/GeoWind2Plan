"""Training: trains the model on cubic patches of the training areas and keeps the epoch with the lowest error on the
validation areas (wind_prediction/config.py). Writes runs/<run-name>/log.txt, best.pt and last.pt.

    python train_wind_model.py --run-name my_run
"""

import argparse
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from wind_prediction.config import MODEL_CONFIG, PATCH_SIZE, SPLIT, TRAIN_OVERLAP
from wind_prediction.data import PatchDataset, check_ids, load_areas, read_feature_settings
from wind_prediction.model import build_model

ROOT = Path(__file__).resolve().parent

class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """Keeps the layout of the description and shows the default of every option that has one."""

    def _get_help_string(self, action):
        return action.help if action.default is None else super()._get_help_string(action)


def masked_rmse(prediction, target, building):
    """Training loss: RMSE of each patch with zero error in building cells, averaged over the batch. The square root is
    taken of at least 1e-20, so a patch inside buildings does not give NaN gradients."""
    air = (~building).unsqueeze(1).float()
    mse = torch.mean(air * torch.square(prediction - target), dim=(1, 2, 3, 4))
    return torch.mean(torch.sqrt(torch.clamp(mse, min=1.0e-20)))


@torch.no_grad()
def evaluate(model, loader, device, fraction=1):
    """MSE and MAE with zero error in building cells, averaged over the batches. With fraction > 1, only the first part
    of the batches is used."""
    model.eval()
    limit = len(loader) // fraction
    total_mse = total_mae = 0.0
    for count, (inputs, target, building) in enumerate(loader, start=1):
        air = (~building.to(device)).unsqueeze(1)
        prediction = model(inputs.to(device)) * air
        target = target.to(device) * air
        total_mse += torch.mean(torch.square(prediction - target)).item()
        total_mae += torch.mean(torch.abs(prediction - target)).item()
        if count > limit:
            break
    return total_mse / count, total_mae / count


def save(path, model, optimizer, scheduler, epoch, best_loss, feature_settings):
    torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "epoch": epoch, "best_loss": best_loss,
                "model_config": MODEL_CONFIG, "feature_settings": feature_settings}, path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="folder with the <id>.nc files")
    parser.add_argument("--feature-dir", type=Path, default=ROOT / "data" / "features", help="folder with the features")
    parser.add_argument("--run-name", required=True, help="name of the run, used as its folder name")
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs", help="folder that holds the runs")
    parser.add_argument("--epochs", type=int, default=50, help="number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="patches per batch")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1.0e-4, help="weight decay of AdamW")
    parser.add_argument("--step-size", type=int, default=5, help="epochs between learning-rate decays")
    parser.add_argument("--gamma", type=float, default=0.7071, help="learning-rate factor at each decay")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda", args.device)

    feature_settings = read_feature_settings(args.feature_dir)
    run_dir = args.run_root / args.run_name
    if (run_dir / "log.txt").exists():
        raise SystemExit(f"{run_dir} already holds a run: use another --run-name, or delete the folder")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = (run_dir / "log.txt").open("a", encoding="utf-8")

    def write(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    model = build_model(MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    check_ids(args.data_dir, SPLIT["train"] + SPLIT["val"])
    print(f"loading {len(SPLIT['train'])} training and {len(SPLIT['val'])} validation areas", flush=True)
    started = perf_counter()
    train_areas = load_areas(args.data_dir, args.feature_dir, SPLIT["train"])
    val_areas = load_areas(args.data_dir, args.feature_dir, SPLIT["val"])
    train_loader = DataLoader(PatchDataset(train_areas, PATCH_SIZE, TRAIN_OVERLAP, train=True),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(PatchDataset(val_areas, PATCH_SIZE, TRAIN_OVERLAP, train=False),
                            batch_size=args.batch_size, shuffle=False)
    write(f"# {args}")
    write(f"# areas loaded in {perf_counter() - started:.0f} s, "
          f"{len(train_loader)} training batches, {len(val_loader)} validation batches")
    write("epoch train_seconds eval_seconds train_mse val_mse train_mae val_mae learning_rate best_val_mse")

    best_loss = float("inf")
    progress_batches = {round(len(train_loader) * k / 5) for k in range(1, 6)}   # every fifth of an epoch
    for epoch in range(args.epochs):
        model.train()
        started = perf_counter()
        for batch, (inputs, target, building) in enumerate(train_loader, start=1):
            inputs, target, building = inputs.to(device), target.to(device), building.to(device)
            optimizer.zero_grad()
            loss = masked_rmse(model(inputs), target, building)
            loss.backward()
            optimizer.step()
            if batch in progress_batches:
                print(f"epoch {epoch}: {batch}/{len(train_loader)} batches", flush=True)
        scheduler.step()
        trained = perf_counter()
        train_mse, train_mae = evaluate(model, train_loader, device, fraction=10)
        val_mse, val_mae = evaluate(model, val_loader, device)
        evaluated = perf_counter()
        if val_mse < best_loss:
            best_loss = val_mse
            save(run_dir / "best.pt", model, optimizer, scheduler, epoch, best_loss, feature_settings)
        save(run_dir / "last.pt", model, optimizer, scheduler, epoch, best_loss, feature_settings)
        write(f"{epoch} {trained - started:.2f} {evaluated - trained:.2f} {train_mse:.6f} {val_mse:.6f} "
              f"{train_mae:.6f} {val_mae:.6f} {optimizer.param_groups[0]['lr']:.8g} {best_loss:.6f}")
    print(f"model saved in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
