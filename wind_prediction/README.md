# Wind prediction

This folder holds the code that predicts the time-averaged wind in an urban area from its buildings. The geometry around every grid cell is described by multi-directional distance features (MDDF) and a signed distance field (SDF). A neural network with Fourier layers and gated MLPs maps local patches of these features to the wind, and the patch predictions are blended into one field for the whole area.

All commands below are run from the repository root. The features are written to `data/features/`, and every trained model and its predictions to `runs/<run-name>/`.

## Installation

An NVIDIA GPU is needed.

```
pip install -r requirements_wind.txt
```

## Data

The model is trained on the CFD simulations in `data/`. Download them into the repository root with the `hf` command (`pip install huggingface_hub`):

```
hf download UMBE-LAB/CityFFD-UrbanMicroclimate --repo-type dataset --include "data/*" --local-dir .
```

Each file `data/<id>.nc` holds one urban area. It contains `building`, which is 1 inside buildings and 0 elsewhere, and the CFD wind `u`, `w` and `v` in m/s. The file has the axes (z, y, x), each cell is 4 m x 4 m horizontally and 1.5 m vertically, and the inflow blows along +x.

The code works on the grid [Y, Z, X]. Y and X are horizontal, Z is the height, and the inflow blows along +X. Y is the y axis of the files in reverse order, and X is their x axis. Wind arrays have the channels (u, w, v), the velocity components along X, Z and Y, so v is the file's v with the sign changed.

## Usage

### prepare_wind_features.py

Computes the model inputs of every urban area from its buildings.

Input: `building` of `data/<id>.nc`.

Output: `data/features/sdf/<id>.npy` (SDF), `data/features/horizontal_mddf/<id>.npy` (horizontal MDDF), `data/features/vertical_mddf/<id>.npy` (vertical MDDF) and `data/features/settings.json` (the MDDF settings).

```
python prepare_wind_features.py
```

To process only some areas, give their ids, the names of their `.nc` files without the extension, with `--ids`, for example `--ids hkg13 osa01`. The SDF is the signed distance to the nearest building surface. The MDDF describe, for every cell, the distance to the nearest building in many directions, both in the horizontal plane and in the vertical plane along the inflow. These distances are reduced to their mean and their lowest Fourier modes over the directions.

The numbers of directions and of stored Fourier modes are set with `--horizontal-directions`, `--vertical-directions`, `--horizontal-modes` and `--vertical-modes`, and `--direction-k` sets how densely the directions gather around the inflow direction. The model uses the number of modes given in `wind_prediction/config.py`, so the files may hold more modes than that. The settings are recorded in `settings.json`. To compute features with other settings, write them to another folder with `--feature-dir`, since one folder holds features of one setting only. The model stores the settings it was trained with, and `predict_wind.py` stops with an error if the features have different settings.

### train_wind_model.py

Trains the model on cubic patches of the training areas and keeps the epoch with the lowest error on the validation areas. The training, validation and test areas are listed in `wind_prediction/config.py`.

Input: the features, and the CFD wind of `data/<id>.nc`.

Output: `runs/<run-name>/best.pt` (model of the best epoch), `last.pt` (model of the last epoch) and `log.txt` (training and validation error of every epoch).

```
python train_wind_model.py --run-name my_run
```

The inputs of every cell are the MDDF, the SDF, the building mask and the grid coordinates. During training, the script prints its progress after every fifth of an epoch. It stops if `runs/<run-name>/` already holds a run, so use another run name or delete that folder. `python train_wind_model.py --help` shows the other options, such as the number of epochs.

### predict_wind.py

Predicts the wind of whole urban areas. Each area is covered by overlapping patches whose predictions are blended.

Input: the model `runs/<run-name>/best.pt` and the features. To compute the error, the CFD wind of `data/<id>.nc` is also needed.

Output: `runs/<run-name>/predictions/<id>.npy`, float32 with shape (Y, Z, X, 3), holding the predicted u, w and v in m/s on the grid [Y, Z, X]. If `data/<id>.nc` contains the CFD wind, the script also writes `runs/<run-name>/predictions/<id>.json` with the RMSE and MAE outside buildings, for every variable in m/s and for all variables together in normalized units.

```
python predict_wind.py --run-name my_run
```

Without `--ids`, the test areas listed in `wind_prediction/config.py` are predicted, and `python predict_wind.py --help` shows them. They include the five areas of blocks A to E.

To predict the wind of another urban area, write its buildings to `data/<id>.nc` as one variable `building`, which is 1 inside buildings and 0 elsewhere, with the dimensions (z, y, x), cells of 4 m x 4 m horizontally and 1.5 m vertically starting at the ground, and the inflow along +x. Then run `prepare_wind_features.py` and `predict_wind.py` with `--ids <id>`. The area needs at least 45 cells along every axis, which is the size of one patch.

## Planning with the predicted wind

Blocks A to E of the planning experiments are the areas hkg13, mtr01, mel02, syd02 and osa01. To plan with your own model instead of `wind_predicted.npy`, predict these areas with `predict_wind.py` and give the run name of the model to the planning script, which also needs `geowind2plan_data/`:

```
python run_planning_experiment.py --block A --wind-model my_run
```

The planning code reads the prediction of the block's area from `runs/my_run/predictions/` (`hkg13.npy` for block A), takes the layers of the 30-120 m flight band and puts the wind components in the order of its array axes, so the prediction lines up with the other fields of the block. The result file name ends with `_model_my_run`, so the results obtained with `wind_predicted.npy` are kept. Planning works for blocks A to E only, because every trajectory is evaluated in the CFD wind of the block.
