# GeoWind2Plan

Code and data for the UAV planning experiments of *GeoWind2Plan: Mission-Time 3D Urban Wind Prediction for Energy-Efficient UAV Planning*.

Demo: https://geowind2plan.com/

Each mission is planned with four planning winds: the CFD wind (Ground truth), the neural-operator prediction (Ours), a height-only wind profile (Profile wind) and zero wind (Wind-agnostic). The predicted wind fields for all experiments of the paper are provided in `geowind2plan_data/`.

## Installation

```
pip install -r requirements.txt
```

The wind prediction code also needs an NVIDIA GPU and `pip install -r requirements_wind.txt`.

## Code

```
run_planning_experiment.py   runs the planning experiment for one urban block
summarize_results.py         prints energy and flight statistics of result files
prepare_wind_features.py     computes the input features of the wind prediction model from the buildings
train_wind_model.py          trains the wind prediction model
predict_wind.py              predicts the wind of whole urban areas
geowind2plan/
  data_loading.py            loads the geometry and the four planning winds
  mission_sampling.py        samples start and goal positions
  mission_planner.py         plans one mission with each planning wind and selects the trajectory
  rrt_path_search.py         RRT search for collision-free initial paths
  trajectory_optimization.py optimizes position, velocity and timing with CasADi and IPOPT
  energy_model.py            UAV energy model used for selection and evaluation
wind_prediction/
  README.md                  how to train the model, predict the wind and plan with the prediction
  mddf.py                    multi-directional distance features of the buildings
  data.py                    reads the data, assembles the model inputs and cuts the patches
  model.py                   neural network with Fourier layers and gated MLPs
  config.py                  constants and the training, validation and test areas
```

## Data

Both data folders come from the CityFFD-UrbanMicroclimate dataset (https://huggingface.co/datasets/UMBE-LAB/CityFFD-UrbanMicroclimate). Download them into the repository root with the `hf` command (`pip install huggingface_hub`).

`geowind2plan_data/` contains the building geometry and the wind fields of blocks A to E used in the paper. It is all you need to run the planning experiments.

```
hf download UMBE-LAB/CityFFD-UrbanMicroclimate --repo-type dataset --include "geowind2plan_data/*" --local-dir .
```

`data/` contains the CFD simulations of 33 urban areas. You can use these simulations if you want to train the wind prediction model yourself.

```
hf download UMBE-LAB/CityFFD-UrbanMicroclimate --repo-type dataset --include "data/*" --local-dir .
```

After the download, `geowind2plan_data/` looks like this:

```
geowind2plan_data/
  profile_wind.npy      profile wind, one value per layer (m/s)
  block_A/ ... block_E/
    buildings.npy       building occupancy
    sdf.npy             signed distance to buildings (m), positive in free space
    wind_cfd.npy        CFD wind, 4 m/s inflow
    wind_predicted.npy  predicted wind, 4 m/s inflow
  block_A/
    wind_cfd_2ms.npy    CFD wind, 2 m/s inflow
    wind_cfd_8ms.npy    CFD wind, 8 m/s inflow
```

All fields were computed on the full domain and then cropped to the 30-120 m flight band. The signed distance therefore also accounts for buildings outside the band. The lowest stored layer is at 30 m.

Arrays have axes (axis 0, axis 1, axis 2), with axis 1 vertical. The grid spacing is 4 m along axes 0 and 2 and 1.5 m along axis 1. Wind arrays have shape `(n0, n1, n2, 3)`, and `wind[..., k]` is the velocity component along axis `k`. The background wind blows along +axis 2.

The predicted wind and the profile wind are given for the 4 m/s reference inflow. `run_planning_experiment.py` rescales them for other wind speeds. The profile wind is the along-wind component and is applied uniformly over each horizontal layer.

## Usage

### run_planning_experiment.py

Plans the missions of one urban block with the four planning winds and evaluates every selected trajectory in the CFD wind.

Input: the data in `geowind2plan_data/` and the settings `--block` (A to E), `--wind-speed` (m/s, default 4), `--altitude` (m, default 75), `--corridor-width` (fraction of the start-goal distance, default none) and `--missions` (default 256). With `--wind-model <run-name>`, the planning uses the wind that your own model predicted with `predict_wind.py` instead of `wind_predicted.npy` (see `wind_prediction/README.md`).

Output: `results/block_<block>_wind_<speed>ms_altitude_<altitude>m.npy`, with `_corridor_<width>` appended when a corridor is used and `_model_<run-name>` when `--wind-model` is given. For every mission it holds the start and goal and, for each of the four methods, the selected trajectory and its energy in the CFD wind.

```
python run_planning_experiment.py --block A --workers 16
```

Missions are solved in parallel. Set `--workers` to the number of processes your machine can run at once.

With `--mission k`, only mission k is planned and its energies are printed to the screen:

```
python run_planning_experiment.py --block A --mission 0
```

Trajectories must stay within the 30-120 m flight envelope, so in a narrow corridor a building taller than 120 m can block every route between start and goal. With `--corridor-width`, the script draws 512 start-goal pairs and discards those for which a feasible route can hardly be found, leaving 256 missions.

### summarize_results.py

Input: one or more result files of `run_planning_experiment.py`.

Output: printed tables for all missions and for tailwind, headwind and crosswind missions. For each method they give the unit-distance energy (Wh/km) in the CFD wind as mean and standard deviation, the extra energy relative to Ground truth in percent, and the mean flight altitude and mean ground speed.

```
python summarize_results.py results/block_A_wind_4ms_altitude_75m.npy
```

## Wind prediction

`wind_prediction/` contains the code that predicts the wind. Its README explains how to train the model on `data/`, predict the wind of an urban area and plan with your own prediction.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{qin2026geowind2planmissiontime3durban,
  title={GeoWind2Plan: Mission-Time 3D Urban Wind Prediction for Energy-Efficient UAV Planning},
  author={Shaoxiang Qin and Yucheng Zhao and Fuyuan Lyu and Di Zhou and Jiachen Yao and Xue Liu and Anima Anandkumar and Liangzhu Leon Wang and Xiongye Xiao},
  year={2026},
  eprint={2609.36056},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2609.36056},
}
```
