# Data

Download the `geowind2plan_data/` folder of CityFFD-UrbanMicroclimate (https://huggingface.co/datasets/UMBE-LAB/CityFFD-UrbanMicroclimate) into the repository root, so that the files are in this folder. For example, run this from the repository root with the `hf` command (`pip install huggingface_hub`):

```
hf download UMBE-LAB/CityFFD-UrbanMicroclimate --repo-type dataset --include "geowind2plan_data/*" --local-dir .
```

```
geowind2plan_data/
  profile_wind.npy
  block_A/ ... block_E/
```
