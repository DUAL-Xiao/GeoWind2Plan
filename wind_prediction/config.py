"""Constants: grid, target normalization, model inputs, patch and model sizes, and the training, validation and test
areas."""

CELL_SIZE_M = (4.0, 1.5, 4.0)     # cell size in metres along [Y, Z, X]

TARGET_CHANNELS = ("u", "w", "v")  # wind components along X, Z and Y
TARGET_CENTER = (4.0, 0.15, 0.0)  # normalized target = (value - center) / scale
TARGET_SCALE = (2.2, 0.4, 0.5)
TARGET_MIRROR_SIGNS = (1.0, 1.0, -1.0)  # sign of each target when a patch is mirrored along Y (v points along Y)

# Fourier modes of the horizontal and vertical MDDF used as model inputs (and stored by default).
HORIZONTAL_MODES = 4
VERTICAL_MODES = 3
# Model inputs: horizontal MDDF, vertical MDDF, SDF, building mask and grid coordinates.
INPUT_CHANNELS = (1 + 2 * HORIZONTAL_MODES) + (1 + 2 * VERTICAL_MODES) + 1 + 1 + 3

# SDF normalization: (sdf - SDF_CENTER) / SDF_SCALE.
SDF_CENTER = 100.0
SDF_SCALE = 65.0

PATCH_SIZE = 45            # cubic patches, in cells
TRAIN_OVERLAP = 0.2        # patch overlap for training and validation
INFER_OVERLAP = 0.4        # patch overlap for full-area prediction

MODEL_CONFIG = {"modes": 12, "width": 60, "layers": 4,
                "input_size": INPUT_CHANNELS, "output_size": len(TARGET_CHANNELS)}

SPLIT = {
    "train": ["hkg01", "tor01", "tor02", "lon01", "mel01", "sfo01", "hkg03", "hkg04", "hkg06", "hkg07", "hkg09",
              "hkg10", "hkg11", "hkg12", "mel03", "mel04", "syd01", "syd03", "syd05", "nbo01", "nbo02", "bcn01",
              "tyo01"],
    "val": ["hkg02", "lon02", "syd04"],
    "test": ["mel02", "hkg05", "hkg08", "hkg13", "syd02", "mtr01", "osa01"],
}
