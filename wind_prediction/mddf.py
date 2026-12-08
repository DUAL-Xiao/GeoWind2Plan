"""Multi-directional distance features (MDDF) of a building occupancy array [Y, Z, X], computed on a CUDA GPU.

For every cell and for N directions a_i in a plane, d_i is the distance from the cell to the first building cell in
direction -a_i. It is 0 inside a building and equals the cap if no building is found. In the Y-X planes a_i is
measured from +X toward +Y. In the Z-X planes it is measured from +X toward +Z, and the ground counts as a building
layer below layer 0. Each distance is transformed to d' = asinh(min(d, cap) / scale) / 1.4 - 1. Over the directions,
d' is reduced to its mean (DC) and its Fourier modes Re_m and Im_m for m = 1 to M. These are rescaled with fixed
constants and stored in float16 as [DC, Re1..ReM, Im1..ImM]. Distances are in cells. The directions are
a_i = atan2(k sin t_i, cos t_i) with t_i = 2 pi i / N, so for k < 1 they are denser around +X and -X, and k = 1 gives
evenly spaced directions. Each plane is divided into parallel lines of cells along every direction, and one GPU
thread walks one line.
"""

import math

import numpy as np

# numba's CUDA target refers to numpy.row_stack, which recent numpy versions no longer provide.
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack

from numba import cuda, float32

MAX_MODES = 16             # largest number of Fourier modes per orientation
DISTANCE_CAP = 400.0       # largest distance, in cells
DISTANCE_SCALE = 40.0      # length scale of the asinh transform, in cells


def make_angles(count, direction_k):
    """Direction angles in radians."""
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False, dtype=np.float64)
    angles = np.mod(np.arctan2(direction_k * np.sin(angles), np.cos(angles)), 2.0 * np.pi)
    return angles.astype(np.float32)


def make_direction_table(angles, max_major):
    """Per-direction tables used by the GPU kernels."""
    count = len(angles)
    offsets = np.empty((count, max_major), dtype=np.int32)
    x_major = np.empty(count, dtype=np.int8)
    major_sign = np.empty(count, dtype=np.int8)
    minor_sign = np.empty(count, dtype=np.int8)
    distance_per_step = np.empty(count, dtype=np.float32)
    ground_distance_per_level = np.full(count, np.float32(np.inf), dtype=np.float32)
    major_index = np.arange(max_major, dtype=np.float64)

    for index, theta in enumerate(angles.astype(np.float64)):
        component_x, component_y = math.cos(theta), math.sin(theta)
        use_x = abs(component_x) >= abs(component_y)
        x_major[index] = int(use_x)
        major_component, minor_component = (component_x, component_y) if use_x else (component_y, component_x)
        slope = abs(minor_component / major_component)
        offsets[index] = np.rint(slope * major_index).astype(np.int32)
        major_sign[index] = 1 if major_component >= 0.0 else -1
        minor_sign[index] = 1 if minor_component >= 0.0 else -1
        distance_per_step[index] = math.sqrt(1.0 + slope**2)
        # Directions whose rays go down reach the ground.
        if component_y > 1.0e-7:
            ground_distance_per_level[index] = 1.0 / component_y

    phase = 2.0 * np.pi * np.arange(1, MAX_MODES + 1)[:, None] * np.arange(count, dtype=np.float64)[None, :] / count
    return {
        "offsets": offsets, "x_major": x_major, "major_sign": major_sign, "minor_sign": minor_sign,
        "distance_per_step": distance_per_step, "ground_distance_per_level": ground_distance_per_level,
        "cosine": np.cos(phase).astype(np.float32), "sine": np.sin(phase).astype(np.float32),
    }


@cuda.jit
def directional_distance_scan(occupancy, transformed_distance, offsets, x_major, major_sign, minor_sign,
                              distance_per_step, ground_distance_per_level, angle_count, max_lines, vertical,
                              distance_cap, distance_scale):
    """One GPU thread per direction, plane and line of cells: walks the line and writes the transformed distance to
    the nearest building of every cell on it."""
    thread = cuda.grid(1)
    if vertical:
        plane_count = occupancy.shape[0]
        plane_height = occupancy.shape[1]
    else:
        plane_count = occupancy.shape[1]
        plane_height = occupancy.shape[0]
    plane_width = occupancy.shape[2]

    threads_per_angle = plane_count * max_lines
    angle = thread // threads_per_angle
    if angle >= angle_count:
        return
    remainder = thread - angle * threads_per_angle
    plane = remainder // max_lines
    line = remainder - plane * max_lines

    use_x = x_major[angle] != 0
    if use_x:
        major_size = plane_width
        minor_size = plane_height
    else:
        major_size = plane_height
        minor_size = plane_width

    maximum_shift = offsets[angle, major_size - 1]
    if line >= minor_size + maximum_shift:
        return

    line_offset = line - maximum_shift
    last_obstacle = -1
    step_distance = distance_per_step[angle]
    ground_step = ground_distance_per_level[angle]
    for major in range(major_size):
        oriented_minor = line_offset + offsets[angle, major]
        if oriented_minor < 0 or oriented_minor >= minor_size:
            continue
        major_coordinate = major if major_sign[angle] > 0 else major_size - 1 - major
        minor_coordinate = oriented_minor if minor_sign[angle] > 0 else minor_size - 1 - oriented_minor
        if use_x:
            x = major_coordinate
            y = minor_coordinate
        else:
            y = major_coordinate
            x = minor_coordinate

        if vertical:
            occupied = occupancy[plane, y, x]
            voxel = (plane * occupancy.shape[1] + y) * occupancy.shape[2] + x
        else:
            occupied = occupancy[y, plane, x]
            voxel = (y * occupancy.shape[1] + plane) * occupancy.shape[2] + x

        if occupied:
            last_obstacle = major
            distance = 0.0
        else:
            distance = distance_cap
            if last_obstacle >= 0:
                obstacle_distance = (major - last_obstacle) * step_distance
                if obstacle_distance < distance:
                    distance = obstacle_distance
            if vertical:
                ground_distance = (y + 1.0) * ground_step
                if ground_distance < distance:
                    distance = ground_distance

        scaled = distance / distance_scale
        transformed = math.log(scaled + math.sqrt(scaled * scaled + 1.0)) / 1.4 - 1.0
        transformed_distance[voxel * angle_count + angle] = transformed


@cuda.jit
def angular_fourier_modes(transformed_distance, features, voxel_count, angle_count, modes, cosine, sine,
                          fixed_scaling):
    """One GPU thread per cell: mean and Fourier modes of the transformed distances over the directions, rescaled
    with fixed constants if fixed_scaling is nonzero. modes <= MAX_MODES."""
    voxel = cuda.grid(1)
    if voxel >= voxel_count:
        return

    real_modes = cuda.local.array(MAX_MODES, dtype=float32)
    imag_modes = cuda.local.array(MAX_MODES, dtype=float32)
    for mode in range(MAX_MODES):
        real_modes[mode] = 0.0
        imag_modes[mode] = 0.0

    mean = 0.0
    input_start = voxel * angle_count
    for angle in range(angle_count):
        value = transformed_distance[input_start + angle]
        mean += value
        for mode in range(modes):
            real_modes[mode] += value * cosine[mode, angle]
            imag_modes[mode] -= value * sine[mode, angle]

    inverse_count = 1.0 / angle_count
    channels = 1 + 2 * modes
    start = voxel * channels
    mean_value = mean * inverse_count
    if fixed_scaling:
        mean_value = (mean_value - 0.5) / 0.5
    features[start] = mean_value
    for mode in range(modes):
        real_value = real_modes[mode] * inverse_count
        imag_value = imag_modes[mode] * inverse_count
        if fixed_scaling:
            standard_deviation = 0.2445 * math.pow(mode + 1, -0.8256)
            real_value /= standard_deviation
            imag_value /= standard_deviation
        features[start + 1 + mode] = real_value
        features[start + 1 + modes + mode] = imag_value


@cuda.jit
def angular_fourier_modes_8(transformed_distance, features, voxel_count, angle_count, modes, cosine, sine,
                            fixed_scaling):
    """Same as angular_fourier_modes for modes <= 8, with 8-entry accumulators per thread."""
    voxel = cuda.grid(1)
    if voxel >= voxel_count:
        return

    real_modes = cuda.local.array(8, dtype=float32)
    imag_modes = cuda.local.array(8, dtype=float32)
    for mode in range(8):
        real_modes[mode] = 0.0
        imag_modes[mode] = 0.0

    mean = 0.0
    input_start = voxel * angle_count
    for angle in range(angle_count):
        value = transformed_distance[input_start + angle]
        mean += value
        for mode in range(8):
            if mode < modes:
                real_modes[mode] += value * cosine[mode, angle]
                imag_modes[mode] -= value * sine[mode, angle]

    inverse_count = 1.0 / angle_count
    channels = 1 + 2 * modes
    start = voxel * channels
    mean_value = mean * inverse_count
    if fixed_scaling:
        mean_value = (mean_value - 0.5) / 0.5
    features[start] = mean_value
    for mode in range(8):
        if mode < modes:
            real_value = real_modes[mode] * inverse_count
            imag_value = imag_modes[mode] * inverse_count
            if fixed_scaling:
                standard_deviation = 0.2445 * math.pow(mode + 1, -0.8256)
                real_value /= standard_deviation
                imag_value /= standard_deviation
            features[start + 1 + mode] = real_value
            features[start + 1 + modes + mode] = imag_value


@cuda.jit
def cast_float32_to_float16(source, destination):
    index = cuda.grid(1)
    if index < source.size:
        destination[index] = source[index]


def compute_chunk(occupancy_host, table, directions, modes, vertical, distance_cap, distance_scale, fixed_scaling):
    """MDDF of a chunk of planes, float16."""
    occupancy = cuda.to_device(np.ascontiguousarray(occupancy_host, dtype=np.bool_))
    voxel_count = int(occupancy_host.size)
    channels = 1 + 2 * modes
    transformed_distance = cuda.device_array(voxel_count * directions, dtype=np.float32)
    output_float32 = cuda.device_array(voxel_count * channels, dtype=np.float32)
    output_float16 = cuda.device_array(voxel_count * channels, dtype=np.float16)

    threads = 128
    plane_count = occupancy_host.shape[0] if vertical else occupancy_host.shape[1]
    max_lines = (occupancy_host.shape[1] if vertical else occupancy_host.shape[0]) + occupancy_host.shape[2]
    blocks = (directions * plane_count * max_lines + threads - 1) // threads
    directional_distance_scan[blocks, threads](
        occupancy, transformed_distance, table["offsets"], table["x_major"], table["major_sign"], table["minor_sign"],
        table["distance_per_step"], table["ground_distance_per_level"], directions, max_lines, int(vertical),
        np.float32(distance_cap), np.float32(distance_scale))
    blocks = (voxel_count + threads - 1) // threads
    fourier_kernel = angular_fourier_modes_8 if modes <= 8 else angular_fourier_modes
    fourier_kernel[blocks, threads](
        transformed_distance, output_float32, voxel_count, directions, modes, table["cosine"], table["sine"],
        int(fixed_scaling))
    blocks = (output_float32.size + threads - 1) // threads
    cast_float32_to_float16[blocks, threads](output_float32, output_float16)
    cuda.synchronize()
    return output_float16.copy_to_host().reshape(occupancy_host.shape + (channels,))


def mddf(building, vertical, modes, directions=360, direction_k=0.5, fixed_scaling=True, memory_fraction=0.9):
    """MDDF of the horizontal planes (vertical=False) or of the vertical planes along X (vertical=True) of a building
    occupancy array [Y, Z, X]. Returns float16 [Y, Z, X, 1 + 2 * modes]: mean, real and imaginary Fourier parts."""
    shape = building.shape
    max_major = max(shape[1] if vertical else shape[0], shape[2])
    table = make_direction_table(make_angles(directions, direction_k), max_major)
    table = {name: cuda.to_device(value) for name, value in table.items()}

    # Planes per chunk, sized from the free GPU memory.
    plane_axis = 0 if vertical else 1
    cells_per_plane = building.size // shape[plane_axis]
    bytes_per_cell = 4 * directions + 6 * (1 + 2 * modes) + 1
    free_bytes = cuda.current_context().get_memory_info().free
    chunk = max(1, min(shape[plane_axis], int(free_bytes * memory_fraction) // (cells_per_plane * bytes_per_cell)))

    output = np.empty(shape + (1 + 2 * modes,), dtype=np.float16)
    for start in range(0, shape[plane_axis], chunk):
        planes = np.s_[start:start + chunk] if vertical else np.s_[:, start:start + chunk]
        output[planes] = compute_chunk(building[planes], table, directions, modes, vertical,
                                       DISTANCE_CAP, DISTANCE_SCALE, fixed_scaling)
        cuda.current_context().deallocations.clear()
    return output
