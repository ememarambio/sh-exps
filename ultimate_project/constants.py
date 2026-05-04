# src/ultimate_project/constants.py

INPUT_MEAN, INPUT_STD = 30.3933, 57.2404

def define_stats(args):
    global INPUT_MEAN, INPUT_STD
    # Read INPUT_MEAN and INPUT_STD from file
    with open(args.path_to_wds_stats, 'r') as f:
        line = f.readline().strip()
        # Expected format: "Mean: 30.3933, Std: 57.2404"
        parts = line.split(', ')
        INPUT_MEAN = float(parts[0].split(': ')[1])
        INPUT_STD = float(parts[1].split(': ')[1])

WAVELENGTH_UM     = 0.658
LOG_SCALARS_EVERY = 500
LOG_FIG_EVERY     = 2_000
LOG_HIST_EVERY    = 10_000