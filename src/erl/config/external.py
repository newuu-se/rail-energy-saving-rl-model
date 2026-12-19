"""The two external checkouts this repo depends on, located through the environment.

This repo holds ONLY the RL layer. The simulator and the route data are separate
repositories, referenced here rather than vendored:

    simulator   https://github.com/newuu-se/NeTrainSim      (build it first)
    route data  https://github.com/newuu-se/train-routes    (private)

Nothing here is validated at import: plotting must keep working without a built
simulator. NeTrainSimEnv raises with build instructions when a file is missing.
"""

import platform

from erl.config.env_vars import env_str

BUILD = "linux" if platform.system() == "Linux" else "mac"

SIMULATOR_BIN = env_str("NETRAINSIM_BIN")
# Folder for the simulator's own files (one trainSummary_*.txt per trip). Unset →
# NeTrainSim's default, ~/Documents/NeTrainSim.
SIMULATOR_OUTPUT_DIR = env_str("NETRAINSIM_OUTPUT_DIR")

# The route: nodes and links (identical for both trips) and one trains file per trip.
# The return trip runs the same consist on the reversed path; it is downhill on
# real_data, so its constant-target frontier differs (measure it with
# `python main.py baselines --return-trip`).
NODES_FILE = env_str("NODE_FILE")
LINKS_FILE = env_str("LINK_FILE")
TRAINS_FILE = env_str("TRAIN_FILE")
TRAINS_FILE_RETURN = env_str("TRAIN_RETURN_FILE")

# Real-life speed of the train along the route (its speed column), for charts only.
REAL_SPEED_LINK_FILE = env_str("REAL_SPEED_LINK_FILE")

# NeTrainSim's own driver (compare-driver only) runs the FORWARD trip on these route
# files when set; its return trip, and any file left unset, use the RL route.
DRIVER_FILES = {
    "forward": {
        "nodes": env_str("DRIVER_NODE_FILE", NODES_FILE),
        "links": env_str("DRIVER_LINK_FILE", LINKS_FILE),
        "trains": env_str("DRIVER_TRAIN_FILE", TRAINS_FILE),
    },
    "return": {"nodes": NODES_FILE, "links": LINKS_FILE, "trains": TRAINS_FILE_RETURN},
}

# Optional: more folders (os.pathsep-separated) whose ERL-* copies join the comparison.
ERL_COPIES_DIRS = env_str("ERL_COPIES_DIRS")
