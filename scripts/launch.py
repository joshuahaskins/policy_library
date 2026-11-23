"""Launch training runs from an experiment file.

    python scripts/launch.py run S03_corner_left --algorithm sac --seed 0
    python scripts/launch.py suite --algorithm sac --gpus 0,1 --runs-per-gpu 3
    python scripts/launch.py suite --algorithm all --gpus 0,1,2,3 --runs-per-gpu 2
    python scripts/launch.py status
    python scripts/launch.py wandb-setup

See goal_grid_env/training/launch.py for every option.
"""

import sys

from goal_grid_env.training.launch import main

if __name__ == "__main__":
    sys.exit(main())
