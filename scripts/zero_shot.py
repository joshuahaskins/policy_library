"""Zero-shot evaluation on the hard courses (library, oracle, generalist).

    python scripts/zero_shot.py suite --dry-run
    python scripts/zero_shot.py suite --jobs 24
    python scripts/zero_shot.py run --method library --algorithm td3 --seed 0 --course hard/H01_L01_01_wp

See goal_grid_env/training/zero_shot.py for the methods and outputs.
"""

import os

# Headless rendering for the videos; must be set before MuJoCo is imported.
os.environ.setdefault("MUJOCO_GL", "egl")

from goal_grid_env.training.zero_shot import main  # noqa: E402

if __name__ == "__main__":
    main()
