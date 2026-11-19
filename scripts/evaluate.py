"""Evaluate a trained run on fixed seeds, on its own course or another one.

    python scripts/evaluate.py runs/skills/sac/grid_plus/seed_0/<time>
    python scripts/evaluate.py <run_dir> --env grid_corner --episodes 100
"""

from goal_grid_env.training.evaluate import main

if __name__ == "__main__":
    main()
