"""Train one SAC, TD3 or DDPG policy on one course.

    python scripts/train.py --env grid_plus --algorithm sac --seed 0
    python scripts/train.py --env grid_plus --algorithm td3 --seed 0 --total-timesteps 20000 --phase dev

See goal_grid_env/training/train.py for the options and runs.py for the
folder each run writes.
"""

from goal_grid_env.training.train import main

if __name__ == "__main__":
    main()
