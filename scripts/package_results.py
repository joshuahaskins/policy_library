"""Bundle every run's results into one shareable .tar.gz.

    python scripts/package_results.py --dry-run     # what would go in, and sizes
    python scripts/package_results.py               # results/skill_library_results_<date>.tar.gz

See goal_grid_env/training/package.py for the contents and options.
"""

from goal_grid_env.training.package import main

if __name__ == "__main__":
    main()
