# One-leg hopping

Choose [left](left/) or [right](right/) by the foot that pushes off and lands. Each policy trains separately on flat ground. Switching policies midair has not been evaluated.

The balance reward encourages single support and upward motion. The landing reward requires prior support, at least 65 ms on the flight timer, and about 40 ms of upright contact after landing. The opposite foot must have been clear since before takeoff. Longer flights stop earning extra credit at 120 ms. Standing on one foot alone earns no landing reward.

Run `uv run tensorboard --logdir logs/rsl_rl` from the repository root to compare runs. Check for repeated same-foot landings in simulation. Reward alone cannot establish a usable gait.
