# Right foot hopping

This policy aims to push off the **right foot**, lift both feet, and land on the **right foot** repeatedly. The left foot stays clear throughout each hop. Select the [other policy](../left/) to switch legs.

**Status** — Experimental simulation training. No validated robot weights are included.

Run from the repository root with Python 3.12 and uv on Apple silicon.

```sh
OMP_NUM_THREADS=2 uv run --locked train Mjlab-HopRight-Flat-MicroDuck --gpu-ids None --env.scene.num-envs 64 --agent.max-iterations 5000 --agent.run-name progression
```

For a quick check use 5 iterations. On CUDA omit `--gpu-ids None` and increase the environment count as memory allows. Checkpoints and TensorBoard events go to `logs/rsl_rl/hop_right/`. Look for sustained `Episode_Reward/hop_landing` and long episodes. Inspect repeated hops in simulation before considering hardware.

Export a local checkpoint with the observation normalizer included. Replace RUN and N with your run directory and iteration.

```sh
uv run scripts/export.py Mjlab-HopRight-Flat-MicroDuck --device cpu --num-envs 1 --checkpoint-file logs/rsl_rl/hop_right/RUN/model_N.pt --onnx-file one-leg-hopping/right/policy.onnx
```
