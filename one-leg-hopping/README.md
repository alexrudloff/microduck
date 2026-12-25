# One-leg hopping

Choose the foot that pushes off and lands — [left](left/) or [right](right/). Each policy learns independently. The five stages use the same observations and actions throughout.

| Stage | Training goal |
|---|---|
| Balance | Stay upright in single support for two continuous seconds. |
| Bounce | Rise 12 mm twice on the chosen leg with an intervening dip of at least 8 mm. |
| Liftoff | Leave the floor for at least 40 ms after single support. |
| Landing | Record at least 65 ms on the flight timer and settle upright on the same foot for about 40 ms. The other foot must be clear before takeoff through landing. |
| Chain | Link three successful hops without touching down on the other foot, missing a landing or losing balance. |

The first four stages advance when one eighth of the simulated ducks have met the current goal since the stage began. Each duck counts once per stage. At 64 environments that takes eight ducks. Chain continues training with bonuses for consecutive hops. Checkpoints preserve the current stage. Resuming starts a fresh count toward promotion.

The early rewards build on ideas from [Collision Flamingo II](https://huggingface.co/Teethyfish/microduck-collision-flamingo-ii/blob/main/config/env.yaml) and [MicroDuck Jump](https://github.com/chenp9527/microduck-jump/blob/HEAD/src/mjlab_microduck/tasks/hop_mdp.py).

## Watch both policies

After the first checkpoints appear, run these commands from the repository root. Keep the terminal open.

```sh
mkdir -p logs/watch-site
cp one-leg-hopping/index.html logs/watch-site/
uv run python one-leg-hopping/watch.py left &
uv run python one-leg-hopping/watch.py right &
python3 -m http.server 8085 --bind 127.0.0.1 --directory logs/watch-site
```

Open [the local viewer](http://127.0.0.1:8085/). Each viewer follows the newest progression run selected at startup and refreshes its weights every 25 iterations. Stage reflects that checkpoint. The preview simulates one duck per side. Toggle **Sample exploratory actions** off to see the learned behavior without sampling noise.

Last airtime is the last observed period with both feet off the floor, sampled at 50 Hz. Successful hops counts qualifying landings, and personal best is the longest streak. Counters restart when the checkpoint or exploration setting changes. A fall ends a streak. Preview scores are separate from the training batch and do not promote the stage.
