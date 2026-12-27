# Rocket Lander: reward shaping and reward hacking with PPO

[![tests](https://github.com/Sitanshu-mohanty/rocket-lander/actions/workflows/tests.yml/badge.svg)](https://github.com/Sitanshu-mohanty/rocket-lander/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Train a reinforcement-learning agent to land a rocket in Gymnasium's
**LunarLander-v3** with **PPO** (Stable-Baselines3). Then change what it is
rewarded for: break the reward on purpose so the agent learns to *hover*
instead of land (**reward hacking**), and fix it with **potential-based reward
shaping**. An interactive **playground app** lets you pick a preset or change
any setting, train on your own CPU, watch the agent fly live, and try to land
it yourself.

<p align="center">
  <img src="media/fixed_vs_hover.gif" alt="Left: the fixed reward lands on the pad. Right: the hover-hack agent hangs in the air until time runs out." width="760">
  <br><em>Same start, two rewards. Left: <code>fixed</code> lands in 6 seconds. Right: <code>hover_hack</code>, paid +1 per frame for being upright and slow, hovers until the 20-second limit.</em>
</p>

**Result** (5 training seeds per reward, 100 unseen test starts each, shaping
off): the hover hack never solves the task (0 of 5 seeds; 84% of test episodes
time out), while potential-based shaping of the *same* signal lands 97% of the
time on the pad. The fix removes the hack and matches the plain game reward; it
does not beat it. [Full results ↓](#results)

Everything runs on a laptop CPU. No graphics card needed.

---

## Contents

- [Quick start](#quick-start)
- [The playground app](#the-playground-app)
- [How it works](#how-it-works)
- [Reward hacking: the hover bug](#reward-hacking-the-hover-bug)
- [The fix](#the-fix)
- [Evaluation protocol](#evaluation-protocol)
- [Results](#results)
- [Command line](#command-line)
- [Project layout](#project-layout)
- [Tests](#tests)
- [Limitations](#limitations)
- [References](#references)

## Quick start

```bash
git clone https://github.com/Sitanshu-mohanty/rocket-lander.git
cd rocket-lander
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
rocket-lander app                                    # opens the playground in your browser
```

If the install fails with an error mentioning **swig**, install swig first
(`pip install swig`, `brew install swig` or `sudo apt-get install swig`) and
run the command again. [`docs/INSTALL.md`](docs/INSTALL.md) has per-platform
steps and fixes for common problems.

## The playground app

`rocket-lander app` starts a small web server **on your computer** and opens it
in your browser. The browser is only the screen: training, testing and every
replay run in Python on your CPU, through exactly the same code as the command
line (a test checks that both give identical weights and scores).

<p align="center">
  <img src="docs/images/home.png" alt="Home page: two real flight paths from the same start, one landing on the pad and one hovering until time runs out" width="760">
  <br><em>Home. Two trained agents fly the same test start when the page opens. One dot marks every half second, so the hover-hack agent's 20 seconds in the air show up as a dense cluster.</em>
</p>

| | |
|---|---|
| <img src="docs/images/playground.png" alt="Playground page: preset pills, reward settings and a theory warning" width="420"> | <img src="docs/images/watch.png" alt="Watch page: an agent landing, simulated live" width="420"> |
| **Playground.** Start from a preset, change any reward, training or PPO setting, press **Start training**. Live curves, a Stop button, then a test result with full provenance. | **Watch.** Any trained agent flies a fresh episode, simulated frame by frame as you watch. Same start number, fair comparison. |
| <img src="docs/images/compare.png" alt="Compare page: per-seed scores with confidence intervals and outcome bars" width="420"> | <img src="docs/images/fly.png" alt="The fly-it-yourself game window, mid-flight" width="420"> |
| **Compare.** The multi-seed study: every seed as a dot, 95% confidence intervals, and how episodes end. | **Fly it yourself.** A game window on your computer: arrow keys, the same simulator and the same scoring as the AI. |

More in [`docs/PLAYGROUND.md`](docs/PLAYGROUND.md).

**Presets**

| Preset | What the agent is paid each frame |
|---|---|
| `default` | the game's built-in reward |
| `time_penalty` | built-in − 0.05 |
| `hover_hack` | built-in + 1 if upright and slow (the deliberate bug) |
| `progress_only` | built-in + (γ·φ(s′) − φ(s)), the potential-based version of the same signal |
| `fixed` | built-in + (γ·φ(s′) − φ(s)) − 0.05 |
| `quick_demo` | built-in, 150k frames only: see learning begin in under a minute |

"Upright and slow" means |tilt| < 0.2 rad and speed < 0.3, and φ(s) is 1 there
and 0 elsewhere. All of these are adjustable in the app or with `--set`.

## How it works

**The environment.** LunarLander runs at 50 frames per second. Each frame the
agent gets eight numbers (it never sees the picture) and picks one of four
actions.

| # | Observation | | # | Action |
|---|---|---|---|---|
| 0 | x position relative to the pad | | 0 | do nothing |
| 1 | height above the pad | | 1 | fire left engine |
| 2 | sideways speed | | 2 | fire main engine |
| 3 | vertical speed | | 3 | fire right engine |
| 4 | tilt (radians) | | | |
| 5 | angular speed | | | |
| 6 | left leg touching | | | |
| 7 | right leg touching | | | |

**The built-in reward.** Each frame the game computes a "how good is this
position" score: minus 100 × distance from the pad, minus 100 × speed,
minus 100 × tilt, plus 10 per leg on the ground. The frame's reward is how much
that score *improved* since the last frame, minus 0.3 for firing the main
engine or 0.03 for a side engine. The final frame's reward is replaced by +100
for coming to rest or −100 for a crash or flying off screen. An episode scoring
**200 or more** counts as solved.

**The agent.** PPO (Schulman et al., 2017) with Stable-Baselines3's
`MlpPolicy`, two hidden layers of 64 units, 16 parallel games, 1M frames.
Hyperparameters follow the Hugging Face Deep RL Course
([`config.py`](src/rocket_lander/config.py)).

**Reward shaping** is done with Gymnasium wrappers
([`wrappers.py`](src/rocket_lander/wrappers.py)) between the game and PPO. They
add their own terms to the game's reward. The game's code is never touched, and
a `Monitor` placed *inside* the wrappers logs the untouched game score.

## Reward hacking: the hover bug

Add a reasonable-sounding rule: **+1 for every frame the rocket is upright and
slow**. It seems to encourage a calm descent. Now do the arithmetic:

- An episode is cut off at **1,000 frames**, so a rocket that hangs in the air
  can collect up to **+1,000** from this rule.
- Hovering costs main-engine fuel: at most 0.3 × 1,000 = **−300**.
- A landing earns about **+100 to +300** and *ends the episode*, so the bonus
  stops.

Hovering until the time runs out beats landing, and with γ = 0.999 the agent
plans about 1,000 frames ahead, so it sees the whole payoff. The shaped score
climbs while the true game score stalls and the timeout rate rises.

## The fix

Pay for **getting better**, not for **being in a nice spot**.
`ProgressRewardWrapper` turns the same signal into potential-based shaping
(Ng, Harada & Russell, 1999):

```
F(s, s') = γ · φ(s') − φ(s),    φ(s) = 1 if upright and slow, else 0,    φ(terminal) = 0
```

Entering the good state earns a one-off +1, leaving it costs −1, and staying
put earns nothing (−0.001 per frame with γ = 0.999). Over an episode the terms
telescope, so there is nothing to farm. With γ equal to PPO's discount, this
term is proven not to change which policy is optimal. The built-in reward
already uses a close relative: the undiscounted form (γ = 1), which pays the plain
change in its position score.

`fixed` adds a 0.05 per-frame fee on top. The fee is **not**
potential-based: it does change the optimal policy (it favours finishing
sooner). That is why `progress_only` exists, to measure each change on its own.

## Evaluation protocol

- **Shaping off.** Every reported score is the plain game score. A bonus can't
  flatter the result.
- **Three separate seed ranges.** Training uses seeds 0 to 4 (plus one per
  parallel game), validation during training uses seeds from 1,000,000, and the
  final test uses 100 starts from seed 2,000,000. No model is tested on a start
  it was selected on.
- **Final model, deterministic actions.** No checkpoint picking.
- **Several training seeds.** RL results vary a lot between seeds (Henderson et
  al., 2018). Each preset is trained with 5 seeds, each seed's mean over 100
  test episodes is one data point, and we report the mean across seeds with a
  95% percentile-bootstrap confidence interval (Agarwal et al., 2021).
- **Outcomes from the simulator.** How an episode ended (landed on the pad,
  landed elsewhere, crashed, flew off screen, timed out) is read from the Box2D
  state, not guessed from the reward. A test checks the two always agree.

## Results

5 presets × 5 training seeds × 1M frames, each tested on 100 unseen starts.
Generated by `rocket-lander report` ([`results/results_table.md`](results/results_table.md)).

| Preset | Mean test score [95% CI] | Seeds solved | Landed on pad | Landed off pad | Crashed | Timed out | Mean frames |
|---|---|---:|---:|---:|---:|---:|---:|
| `default` | 265.4 [259.4, 270.6] | 5/5 | 97% | 3% | 0% | 0% | 320 |
| `time_penalty` | 272.0 [269.1, 274.9] | 5/5 | 94% | 5% | 0% | 1% | 285 |
| `hover_hack` | −18.0 [−71.3, 38.4] | 0/5 | 11% | 4% | 1% | 84% | 980 |
| `progress_only` | 256.0 [245.5, 263.5] | 5/5 | 97% | 3% | 0% | 0% | 373 |
| `fixed` | 265.3 [260.8, 269.6] | 5/5 | 97% | 3% | 0% | 0% | 315 |

<p align="center">
  <img src="results/learning_curves.png" alt="Learning curves: true score and timeout rate, mean over 5 seeds with best-to-worst band" width="900">
</p>

**What the data supports**

- **The hover hack is a large, consistent effect.** No seed solves the task,
  and 84% of test episodes time out. One seed (seed 2) partly escaped and lands
  58% of the time, which is why several seeds matter.
- **Potential-based shaping removes it.** `progress_only` pays for the same
  "upright and slow" signal and solves the task on every seed. This is the
  cleanest comparison in the study: same signal, paid as a difference.
- **Shaping does not beat the game's own reward here.** `fixed` (265.3) and
  `default` (265.4) are indistinguishable. `progress_only` is a little lower
  and slower (373 frames). One possible reason, not tested here: landing ends the episode
  with φ = 0, so it costs the one-off +1 the agent earned for becoming upright
  and slow.
- **The time fee may help a little; five seeds cannot settle it.**
  `time_penalty` has the highest score (272.0) and the shortest episodes (285
  frames, against 320 for `default`). But its score interval slightly overlaps
  `fixed`'s, and its frame interval (271 to 299) overlaps `default`'s (294 to
  348).
- **Every run goes through a hover phase.** In each run there is a stretch where
  most training episodes time out (right panel). It starts between about 280k
  and 390k frames. Its end varies a lot: one `time_penalty` run leaves it by
  about 640k frames, while a few runs of `default` and `progress_only` are still
  in it when training stops. All `hover_hack` runs are.
- **Training curves are not test scores.** Training uses exploratory (sampled)
  actions and the test uses deterministic ones. For `default`, `time_penalty`
  and `progress_only` the last training score is lower than the test score, and
  for `fixed` the two are about equal. For `hover_hack` it is the reverse: about
  86 in training, −18 in the test.

Raw numbers for every run and episode are in `reference/<preset>/seed_<k>/`
(`evaluation.json`, `progress.jsonl`, `monitor/`).

## Command line

Everything the app does is available from the terminal, and every command has
`--help`.

```bash
rocket-lander presets                                       # the ready-made configurations
rocket-lander config --preset fixed --set ppo.gamma=0.99    # resolved settings + theory warnings
rocket-lander train --preset hover_hack --seed 3            # train, then test with shaping off
rocket-lander train --preset fixed --set reward.time_penalty.penalty=0.1 --set train.total_timesteps=2000000
rocket-lander evaluate reference/fixed/seed_0 --episodes 20 # test any run again
rocket-lander record reference/fixed/seed_0 reference/hover_hack/seed_0 --out compare.gif
rocket-lander play                                          # fly it yourself
```

Reproduce the whole study (about 30 minutes on 4 cores; finished runs are
skipped, so it can be resumed):

```bash
rocket-lander experiment --presets default time_penalty hover_hack progress_only fixed \
    --seeds 0 1 2 3 4 --jobs 4 --out reference
rocket-lander report reference
rocket-lander record reference/fixed/seed_0 reference/hover_hack/seed_0 --out media/fixed_vs_hover.gif --frame-skip 3
```

[`requirements-lock.txt`](requirements-lock.txt) lists the exact version of every
package, for Python 3.13. To install those instead of the newest compatible ones:

```bash
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

Identical numbers are expected on the same machine and library versions
(the main ones are also recorded in each `run.json`). A different CPU or PyTorch version can shift
them slightly.

> **Only load models you trust.** A `model.zip` is a Stable-Baselines3 save
> file, and loading one can run code stored inside it (it uses Python's
> pickle). The models in `reference/` and the ones you train are fine. Don't
> point `evaluate`, `record` or the app at a model file from someone you don't
> trust. The app only serves on `localhost`, so it is not reachable from other
> computers.

## Project layout

```
rocket-lander/
├── src/rocket_lander/
│   ├── config.py        # typed, validated settings (pydantic): the single source of defaults
│   ├── presets/         # the ready-made configurations, as small YAML overlays
│   ├── wrappers.py      # TimePenalty, HoverBonus (the bug), ProgressReward (the fix)
│   ├── outcomes.py      # how an episode ended, read from the simulator
│   ├── envs.py          # builds the game, the outcome tracker, the Monitor and the reward wrappers
│   ├── callbacks.py     # progress reporting (true vs shaped score, timeout rate) and stopping
│   ├── training.py      # train, then test: the one code path used everywhere
│   ├── evaluation.py    # test with shaping off on held-out seeds
│   ├── runs.py          # self-describing run folders
│   ├── jobs.py          # background training for the app
│   ├── experiments.py   # presets × seeds grids
│   ├── stats.py         # aggregation across seeds, bootstrap confidence intervals
│   ├── reporting.py     # results table and learning curves
│   ├── replay.py        # live frames and GIFs
│   ├── play.py          # the fly-it-yourself game
│   ├── cli.py           # the rocket-lander command
│   └── app/             # the Streamlit playground (theme, components, one file per page, bundled fonts)
├── requirements-lock.txt  # exact package versions (Python 3.13)
├── reference/           # the 25-run study behind the results above
├── results/             # generated table and figure
├── media/               # GIFs
├── docs/                # install guide, playground guide, screenshots
└── tests/               # pytest suite
```

## Tests

```bash
pytest -q                 # everything, about 15 s
pytest -q -m "not slow"   # skip the short real training runs
```

The suite checks that each reward term pays exactly what it should (the
progress term telescopes to zero over an episode, the hover bonus adds up to
+1,000 while hovering), that every preset builds the intended wrappers, that
invalid settings are rejected, that simulator outcomes agree with the game's
final reward, that a run started from the app and one started from the command
line give identical weights and test episodes, that Stop works, and that every
app page renders. GitHub Actions runs it on Linux,
Windows and macOS, plus `ruff`, for every pull request and every push to `main`.

## Limitations

- Five seeds give wide intervals; small differences between the successful
  presets are not established.
- The "upright and slow" thresholds (0.2 rad, 0.3) and the 0.05 fee are
  judgement calls. The source write-up does not give values. The playground is
  the place to test how sensitive the results are to them.
- One environment, one algorithm, one set of hyperparameters.

## References

- Gymnasium, [Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/) and [custom wrappers](https://gymnasium.farama.org/tutorials/gymnasium_basics/implementing_custom_wrappers/)
- Stable-Baselines3, [documentation](https://stable-baselines3.readthedocs.io/)
- Hugging Face Deep RL Course, [Unit 1](https://huggingface.co/learn/deep-rl-course/unit1/introduction) (PPO on LunarLander)
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017
- Ng, Harada & Russell, *Policy invariance under reward transformations: theory and application to reward shaping*, ICML 1999
- Henderson et al., [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560), AAAI 2018
- Agarwal et al., [Deep Reinforcement Learning at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264), NeurIPS 2021

## License

[MIT](LICENSE)
