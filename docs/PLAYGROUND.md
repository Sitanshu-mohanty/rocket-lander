# The playground app

```bash
rocket-lander app
```

This starts a small web server **on your own computer** and opens
`http://localhost:8501` in your browser. The browser is only the screen:
training, testing and every replay run in Python on your CPU, using exactly
the same code as the command line. Nothing is sent anywhere. Press `Ctrl+C` in
the terminal to stop it.

## Pages

The pages share one light colour scheme with a top menu. Each outcome (landed
on the pad, landed off it, crashed, flew off screen, timed out) has one colour
on every page, and every chart also has a legend or labels, so colour never
carries meaning on its own.

| Page | What you do there |
|---|---|
| **Home** | Two reference agents fly the same test start live, one landing and one hovering, drawn as flight paths. Below that, the idea in three steps and headline numbers read from `reference/`. |
| **Playground** | Pick a preset, change any setting, press **Start training**. A separate process trains on your CPU while the page shows live curves and a **Stop** button. When it finishes, the agent is tested with shaping off and the result appears with its full provenance. |
| **Watch** | Choose any trained agent (the reference ones or yours) and a start position, then press **Fly**. Every frame is simulated at that moment: nothing is pre-recorded. Playback runs at about 25 frames per second (every second simulator step). Use the same start number to compare agents fairly. |
| **Compare** | The multi-seed reference study (mean, 95% confidence interval, every seed as a dot, how episodes end), then any runs side by side. |
| **Fly it yourself** | Opens a game window on this computer. Same simulator, same four controls, same scoring as the AI. Your attempts are saved and compared with an agent flying the same starts. |

## Settings

Every setting has a short explanation behind its **?** icon, and limits taken
from the same schema the command line uses
([`config.py`](../src/rocket_lander/config.py)), so the app cannot create a
run the command line would reject.

| Group | Settings |
|---|---|
| Reward | time fee on/off and size, hover bonus on/off and size, progress shaping on/off, scale and gamma, and the "upright and slow" thresholds |
| Training | length in frames, seed, parallel games, time limit |
| Agent (PPO) | learning rate, gamma, exploration bonus, rollout length, batch size, epochs, GAE lambda, clip range, network size |
| Testing | number of test episodes |

The page warns you when a setting breaks a guarantee or a known pitfall, for
example progress shaping whose gamma differs from PPO's, a hover bonus (which
invites reward hacking), or a run too short to learn to land.

## Where things are saved

Each run is a folder under `runs/` (ignored by git):

```
runs/20261220-101500_fixed_s0/
  run.json         status, timings, seed, config fingerprint, library versions
  config.yaml      the full configuration, reusable with `rocket-lander train --config`
  progress.jsonl   one line per PPO update: true score, shaped score, timeout rate
  monitor/         every training episode: true score, length, outcome
  model.zip        the trained policy
  evaluation.json  every test episode: seed, score, frames, outcome
  train.log        the console output of the background job
  heartbeat        touched every few seconds while training, so a slow run is not mistaken for a stopped one
```

Any run can be checked from the terminal:

```bash
rocket-lander evaluate runs/20261220-101500_fixed_s0      # test it again
rocket-lander record runs/20261220-101500_fixed_s0 --out me.gif
```

Closing the browser tab does not stop a training run. Closing the terminal
does; the run is then shown as *interrupted*, and its files are kept.

## Timing

A 1M-frame run takes about 3 to 4 minutes per CPU core on a recent laptop.
The **Quick demo** preset (150k frames) finishes in under a minute but
usually cannot land yet; it is there to see learning begin.
