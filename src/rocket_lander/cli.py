"""The ``rocket-lander`` command.

Examples::

    rocket-lander presets                                   # list the ready-made configurations
    rocket-lander config --preset fixed --set reward.time_penalty.penalty=0.1
    rocket-lander train --preset hover_hack --seed 3
    rocket-lander evaluate runs/<run>                       # test a run again (shaping off)
    rocket-lander experiment --presets default fixed --seeds 0 1 2 3 4 --jobs 4
    rocket-lander report reference
    rocket-lander record reference/hover_hack/seed_0 reference/fixed/seed_0 --out media/compare.gif
    rocket-lander play                                      # fly the rocket yourself
    rocket-lander app                                       # open the playground in your browser
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from rocket_lander.config import PROJECT_ROOT, build_config, list_presets, preset_path

DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs"
REFERENCE_DIR = PROJECT_ROOT / "reference"


# --- helpers -----------------------------------------------------------------


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", choices=list_presets(), help="start from a ready-made configuration")
    p.add_argument("--config", help="YAML file with settings to apply on top of the preset")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one setting, e.g. --set ppo.learning_rate=1e-4 (repeatable)",
    )
    p.add_argument("--seed", type=int, help="training seed (same as --set seed=N)")


def _config_from_args(args: argparse.Namespace):
    overrides = list(args.overrides)
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    return build_config(args.preset, overrides, args.config)


def _print_notes(cfg) -> None:
    for note in cfg.theory_notes():
        print(f"note: {note}")


def _print_summary(summary: dict) -> None:
    outcomes = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in summary["outcomes"].items() if v)
    verdict = "solved" if summary["solved"] else "not solved"
    print(
        f"Test score {summary['mean_score']:.1f} ± {summary['std_score']:.1f} over "
        f"{summary['n_episodes']} episodes ({verdict}) | {outcomes}"
    )


def _load_policy(target: str):
    """A run folder, a model .zip, or 'random'.

    Loading a model file can run code stored in it (Stable-Baselines3 uses pickle),
    so only load models you trained yourself or got from someone you trust.
    """
    from stable_baselines3 import PPO

    from rocket_lander.config import ExperimentConfig, load_config
    from rocket_lander.evaluation import model_policy, random_policy

    if target == "random":
        return random_policy(), ExperimentConfig(name="random")
    path = Path(target)
    model_file = path / "model.zip" if path.is_dir() else path
    cfg_file = model_file.parent / "config.yaml"
    cfg = load_config(cfg_file) if cfg_file.exists() else ExperimentConfig()
    return model_policy(PPO.load(model_file, device="cpu"), cfg.evaluate.deterministic), cfg


# --- commands ----------------------------------------------------------------


def cmd_presets(_: argparse.Namespace) -> None:
    for name in list_presets():
        description = yaml.safe_load(preset_path(name).read_text(encoding="utf-8")).get("description", "")
        print(f"{name:15s} {description}")


def cmd_config(args: argparse.Namespace) -> None:
    cfg = _config_from_args(args)
    print(yaml.safe_dump(cfg.model_dump(), sort_keys=False), end="")
    print(f"# fingerprint: {cfg.fingerprint()}")
    _print_notes(cfg)


def cmd_train(args: argparse.Namespace) -> None:
    from rocket_lander.runs import Run
    from rocket_lander.training import execute_run

    cfg = _config_from_args(args)
    run = Run.create(args.run_dir, cfg, args.preset) if args.run_dir else Run.create_in(args.runs_dir, cfg, args.preset)
    print(f"Run {run.path}\nTraining {cfg.name} | seed {cfg.seed} | {cfg.train.total_timesteps:,} frames")
    _print_notes(cfg)
    status = execute_run(run, verbose=args.verbose)
    print(f"Status: {status}")
    if status == "finished":
        _print_summary(run.meta()["summary"])


def cmd_execute(args: argparse.Namespace) -> None:
    """Run an already prepared run folder (used by the app's background jobs)."""
    from rocket_lander.runs import Run
    from rocket_lander.training import execute_run

    execute_run(Run(Path(args.run_dir)), verbose=1)


def cmd_evaluate(args: argparse.Namespace) -> None:
    from rocket_lander.evaluation import evaluate

    policy, cfg = _load_policy(args.target)

    def show(i, ep):
        print(f"episode {i:3d}  seed {ep.seed}  score {ep.score:+8.1f}  frames {ep.frames:4d}  {ep.outcome}")

    report = evaluate(policy, cfg, args.episodes, args.first_seed, on_episode=show)
    _print_summary(report.summary())
    if args.out:
        Path(args.out).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")


def cmd_experiment(args: argparse.Namespace) -> None:
    from rocket_lander.config import parse_override
    from rocket_lander.experiments import prepare_grid, run_grid

    overrides = dict(parse_override(o) for o in args.overrides)
    runs = prepare_grid(args.presets, args.seeds, args.out, overrides)
    print(f"{len(runs)} runs to do ({len(args.presets) * len(args.seeds) - len(runs)} already finished)")
    if runs:
        run_grid(runs, jobs=args.jobs)


def cmd_report(args: argparse.Namespace) -> None:
    from rocket_lander.experiments import collect
    from rocket_lander.reporting import write_report

    groups = collect(args.experiment_dir)
    if not groups:
        sys.exit(f"No finished runs under {args.experiment_dir}")
    for path in write_report(groups, Path(args.experiment_dir), Path(args.out)):
        print(f"Wrote {path}")


def cmd_record(args: argparse.Namespace) -> None:
    from rocket_lander.replay import save_gif

    agents = [_load_policy(target) for target in args.targets]
    seeds = [args.seed + i for i in range(args.episodes)]
    results = save_gif(agents, seeds, Path(args.out), fps=args.fps, frame_skip=args.frame_skip)
    for target, episodes in zip(args.targets, results, strict=True):
        for ep in episodes:
            print(f"{target}: seed {ep.seed}, score {ep.score:+.1f}, {ep.frames} frames, {ep.outcome}")
    print(f"Wrote {args.out}")


def cmd_play(args: argparse.Namespace) -> None:
    from rocket_lander.play import play

    play(seed=args.seed, scores_file=Path(args.scores))


def cmd_app(args: argparse.Namespace) -> None:
    from rocket_lander.app.launch import launch

    launch(port=args.port, open_browser=not args.no_browser)


# --- parser ------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rocket-lander", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sub.add_parser("presets", help="list the ready-made configurations").set_defaults(func=cmd_presets)

    p = sub.add_parser("config", help="print a fully resolved configuration")
    _add_config_args(p)
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("train", help="train and test one run")
    _add_config_args(p)
    p.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR), help="where new run folders go (default: runs/)")
    p.add_argument("--run-dir", help="exact folder for this run (overrides --runs-dir)")
    p.add_argument("--verbose", type=int, default=0, choices=[0, 1], help="print PPO's training table")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("execute")  # internal: used by the app; not shown in --help
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_execute)
    sub._choices_actions = [a for a in sub._choices_actions if a.dest != "execute"]

    p = sub.add_parser("evaluate", help="test a run or model with shaping off")
    p.add_argument("target", help="run folder, model .zip, or 'random'")
    p.add_argument("--episodes", type=int, help="number of test episodes (default: from the run's config)")
    p.add_argument("--first-seed", type=int, help="first test seed (default: from the run's config)")
    p.add_argument("--out", help="write the full report as JSON")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("experiment", help="train several presets × seeds (resumable)")
    p.add_argument("--presets", nargs="+", choices=list_presets(), required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--jobs", type=int, default=1, help="runs in parallel (one CPU core each)")
    p.add_argument("--out", default=str(REFERENCE_DIR), help="experiment folder (default: reference/)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.set_defaults(func=cmd_experiment)

    p = sub.add_parser("report", help="tables and plots from an experiment folder")
    p.add_argument("experiment_dir", nargs="?", default=str(REFERENCE_DIR))
    p.add_argument("--out", default=str(PROJECT_ROOT / "results"))
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("record", help="save episodes as a GIF (several agents: side by side)")
    p.add_argument("targets", nargs="+", help="run folders, model .zip files, or 'random'")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=2_000_000, help="first episode seed (default: first test seed)")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--frame-skip", type=int, default=2, help="keep every Nth frame")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("play", help="fly the rocket yourself with the arrow keys")
    p.add_argument("--seed", type=int, help="start position (default: random)")
    p.add_argument("--scores", default=str(DEFAULT_RUNS_DIR / "human_scores.jsonl"), help="where scores are saved")
    p.set_defaults(func=cmd_play)

    p = sub.add_parser("app", help="open the interactive playground in your browser")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    p.set_defaults(func=cmd_app)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
