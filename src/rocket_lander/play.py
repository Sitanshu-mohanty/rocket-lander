"""Fly the rocket yourself, in the same simulator and with the same scoring as the AI.

Controls: ↑ / W main engine, ← / A rotate left, → / D rotate right.
Like the agent, you fire at most one engine per frame; holding the main engine
and a side engine together alternates between them every frame.

Each finished attempt is appended to a JSON-lines file so the app can show it
next to the AI's score for the same start position.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from rocket_lander.config import ExperimentConfig
from rocket_lander.envs import make_env
from rocket_lander.outcomes import Outcome

NOOP, LEFT, MAIN, RIGHT = 0, 1, 2, 3
FPS = 50  # the game's own frame rate
SCALE = 1.5  # the game renders at 600 × 400; show it larger
HUD_HEIGHT = 72
BACKGROUND = (14, 18, 30)
TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
ACCENT = (129, 178, 154)


def human_config() -> ExperimentConfig:
    """The rules a person plays by. The app also uses them when the AI flies a person's start,
    so both are scored with the same time limit."""
    return ExperimentConfig(name="human")


def keys_to_action(main: bool, left: bool, right: bool, frame: int) -> int:
    """Map held keys to one of the 4 discrete actions."""
    side = LEFT if left and not right else RIGHT if right and not left else NOOP
    if main and side != NOOP:
        return MAIN if frame % 2 == 0 else side
    if main:
        return MAIN
    return side


@dataclass
class Attempt:
    seed: int
    score: float
    frames: int
    outcome: str
    played_at: str


def save_attempt(attempt: Attempt, scores_file: Path) -> None:
    scores_file.parent.mkdir(parents=True, exist_ok=True)
    with open(scores_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(attempt)) + "\n")


def load_attempts(scores_file: Path) -> list[Attempt]:
    if not scores_file.exists():
        return []
    lines = scores_file.read_text(encoding="utf-8").splitlines()
    return [Attempt(**json.loads(line)) for line in lines if line.strip()]


def play(seed: int | None = None, scores_file: Path | None = None) -> None:  # pragma: no cover - needs a screen
    import pygame

    cfg = human_config()
    env = make_env(cfg, shaped=False, render_mode="rgb_array")
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_caption("Rocket Lander — you fly")
    env.reset(seed=0)
    h, w = (int(n * SCALE) for n in env.render().shape[:2])
    screen = pygame.display.set_mode((w, h + HUD_HEIGHT))
    font, small = pygame.font.SysFont(None, 36), pygame.font.SysFont(None, 26)
    clock = pygame.time.Clock()

    def draw(frame, lines: list[tuple[str, tuple[int, int, int]]], overlay: list[str] | None = None) -> None:
        screen.fill(BACKGROUND)
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.blit(pygame.transform.smoothscale(surface, (w, h)), (0, 0))
        x = 16
        for text, color in lines:
            img = font.render(text, True, color)
            screen.blit(img, (x, h + (HUD_HEIGHT - img.get_height()) // 2))
            x += img.get_width() + 28
        if overlay:
            shade = pygame.Surface((w, h), pygame.SRCALPHA)
            shade.fill((10, 14, 24, 190))
            screen.blit(shade, (0, 0))
            for i, text in enumerate(overlay):
                img = (font if i == 0 else small).render(text, True, TEXT if i == 0 else MUTED)
                screen.blit(img, ((w - img.get_width()) // 2, h // 2 - 60 + i * 38))
        pygame.display.flip()

    def wait_for_key() -> str:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return "quit"
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    return "new"
                if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    return "retry"
            clock.tick(30)

    current = seed if seed is not None else random.randrange(1_000_000)
    obs, _ = env.reset(seed=current)
    draw(
        env.render(),
        [(f"Start #{current}", MUTED)],
        ["Ready?", "UP main engine     LEFT / RIGHT rotate", "SPACE to launch   ESC to quit"],
    )
    choice = wait_for_key()
    try:
        while choice != "quit":
            if choice == "new" and seed is None:
                current = random.randrange(1_000_000)
            obs, _ = env.reset(seed=current)
            score, frame, done = 0.0, 0, False
            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                keys = pygame.key.get_pressed()
                main = keys[pygame.K_UP] or keys[pygame.K_w]
                left = keys[pygame.K_LEFT] or keys[pygame.K_a]
                right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
                obs, reward, terminated, truncated, info = env.step(keys_to_action(main, left, right, frame))
                score += float(reward)
                frame += 1
                done = terminated or truncated
                draw(
                    env.render(),
                    [(f"Score {score:+.0f}", TEXT), (f"{frame / FPS:4.1f} s", MUTED), (f"Start #{current}", MUTED)],
                )
                clock.tick(FPS)

            outcome = Outcome(info["outcome"])
            if scores_file is not None:
                save_attempt(
                    Attempt(current, round(score, 2), frame, outcome.value, time.strftime("%Y-%m-%d %H:%M:%S")),
                    scores_file,
                )
            verdict = "Solved-level landing!" if score >= cfg.evaluate.solved_threshold else outcome.label
            draw(
                env.render(),
                [(f"Score {score:+.0f}", ACCENT if outcome.landed else TEXT)],
                [f"{verdict}   {score:+.1f}", "R  retry this start     SPACE  new start     ESC  quit"],
            )
            choice = wait_for_key()
    finally:
        env.close()
        pygame.quit()
