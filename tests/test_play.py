"""Keyboard mapping and score storage for the fly-it-yourself game."""

from __future__ import annotations

import pytest

from rocket_lander.play import LEFT, MAIN, NOOP, RIGHT, Attempt, keys_to_action, load_attempts, save_attempt


@pytest.mark.parametrize(
    "main, left, right, expected",
    [
        (False, False, False, NOOP),
        (True, False, False, MAIN),
        (False, True, False, LEFT),
        (False, False, True, RIGHT),
        (False, True, True, NOOP),  # opposite keys cancel out
    ],
)
def test_single_keys(main, left, right, expected):
    assert keys_to_action(main, left, right, frame=0) == expected


def test_main_and_side_alternate_every_frame():
    assert [keys_to_action(True, True, False, frame=f) for f in range(4)] == [MAIN, LEFT, MAIN, LEFT]


def test_attempts_round_trip(tmp_path):
    path = tmp_path / "scores.jsonl"
    save_attempt(Attempt(5, 210.5, 300, "landed_on_pad", "2026-01-01 10:00:00"), path)
    save_attempt(Attempt(6, -100.0, 80, "crashed", "2026-01-01 10:01:00"), path)
    assert [a.seed for a in load_attempts(path)] == [5, 6]
