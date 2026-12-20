# Installation and troubleshooting

The project needs Python 3.10 or newer. Everything runs on a CPU; no graphics
card is needed.

## 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
```

## 2. Install swig (only if Box2D has to be built)

LunarLander uses the Box2D physics engine, installed by Gymnasium's `box2d`
extra. On many platforms pip downloads a prebuilt Box2D wheel and you can skip
this step. If pip has to build Box2D from source, it needs **swig** first,
otherwise the install fails with an error that mentions `swig`.

| Platform | Command |
| --- | --- |
| Any (pip) | `pip install swig` |
| Ubuntu / Debian | `sudo apt-get install swig build-essential python3-dev` |
| macOS (Homebrew) | `brew install swig` |
| Windows | `pip install swig`, plus the *Microsoft C++ Build Tools* ("Desktop development with C++") |
| Conda | `conda install -c conda-forge swig box2d-py` |

## 3. Install the project

```bash
pip install -e ".[dev]"
```

This installs Gymnasium with Box2D, Stable-Baselines3 (which brings PyTorch),
and the plotting and GIF tools. If you only want a CPU build of PyTorch
(smaller download), install it first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 4. Check it worked

```bash
python -c "import gymnasium, Box2D, stable_baselines3; gymnasium.make('LunarLander-v3'); print('ok')"
rocket-lander presets
pytest -q
```

## Common problems

**`error: command 'swig' failed` / `swig.exe not found`.** Install swig (step 2),
then reinstall the extra: `pip install --no-cache-dir "gymnasium[box2d]"`.

**`Environment LunarLander-v2 doesn't exist`.** Old tutorials use v2. Current
Gymnasium only has `LunarLander-v3`; change the 2 to a 3.

**`DependencyNotInstalled: pygame`.** Rendering needs pygame, which the box2d
extra installs. Reinstall with `pip install "gymnasium[box2d]"`.

**No game window on a server or in WSL.** The **Fly it yourself** page needs a
desktop. Everything else works headless: the app's Watch page draws frames in
the browser, and `rocket-lander record` saves GIFs.

**`rocket-lander: command not found`.** The virtual environment is not active,
or the package is not installed: activate `.venv` and run `pip install -e .`
again. `python -m rocket_lander ...` works the same way.

**The app's port is taken.** Use another one: `rocket-lander app --port 8502`.

**`DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute`.**
Harmless warning from Box2D's swig bindings on newer Pythons.
