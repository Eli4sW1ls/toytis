#!/usr/bin/env python3
"""Standalone version of staple_test.ipynb.

This script reproduces the notebook's 2D setup, runs the simulation, and
creates the same diagnostic plots without requiring Jupyter.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import logging
import os
import shutil
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from simulation import Simulation
from potentials.cos_well import CosWellWalls
from potentials.potential_rectangular_channels import PotentialRectangularChannels
from potentials.sjoelbak_angle import RectangularGridWithAngledBarrierPotential


DEFAULT_WORK_DIR = Path("simulations") / "sim_script"


def build_settings_1d(intfs: list[float], simtype: str) -> dict:
    settings = {
        "interfaces": intfs,
        "simtype": "i*" if simtype == "istar" else simtype,
        "method": "load",
        "max_len": 200000,
        "dt": 0.005,
        "temperature": 1.0,
        "friction": 1.0,
        "high_friction": False,
        "max_cycles": 50000,
        "p_shoot": 0.9,
        "include_stateB": False,
        "prime_both_starts": True,
        "snake_Lmax": 0,
        "max_paths": 5,
        "dim": 1,
        "mass": 1,
        "potential": CosWellWalls(),
    }
    if simtype == "retis":
        settings["max_cycles"] = 100000
        settings["prime_both_starts"] = False
    elif simtype == "istar":
        settings["v_ord"] = True
    return settings


def build_settings_2d(intfs: list[float], simtype: str) -> dict:
    settings = {
        "interfaces": intfs,
        "simtype": "i*" if simtype == "istar" else simtype,
        "method": "load",
        "max_len": 1000000,
        "dt": 0.002,
        "temperature": 0.05,
        "friction": 2.0,
        "high_friction": False,
        "max_cycles": 100000,
        "p_shoot": 0.8,
        "include_stateB": False,
        "prime_both_starts": True,
        "snake_Lmax": 0,
        "max_paths": 5,
        "dim": 2,
        "mass": 1,
        "permeability": False,
        "zero_left": 0.1,
        "v_ord": True,
        "potential": PotentialRectangularChannels(),
    }
    if simtype == "retis":
        settings["prime_both_starts"] = False
    elif simtype == "repptis":
        settings["dt"] = 0.01
        settings["temperature"] = 0.07
        settings["friction"] = 5.0
        settings["permeability"] = True
    return settings


def load_potential(spec: str, kwargs: dict):
    """Instantiate a potential from 'module:Class', e.g. 'sjoelbak:RectangularGridWithBarrierPotential'."""
    module_name, sep, class_name = spec.partition(":")
    if not sep or not class_name:
        raise ValueError("--potential must be module:Class, got {!r}".format(spec))
    try:
        module = importlib.import_module("potentials." + module_name)
    except ModuleNotFoundError:
        module = importlib.import_module(module_name)
    return getattr(module, class_name)(**kwargs)


def set_potential_params(potential, overrides: dict) -> None:
    """Update `potential.params` in place; unknown keys are an error, not a silent no-op."""
    params = getattr(potential, "params", None)
    if not isinstance(params, dict):
        raise ValueError("--pot-params: {} has no `params` dict".format(type(potential).__name__))
    unknown = sorted(set(overrides) - set(params))
    if unknown:
        raise ValueError("--pot-params: unknown key(s) {} for {}; valid keys: {}".format(
            unknown, type(potential).__name__, sorted(params)))
    params.update(overrides)


def parse_key_values(pairs: list[str], option: str) -> dict:
    """KEY=VALUE pairs to a dict; values are Python literals, otherwise kept as strings."""
    out = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError("{} entries must be KEY=VALUE, got {!r}".format(option, pair))
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


def prepare_run_directory(project_root: Path, work_dir: Path) -> Path:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    for entry in project_root.iterdir():
        if entry.is_file() and entry.suffix in {".py", ".png"}:
            shutil.copy2(entry, work_dir / entry.name)

    potentials_src = project_root / "potentials"
    if potentials_src.exists():
        shutil.copytree(potentials_src, work_dir / "potentials", dirs_exist_ok=True)

    return work_dir


def open_run_directory(project_root: Path, work_dir: Path, restart: bool,
                       restart_file: str = "restart.pkl") -> Path:
    """Fresh run: wipe and prepare work_dir. Restart: reuse it as is (it must hold a checkpoint)."""
    if not restart:
        return prepare_run_directory(project_root, work_dir)
    if not (work_dir / restart_file).exists():
        raise FileNotFoundError(f"--restart given but {work_dir / restart_file} does not exist")
    return work_dir


def configure_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger()
    logger.handlers.clear()
    logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(log_path)
    formatter = logging.Formatter("[%(levelname)s] %(name)s %(funcName)s %(lineno)d: %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def plot_potential_1d(sim: Simulation, intfs: list[float], output_dir: Path) -> None:
    x = np.linspace(-0.3, 1.5, 1000)
    pot = np.zeros_like(x)
    for i, xval in enumerate(x):
        pot[i], _ = sim.ensembles[0].engine.potential.potential_and_force((xval, 0.0))

    fig, ax = plt.subplots()
    ax.plot(x, pot)
    for intf in intfs:
        ax.axvline(intf, color="black", linestyle="--")
    ax.set_xlabel("x")
    ax.set_ylabel("potential")
    ax.set_title("Potential profile")
    fig.tight_layout()
    fig.savefig(output_dir / "potential_profile.png", dpi=200)


def plot_potential_surface(sim: Simulation, intfs: list[float], output_dir: Path) -> None:
    n_grid = 200
    xvals = np.linspace(0.0, 0.92, n_grid)
    yvals = np.linspace(-0.01, 0.31, n_grid)
    potvals = np.zeros((n_grid, n_grid))

    for i, xval in enumerate(xvals):
        for j, yval in enumerate(yvals):
            potvals[j, i], _ = sim.ensembles[0].engine.potential.potential_and_force(
                (np.array([yval, xval]), np.array([0.0, 0.0]))
            )

    fig, ax = plt.subplots(figsize=(8, 6))
    vmin = np.min(potvals)
    vmax = np.max(potvals)
    cs = ax.contourf(xvals, yvals, potvals, 100, cmap="viridis", vmin=vmin, vmax=vmax, extend="both")

    for idx, intf in enumerate(intfs):
        ax.axvline(
            intf,
            color="white",
            linestyle="--",
            linewidth=1.2,
            alpha=0.9,
            label="interfaces" if idx == 0 else None,
        )

    ax.set_title("Potential surface (potential_and_force)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right")
    fig.colorbar(cs, ax=ax, label="potential", extend="both")
    fig.tight_layout()
    fig.savefig(output_dir / "potential_surface.png", dpi=200)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the staple_test simulation standalone.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Simulation working directory relative to the project root.",
    )
    parser.add_argument(
        "--mode",
        choices=["1d", "2d"],
        required=True,
        help="Simulation mode: 1d uses the 1D setup, 2d uses the 2D setup.",
    )
    parser.add_argument(
        "--simtype",
        choices=["istar", "retis", "repptis"],
        default="istar",
        help="Simulation type: istar (i*), retis, or repptis.",
    )
    parser.add_argument(
        "--interfaces",
        type=float,
        nargs="+",
        required=True,
        help="Space-separated interface values (example: --interfaces 0.05 0.13 0.21).",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Show plots interactively after saving them.",
    )
    parser.add_argument(
        "--dt",
        type=float,
        help="Time step (dt) for the simulation.",
    )
    parser.add_argument(
        "--friction",
        type=float,
        help="Friction coefficient.",
    )
    parser.add_argument(
        "--high-friction",
        action="store_true",
        help="Enable high friction mode (default is False).",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        help="Maximum number of cycles.",
    )
    parser.add_argument(
        "--mass",
        type=float,
        help="Mass scale.",
    )
    parser.add_argument(
        "--potential",
        help="Potential as module:Class (module looked up in potentials/ first), replacing the "
             "mode's default, e.g. sjoelbak:RectangularGridWithBarrierPotential.",
    )
    parser.add_argument(
        "--pot-kwargs", nargs="+", default=[], metavar="KEY=VALUE",
        help="Constructor arguments of --potential (Python literals).",
    )
    parser.add_argument(
        "--pot-params", nargs="+", default=[], metavar="KEY=VALUE",
        help="Override entries of the potential's `params` dict (Python literals), for the "
             "mode's default potential or for --potential, e.g. deltaf=2.2. Only existing "
             "keys are accepted.",
    )
    parser.add_argument(
        "--set", nargs="+", default=[], metavar="KEY=VALUE", dest="overrides",
        help="Override any simulation setting (Python literals), e.g. temperature=0.05 "
             "p_shoot=0.9 max_len=200000 zero_left=0.1 v_ord=False. Applied last.",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Continue the run in --work-dir from its restart.pkl checkpoint instead of "
             "starting over (a larger --max-cycles extends a finished run).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    os.chdir(project_root)

    work_dir = open_run_directory(project_root, project_root / args.work_dir, args.restart)
    os.chdir(work_dir)
    print(os.getcwd())

    intfs = args.interfaces

    if args.mode == "1d":
        settings = build_settings_1d(intfs, args.simtype)
    else:
        settings = build_settings_2d(intfs, args.simtype)

    if args.dt is not None:
        settings["dt"] = args.dt
    if args.friction is not None:
        settings["friction"] = args.friction
    if args.high_friction:
        settings["high_friction"] = True
    if args.max_cycles is not None:
        settings["max_cycles"] = args.max_cycles
    if args.mass is not None:
        settings["mass"] = args.mass
    if args.restart:
        settings["method"] = "restart"
    if args.potential is not None:
        settings["potential"] = load_potential(args.potential, parse_key_values(args.pot_kwargs, "--pot-kwargs"))
    if args.pot_params:
        set_potential_params(settings["potential"], parse_key_values(args.pot_params, "--pot-params"))
    settings.update(parse_key_values(args.overrides, "--set"))

    logger = configure_logging(work_dir / "logging.log")
    logger.info("\ninterfaces = {}\n".format(intfs) + "timestep = {}\n".format(settings["dt"]))
    # The potential object only shows up as a repr in "Full settings", so record its
    # parameters explicitly; earlier runs could not be reconstructed from their logs.
    pot = settings.get("potential")
    logger.info("potential = {}.{} params = {}".format(
        type(pot).__module__, type(pot).__name__, getattr(pot, "params", None)))

    sim = Simulation(settings)
    logger.info("Full settings:\n{}".format(sim.settings))

    logging.getLogger("matplotlib").setLevel(logging.DEBUG)
    sim.run()

    for ens in sim.ensembles:
        print(ens.intfs)

    if args.mode == "1d":
        plot_potential_1d(sim, intfs, work_dir)
    else:
        plot_potential_surface(sim, intfs, work_dir)

    if args.show_plots:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
