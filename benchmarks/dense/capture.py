"""Record Dense-Ewald accepted configurations and live reciprocal state."""

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np

BASE = Path(__file__).resolve().parent

SEEDS = (1226127, 1226153, 1226161, 1226197)
REFRESH_INTERVAL = 16384
REFRESH_STEPS = (196608, 262144, 524288, 786432, 1048576)
MOVES = ("insert", "delete", "translate", "rotate")


def snapshot(sim, sampled_energy):
    """Read through the checkpoint interface and preserve the live native values."""
    checkpoint = sim.checkpoint()
    header, core = checkpoint["long_range_state"].split("\n", 1)
    if header != "PoreMC-FastEwald-v3" or not core.startswith('"'):
        raise ValueError("Unexpected native checkpoint wrapper")
    lines = core[1:].split("\n", 1688)
    tag, method, n_modes, charge, charge_square, half, cutoff = lines[0].split()
    if (tag, method, int(n_modes), half, float(cutoff)) != (
        "PoreMC-EwaldState-v2",
        "0",
        1687,
        "1",
        0.0,
    ):
        raise ValueError("Unexpected native spectrum format")
    rows = lines[1 : 1 + int(n_modes)]
    pairs = np.fromstring(" ".join(rows), sep=" ").reshape(-1, 2)
    particles = sim.entries()
    species = np.array([i for i, _ in particles])
    coordinates = np.concatenate([x for _, x in particles])
    if sampled_energy != checkpoint["dense_energy_K"]:
        raise ValueError("Recorded energy and accumulator disagree")
    return dict(
        step=sim.step_count,
        counts=sim.counts.tolist(),
        counters=checkpoint["counters"],
        tracked_energy_K=sampled_energy,
        charge_e=float(charge),
        charge_square_e2=float(charge_square),
        coords_A=coordinates,
        species=species,
        spectrum_e=pairs[:, 0] + 1j * pairs[:, 1],
    )


def advance(sim, next_step):
    length = next_step - sim.step_count
    result = sim.run(length, sample_every=length, record_energy=True)
    if sim.step_count != next_step:
        raise ValueError("Unexpected number of attempts")
    return snapshot(sim, result["energies_kelvin"][0])


def transition_audit(sim, initial_state, stored):
    """Retain the first accepted and rejected example for each move in each chain."""
    previous = initial_state
    events = []
    sampled_outcomes = set()
    for step in range(previous["step"] + 1, previous["step"] + 513):
        state = advance(sim, step)
        (move,) = [
            key
            for key in MOVES
            if state["counters"][key]["attempted"]
            > previous["counters"][key]["attempted"]
        ]
        accepted = (
            state["counters"][move]["accepted"] > previous["counters"][move]["accepted"]
        )
        if not accepted:
            for field in ("coords_A", "species", "spectrum_e", "tracked_energy_K"):
                if not np.array_equal(previous[field], state[field]):
                    raise ValueError(f"Rejected {move} at step {step} changed {field}")
        if (move, accepted) not in sampled_outcomes:
            sampled_outcomes.add((move, accepted))
            for s in (previous, state):
                stored[s["step"]] = s
            events.append(
                dict(move=move, accepted=accepted, before=previous["step"], after=step)
            )
        if len(sampled_outcomes) == 2 * len(MOVES):
            break
        previous = state
    return events, step - initial_state["step"]


def save_seed(folder, seed, snapshots, metadata):
    arrays = {}
    fields = ("coords_A", "species", "spectrum_e")
    rows = {}
    for step, state in sorted(snapshots.items()):
        for name in fields:
            arrays[f"{step}_{name}"] = state[name]
        rows[str(step)] = {k: v for k, v in state.items() if k not in fields}
    np.savez_compressed(folder / f"seed_{seed}.npz", **arrays)
    (folder / f"seed_{seed}.json").write_text(
        json.dumps(dict(states=rows, **metadata), indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    engine, output = BASE.parents[1], options.output.resolve()
    sys.path.insert(0, str(engine))
    from poremc import __version__
    from poremc.cli import construct_case
    from poremc.kernels import _load_native

    actual_library = Path(_load_native()._name).resolve()
    if actual_library.parent != engine / "poremc":
        raise ValueError(f"Unexpected native library {actual_library}")
    output.mkdir(parents=True, exist_ok=True)
    metadata_file = output / "environment.json"
    if metadata_file.exists():
        raise FileExistsError(f"Choose a fresh --output directory instead of {output}.")
    environment = dict(
        engine_version=__version__,
        library=actual_library.name,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        refresh_interval=REFRESH_INTERVAL,
        checkpoint_triplets=REFRESH_STEPS,
        seeds=SEEDS,
    )
    if sys.platform == "darwin":
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        if cpu.returncode == 0:
            environment["cpu"] = cpu.stdout.strip()
    metadata_file.write_text(json.dumps(environment, indent=2) + "\n")
    model = json.loads((BASE / "ir_mof1_binary_100bar.json").read_text())
    print("Running", environment, flush=True)
    for seed in SEEDS:
        config = copy.deepcopy(model)
        config["sampling"].update(
            seed=seed, host_field_cache=str(output / "host_fields")
        )
        snapshots = {}
        production_counters = None
        with construct_case(config, base_directory=BASE)[0] as sim:
            for refresh in REFRESH_STEPS:
                for step in (refresh - 1, refresh, refresh + 1):
                    state = advance(sim, step)
                    snapshots[step] = state
                if refresh == REFRESH_STEPS[0]:
                    production_counters = state["counters"]
                    events, assessed_steps = transition_audit(sim, state, snapshots)
                    if len(events) != 2 * len(MOVES):
                        raise RuntimeError(
                            f"Incomplete one-step coverage for seed {seed}"
                        )
                print(
                    seed,
                    state["step"],
                    state["counts"],
                    state["tracked_energy_K"],
                    flush=True,
                )
            assert sim.long_range_profile["backend"] == "cpu"
            assert sim.acceleration_profile["sampling_mode"] == "dense-ewald"
            save_seed(
                output,
                seed,
                snapshots,
                dict(
                    seed=seed,
                    step_count=sim.step_count,
                    counters_before=production_counters,
                    counters_final=sim.counters,
                    audit_start=REFRESH_STEPS[0] + 1,
                    local_attempts_audited=assessed_steps,
                    events=events,
                    long_range=sim.long_range_profile,
                ),
            )


if __name__ == "__main__":
    main()
