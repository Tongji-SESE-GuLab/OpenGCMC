"""Run paired exact-target CPU GCMC ablations over a common MFI model."""

import argparse
import copy
import itertools
import json
import os
from pathlib import Path
import platform
import time

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
import scipy
from poremc.cli import clean_json, construct_case


ROOT = Path(__file__).resolve().parent
MODES = ("exact", "reference-mh", "delayed")
SEEDS = (19427, 37159, 57269, 74521, 93851, 121607)
CHUNK = 16000
BURNIN = 32000
STEPS = 320000
STRIDE = 20


def write_json(path, value):
    path.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + "\n")


def stage_counts(profile, burn_profile):
    if profile["sampling_mode"] == "exact":
        return {}
    return {
        move: {
            key: value - burn_profile["stages"][move][key]
            for key, value in counters.items()
        }
        for move, counters in profile["stages"].items()
    }


def run_chain(config, mode, seed, output):
    config = copy.deepcopy(config)
    config["sampling"].update(
        sampling_mode=mode,
        seed=seed,
    )
    if mode == "exact":
        config["sampling"].pop("grid_root_bias")
    else:
        config["sampling"]["host_field_cache"] = str(output / "fields" / mode)
    started = time.perf_counter()
    sim, _, framework, physics, _ = construct_case(config, ROOT)
    setup = time.perf_counter() - started
    with sim:
        assert not np.any(sim.counts)
        assert sim.acceleration_profile["sampling_mode"] == mode
        initialized = sim.run(0, burnin=BURNIN, record_energy=False)
        chunks = [
            sim.run(CHUNK, sample_every=STRIDE, record_energy=False)
            for _ in range(STEPS // CHUNK)
        ]
        steps = np.asarray(sim.sample_steps, dtype=np.int64)
        count = np.asarray(sim.count_trace, dtype=np.int32)
        counters = sim.counters
        assert np.array_equal(
            steps, np.arange(BURNIN + STRIDE, BURNIN + STEPS + 1, STRIDE)
        )
        assert count.shape == (STEPS // STRIDE, len(sim.species))
        assert sim.step_count == BURNIN + STEPS
        previous = initialized["acceptance"]
        assert sum(x["attempted"] for x in counters.values()) == BURNIN + STEPS
        production_moves = {
            name: {
                key: value - previous[name][key]
                for key, value in counters[name].items()
            }
            for name in counters
        }
        mode_profile = chunks[-1]["acceleration"]
        metadata = {
            "mode": mode,
            "seed": seed,
            "setup_seconds": setup,
            "burnin_seconds": initialized["elapsed_seconds"],
            "chunk_production_seconds": [part["production_seconds"] for part in chunks],
            "production_moves": production_moves,
            "correction_counters": stage_counts(
                mode_profile, initialized["acceleration"]
            ),
            "host_grid": mode_profile.get("host_grid"),
            "long_range": chunks[-1]["long_range"],
            "framework_mass_amu": framework.mass_amu,
            "species": [m.name for m in sim.species],
            "physics_id": physics,
        }
    stem = output / f"{mode}_{seed}"
    np.savez_compressed(stem.with_suffix(".npz"), samples=steps, counts=count)
    write_json(stem.with_suffix(".json"), metadata)
    print(
        mode,
        seed,
        f"setup {setup:.3f}s",
        f"production {sum(metadata['chunk_production_seconds']):.3f}s",
        "counts",
        count.mean(axis=0).tolist(),
        flush=True,
    )
    return physics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    source = json.loads((ROOT / "mfi_source.json").read_text())
    source["reservoir"]["pressure_Pa"] = 20_000
    source["potential"]["threads"] = 1
    source["sampling"].update(
        burnin=BURNIN,
        steps=STEPS,
        sample_every=STRIDE,
        reciprocal_method="direct",
        reciprocal_backend="cpu",
        short_range_backend="cpu",
        ewald_half_spectrum=True,
        ewald_k_cutoff=0.0,
        rigid_proposal="whole",
    )
    write_json(output / "input.json", source)
    schedule = list(zip(SEEDS, itertools.permutations(MODES), strict=True))
    write_json(
        output / "protocol.json",
        {
            "schedule": schedule,
            "chunk_steps": CHUNK,
            "burnin_steps": BURNIN,
            "production_steps": STEPS,
            "sample_every": STRIDE,
            "threads": 1,
            "count_mcse_threshold": 0.20,
            "log_selectivity_mcse_threshold": 0.10,
            "rhat_threshold_exclusive": 1.01,
            "min_ess": 400,
            "cumulative_confirmations": 2,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
    )
    all_physics = {
        run_chain(source, mode, seed, output)
        for seed, order in schedule
        for mode in order
    }
    assert len(all_physics) == 1, "The three kernels must target the same model."


if __name__ == "__main__":
    main()
