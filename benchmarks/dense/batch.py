"""Batch independent Dense-Ewald CO2 chains at 323 K and 100 bar in IRMOF-1."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np

from poremc.cli import construct_case, write_json
from poremc.fast import FastGCMC
from poremc.statistics import chain_mean_interval

ROOT = Path(__file__).resolve().parents[2]


def run(width, output):
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / "examples/dense/IRMOF-1_CO2_CUDA.json").read_text())
    if width == 96:
        config["sampling"].update(steps=3_200_000, sample_every=500)
    traces, errors, seeds = [], [], [31729 + 3851 * i for i in range(width)]
    start = time.perf_counter()
    with ExitStack() as stack:
        chains = []
        for seed in seeds:
            config["sampling"].update(
                seed=seed, host_field_cache=str(output / "fields")
            )
            sim, options, *_ = construct_case(config, ROOT)
            chains.append(stack.enter_context(sim))
        results = FastGCMC.run_replicas(chains, **options)
        for i, (sim, result) in enumerate(zip(chains, results, strict=True)):
            if result["short_range"]["dense_run"]["replicas_per_launch"] != width:
                raise RuntimeError("Unexpected GPU batch width")
            counts = np.ravel(result["counts"])
            traces.append(counts)
            # Rebuild the accepted configuration in a separate direct CPU sampler.
            with FastGCMC(
                sim.species,
                sim.potential,
                sim.cell,
                sim.temperature,
                sim.activities,
                guest_update="incremental",
            ) as reference:
                for species, xyz in sim.entries():
                    reference.add_particle(species, xyz)
                energy = reference.total_energy()
            tracked = result["acceleration"]["cavity"]["tracked_energy_K"]
            error = max(abs(energy - sim.total_energy()), abs(energy - tracked))
            if not np.isfinite(error) or error > 1.0e-6 + abs(energy) * 1.0e-10:
                raise RuntimeError(f"Chain {i} energy discrepancy {error} K")
            errors.append(error)
            np.savez_compressed(
                output / f"{i}.npz", counts=counts, energies=result["energies_kelvin"]
            )
    wall = time.perf_counter() - start
    stats = chain_mean_interval(traces)
    production = results[0]["production_seconds"]  # All chains share this clock.
    report = dict(
        chains=width,
        seeds=seeds,
        **options,
        wall_s=wall,
        production_s=production,
        count_statistics=stats,
        ess_wall_s=stats["ess"] / wall,
        ess_production_s=stats["ess"] / production,
        max_energy_error_K=max(errors),
    )
    write_json(output / "summary.json", report)
    print(
        f"{width} chains, {wall:.3f} s, {report['ess_wall_s']:.2f} ESS/s, max error {max(errors):.3g} K"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chains", type=int, choices=(24, 96), default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.chains, args.output.resolve())
