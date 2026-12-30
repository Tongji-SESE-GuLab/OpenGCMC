"""Run the published feed set with the archived OpenGCMC seeds and window lengths."""

import argparse
import csv
import json
import os
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
from verify import MODELS, confirmed, diagnostics, read, require

from poremc.cli import construct_case


def segment(pair, row, particles, cache):
    deck = json.loads((MODELS / (pair["case"] + ".json")).read_text())
    chain, window = int(row["chain"]), int(row["window"])
    # Deplete B on chain 3 and A on chain 4 during initialization only.
    if window == 0 and chain in (3, 4):
        deck["reservoir"]["fugacity_coefficients"][4 - chain] *= 0.01
    stride = 2 * max(20, len(particles))
    require(
        stride == int(row["stride"]),
        f"Unexpected starting count for {pair['case']}, window {window}, chain {chain}",
    )
    deck["initial_particles"] = particles
    deck["sampling"].update(seed=int(row["seed"]), host_field_cache=str(cache))
    simulation, _, host, _, _ = construct_case(deck, MODELS)
    with simulation as sim:
        require(
            sim.sampling_mode == "delayed" and sim.grid_root_bias == 0.6,
            "Expected delayed acceptance",
        )
        require(
            all(np.all(k == 10) for k in sim.trials), "Expected K = 10 for both species"
        )
        require(
            sim.rigid_proposal == pair["proposal"]
            and sim.host_grid_mesh == (int(pair["grid"]),) * 3,
            "Unexpected proposal or grid",
        )
        require(
            sim.host_grid_steep == ("linear" if pair["grid"] == "64" else "boltzmann"),
            "Unexpected steep-region interpolation",
        )
        result = sim.run(
            stride * int(row["cycles"]), sample_every=stride, record_energy=False
        )
        state = [
            {"species": i, "positions_A": xyz.tolist()} for i, xyz in sim.entries()
        ]
        return np.asarray(result["counts"]), state, host.mass_amu


def run(pair, output, rows):
    case = pair["case"]
    state = {i: [] for i in range(1, 5)}
    summaries = []
    for w in range(3):
        block = [
            r
            for r in rows
            if r["case"] == case and int(r["window"]) == w and r["engine"] == "OpenGCMC"
        ]
        require(
            len(block) == 4 and {int(r["chain"]) for r in block} == set(state),
            "Missing or duplicate chains",
        )
        traces = []
        for r in sorted(block, key=lambda r: int(r["chain"])):
            i = int(r["chain"])
            counts, state[i], mass = segment(pair, r, state[i], output / "fields")
            traces.append(counts)
        print(f"{case} window {w} complete", flush=True)
        if w:
            counts = np.stack(traces)
            np.savez_compressed(output / f"{case}_{w}.npz", counts=counts)
            result = diagnostics(counts, mass, float(pair["yA"]))
            result.update(
                case=case,
                window=w,
                confirmed=w == 2 and confirmed(summaries[0], result),
            )
            summaries.append(result)
    with (output / (case + ".csv")).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    last = summaries[-1]
    print(
        f"{case}: S={last['S']:.6f}, max Rhat={last['max_Rhat']:.5f}, min ESS={last['min_ESS']:.0f}, confirmed={last['confirmed']}",
        flush=True,
    )
    return summaries[-1]["confirmed"]


def main():
    pairs = read("pairs.csv")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[p["case"] for p in pairs])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = read("segments.csv")
    failed = [
        p["case"]
        for p in pairs
        if (not args.case or args.case == p["case"]) and not run(p, output, rows)
    ]
    if failed:
        raise SystemExit("Archived budget did not confirm: " + ", ".join(failed))


if __name__ == "__main__":
    main()
