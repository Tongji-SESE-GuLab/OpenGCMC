"""Isolate the cavity bias in four-chain methane simulations of IRMOF-1."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from poremc.cli import construct_case
from poremc.statistics import integrated_autocorrelation_time

HERE = Path(__file__).resolve().parent


def generate(deck, row, preload):
    deck["sampling"].update(seed=int(row["seed"]), grid_root_bias=float(row["bias"]))
    sampler, options, *_ = construct_case(deck)
    with sampler as sim:
        if preload:
            target = sim.activities.copy()
            phi = deck["reservoir"]["fugacity_coefficients"][0]
            sim.set_activities(target * (500 / (100 * phi)))
            sim.run(0, burnin=20000, record_energy=False)
            sim.set_activities(target)
        sim.run(0, burnin=options["burnin"], record_energy=False)
        before = sim.counters["insert"]
        counts, seconds = [], 0.0
        for _ in range(8):
            result = sim.run(200000, sample_every=5, record_energy=False)
            seconds += result["production_seconds"]
            counts.extend(result["counts"])
        after = sim.counters["insert"]
        return dict(
            bias=row["bias"],
            seed=row["seed"],
            steps=len(counts) * 5,
            production_s=seconds,
            insert_attempts=after["attempted"] - before["attempted"],
            insert_accepts=after["accepted"] - before["accepted"],
            tau_attempts=integrated_autocorrelation_time(np.ravel(counts)) * 5,
            mean_count=np.mean(counts),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rerun",
        type=Path,
        metavar="NEW_CSV",
        help="Resample and save new chain records",
    )
    args = parser.parse_args()
    with (HERE / "methane.csv").open() as f:
        records = list(csv.DictReader(f))
    if args.rerun:
        deck = json.loads(
            (HERE.parents[1] / "examples/dense/IRMOF-1_CH4.json").read_text()
        )
        with args.rerun.open("x", newline="") as f:
            records = [generate(deck, row, i % 4 >= 2) for i, row in enumerate(records)]
            writer = csv.DictWriter(f, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    for bias in (0.0, 0.95):
        rows = [r for r in records if float(r["bias"]) == bias]
        attempts = sum(int(r["steps"]) for r in rows)
        time = sum(float(r["production_s"]) for r in rows)
        acceptance = sum(int(r["insert_accepts"]) for r in rows) / sum(
            int(r["insert_attempts"]) for r in rows
        )
        tau = np.mean([float(r["tau_attempts"]) for r in rows])
        print(
            f"bias {bias:.2f}, insertion {100 * acceptance:.2f}%, {tau:.0f} attempts/ESS, {attempts / tau / time:.2f} ESS/s"
        )


if __name__ == "__main__":
    main()
