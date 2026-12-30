"""Measure mixing across an activity ladder in a fixed binary adsorption model."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from poremc.cli import construct_case
from poremc.ensembles import GrandCanonicalReplicaExchange
from poremc.fast import FastGCMC
from poremc.scheduling import _point_summary, _publish


def run_ladder(path, pressures, seed, cache, warmup, rounds, steps, energy_audit=False):
    config = json.loads(path.read_text())
    config["reservoir"]["pressure_Pa"] = pressures[0]
    config.setdefault("sampling", {})["host_field_cache"] = str(cache)
    config["sampling"]["seed"] = seed
    start = time.perf_counter()
    first, _, host, _, _ = construct_case(config, path.parent)
    records = [
        {
            "counts": [],
            "production_seconds": 0.0,
            "setup_seconds": 0.0,
            "framework_mass_amu": host.mass_amu,
            "species_order": [m.name for m in first.species],
        }
        for _ in pressures
    ]
    endpoints = []
    snapshot_seconds = 0.0
    with ExitStack() as stack:
        walkers = [stack.enter_context(first)]
        for i, pressure in enumerate(pressures[1:], 1):
            walkers.append(
                stack.enter_context(
                    FastGCMC(
                        first.species,
                        first.potential,
                        first.cell,
                        first.temperature,
                        first.activities * (pressure / pressures[0]),
                        seed=seed + i,
                        trials=first.trials,
                        **first._acceleration_options(),
                    )
                )
            )
        rex = GrandCanonicalReplicaExchange(walkers, seed=seed + 101)
        for _ in range(warmup):
            rex.advance(steps, sample_every=config["sampling"]["sample_every"])
        visited = [0] * len(walkers)
        round_trips = 0
        for _ in range(rounds):
            batch = rex.advance(steps, sample_every=config["sampling"]["sample_every"])
            for record, result in zip(records, batch):
                record["counts"].extend(result["counts"])
                record["production_seconds"] += result["production_seconds"]
            low, high = rex.occupants[0], rex.occupants[-1]
            if visited[high] == 1:
                visited[high] = 2
            if visited[low] == 2:
                round_trips += 1
            visited[low] = 1
        if energy_audit:
            snapshot_start = time.perf_counter()
            for label, walker in enumerate(rex.occupants):
                sim = walkers[walker]
                endpoints.append(
                    dict(
                        label=label,
                        pressure_Pa=pressures[label],
                        walker=walker,
                        native_K=sim.total_energy(),
                        entries=[(sid, x.tolist()) for sid, x in sim.entries()],
                    )
                )
            snapshot_seconds = time.perf_counter() - snapshot_start
    return {
        "seed": seed,
        "records": records,
        "attempts": rex.attempts.tolist(),
        "accepted": rex.accepts.tolist(),
        "round_trips": round_trips,
        "wall_s": time.perf_counter() - start - snapshot_seconds,
        "endpoint_snapshot_seconds": snapshot_seconds,
        "endpoints": endpoints,
    }


def audit_ladders(args, results):
    from mfi_energy import MFIEnergy, energy_record

    config = json.loads(args.input.read_text())
    config["sampling"].update(sampling_mode="exact", grid_root_bias=0.0)
    sim, *_ = construct_case(config, args.input.parent)
    with sim:
        oracle = MFIEnergy(sim.potential)
        rows = [
            dict(
                endpoint,
                seed=result["seed"],
                **energy_record(
                    oracle, endpoint["entries"], endpoint["native_K"], sim.temperature
                ),
            )
            for result in results
            for endpoint in result["endpoints"]
        ]
    expected_endpoints = args.ladders * len(args.pressure_pa)
    passed = len(rows) == expected_endpoints and all(row["passed"] for row in rows)
    endpoints = args.output.with_name(args.output.stem + "_endpoints.json")
    _publish(
        endpoints,
        dict(
            passed=passed,
            full_signed_modes=len(oracle.k),
            endpoints=len(rows),
            maximum_absolute_error_K=max(r["absolute_error_K"] for r in rows),
            maximum_absolute_error_kBT_per_guest=max(
                r["absolute_error_kBT_per_guest"] for r in rows
            ),
            records=rows,
        ),
    )
    if not passed:
        raise RuntimeError(f"MFI endpoint energy audit failed. See {endpoints}.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument(
        "--pressure-pa",
        type=float,
        nargs="+",
        default=[
            2500,
            5000,
            10000,
            20000,
            40000,
            65000,
            100000,
            160000,
            250000,
            360000,
            500000,
        ],
    )
    p.add_argument("--ladders", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rounds", type=int, default=900)
    p.add_argument("--burnin-rounds", type=int, default=100)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=718631)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--energy-audit", action="store_true")
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        p.error("Choose a new output file")
    bulk = json.loads(a.input.read_text())["reservoir"]
    start = time.perf_counter()

    def one(i):
        seed = int(np.random.SeedSequence([a.seed, i]).generate_state(1)[0])
        result = run_ladder(
            a.input,
            a.pressure_pa,
            seed,
            a.cache.resolve(),
            a.burnin_rounds,
            a.rounds,
            a.steps,
            a.energy_audit,
        )
        print(
            f"Ladder {i + 1}/{a.ladders}, round trips {result['round_trips']}",
            flush=True,
        )
        return result

    with ThreadPoolExecutor(a.workers) as pool:
        results = list(pool.map(one, range(a.ladders)))
    wall = time.perf_counter() - start
    points = [
        _point_summary(
            {**bulk, "pressure_Pa": pressure},
            [[r["records"][j]] for r in results],
            dict(count_mcse=0.20, log_selectivity_mcse=0.10),
        )
        for j, pressure in enumerate(a.pressure_pa)
    ]
    raw = a.output.with_name(a.output.stem + "_counts.npz")
    counts = np.asarray(
        [[p["counts"] for p in r["records"]] for r in results], dtype=np.int32
    )
    np.savez_compressed(
        raw,
        pressures_Pa=a.pressure_pa,
        seeds=[r["seed"] for r in results],
        counts=counts,
    )
    report = {
        "points": points,
        "workers": a.workers,
        "rounds": a.rounds,
        "burnin_rounds": a.burnin_rounds,
        "steps_per_round": a.steps,
        "wall_s": wall,
        "root_seed": a.seed,
        "wall_includes_endpoint_snapshots": a.energy_audit,
        "ladders": [
            {k: v for k, v in r.items() if k not in ("endpoints", "records")}
            for r in results
        ],
    }
    _publish(a.output, report)
    if a.energy_audit:
        audit_ladders(a, results)


if __name__ == "__main__":
    main()
