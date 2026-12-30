"""Calculate precision trajectories, efficiency, and correction counters."""

import argparse
import csv
import json
import math
import os
from pathlib import Path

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
from poremc.cli import clean_json
from poremc.statistics import chain_mean_interval


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(clean_json(records))


def finite(value):
    return math.isfinite(value)


def summarize_observables(counts, fractions):
    stats = {
        "CO2": chain_mean_interval(counts[:, :, 0]),
        "CH4": chain_mean_interval(counts[:, :, 1]),
        "total": chain_mean_interval(counts.sum(axis=2)),
    }
    a, b = counts.mean(axis=(0, 1))
    if not (a > 0 and b > 0):
        raise ValueError("No samples for a selectivity confidence interval.")
    log_s = math.log(a / b) - math.log(fractions[0] / fractions[1])
    influence = counts[:, :, 0] / a - counts[:, :, 1] / b
    stats["logS"] = chain_mean_interval(influence + log_s)
    return stats


def precision_pass(stats, protocol):
    keys = ("CO2", "CH4", "logS")
    thresholds = (
        protocol["count_mcse_threshold"],
        protocol["count_mcse_threshold"],
        protocol["log_selectivity_mcse_threshold"],
    )
    return all(
        metric["mcse"] <= threshold
        and metric["rank_split_rhat"] < protocol["rhat_threshold_exclusive"]
        and metric["ess"] >= protocol["min_ess"]
        for metric, threshold in zip(
            (stats[key] for key in keys), thresholds, strict=True
        )
    )


def load(path):
    return json.loads(path.read_text())


def stage_totals(mode, data):
    counters = [c for chain in data for c in chain["correction_counters"].values()]
    stage_one = None
    proceed = None
    exact = None
    accepted = None
    if mode != "exact":
        proposals_key = (
            "stage1_evaluated" if mode == "delayed" else "reference_proposals"
        )
        proceed_key = (
            "stage1_passed" if mode == "delayed" else "proposals_reaching_exact"
        )
        accepts_key = "stage2_accepted" if mode == "delayed" else "accepted"
        stage_one = sum(c[proposals_key] for c in counters)
        proceed = sum(c[proceed_key] for c in counters)
        exact = sum(c["exact_evaluations"] for c in counters)
        accepted = sum(c[accepts_key] for c in counters)
    return {
        "reference_proposals_evaluated": stage_one,
        "reference_proposals_reaching_correction": proceed,
        "target_correction_evaluations": exact,
        "reference_proposals_accepted": accepted,
        "correction_reach_fraction": proceed / stage_one if stage_one else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    path = parser.parse_args().results
    protocol = load(path / "protocol.json")
    fractions = load(path / "input.json")["reservoir"]["mole_fractions"]
    seeds = [seed for seed, _ in protocol["schedule"]]
    modes = protocol["schedule"][0][1]
    nchunks = protocol["production_steps"] // protocol["chunk_steps"]
    nconfirm = protocol["cumulative_confirmations"]
    chunk_draws = protocol["chunk_steps"] // protocol["sample_every"]
    full_attempts = protocol["production_steps"] * len(seeds)
    timing_records = []
    summary = []
    trajectory = []
    metric_records = []
    moves = []
    for mode in modes:
        chains = [load(path / f"{mode}_{seed}.json") for seed in seeds]
        assert len({chain["physics_id"] for chain in chains}) == 1
        assert all(chain["species"] == ["CO2", "CH4"] for chain in chains)
        started = sum(row["setup_seconds"] + row["burnin_seconds"] for row in chains)
        totals = np.zeros(nchunks)
        counts = []
        for row in chains:
            totals += np.cumsum(row["chunk_production_seconds"])
            row_prod = sum(row["chunk_production_seconds"])
            host_grid = row["host_grid"] or {}
            timing_records.append(
                {
                    "mode": mode,
                    "seed": row["seed"],
                    "setup_seconds": row["setup_seconds"],
                    "burnin_seconds": row["burnin_seconds"],
                    "production_seconds": row_prod,
                    "attempts_per_second": protocol["production_steps"] / row_prod,
                    "raw_field_builds": host_grid.get("raw_field_builds"),
                    "raw_field_loads": host_grid.get("raw_field_loads"),
                }
            )
            with np.load(path / f"{mode}_{row['seed']}.npz", allow_pickle=False) as f:
                counts.append(f["counts"])
            for move, values in row["production_moves"].items():
                correction = row["correction_counters"].get(move, {})
                moves.append(
                    {
                        "mode": mode,
                        "seed": row["seed"],
                        "move": move,
                        **values,
                        "reference_proposals": correction.get(
                            "reference_proposals", correction.get("stage1_evaluated")
                        ),
                        "reaching_correction": correction.get(
                            "proposals_reaching_exact", correction.get("stage1_passed")
                        ),
                        "correction_evaluations": correction.get("exact_evaluations"),
                        "accepted_after_correction": correction.get(
                            "accepted", correction.get("stage2_accepted")
                        ),
                    }
                )
        counts = np.asarray(counts)
        confirmations = 0
        precision_time = None
        precision_attempts = None
        for i in range(1, nchunks + 1):
            attempts_per_chain = i * protocol["chunk_steps"]
            stats = summarize_observables(counts[:, : i * chunk_draws], fractions)
            passed = precision_pass(stats, protocol)
            confirmations = confirmations + 1 if passed else 0
            if confirmations == nconfirm and precision_time is None:
                precision_time = started + totals[i - 1]
                precision_attempts = attempts_per_chain
            trajectory.append(
                {
                    "mode": mode,
                    "production_attempts_per_chain": attempts_per_chain,
                    "production_seconds": totals[i - 1],
                    "elapsed_seconds": started + totals[i - 1],
                    "passed": passed,
                    "consecutive_passes": confirmations,
                    **{
                        f"{observable}_{key}": result[key]
                        for observable, result in stats.items()
                        for key in ("mean", "mcse", "rank_split_rhat", "ess")
                    },
                }
            )
        for metric, row in stats.items():
            charge = (
                {} if metric == "logS" else {"unit": "molecules per simulation box"}
            )
            metric_records.append(
                {
                    "mode": mode,
                    "observable": metric,
                    "mean": row["mean"],
                    "mcse": row["mcse"],
                    "ci95_low": row["ci95"][0],
                    "ci95_high": row["ci95"][1],
                    "rank_split_rhat": row["rank_split_rhat"],
                    "ess": row["ess"],
                    "ess_per_production_second": row["ess"] / totals[-1],
                    "attempts_per_ess": full_attempts / row["ess"]
                    if finite(row["ess"])
                    else None,
                    "unit": charge.get("unit", "dimensionless"),
                },
            )
        summary.append(
            {
                "mode": mode,
                "n_chains": len(seeds),
                "attempts": full_attempts,
                "setup_seconds": sum(row["setup_seconds"] for row in chains),
                "burnin_seconds": sum(row["burnin_seconds"] for row in chains),
                "production_seconds": totals[-1],
                "elapsed_seconds": started + totals[-1],
                "attempts_per_second": full_attempts / totals[-1],
                "total_ess_per_second": stats["total"]["ess"] / totals[-1],
                "logS_ess_per_second": stats["logS"]["ess"] / totals[-1],
                "total_attempts_per_ess": full_attempts / stats["total"]["ess"],
                "logS_attempts_per_ess": full_attempts / stats["logS"]["ess"],
                "CO2_count": stats["CO2"]["mean"],
                "CO2_count_mcse": stats["CO2"]["mcse"],
                "CH4_count": stats["CH4"]["mean"],
                "CH4_count_mcse": stats["CH4"]["mcse"],
                "selectivity": math.exp(stats["logS"]["mean"]),
                "selectivity_low95": math.exp(stats["logS"]["ci95"][0]),
                "selectivity_high95": math.exp(stats["logS"]["ci95"][1]),
                "precision_pass_final": passed,
                "precision_time_seconds": precision_time,
                "precision_production_attempts_per_chain": precision_attempts,
                **stage_totals(mode, chains),
            }
        )
    summary_by_mode = {row["mode"]: row for row in summary}
    baseline = summary_by_mode["exact"]
    for row in summary:
        row["attempt_rate_ratio_vs_exact"] = (
            row["attempts_per_second"] / baseline["attempts_per_second"]
        )
        row["total_count_ess_rate_ratio_vs_exact"] = (
            row["total_ess_per_second"] / baseline["total_ess_per_second"]
        )
        row["logS_ess_rate_ratio_vs_exact"] = (
            row["logS_ess_per_second"] / baseline["logS_ess_per_second"]
        )
        row["time_to_precision_speedup_vs_exact"] = (
            baseline["precision_time_seconds"] / row["precision_time_seconds"]
            if baseline["precision_time_seconds"] and row["precision_time_seconds"]
            else None
        )
    write_csv(path / "summary.csv", summary)
    write_csv(path / "precision_trajectory.csv", trajectory)
    write_csv(path / "chain_times.csv", timing_records)
    write_csv(path / "observables.csv", metric_records)
    write_csv(path / "move_counters.csv", moves)
    print(json.dumps(clean_json(summary), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
