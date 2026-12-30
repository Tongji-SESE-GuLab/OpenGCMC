"""Recompute the eight matched timings and equivalence intervals from archived rows."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import t

from poremc.io import read_cif
from poremc.statistics import chain_mean_interval

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "examples" / "screen"
FEEDS = {"CO2/N2": 0.15, "CO2/CH4": 0.40, "C2H6/C2H4": 0.50, "SF6/N2": 0.10}
ENGINES = ("OpenGCMC", "RASPA3")
T95 = t.ppf(0.975, 3)  # Four independent chain means.


def read(name):
    with (HERE / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(actual, reference, label):
    require(
        math.isclose(actual, float(reference), rel_tol=1e-9, abs_tol=1e-10),
        f"{label}: {actual} differs from {reference}",
    )


def diagnostics(counts, mass, y):
    a, b = counts.mean(axis=(0, 1))
    require(min(a, b) > 0, "Selectivity needs both species")
    q = counts * (1000.0 / mass)
    qa, qb, total, contrast = [
        chain_mean_interval(v)
        for v in (
            q[:, :, 0],
            q[:, :, 1],
            counts.sum(axis=2),
            counts[:, :, 0] / a - counts[:, :, 1] / b,
        )
    ]

    def moments(x):
        u, v = x.mean(axis=(0, 1))
        require(min(u, v) > 0, "Both species must be sampled in each half")
        return np.array([u, v, np.log(u / v * (1 - y) / y)])

    first, second = np.split(q, 2, axis=1)
    drift = np.abs(moments(first) - moments(second))
    stats = (qa, qb, total, contrast)
    rhat = np.max([v["rank_split_rhat"] for v in stats])
    ess = np.min([v["ess"] for v in stats])
    se = np.array([qa["mcse"], qb["mcse"], contrast["mcse"]])
    passed = (
        rhat <= 1.01
        and ess >= 400
        and np.all(T95 * se <= [0.05, 0.05, np.log(1.15)])
        and np.all(drift <= [0.1, 0.1, np.log(1.25)])
    )
    mean = moments(q)
    return {
        "qA_mmol_g": mean[0],
        "qB_mmol_g": mean[1],
        "S": np.exp(mean[2]),
        "qA_se": se[0],
        "qB_se": se[1],
        "logS_se": se[2],
        "max_Rhat": rhat,
        "min_ESS": ess,
        "window_ok": bool(passed),
    }


def confirmed(first, last):
    """Two passing disjoint windows, with between-window drift within both bounds."""
    if not first["window_ok"] or not last["window_ok"]:
        return False
    for value, error, bound in (
        ("qA_mmol_g", "qA_se", 0.10),
        ("qB_mmol_g", "qB_se", 0.10),
        ("S", "logS_se", math.log(1.25)),
    ):
        transform = math.log if value == "S" else float
        shift = abs(transform(float(last[value])) - transform(float(first[value])))
        if shift > min(bound, 3 * math.hypot(float(last[error]), float(first[error]))):
            return False
    return True


def check_input(pair):
    case = pair["case"]
    deck = json.loads((MODELS / f"{case}.json").read_text())
    reservoir = deck["reservoir"]
    require("/".join(m["name"] for m in deck["species"]) == pair["feed"], case)
    same(float(deck["temperature_K"]), 298.15, case)
    same(float(reservoir["pressure_Pa"]), 1e5 * float(pair["pressure_bar"]), case)
    same(float(reservoir["mole_fractions"][0]), pair["yA"], case)
    same(float(reservoir["mole_fractions"][1]), 1 - float(pair["yA"]), case)
    pinned = {
        "driver",
        "sampling_mode",
        "trials",
        "grid_root_bias",
        "host_grid_mesh",
        "host_grid_steep",
        "rigid_proposal",
    }
    require(pinned.isdisjoint(deck["sampling"]), f"{case}: use the automatic defaults")
    charged = any(any(m["charge"]) for m in deck["species"])
    expected = ("64", "host-pose") if charged else ("32", "whole")
    require((pair["grid"], pair["proposal"]) == expected, case)


def check_run(pair, engine, segments, windows):
    key = (pair["case"], engine)
    parts = [r for r in segments if (r["case"], r["engine"]) == key]
    passed = [r for r in windows if (r["case"], r["engine"]) == key]
    passed.sort(key=lambda r: int(r["window"]))
    require(len(passed) == 2 and passed[-1]["equilibrated"] == "True", key)
    first, last = passed
    n = int(last["window"])
    require(int(first["window"]) == n - 1, key)
    # Every archived window fits one segment per chain, including initialization (0).
    ids = {(int(r["window"]), int(r["chain"])) for r in parts}
    require(
        len(ids) == len(parts)
        and ids == {(w, c) for w in range(n + 1) for c in range(1, 5)},
        key,
    )
    for part in parts:
        require(
            int(part["total_attempts"]) == int(part["cycles"]) * int(part["stride"])
            and int(part["part"]) == 0
            and float(part["wall_s"]) > 0,
            key,
        )
    seconds = math.fsum(float(r["wall_s"]) for r in parts)
    same(seconds, pair[engine + "_s"], key)
    y = float(pair["yA"])
    for row in passed:
        require(
            row["window_ok"] == "True"
            and float(row["max_Rhat"]) <= 1.01
            and float(row["min_ESS"]) >= 400,
            key,
        )
        for k in ("A", "B"):
            require(
                T95 * float(row[f"q{k}_se"]) <= 0.05
                and float(row[f"half_delta_{k}"]) <= 0.10,
                key,
            )
        require(
            T95 * float(row["logS_se"]) <= math.log(1.15)
            and float(row["half_S_factor"]) <= 1.25,
            key,
        )
        same(
            float(row["qA_mmol_g"]) / float(row["qB_mmol_g"]) * (1 - y) / y,
            row["S"],
            key,
        )
    require(confirmed(first, last), key)
    same(float(last["S"]), pair[engine + "_S"], key)
    return seconds, last


def check_replay(folder, pair, windows):
    """Recalculate both windows from raw count arrays and compare to the archived run."""
    case = pair["case"]
    archived = sorted(
        (row for row in windows if row["case"] == case and row["engine"] == "OpenGCMC"),
        key=lambda r: int(r["window"]),
    )
    with (folder / f"{case}.csv").open(newline="") as handle:
        saved = list(csv.DictReader(handle))
    require(
        len(saved) == len(archived) == 2, f"{case}: expected two production windows"
    )
    force_field = json.loads((MODELS / "framework.json").read_text())
    mass = read_cif(MODELS / "Co_TPT_TATBA.cif", force_field).mass_amu
    results = []
    errors = np.zeros(3)
    for w, (old, record) in enumerate(zip(archived, saved), start=1):
        key = (case, w)
        require(
            record["case"] == case and int(record["window"]) == int(old["window"]) == w,
            key,
        )
        with np.load(folder / f"{case}_{w}.npz", allow_pickle=False) as trace:
            counts = trace["counts"]
        require(counts.shape == (4, int(old["cycles"]), 2), key)
        require(np.issubdtype(counts.dtype, np.integer) and np.all(counts >= 0), key)
        stats = diagnostics(counts, mass, float(pair["yA"]))
        require(stats["window_ok"] and record["window_ok"] == "True", key)
        for field in stats.keys() - {"window_ok"}:
            same(stats[field], record[field], (key, field))
        delta = [abs(stats[f] - float(old[f])) for f in ("qA_mmol_g", "qB_mmol_g", "S")]
        errors = np.maximum(errors, delta)
        results.append(stats)
    require(
        confirmed(*results) and saved[-1]["confirmed"] == "True",
        f"{case}: unconfirmed replay",
    )
    return results[-1], errors


def check_equivalence(case, left, right):
    for k in ("qA", "qB"):
        diff = float(left[k + "_mmol_g"]) - float(right[k + "_mmol_g"])
        half = T95 * math.hypot(float(left[k + "_se"]), float(right[k + "_se"]))
        require(abs(diff) + half <= 0.1, f"{case} {k} equivalence")
    ratio = float(left["S"]) / float(right["S"])
    delta = T95 * math.hypot(float(left["logS_se"]), float(right["logS_se"]))
    require(
        abs(math.log(ratio)) + delta <= math.log(1.25),
        f"{case} selectivity equivalence",
    )
    return ratio, delta


def verify(replay=None, selected=None):
    pairs, segments, windows = map(read, ("pairs.csv", "segments.csv", "windows.csv"))
    expected = {(k, y, p) for k, y in FEEDS.items() for p in (0.1, 1.0)}
    require(
        len(pairs) == 8 and len({r["case"] for r in pairs}) == 8,
        "Expected eight distinct states",
    )
    require(
        {(r["feed"], float(r["yA"]), float(r["pressure_bar"])) for r in pairs}
        == expected,
        "Feed, fraction or pressure mismatch",
    )
    keys = {(row["case"], engine) for row in pairs for engine in ENGINES}
    for records in (segments, windows):
        require(
            {(r["case"], r["engine"]) for r in records} == keys,
            "Unexpected case or engine",
        )
    totals = [0.0, 0.0]
    ratios = []
    differences = []
    print("Archived timings       OpenGCMC    RASPA3   ratio")
    for pair in pairs:
        check_input(pair)
        (a, left), (b, right) = [check_run(pair, e, segments, windows) for e in ENGINES]
        ratio, delta = check_equivalence(pair["case"], left, right)
        if replay is not None and selected in (None, pair["case"]):
            result, errors = check_replay(replay, pair, windows)
            check_equivalence(pair["case"] + " replay vs RASPA3", result, right)
            differences.append(errors)
        for sign, tag in ((-1, "lo"), (1, "hi")):
            same(ratio * math.exp(sign * delta), pair[f"S_ratio_{tag}95"], pair["case"])
        same(b / a, pair["speedup"], pair["case"])
        ratios.append(b / a)
        totals[0] += a
        totals[1] += b
        print(f"{pair['case']:20} {a:9.2f} {b:9.2f} {b / a:6.2f}x")
    a, b = totals
    print(
        f"{len(segments)} segments, {len(pairs)} matched states, all equivalence checks passed"
    )
    print(
        f"OpenGCMC {a:.2f} s, RASPA3 {b:.2f} s, ratio of totals {b / a:.2f}x, median {median(ratios):.2f}x"
    )

    if replay is not None:
        require(len(differences) == (1 if selected else 8), "Incomplete replay")
        qa, qb, selectivity = np.max(differences, axis=0)
        print(
            f"Replay: {len(differences)} states confirmed and equivalent to archived RASPA3. "
            f"Max absolute changes vs archived OpenGCMC over both windows: "
            f"qA={qa:.4g}, qB={qb:.4g} mmol/g, S={selectivity:.4g}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", type=Path, help="Also verify the saved OpenGCMC trajectories"
    )
    parser.add_argument(
        "--case",
        choices=[p["case"] for p in read("pairs.csv")],
        help="Check one replayed state against the complete timing archive",
    )
    args = parser.parse_args()
    if args.case and not args.replay:
        parser.error("--case requires --replay")
    verify(args.replay, args.case)
