"""Select a frozen CPU reference grid using separate pilot chains."""

from copy import deepcopy
import math
from numbers import Integral, Real
from time import perf_counter

import numpy as np
from scipy.stats import qmc

from .cli import clean_json, construct_case
from .fast import _normalize_host_grid_adaptive
from .statistics import chain_mean_interval


_REFERENCE = {"mesh": [64, 64, 64]}
_DEFAULTS = (
    {"mesh": 32},
    {"mesh": 16, "adaptive": {"layout": "hybrid", "max_depth": 2, "tolerance_K": 25.}},
)
_COUNTERS = ("stage1_evaluated", "stage1_passed", "stage2_accepted", "exact_evaluations")
_MIN_PILOT_ESS = 25.
_MAX_PILOT_RHAT = 1.20


def _integer(value, name, minimum, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < minimum or (maximum is not None and value > maximum)):
        raise ValueError(f"invalid {name}")
    return int(value)


def _positive(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0.):
        raise ValueError(f"invalid {name}")
    return float(value)


def _candidate_decks(config, candidates):
    capped_reference = float(config["sampling"].get("host_grid_cap", 1e5)) != 0.
    if candidates is None:
        candidates = tuple(row for row in _DEFAULTS if capped_reference or "adaptive" not in row)
    if not isinstance(candidates, (list, tuple)):
        raise ValueError("grid candidates must be a sequence of objects with mesh and optional adaptive")
    result = []
    is_ewald = config.get("potential", {}).get("coulomb", "none") == "ewald"
    for row in (_REFERENCE, *candidates):
        if not isinstance(row, dict) or "mesh" not in row or row.keys() - {"mesh", "adaptive"}:
            raise ValueError("each grid candidate needs mesh and may include adaptive")
        mesh = row["mesh"]
        if isinstance(mesh, Integral):
            mesh = [mesh] * 3
        if not isinstance(mesh, (tuple, list)) or len(mesh) != 3:
            raise ValueError("candidate mesh must be an integer or a three-axis list")
        mesh = [_integer(n, "candidate mesh dimension", 4) for n in mesh]
        if is_ewald and any(n < 8 or n & (n - 1) for n in mesh):
            raise ValueError("Ewald candidates require power-of-two mesh dimensions of at least 8")
        adaptive = _normalize_host_grid_adaptive(row.get("adaptive"))
        if adaptive and not capped_reference:
            raise ValueError("adaptive grid candidates require a positive host_grid_cap")
        scale = 1 << adaptive["max_depth"] if adaptive else 1
        if math.prod(n * scale for n in mesh) > 256**3:
            raise ValueError("candidate exceeds the 256^3 finest-grid node limit")
        spec = {"mesh": mesh}
        if adaptive:
            spec["adaptive"] = adaptive
        if spec not in result:
            result.append(spec)
    return result


def _with_grid(config, candidate, *, pilot=False):
    deck = deepcopy(config)
    sampling = deck["sampling"]
    sampling["host_grid_mesh"] = candidate["mesh"].copy()
    sampling.pop("host_grid_adaptive", None)
    adaptive = candidate.get("adaptive")
    if adaptive:
        sampling["host_grid_adaptive"] = adaptive.copy()
    if pilot or adaptive:
        sampling.pop("host_grid_cache", None)
        sampling.pop("host_field_cache", None)
    if pilot and deck.get("root_bias"):
        deck["root_bias"].pop("cache_dir", None)
    return deck


def _unique_sites(sim):
    sites = {}
    for component, species in enumerate(sim.species):
        for site, values in enumerate(zip(species.sigma, species.epsilon, species.charge)):
            sites.setdefault(tuple(values), (component, site, species.name))
    return list(sites.values())


def _field_errors(sim, probes, sites, direct, reference, ratio):
    out = []
    for i, ((component, site, name), exact) in enumerate(zip(sites, direct)):
        estimated = sim.host_site_energies(probes, species=component, site=site, reference=True)
        accessible = np.isfinite(exact) & (exact <= 10. * sim.temperature)
        predicted_accessible = np.isfinite(estimated) & (estimated <= 10. * sim.temperature)
        row = {
            "species": name, "component": component, "site": site,
            "accessible_points": int(accessible.sum()),
            "false_open_points": int((~accessible & predicted_accessible).sum()),
            "false_blocked_points": int((accessible & ~predicted_accessible).sum()),
            "thermal_rmse_K": None, "accessible_p95_K": None, "thermal_probe_ess": None,
            "thermal_rmse_limit_K": None, "passed": False,
        }
        if accessible.any() and np.isfinite(estimated[accessible]).all():
            ex = exact[accessible]
            weights = np.exp(-(ex - ex.min()) / sim.temperature)
            delta = estimated[accessible] - ex
            rms = float(np.sqrt(np.average(delta * delta, weights=weights)))
            limit = rms * ratio if reference is None else reference[i]["thermal_rmse_limit_K"]
            row.update(
                thermal_rmse_K=rms, thermal_rmse_limit_K=limit,
                accessible_p95_K=float(np.quantile(np.abs(delta), .95)),
                thermal_probe_ess=float(weights.sum() ** 2 / np.dot(weights, weights)),
                passed=limit is not None and rms <= limit + 1e-10,
            )
        out.append(row)
    return out


def _pilot_observables(counts, names, activities, thresholds, seconds):
    answer = {}
    ratios = []
    for i, (name, activity, target) in enumerate(zip(names, activities, thresholds)):
        if activity == 0:
            answer[name] = {"active": False, "target_count_mcse": target, "pilot_supported": True}
            continue
        stats = chain_mean_interval(counts[:, :, i])
        mcse, ess, rhat = (stats[key] for key in ("mcse", "ess", "rank_split_rhat"))
        supported = all(map(math.isfinite, (mcse, ess, rhat))) and ess >= _MIN_PILOT_ESS and rhat <= _MAX_PILOT_RHAT
        scale = mcse / target
        forecast = scale * scale
        answer[name] = {
            **stats, "active": True, "target_count_mcse": target,
            "ess_per_second": ess / seconds if seconds > 0 else math.nan,
            "pilot_supported": supported, "projected_production_multiplier": forecast,
        }
        if supported and math.isfinite(forecast):
            ratios.append(forecast)
    active = sum(activity > 0 for activity in activities)
    multiplier = max(1., *ratios) if active and len(ratios) == active else None
    return answer, multiplier


def tune_host_grid(config, base_directory=".", *, candidates=None, seed=20261209,
                   pilot_steps=20000, burnin=2000, sample_every=20, replicas=4,
                   count_mcse=0.2, field_ratio=1.05, probe_points=1024):
    """Return a production deck and a grid decision supported by cold pilots.

    Pilots run serially, use matched replica seeds across candidates and do not
    contribute samples or final configurations to the production input.
    """
    sampling = config.get("sampling", {})
    if (sampling.get("driver") != "cpp" or sampling.get("sampling_mode") != "delayed"
            or sampling.get("reciprocal_method", "direct") != "direct"
            or sampling.get("reciprocal_backend", "cpu") != "cpu"
            or sampling.get("short_range_backend", "cpu") != "cpu"):
        raise ValueError("grid tuning requires the C++ CPU direct backend with delayed sampling")
    seed = _integer(seed, "tuning seed", 0, 2**64-1)
    production_seed = _integer(sampling.get("seed", 12345), "production seed", 0, 2**64-1)
    pilot_steps = _integer(pilot_steps, "pilot steps", 4)
    sample_every = _integer(sample_every, "sample interval", 1)
    burnin = _integer(burnin, "pilot burn-in", 0)
    replicas = _integer(replicas, "pilot replicas", 2)
    probe_points = _integer(probe_points, "probe points", 16)
    if pilot_steps // sample_every < 4:
        raise ValueError("the pilot must save at least four draws per replica")
    field_ratio = _positive(field_ratio, "field RMSE ratio")
    n_species = len(config["species"])
    if isinstance(count_mcse, (list, tuple)):
        if len(count_mcse) != n_species:
            raise ValueError("specify one count MCSE target per species")
        thresholds = [_positive(t, "count MCSE target") for t in count_mcse]
    else:
        thresholds = [_positive(count_mcse, "count MCSE target")] * n_species
    specs = _candidate_decks(config, candidates)

    probe_sequence, pilot_sequence = np.random.SeedSequence(seed).spawn(2)
    probe_rng = int(probe_sequence.generate_state(1)[0])
    fraction = qmc.Sobol(3, scramble=True, seed=probe_rng).random_base2((probe_points - 1).bit_length())[:probe_points]
    pilot_rng = np.random.default_rng(pilot_sequence)
    seeds = []
    while len(seeds) < replicas:
        trial = int(pilot_rng.integers(0, 2**64, dtype=np.uint64))
        if trial != production_seed and trial not in seeds:
            seeds.append(trial)

    started = perf_counter()
    candidates_report = []
    reference_errors = direct = points = sites = names = activities = None
    for candidate in specs:
        cold = _with_grid(config, candidate, pilot=True)
        times, warm_times, production_times, traces, starts = [], [], [], [], []
        counters = dict.fromkeys(_COUNTERS, 0)
        errors = []
        field_profile = None
        for replica, pilot_seed in enumerate(seeds):
            pilot = deepcopy(cold)
            pilot["sampling"]["seed"] = pilot_seed
            preload = replica % 2 == 1 and bool(cold.get("initial_particles"))
            if not preload:
                pilot["initial_particles"] = []
            timer = perf_counter()
            sim = construct_case(pilot, base_directory)[0]
            times.append(perf_counter() - timer)
            with sim:
                grid_profile = sim.acceleration_profile.get("host_grid", {})
                if replica == 0:
                    field_profile = grid_profile
                    if direct is None:
                        points = fraction @ sim.cell
                        sites = _unique_sites(sim)
                        direct = [sim.host_site_energies(points, species=component, site=site)
                                  for component, site, _ in sites]
                        names = [species.name for species in sim.species]
                        activities = sim.activities.tolist()
                    errors = _field_errors(sim, points, sites, direct, reference_errors, field_ratio)
                    if reference_errors is None:
                        reference_errors = errors
                    if not all(row["passed"] for row in errors):
                        break
                starts.append({
                    "seed": pilot_seed, "preloaded": preload, "initial_counts": sim.counts.tolist(),
                    "cold_setup_s": times[-1], "host_field_work_s": grid_profile.get("real_space_field_seconds"),
                })
                warm = sim.run(steps=0, burnin=burnin, record_energy=False)
                warm_times.append(warm["elapsed_seconds"])
                before = sim.acceleration_profile
                result = sim.run(pilot_steps, sample_every=sample_every, record_energy=False)
                after = sim.acceleration_profile
                production_times.append(result["production_seconds"])
                traces.append(result["counts"])
                for counter in counters:
                    counters[counter] += after[counter] - before[counter]

        field_pass = all(row["passed"] for row in errors)
        measured_production = float(sum(production_times))
        report = {
            "candidate": candidate, "field_errors": errors, "field_pass": field_pass,
            "first_host_grid_profile": field_profile,
            "pilot_pass": False, "reason": "field_gate_failed" if not field_pass else "inadequate_count_diagnostics",
            "cold_setup_s": float(sum(times)), "warmup_s": float(sum(warm_times)),
            "production_s": measured_production, "replicas": starts, "stage_counts": counters,
            "stage1_pass_rate": None, "stage2_acceptance_given_pass": None,
            "exact_evaluations_per_attempt": None, "observables": {}, "projected_serial_wall_s": None,
        }
        if field_pass and len(traces) == replicas:
            first, passed = counters["stage1_evaluated"], counters["stage1_passed"]
            observables, multiplier = _pilot_observables(
                np.asarray(traces), names, activities, thresholds, measured_production,
            )
            report.update(
                stage1_pass_rate=passed / first if first else None,
                stage2_acceptance_given_pass=counters["stage2_accepted"] / passed if passed else None,
                exact_evaluations_per_attempt=counters["exact_evaluations"] / (replicas * pilot_steps),
                observables=observables,
            )
            if multiplier is not None and measured_production > 0.:
                projected = report["cold_setup_s"] + report["warmup_s"] + measured_production * multiplier
                if math.isfinite(projected):
                    report.update(pilot_pass=True, reason="eligible", projected_serial_wall_s=projected)
        candidates_report.append(report)

    qualified = [row for row in candidates_report if row["pilot_pass"]]
    chosen = min(qualified, key=lambda row: row["projected_serial_wall_s"]) if qualified else candidates_report[0]
    report = {
        "status": "selected" if qualified else "fallback",
        "selected": chosen["candidate"], "reference": specs[0], "candidates": candidates_report,
        "pilot": {
            "seed": seed, "replica_seeds": seeds, "production_seed": production_seed,
            "replicas": replicas, "attempts_per_replica": pilot_steps, "burnin_per_replica": burnin,
            "sample_every": sample_every, "count_mcse": dict(zip(names, thresholds)),
            "probe_points": probe_points, "probe_seed": probe_rng,
            "accessible_host_energy_kBT": 10., "thermal_rmse_ratio": field_ratio,
            "minimum_count_ess": _MIN_PILOT_ESS, "maximum_rank_split_rhat": _MAX_PILOT_RHAT,
            "objective": "sum of cold build and warm-up time plus serial pilot production time "
                         "times max(1, max_j((MCSE_j/target_j)^2))",
        },
        "pilot_wall_s": perf_counter() - started,
    }
    return _with_grid(config, chosen["candidate"]), clean_json(report)
