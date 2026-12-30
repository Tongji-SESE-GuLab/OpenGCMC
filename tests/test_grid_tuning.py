"""Verify pilot isolation, fallback selection, and the frozen deck's CLI path."""

import json
from pathlib import Path

import pytest

from poremc.cli import construct_case, main
from poremc.grid_tuning import tune_host_grid


def _case(activity=4e-4):
    return {
        "temperature_K": 300., "cell_A": [20., 20., 20.],
        "species": [{"name": "ideal", "sigma": [0.], "epsilon": [0.]}],
        "potential": {"kind": "classical", "coulomb": "none", "cutoff_A": 8.},
        "reservoir": {"activities_A3_inverse": [activity]},
        "sampling": {"driver": "cpp", "sampling_mode": "delayed", "steps": 200,
                     "burnin": 20, "sample_every": 10, "seed": 2222, "trials": 1},
    }


def test_grid_tuning_ranks_supported_pilots_with_separate_seeds():
    config = _case()
    init = [{"species": 0, "positions_A": [[1., 2., 3.]]}]
    config["initial_particles"] = init
    frozen, report = tune_host_grid(
        config, candidates=[{"mesh": 4}], seed=2222, probe_points=32,
        replicas=4, pilot_steps=2400, sample_every=10, burnin=100, count_mcse=.15,
    )
    assert report["status"] == "selected"
    eligible = [row for row in report["candidates"] if row["pilot_pass"]]
    assert len(eligible) == 2
    assert report["selected"] == min(eligible, key=lambda row: row["projected_serial_wall_s"])["candidate"]
    seeds = report["pilot"]["replica_seeds"]
    assert len(set(seeds)) == 4 and config["sampling"]["seed"] not in seeds
    for row in eligible:
        assert [r["seed"] for r in row["replicas"]] == seeds
        assert [r["initial_counts"][0] for r in row["replicas"]] == [0, 1, 0, 1]
        assert row["observables"]["ideal"]["ess_per_second"] > 0
    assert frozen["sampling"]["seed"] == 2222
    assert frozen["initial_particles"] == init
    assert frozen["reservoir"] == config["reservoir"]
    assert "host_grid_mesh" not in config["sampling"]


def test_grid_tuning_constant_pilot_falls_back():
    frozen, report = tune_host_grid(_case(0.), candidates=[{"mesh": 4}], probe_points=16,
                                    replicas=2, pilot_steps=40, sample_every=5, burnin=0)
    assert report["status"] == "fallback"
    assert frozen["sampling"]["host_grid_mesh"] == [64, 64, 64]
    assert all(r["projected_serial_wall_s"] is None for r in report["candidates"])


def test_uncapped_tuning_default_keeps_legal_regular_candidates():
    config = _case(0.)
    config["sampling"]["host_grid_cap"] = 0.
    _, report = tune_host_grid(config, replicas=2, pilot_steps=40, sample_every=5,
                               burnin=0, probe_points=16)
    assert [row["candidate"] for row in report["candidates"]] == [
        {"mesh": [64, 64, 64]}, {"mesh": [32, 32, 32]},
    ]
    with pytest.raises(ValueError, match="adaptive grid candidates require a positive host_grid_cap"):
        tune_host_grid(config, candidates=[{
            "mesh": 16, "adaptive": {"max_depth": 2, "tolerance_K": 25.},
        }])


def test_tuned_cli_preserves_external_inputs_and_starts_production(tmp_path):
    case = _case()
    case["host"] = {"positions_A": [[1., 1., 1.], [3., 3., 3.]], "mass_amu": [12., 16.]}
    species = case["species"][0]
    (tmp_path / "guest.json").write_text(json.dumps(species))
    case["species"] = [{"file": "guest.json"}]
    deck = tmp_path / "original.json"
    deck.write_text(json.dumps(case))
    candidates = tmp_path / "candidates.json"
    candidates.write_text(json.dumps([{"mesh": 4}]))
    chosen = tmp_path / "tuned" / "selected.json"
    production = tmp_path / "production"
    assert main(["tune-host-grid", str(deck), "-o", str(chosen),
                 "--run-output", str(production), "--candidates", str(candidates),
                 "--replicas", "2", "--pilot-steps", "2500", "--pilot-burnin", "100",
                 "--pilot-stride", "10", "--probe-points", "32"]) == 0
    report = json.loads(chosen.with_suffix(".tuning.json").read_text())
    config = json.loads(chosen.read_text())
    guest = Path(config["species"][0]["file"])
    assert (chosen.parent / guest).resolve() == tmp_path / "guest.json"
    assert case["sampling"]["seed"] not in report["pilot"]["replica_seeds"]
    with construct_case(config, chosen.parent)[0] as sim:
        assert list(sim.host_grid_mesh) == report["selected"]["mesh"]
    run = json.loads((production / "result.json").read_text())
    assert run["sample_steps"] == list(range(30, 221, 10))
    assert run["uptake_mmol_g"]["ideal"] == 1000 * run["species_statistics"]["ideal"]["mean"] / 28.
