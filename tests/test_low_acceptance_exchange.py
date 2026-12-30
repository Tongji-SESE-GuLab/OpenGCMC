"""Exact trajectory, cache activation and restart checks for rigid K=1 exchange."""
import json
from pathlib import Path

import numpy as np
import pytest

from poremc.cli import construct_case
from poremc.fast import FastGCMC
from test_short_range_cuda import cuda_plugin


INPUTS = Path(__file__).resolve().parents[1]/"tests"/"data"
STEPS, SPLIT = 2048, 1031


def select_mode(monkeypatch, cache, ahead, bound, spatial=0):
    for name, value in (("POREMC_DELETE_CACHE", cache), ("POREMC_EXCHANGE_LOOKAHEAD", ahead),
                        ("POREMC_PROVEN_REJECT", bound), ("POREMC_SPATIAL_REJECT", spatial)):
        monkeypatch.setenv(name, str(value))


def observe(sim, counts):
    entries = sim.entries()
    # Read the same native RNG serialization used by checkpoint(), without
    # repeatedly serializing all 140 molecules' Fourier spectra as well.
    return (counts, sim.counters, sim.step_count, sim._native_string("poremc_fast_rng"),
            [sid for sid, _ in entries], np.array([xyz for _, xyz in entries]), sim.total_energy())


def same_trajectory(actual, expected):
    assert actual[:5] == expected[:5]
    np.testing.assert_array_equal(actual[5], expected[5])
    assert actual[6] == expected[6]


@pytest.mark.parametrize(("snapshot", "seed"), [(2, 261208711), (3, 261208727)])
def test_exact_exchange_options_and_checkpoint(cuda_plugin, monkeypatch, snapshot, seed):
    config = json.loads((INPUTS/"xylene_high.json").read_text())
    initial = json.loads((INPUTS/"xylene_high_starts.json").read_text())[snapshot]
    config["sampling"] = {
        "driver": "cpp", "seed": seed, "sampling_mode": "exact", "trials": 1,
        "move_weights": dict(insert=.5, delete=.5, translate=0., rotate=0., regrow=0.),
        "guest_update": "incremental", "short_range_backend": "cuda", "short_range_min_batch": 1,
        "reciprocal_method": "direct", "reciprocal_backend": "cuda-tensor",
        "ewald_k_cutoff": 1.7127805097832351, "cuda_library": str(cuda_plugin),
    }
    config["initial_particles"] = [dict(species=sid, positions_A=xyz) for sid, xyz in initial]

    expected = None
    for cache, ahead, bound, spatial in ((0, 0, 0, 0), (1, 0, 0, 0), (0, 8, 0, 0),
                                         (0, 0, 1, 0), (0, 0, 0, 1), (1, 8, 1, 1)):
        select_mode(monkeypatch, cache, ahead, bound, spatial)
        with construct_case(config, INPUTS)[0] as sim:
            result = sim.run(STEPS, sample_every=1, record_energy=False)
            current = observe(sim, result["counts"])
            s = sim.short_range_profile
            assert (s["rigid_delete_cache_hits"] > 0) == bool(cache)
            assert (s["exchange_prefetch_hits"] > 0) == bool(ahead)
            assert (s["bound_realized_rejects"] > 0) == bool(bound)
            assert (s["spatial_realized_rejects"] > 0) == bool(spatial)
            if expected is None:
                assert sum(m["accepted"] for m in sim.counters.values()) > 0
                assert sim.long_range_profile["gpu_batches"] > 0
                expected = current
            else:
                same_trajectory(current, expected)

    # Restart at an odd attempt. Neither speculative poses nor cached deletion
    # weights are serialized; rebuilding them must leave the next move unchanged.
    with construct_case(config, INPUTS)[0] as sim:
        before = sim.run(SPLIT, sample_every=1, record_energy=False)["counts"]
        checkpoint, potential = sim.checkpoint(), sim.potential
    with FastGCMC.from_checkpoint(checkpoint, potential) as resumed:
        after = resumed.run(STEPS-SPLIT, sample_every=1, record_energy=False)["counts"]
        same_trajectory(observe(resumed, before+after), expected)
        s = resumed.short_range_profile
        assert all(s[k] for k in ("rigid_delete_cache_hits", "exchange_prefetch_hits",
                                  "bound_realized_rejects", "spatial_realized_rejects"))
