"""Verify the native host residual, periodic MLP inference, and frozen restarts."""

import copy
import json

import numpy as np
import pytest

from poremc.cli import construct_case, main
from poremc.fast import FastGCMC
from poremc.host_mlp import predict_host_mlp
from test_native_longrange_physics import independent_guest_energy, independent_periodic_energy
from test_rigid_pose_guide import linear_charged_fixture


def periodic_network(molecule, amplitude):
    n = molecule.n_atoms
    inputs = np.zeros((n, 2, 6))
    inputs[:, 0, 0] = 2
    inputs[:, 1, 3] = -1.5
    return {
        "schema": "poremc-host-mlp-v1",
        "species": {molecule.name: {
            "input_weights": inputs.tolist(),
            "hidden_bias": [[.4, -.1]] * n,
            "output_weights": [[amplitude, -amplitude / 2]] * n,
            "output_bias_K": [amplitude / 4] * n,
            "cap_K": 220.0,
        }},
    }


def charged_options(molecule, target):
    return dict(
        species=molecule, potential=target, cell=target.cell, temperature=500,
        activities=[2.1 / np.linalg.det(target.cell)], sampling_mode="delayed",
        host_grid_mesh=8, rigid_proposal="host-pose", trials=3, seed=72371,
    )


def test_native_host_labels_and_periodic_mlp():
    molecule, target = linear_charged_fixture()
    model = periodic_network(molecule, 145.)
    options = charged_options(molecule, target)
    fractional = np.array([[.12, .75, .84], [.25, .56, .61], [.91, .22, .34]])
    points = fractional @ target.cell
    poses = points[:, None, :] + molecule.rigid_positions
    shift = np.array([2, -1, 3]) @ target.cell
    with FastGCMC(**options, host_residual_mlp=model) as sim:
        reference = predict_host_mlp(model, molecule.name, poses, target.cell)
        assert np.ptp(reference) > 50.
        np.testing.assert_allclose(sim.trial_host_mlp_residuals(poses, species=molecule.name),
                                   reference, atol=4e-12, rtol=0.)
        np.testing.assert_allclose(sim.trial_host_mlp_residuals(poses + shift),
                                   reference, atol=4e-12, rtol=0.)

        charge = molecule.charge[:1]
        host_position = target.host_positions
        host_charge = target.host_charge
        ewald_options = dict(cell=target.cell, cutoff=target.cutoff, alpha=target.alpha,
                             kmax=tuple(target.ewald.kmax))
        empty_energy = independent_periodic_energy(host_position, host_charge, **ewald_options)
        direct_cross = []
        for point in points:
            xyz = point[None, :]
            total = independent_periodic_energy(
                np.vstack((host_position, xyz)), np.r_[host_charge, charge], **ewald_options,
            )
            direct_cross.append(total - empty_energy - independent_periodic_energy(
                xyz, charge, **ewald_options,
            ))
        grid_site = sim.trial_surrogate_site_energies([], points)
        labels = sim.host_residual_site_energies(points, species=molecule.name)
        np.testing.assert_allclose(labels, np.asarray(direct_cross) - grid_site, atol=2e-8, rtol=0.)
        np.testing.assert_allclose(sim.host_residual_site_energies(points + shift), labels,
                                   atol=2e-8, rtol=0.)
        assert sim.step_count == 0 and sim.counts[0] == 0


def test_zero_mlp_matches_baseline_and_nonzero_mlp_restarts():
    molecule, target = linear_charged_fixture()
    options = charged_options(molecule, target)
    with FastGCMC(**options) as baseline, FastGCMC(
        **options, host_residual_mlp=periodic_network(molecule, 0.),
    ) as zero:
        for engine in (baseline, zero):
            engine.run(800, sample_every=20, record_energy=True)
        assert baseline.counters == zero.counters
        np.testing.assert_array_equal(baseline.count_trace, zero.count_trace)
        np.testing.assert_array_equal(baseline.energy_trace, zero.energy_trace)
        np.testing.assert_array_equal(baseline.particles[0].positions, zero.particles[0].positions)

    model = periodic_network(molecule, 145.)
    with FastGCMC(**options, host_residual_mlp=model) as sim:
        sim.run(1000, sample_every=40, record_energy=False)
        for move in sim.MOVE_NAMES:
            assert sim.counters[move]["accepted"] > 10
        assert sim.total_energy() == pytest.approx(independent_guest_energy(target, sim.entries()), abs=3e-8)
        checkpoint = sim.checkpoint()
        assert checkpoint["acceleration_options"]["host_residual_mlp"] == model
        resumed = FastGCMC.from_checkpoint(checkpoint, target)
        with resumed:
            for engine in (sim, resumed):
                engine.run(720, sample_every=20, record_energy=True)
            np.testing.assert_array_equal(sim.count_trace, resumed.count_trace)
            np.testing.assert_array_equal(sim.energy_trace, resumed.energy_trace)
            assert sim.counters == resumed.counters
            assert sim.acceleration_profile["exact_evaluations"] == resumed.acceleration_profile["exact_evaluations"]
            assert sim.total_energy() == pytest.approx(independent_guest_energy(target, sim.entries()), abs=3e-8)


def test_cli_fits_loads_and_freezes_mlp(tmp_path):
    molecule, target = linear_charged_fixture()
    config = {
        "schema": "poremc-v1", "temperature_K": 500, "cell_A": target.cell.tolist(),
        "species": [molecule.to_dict()],
        "host": {"positions_A": target.host_positions.tolist(), "charge_e": target.host_charge.tolist()},
        "potential": {"cutoff_A": target.cutoff, "coulomb": "ewald", "alpha": target.alpha,
                      "kmax": target.ewald.kmax.tolist()},
        "reservoir": {"activities_A3_inverse": [1e-4]},
        "sampling": {"driver": "cpp", "sampling_mode": "delayed", "host_grid_mesh": 8,
                     "steps": 200, "burnin": 20, "sample_every": 10},
    }
    inp, model_file, report_file = (tmp_path / name for name in ("input.json", "model.json", "fit.json"))
    inp.write_text(json.dumps(config))
    assert main(["fit-host-mlp", str(inp), "-o", str(model_file), "--report", str(report_file),
                 "--width", "4", "--samples", "48", "--validation", "24", "--max-iter", "8"]) == 0
    report = json.loads(report_file.read_text())
    assert report["species"][molecule.name][0]["validation_retained"] > 0
    config["sampling"]["host_residual_mlp"] = {"file": model_file.name}
    inp.write_text(json.dumps(config))
    output = tmp_path / "run"
    assert main(["run", str(inp), "-o", str(output)]) == 0
    checkpoint = json.loads((output / "checkpoint.json").read_text())
    assert checkpoint["step_count"] == 220
    bad_config = copy.deepcopy(config)
    bad_config["sampling"]["host_residual_mlp"] = periodic_network(molecule, 1)
    with pytest.raises(ValueError, match="frozen checkpoint model"):
        construct_case(bad_config, tmp_path, checkpoint=checkpoint)
    bad_config["sampling"]["sampling_mode"] = "exact"
    with pytest.raises(ValueError, match="requires delayed"):
        construct_case(bad_config, tmp_path)
