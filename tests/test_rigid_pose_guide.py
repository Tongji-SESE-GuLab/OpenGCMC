"""Check joint rigid-pose proposals against independent equilibrium and Ewald oracles."""

import math

import numpy as np
import pytest

from poremc.fast import FastGCMC
from poremc.potentials import ClassicalPotential
from poremc.proposals import VoxelProposal
from poremc.topology import Molecule
from test_native_longrange_physics import electrostatic_fixture, independent_guest_energy
from test_rigid_factorized import ideal_diatomic_oracle, ideal_observables


def estimates(sim, molecule, inverse, *, include_count):
    observations = []
    for _ in range(48):
        samples = []
        for _ in range(80):
            sim.run(6, sample_every=6, record_energy=False)
            entries = sim.entries()
            size = len(entries)
            if size:
                pose = np.array([x for _, x in entries])
                axis = (pose[:, 1] - pose[:, 0]) / molecule.rigid_positions[1, 0]
                marks = ideal_observables(pose[:, 0], axis, inverse).sum(axis=0)
            else:
                marks = np.zeros(3)
            count = [*[float(min(size, 4) == i) for i in range(5)], size] if include_count else []
            samples.append([*count, *marks])
        observations.append(np.mean(samples, axis=0))
    return np.mean(observations, axis=0), np.std(observations, axis=0, ddof=1) / np.sqrt(len(observations))


@pytest.mark.parametrize("mode", ["reference-mh", "delayed"])
def test_host_pose_number_and_directed_orientation(mode, ideal_diatomic_oracle):
    molecule, p, temp, z, orientation = ideal_diatomic_oracle
    inverse = np.linalg.inv(p.cell)
    lam = 2.25
    expected_count = [math.exp(-lam) * lam**i / math.factorial(i) for i in range(4)]
    expected = np.r_[expected_count, 1 - sum(expected_count), lam, lam * orientation]
    settings = dict(trials=3, rigid_proposal="host-pose", sampling_mode=mode, host_grid_mesh=8,
                    host_grid_cap=2500., grid_root_bias=.93)
    with FastGCMC(
        molecule, p, p.cell, temp, [lam / z], seed=604291,
        move_weights={"insert": .41, "delete": .39, "regrow": .20}, **settings,
    ) as sim:
        profile = sim.acceleration_profile
        assert profile["rigid_proposal"] == "host-pose"
        assert profile["host_pose_guide"] == {
            "position_shape": [16, 16, 16], "cos_theta_bins": 4, "azimuth_bins": 8,
            "bins_per_guided_species": 16**3 * 4 * 8, "bias": .93, "guided_species": [0],
        }
        sim.run(1200, sample_every=1200, record_energy=False)
        mean, se = estimates(sim, molecule, inverse, include_count=True)
        np.testing.assert_array_less(np.abs(mean - expected), 5.5 * se + .004)
        for move in ("insert", "delete", "regrow"):
            assert sim.counters[move]["accepted"] > 150, move

    # Test old-pose retracing without insertions or deletions to reset the orientation.
    with FastGCMC(
        molecule, p, p.cell, temp, [lam / z], seed=604123, move_weights={"regrow": 1.}, **settings,
    ) as sim:
        start = np.array([.995, .035, .85]) @ p.cell
        sim.add_particle(0, molecule.rigid_positions + start)
        sim.run(1200, sample_every=1200, record_energy=False)
        mean, se = estimates(sim, molecule, inverse, include_count=False)
        np.testing.assert_array_less(np.abs(mean - orientation), 5.5 * se + .004)
        assert sim.counters["regrow"]["accepted"] > 500


def linear_charged_fixture():
    _, baseline, _ = electrostatic_fixture("rigid", skew=True, charge_scale=.4)
    molecule = Molecule(
        "linear_ion_sites", [0.] * 3, [0.] * 3, charge=[.13, .09, -.22],
        rigid_positions=[[.65, 1.2, -.8], [.65, 2.3, -.8], [.65, -.2, -.8]],
    )
    p = ClassicalPotential(
        [molecule], baseline.cell, baseline.cutoff,
        baseline.host_positions, baseline.host_sigma, baseline.host_epsilon, baseline.host_charge,
        coulomb="ewald", alpha=baseline.alpha, kmax=tuple(baseline.ewald.kmax), algorithm="cached",
    )
    return molecule, p


@pytest.mark.parametrize("mode", ["reference-mh", "delayed"])
def test_host_pose_skew_charged_target_and_restart(mode, tmp_path):
    molecule, p = linear_charged_fixture()
    settings = dict(trials=3, sampling_mode=mode, rigid_proposal="host-pose", host_grid_mesh=8,
                    seed=39317, move_weights={"insert": .27, "delete": .23, "rotate": .10, "regrow": .40})
    path = tmp_path / "host-pose.json"
    with FastGCMC(molecule, p, p.cell, 600., [2.4 / np.linalg.det(p.cell)], **settings) as sim:
        profile = sim.acceleration_profile["host_pose_guide"]
        assert profile["guided_species"] == [0] and profile["bias"] == .60
        for fractional in ([.995, 1.014, -.009], [.43, .67, .81]):
            sim.add_particle(0, molecule.rigid_positions + np.array(fractional) @ p.cell)
        lengths = np.linalg.norm(molecule.rigid_positions[1:] - molecule.rigid_positions[0], axis=1)
        for _ in range(6):
            sim.run(95, sample_every=95, record_energy=False)
            assert sim.total_energy() == pytest.approx(independent_guest_energy(p, sim.entries()), abs=3e-8)
            for _, pose in sim.entries():
                np.testing.assert_allclose(np.linalg.norm(pose[1:] - pose[0], axis=1), lengths,
                                           rtol=0., atol=2e-12)
        for move in ("insert", "delete", "regrow"):
            assert sim.counters[move]["accepted"] > 30, move
        sim.save_checkpoint(path)
        expected = sim.run(160, sample_every=8, record_energy=True)
        with FastGCMC.from_checkpoint(path, p) as resumed:
            assert resumed.acceleration_profile["host_pose_guide"] == profile
            actual = resumed.run(160, sample_every=8, record_energy=True)
            assert actual["counts"] == expected["counts"]
            np.testing.assert_allclose(actual["energies_kelvin"], expected["energies_kelvin"],
                                       rtol=1e-12, atol=2e-10)
            for (_, x), (_, y) in zip(sim.entries(), resumed.entries(), strict=True):
                np.testing.assert_array_equal(x, y)


def test_host_pose_only_guides_linear_guests_and_rejects_root_override():
    linear, p = linear_charged_fixture()
    mono = Molecule("mono", [0.], [0.])
    bent = Molecule("bent", [0.] * 3, [0.] * 3,
                    rigid_positions=[[0., 0., 0.], [1.2, 0., 0.], [0., 1.2, 0.]])
    species = [mono, linear, bent]
    potential = ClassicalPotential(species, p.cell, p.cutoff, coulomb="none", algorithm="cached")
    args = (species, potential, p.cell, 600., [1e-4] * 3)
    with FastGCMC(*args, sampling_mode="delayed", rigid_proposal="host-pose", host_grid_mesh=8) as sim:
        assert sim.acceleration_profile["host_pose_guide"]["guided_species"] == [1]
    with pytest.raises(ValueError, match="cannot combine"):
        FastGCMC(*args, sampling_mode="delayed", rigid_proposal="host-pose",
                 root_proposal=VoxelProposal(p.cell, np.ones((2, 2, 2)) / 8))
    with pytest.raises(ValueError, match="requires delayed or reference-mh"):
        FastGCMC(*args, sampling_mode="exact", rigid_proposal="host-pose")
