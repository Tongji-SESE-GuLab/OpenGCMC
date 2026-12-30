"""Validate adaptive reference fields against independent energies and statistics."""

import math

import numpy as np
import pytest

from poremc.fast import FastGCMC
from poremc.potentials import ClassicalPotential
from poremc.topology import Molecule
from test_native_longrange_physics import independent_guest_energy, independent_periodic_energy
from test_rigid_pose_guide import linear_charged_fixture


def _ideal_lj_fixture():
    cell = np.array([[16., 0., 0.], [2.4, 15., 0.], [-1.5, 1.8, 17.]])
    host = np.array([[.24, .37, .40], [.35, .56, .60], [.80, .43, .33]]) @ cell
    # A zero guest sigma retains mixed guest–host LJ via arithmetic mixing.
    # Every guest–guest pair has zero sigma so the adsorbates are independent.
    molecule = Molecule("ideal_adsorbate", [0.], [300.])
    potential = ClassicalPotential(
        [molecule], cell, 6.5, host_positions=host,
        host_sigma=[6.8, 7.4, 5.8], host_epsilon=[245., 270., 145.],
        coulomb="none", shifted=True, algorithm="cached",
    )
    return molecule, potential, 400.


def _independent_lj(potential, xyz):
    inverse = np.linalg.inv(potential.cell)
    assert potential.cutoff < .5 * np.min(1. / np.linalg.norm(inverse, axis=0))
    guest = potential.species[0]
    energy = np.zeros(len(xyz))
    for site, sigma, epsilon in zip(
        potential.host_positions, potential.host_sigma, potential.host_epsilon, strict=True,
    ):
        relative = (xyz - site) @ inverse
        distance = np.linalg.norm((relative - np.rint(relative)) @ potential.cell, axis=1)
        active = distance < potential.cutoff
        mixed_sigma = .5 * (guest.sigma[0] + sigma)
        shape = (mixed_sigma / distance[active]) ** 6
        at_cutoff = (mixed_sigma / potential.cutoff) ** 6
        energy[active] += 4 * math.sqrt(guest.epsilon[0] * epsilon) * (
            shape * (shape - 1) - at_cutoff * (at_cutoff - 1)
        )
    return energy


def _adaptive(depth, *, tolerance=15.):
    return {"tolerance_K": tolerance, "max_depth": depth, "repulsion_kBT": 10.}


def _quadrature(potential, temperature, side):
    axis = (np.arange(side) + .5) / side
    fractional = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = np.exp(-_independent_lj(potential, fractional @ potential.cell) / temperature)
    integral = np.linalg.det(potential.cell) * weights.mean()
    a_fraction = weights[fractional[:, 0] < .5].sum() / weights.sum()
    return integral, a_fraction


def test_adaptive_resolution_and_triclinic_periodicity():
    molecule, potential, temperature = _ideal_lj_fixture()
    fractional = np.random.default_rng(92361).random((1536, 3))
    # Include equivalent points on the periodic seam, away from host sites.
    fractional[:2] = [[0., .428, .502], [.443, 0., .299]]
    xyz = fractional @ potential.cell
    shifted = xyz + np.array([2, -1, 3]) @ potential.cell
    exact = _independent_lj(potential, xyz)
    active = exact <= 2. * temperature
    errors = []
    for depth in (1, 3):
        with FastGCMC(
            molecule, potential, potential.cell, temperature, [1.e-4],
            sampling_mode="delayed", host_grid_mesh=4, host_grid_cap=6000.,
            host_grid_adaptive=_adaptive(depth),
        ) as simulation:
            approx = simulation.host_site_energies(xyz, reference=True)
            assert np.isfinite(approx).all()
            np.testing.assert_allclose(
                simulation.host_site_energies(shifted, reference=True),
                approx, atol=2.e-8, rtol=0.,
            )
            np.testing.assert_allclose(
                simulation.host_site_energies(xyz[active]), exact[active],
                atol=2.e-9, rtol=2.e-11,
            )
            errors.append(np.mean(np.abs(approx[active] - exact[active])))
            grid = simulation.acceleration_profile["host_grid"]
            assert grid["adaptive_refined_cells"] > 0
            assert grid["adaptive_probes"] > 0
            assert grid["adaptive_depth_reached"] == depth
            assert grid["adaptive_leaves"] <= (4 << depth) ** 3
    assert grid["adaptive_leaves"] < (4 << 3) ** 3
    assert errors[1] < errors[0], errors


@pytest.mark.parametrize("mode", ["delayed", "reference-mh"])
def test_adaptive_preserves_poisson_counts_and_local_occupancy(mode):
    molecule, potential, temperature = _ideal_lj_fixture()
    coarse, coarse_a = _quadrature(potential, temperature, 34)
    integral, a_fraction = _quadrature(potential, temperature, 54)
    target_mean = 2.4
    activity = target_mean / integral

    def moments(mean, p_a):
        poisson = [math.exp(-mean) * mean**n / math.factorial(n) for n in range(3)]
        return np.array([mean, *poisson, mean * p_a])

    expected = moments(target_mean, a_fraction)
    integration_error = np.abs(expected - moments(coarse * activity, coarse_a))
    assert integration_error.max() < .01
    inverse = np.linalg.inv(potential.cell)
    observations = []
    with FastGCMC(
        molecule, potential, potential.cell, temperature, [activity],
        seed=18371, trials=3, move_weights={"insert": .45, "delete": .45, "regrow": .10},
        sampling_mode=mode, host_grid_mesh=4, host_grid_cap=6000.,
        host_grid_adaptive=_adaptive(1), grid_root_bias=.7,
    ) as simulation:
        simulation.run(1400, sample_every=1400, record_energy=False)
        for _ in range(32):
            block = []
            for _ in range(56):
                simulation.run(12, sample_every=12, record_energy=False)
                entries = simulation.entries()
                n = len(entries)
                points = np.array([x[0] for _, x in entries]).reshape(n, 3)
                p_a = np.count_nonzero((points @ inverse)[:, 0] % 1. < .5)
                block.append([n, n == 0, n == 1, n == 2, p_a])
            observations.append(np.mean(block, axis=0))
        mean = np.mean(observations, axis=0)
        standard_error = np.std(observations, axis=0, ddof=1) / np.sqrt(len(observations))
        np.testing.assert_array_less(np.abs(mean - expected), 5.5 * standard_error + integration_error + .007)
        for move in ("insert", "delete", "regrow"):
            assert simulation.counters[move]["accepted"] > 100


def test_adaptive_ewald_host_nodes_and_checkpoint():
    molecule, potential = linear_charged_fixture()
    settings = _adaptive(2, tolerance=25.)
    with FastGCMC(
        molecule, potential, potential.cell, 600., [2.3 / np.linalg.det(potential.cell)],
        seed=47115, trials=3, sampling_mode="delayed", host_grid_mesh=8,
        host_grid_adaptive=settings, rigid_proposal="host-pose",
    ) as simulation:
        points = (np.array([[2, 4, 1], [6, 1, 7], [1, 4, 3]]) / 8.) @ potential.cell
        ewald = dict(cell=potential.cell, cutoff=potential.cutoff, alpha=potential.alpha,
                     kmax=tuple(potential.ewald.kmax))
        host, host_charge = potential.host_positions, potential.host_charge
        empty = independent_periodic_energy(host, host_charge, **ewald)
        charge = molecule.charge[:1]
        independent = [
            independent_periodic_energy(np.vstack((host, xyz)), np.r_[host_charge, charge], **ewald)
            - empty - independent_periodic_energy(xyz[None, :], charge, **ewald)
            for xyz in points
        ]
        np.testing.assert_allclose(simulation.host_site_energies(points), independent, atol=2.e-8, rtol=0.)
        np.testing.assert_allclose(
            simulation.host_site_energies(points, reference=True), independent, atol=2.e-8, rtol=0.,
        )
        simulation.add_particle(0, molecule.rigid_positions + np.array([.97, .34, .12]) @ potential.cell)
        simulation.run(480, sample_every=40, record_energy=True)
        checkpoint = simulation.checkpoint()
        assert checkpoint["acceleration_options"]["host_grid_adaptive"] == settings
        expected = simulation.run(240, sample_every=20, record_energy=True)
        with FastGCMC.from_checkpoint(checkpoint, potential) as resumed:
            actual = resumed.run(240, sample_every=20, record_energy=True)
            assert actual["counts"] == expected["counts"]
            assert actual["sample_steps"] == expected["sample_steps"]
            np.testing.assert_allclose(actual["energies_kelvin"], expected["energies_kelvin"],
                                       atol=2.e-10, rtol=2.e-12)
            assert resumed.total_energy() == pytest.approx(
                independent_guest_energy(potential, resumed.entries()), abs=3.e-8,
            )
            for (_, x), (_, y) in zip(resumed.entries(), simulation.entries(), strict=True):
                np.testing.assert_array_equal(x, y)
