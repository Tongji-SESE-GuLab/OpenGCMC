"""Factorized rigid CBMC checks against enumeration and independent energies."""

from itertools import product
import math

import numpy as np
import pytest
from scipy.stats import qmc

from poremc.fast import FastGCMC
from poremc.potentials import ClassicalPotential
from poremc.proposals import VoxelProposal
from poremc.topology import Molecule
from test_native_longrange_physics import electrostatic_fixture, independent_guest_energy


def candidate_lists(probabilities, trials, anchor=None):
    random_count = trials if anchor is None else trials - 1
    for random in product(range(len(probabilities)), repeat=random_count):
        draws = random if anchor is None else (anchor, *random)
        yield draws, math.prod(probabilities[i] for i in random)


def enumerate_rigid_kernel(*, delayed, root_bias_correction=True):
    """Sum trial-list probabilities on a finite position and orientation space."""
    trials = 2
    proposal_root = np.array([.67, .22, .11])
    proposal_orientation = np.array([.5, .5])
    root_energy = np.array([.28, -.17, .71])
    reference = np.array([[.34, -.74], [1.12, -.09], [-.35, .83]])
    target = np.array([[1.32, -.21], [-.37, .14], [-1.06, .12]])
    weights_root = np.exp(-root_energy)
    if root_bias_correction:
        weights_root /= 3 * proposal_root
    weights_orientation = np.exp(-reference + root_energy[:, None])
    poses = list(product(range(3), range(2)))
    residual = np.exp(reference - target)
    growth = {pose: [] for pose in poses}
    retrace = {pose: [] for pose in poses}

    for root, p_root in candidate_lists(proposal_root, trials):
        root_weights = weights_root[list(root)]
        for i, position in enumerate(root):
            for orient, p_orient in candidate_lists(proposal_orientation, trials):
                orient_weights = weights_orientation[position, list(orient)]
                weight = root_weights.mean() * orient_weights.mean()
                for j, direction in enumerate(orient):
                    probability = (p_root * p_orient * (root_weights[i] / root_weights.sum())
                                   * (orient_weights[j] / orient_weights.sum()))
                    growth[position, direction].append((weight, probability))

    for position, direction in poses:
        for root, p_root in candidate_lists(proposal_root, trials, anchor=position):
            for orient, p_orient in candidate_lists(proposal_orientation, trials, anchor=direction):
                weight = (weights_root[list(root)].mean()
                          * weights_orientation[position, list(orient)].mean())
                retrace[position, direction].append((weight, p_root * p_orient))

    def acceptance(r0, rex):
        if delayed:
            return min(1., r0) * min(1., rex)
        return min(1., r0 * rex)

    lam, insert, delete, regrow = .94, .27, .31, .42
    ratio_scale = lam * delete / insert
    transition = np.zeros((1 + len(poses), 1 + len(poses)))
    for i, pose in enumerate(poses, 1):
        transition[0, i] = insert * sum(
            p * acceptance(ratio_scale * w, residual[pose]) for w, p in growth[pose]
        )
        transition[i, 0] = delete * sum(
            p * acceptance(1 / (ratio_scale * w), 1 / residual[pose])
            for w, p in retrace[pose]
        )
        for j, other in enumerate(poses, 1):
            if other == pose:
                continue
            r = residual[other] / residual[pose]
            transition[i, j] = regrow * sum(
                p_new * p_old * acceptance(w_new / w_old, r)
                for w_new, p_new in growth[other]
                for w_old, p_old in retrace[pose]
            )

    np.fill_diagonal(transition, 1 - transition.sum(axis=1))
    assert np.all(transition >= 0)
    probability = np.r_[1., lam * np.exp(-target).ravel() / len(poses)]
    probability /= probability.sum()
    return transition, probability


@pytest.mark.parametrize("delayed", [False, True])
def test_rigid_factorization_finite_state_balance(delayed):
    transition, weights = enumerate_rigid_kernel(delayed=delayed)
    flux = weights[:, None] * transition
    np.testing.assert_allclose(flux, flux.T, rtol=0, atol=2e-16)
    np.testing.assert_allclose(weights @ transition, weights, rtol=0, atol=2e-16)

    biased, _ = enumerate_rigid_kernel(delayed=delayed, root_bias_correction=False)
    assert np.max(np.abs(weights @ biased - weights)) > .01


def ideal_diatomic_fixture():
    """An inhomogeneous Poisson gas of oriented rigid molecules in an LJ field."""
    cell = np.array([[15., 0., 0.], [2.2, 14.3, 0.], [-1.6, 1.5, 16.2]])
    host = np.array([[.17, .29, .25], [.40, .37, .61], [.65, .68, .68],
                     [.83, .67, .33]]) @ cell
    molecule = Molecule("ideal_rigid", [0., 0.], [300., 245.],
                        rigid_positions=[[0., 0., 0.], [2.65, 0., 0.]])
    potential = ClassicalPotential(
        [molecule], cell, 6.5, host_positions=host,
        host_sigma=[8.2, 7.8, 7.4, 8.1], host_epsilon=[230., 170., 145., 240.],
        host_charge=[0.] * 4, coulomb="none", shifted=True, algorithm="cached",
    )
    return molecule, potential


def ideal_observables(positions, axes, inverse):
    frac = (positions @ inverse) % 1
    return np.column_stack((frac[:, 0] < .5,
                            (frac[:, 0] < .5) & (axes[:, 0] > 0),
                            axes[:, 0] * np.sin(2 * np.pi * frac[:, 0])))


def diatomic_quadrature(molecule, p, temp, fields, exponent):
    xyz = fields[:2**exponent, :3] @ p.cell
    ct = 2 * fields[:len(xyz), 3] - 1
    az = 2 * np.pi * fields[:len(xyz), 4]
    st = np.sqrt(1 - ct**2)
    axes = np.column_stack((st * np.cos(az), st * np.sin(az), ct))
    endpoints = (xyz, xyz + molecule.rigid_positions[1, 0] * axes)
    inverse = np.linalg.inv(p.cell)
    energy = np.zeros(len(xyz))
    for site, coords in enumerate(endpoints):
        for host, sigma, epsilon in zip(p.host_positions, p.host_sigma, p.host_epsilon):
            fractional = (coords - host) @ inverse
            distance = np.linalg.norm((fractional - np.rint(fractional)) @ p.cell, axis=1)
            within = distance < p.cutoff
            s6 = (.5 * sigma / distance[within])**6
            c6 = (.5 * sigma / p.cutoff)**6
            energy[within] += 4 * math.sqrt(molecule.epsilon[site] * epsilon) * (
                s6 * (s6 - 1) - c6 * (c6 - 1)
            )
    weight = np.exp(-energy / temp)
    observables = ideal_observables(xyz, axes, inverse)
    return weight.mean() * np.linalg.det(p.cell), (weight @ observables) / weight.sum()


@pytest.fixture(scope="module")
def ideal_diatomic_oracle():
    molecule, p = ideal_diatomic_fixture()
    temp = 400.
    fields = qmc.Sobol(d=5, scramble=True, seed=4213).random_base2(18)
    z, moments = diatomic_quadrature(molecule, p, temp, fields, 18)
    z_coarse, coarse = diatomic_quadrature(molecule, p, temp, fields, 17)
    assert abs(z_coarse / z - 1) < .003
    assert np.max(np.abs(moments - coarse)) < .003
    return molecule, p, temp, z, moments


@pytest.mark.parametrize("mode", ["reference-mh", "delayed"])
def test_native_factorized_diatomic_poisson_and_orientations(mode, ideal_diatomic_oracle):
    molecule, p, temp, z, moments = ideal_diatomic_oracle
    lam = 2.25
    probabilities = np.array([.38, .13, .11, .07, .06, .07, .09, .09]).reshape(2, 2, 2)
    proposal = VoxelProposal(p.cell, probabilities)
    inverse = np.linalg.inv(p.cell)
    expected_counts = [math.exp(-lam) * lam**i / math.factorial(i) for i in range(4)]
    expected = np.r_[expected_counts, 1 - sum(expected_counts), lam, lam * moments]
    with FastGCMC(
        molecule, p, p.cell, temp, [lam / z], trials=3, seed=420267,
        move_weights={"insert": .41, "delete": .39, "regrow": .20},
        sampling_mode=mode, host_grid_mesh=8, host_grid_cap=2500.,
        root_proposal=proposal, rigid_proposal="factorized",
    ) as sim:
        assert sim.acceleration_profile["rigid_proposal"] == "factorized"
        sim.run(1200, sample_every=1200, record_energy=False)
        block_means = []
        for _ in range(48):
            observations = []
            for _ in range(80):
                sim.run(6, sample_every=6, record_energy=False)
                entries = sim.entries()
                n = len(entries)
                if n:
                    poses = np.array([x for _, x in entries])
                    axes = (poses[:, 1] - poses[:, 0]) / molecule.rigid_positions[1, 0]
                    marks = ideal_observables(poses[:, 0], axes, inverse).sum(axis=0)
                else:
                    marks = np.zeros(3)
                observations.append([*[float(min(n, 4) == i) for i in range(5)], n, *marks])
            block_means.append(np.mean(observations, axis=0))
        mean = np.mean(block_means, axis=0)
        se = np.std(block_means, axis=0, ddof=1) / np.sqrt(len(block_means))
        np.testing.assert_array_less(np.abs(mean - expected), 5.5 * se + .006)
        for move in ("insert", "delete", "regrow"):
            assert sim.counters[move]["accepted"] > 150, move


@pytest.mark.parametrize("mode", ["exact", "reference-mh", "delayed-direct"])
def test_factorized_charged_skew_updates_and_checkpoint(mode, tmp_path):
    molecule, p, local = electrostatic_fixture("rigid", skew=True, charge_scale=.4)
    settings = dict(seed=39317, trials=3, sampling_mode=mode, rigid_proposal="factorized",
                    host_grid_mesh=8, move_weights={"insert": .31, "delete": .29,
                                                  "regrow": .4})
    if mode != "delayed-direct":
        probabilities = np.array([.17, .014, .11, .20, .14, .12, .16, .086]).reshape(2, 2, 2)
        settings["root_proposal"] = VoxelProposal(p.cell, probabilities)
    path = tmp_path / "factorized.json"
    with FastGCMC(molecule, p, p.cell, 600., [2.4 / np.linalg.det(p.cell)], **settings) as sim:
        for offset in ([6., 8., 9.], [16., 17., 20.]):
            sim.add_particle(0, local + offset)
        for _ in range(6):
            sim.run(95, sample_every=95, record_energy=False)
            expected = independent_guest_energy(p, sim.entries())
            assert sim.total_energy() == pytest.approx(expected, abs=3e-8)
        for move in ("insert", "delete", "regrow"):
            assert sim.counters[move]["accepted"] > 30, move
        sim.save_checkpoint(path)
        continued = sim.run(160, sample_every=8, record_energy=True)
        final_positions = [x.copy() for _, x in sim.entries()]
        with FastGCMC.from_checkpoint(path, p) as resumed:
            mode_info = resumed.acceleration_profile
            assert mode_info["rigid_proposal"] == "factorized"
            repeated = resumed.run(160, sample_every=8, record_energy=True)
            assert continued["counts"] == repeated["counts"]
            np.testing.assert_allclose(continued["energies_kelvin"],
                                       repeated["energies_kelvin"], atol=2e-10, rtol=1e-12)
            for expected, (_, actual) in zip(final_positions, resumed.entries()):
                np.testing.assert_array_equal(expected, actual)


def test_whole_rigid_default_reproduces_explicit_legacy_choice():
    molecule, p, local = electrostatic_fixture("rigid", skew=True, charge_scale=.2)
    arguments = (molecule, p, p.cell, 600., [2.3 / np.linalg.det(p.cell)])
    settings = dict(seed=31514, trials=3, sampling_mode="reference-mh", host_grid_mesh=8)
    with FastGCMC(*arguments, **settings) as default:
        with FastGCMC(*arguments, rigid_proposal="whole", **settings) as explicit:
            for sim in (default, explicit):
                sim.add_particle(0, local + [6., 8., 9.])
            a = default.run(120, sample_every=6, record_energy=True)
            b = explicit.run(120, sample_every=6, record_energy=True)
            assert a["counts"] == b["counts"]
            assert a["energies_kelvin"] == b["energies_kelvin"]
            assert a["acceptance"] == b["acceptance"]
            for (_, x), (_, y) in zip(default.entries(), explicit.entries()):
                np.testing.assert_array_equal(x, y)
