"""Reference-grid interpolation, symmetry reuse, and exact hybrid restarts."""

import numpy as np
import pytest

from poremc.fast import FastGCMC
from poremc.potentials import ClassicalPotential
from poremc.topology import Molecule
from test_native_longrange_physics import independent_guest_energy
from test_rigid_pose_guide import linear_charged_fixture


def _hybrid(depth, tolerance=25.):
    return {
        "layout": "hybrid",
        "tolerance_K": tolerance,
        "max_depth": depth,
        "repulsion_kBT": 10.,
    }


@pytest.mark.parametrize("steep", ["linear", "boltzmann"])
def test_hybrid_uses_regular_interpolation_at_both_resolutions(steep, monkeypatch):
    monkeypatch.setenv("POREMC_HOST_GRID_SYMMETRY", "1")
    cell = np.eye(3) * 24.
    molecule = Molecule("adsorbate", [3.1], [158.])
    potential = ClassicalPotential(
        [molecule], cell, 5.9,
        host_positions=np.array([[.25, .5, .5], [.75, .5, .5]]) @ cell,
        host_sigma=[3.3, 3.3], host_epsilon=[220., 220.],
        coulomb="none", shifted=True, algorithm="cached",
    )
    fractional = np.random.default_rng(92713).random((384, 3))
    fractional[:3] = [[0., .31, .58], [.25, .41, .57], [.995, .6, .455]]
    points = fractional @ cell
    args = molecule, potential, cell, 300., [1e-4]
    options = dict(sampling_mode="delayed", host_grid_cap=6000., host_grid_steep=steep)
    with (
        FastGCMC(*args, host_grid_mesh=8, **options) as coarse,
        FastGCMC(*args, host_grid_mesh=16, **options) as fine,
        FastGCMC(*args, host_grid_mesh=8, host_grid_adaptive=_hybrid(1), **options) as hybrid,
    ):
        expected_coarse = coarse.host_site_energies(points, reference=True)
        expected_fine = fine.host_site_energies(points, reference=True)
        stats = hybrid.acceleration_profile["host_grid"]
        assert stats["layout"] == "hybrid-octree"
        assert stats["adaptive_refined_cells"] > 0
        assert stats["hybrid_symmetry_reuses"] > 0
        use_fine = np.zeros(len(points), dtype=bool)
        energies = np.empty(len(points))
        for i, point in enumerate(points):
            energies[i] = hybrid.host_site_energies(point[None, :], reference=True)[0]
            next_stats = hybrid.acceleration_profile["host_grid"]
            fine_hit = next_stats["hybrid_fine_lookups"] - stats["hybrid_fine_lookups"]
            base_hit = next_stats["hybrid_base_lookups"] - stats["hybrid_base_lookups"]
            assert (base_hit, fine_hit) in {(0, 1), (1, 0)}
            use_fine[i] = bool(fine_hit)
            stats = next_stats
        assert use_fine.any() and not use_fine.all()
        assert np.max(np.abs(expected_coarse[use_fine] - expected_fine[use_fine])) > 1.
        np.testing.assert_allclose(
            energies, np.where(use_fine, expected_fine, expected_coarse), atol=2e-8, rtol=0.,
        )
        np.testing.assert_allclose(
            hybrid.host_site_energies(points + np.array([2, -1, 3]) @ cell, reference=True),
            energies, atol=2e-8, rtol=0.,
        )


def test_triclinic_hybrid_restarts_exactly():
    molecule, potential = linear_charged_fixture()
    settings = _hybrid(2)
    with FastGCMC(
        molecule, potential, potential.cell, 600., [2.3 / np.linalg.det(potential.cell)],
        seed=47115, trials=3, sampling_mode="delayed", host_grid_mesh=8,
        host_grid_adaptive=settings, rigid_proposal="host-pose",
    ) as sim:
        fractional = np.random.default_rng(7004).random((128, 3))
        points = fractional @ potential.cell
        np.testing.assert_allclose(
            sim.host_site_energies(points, reference=True),
            sim.host_site_energies(points + np.array([-1, 3, 2]) @ potential.cell, reference=True),
            atol=2e-8, rtol=0.,
        )
        stats = sim.acceleration_profile["host_grid"]
        assert stats["layout"] == "hybrid-octree"
        assert stats["hybrid_symmetry_reuses"] == 0

        sim.add_particle(0, molecule.rigid_positions + np.array([.97, .34, .12]) @ potential.cell)
        sim.run(480, sample_every=40, record_energy=True)
        checkpoint = sim.checkpoint()
        assert checkpoint["acceleration_options"]["host_grid_adaptive"] == settings
        expected = sim.run(240, sample_every=20, record_energy=True)
        with FastGCMC.from_checkpoint(checkpoint, potential) as resumed:
            actual = resumed.run(240, sample_every=20, record_energy=True)
            assert actual["counts"] == expected["counts"]
            assert actual["sample_steps"] == expected["sample_steps"]
            assert resumed.counters == sim.counters
            np.testing.assert_allclose(actual["energies_kelvin"], expected["energies_kelvin"],
                                       atol=2e-10, rtol=2e-12)
            assert resumed.total_energy() == pytest.approx(
                independent_guest_energy(potential, resumed.entries()), abs=3e-8,
            )
            for (_, x), (_, y) in zip(resumed.entries(), sim.entries(), strict=True):
                np.testing.assert_array_equal(x, y)


def test_hybrid_reuses_only_real_space_with_anisotropic_ewald(monkeypatch):
    cell = np.eye(3) * 24.
    molecule = Molecule(
        "adsorbate", [3., 3.], [78., 78.], charge=[.3, -.3],
        rigid_positions=[[0., 0., 0.], [1.3, 0., 0.]],
    )
    potential = ClassicalPotential(
        [molecule], cell, 7.,
        host_positions=np.array([[.25, .25, .5], [.75, .75, .5]]) @ cell,
        host_sigma=[3.1, 3.1], host_epsilon=[180., 180.], host_charge=[.6, -.6],
        coulomb="ewald", alpha=.29, kmax=(2, 6, 3), algorithm="cached",
    )
    points = np.random.default_rng(811).random((256, 3)) @ cell
    swapped = points[:, [1, 0, 2]]
    combined = np.concatenate([points, swapped])
    both = []
    for setting in ("0", "1"):
        monkeypatch.setenv("POREMC_HOST_GRID_SYMMETRY", setting)
        with FastGCMC(molecule, potential, cell, 450., [1e-4],
                      sampling_mode="delayed", host_grid_mesh=8,
                      host_grid_adaptive=_hybrid(1)) as sim:
            both.append(sim.host_site_energies(combined, reference=True))
            stats = sim.acceleration_profile["host_grid"]
            assert (stats["hybrid_symmetry_reuses"] > 0) == (setting == "1")
    assert np.max(np.abs(both[0][:len(points)] - both[0][len(points):])) > 1.
    np.testing.assert_allclose(both[0], both[1], atol=2e-8, rtol=0.)
