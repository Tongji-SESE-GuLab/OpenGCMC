"""Numerical checks of the same frozen reference queried by the sampler."""

import numpy as np
import pytest

from poremc.fast import FastGCMC
from test_adaptive_host_grid import _ideal_lj_fixture


_ROOT_MESH = np.array([8, 10, 12])


def finite_differences(reference, points, step=1e-3):
    """Use independent five-point Cartesian differences of scalar values."""
    center = reference(points)
    gradient = np.empty_like(points)
    laplacian = np.zeros(len(points))
    for axis, displacement in enumerate(step * np.eye(3)):
        low2 = reference(points - 2 * displacement)
        low1 = reference(points - displacement)
        high1 = reference(points + displacement)
        high2 = reference(points + 2 * displacement)
        gradient[:, axis] = (low2 - 8 * low1 + 8 * high1 - high2) / (12 * step)
        laplacian += (-high2 + 16 * high1 - 30 * center + 16 * low1 - low2) / (12 * step**2)
    return gradient, laplacian


@pytest.mark.parametrize("layout", ["regular", "octree", "hybrid"])
@pytest.mark.parametrize("steep", ["linear", "boltzmann"])
def test_reference_grid_derivatives_in_cartesian_coordinates(layout, steep):
    molecule, potential, temperature = _ideal_lj_fixture()
    adaptive = None if layout == "regular" else {
        "layout": layout, "tolerance_K": 25., "max_depth": 1, "repulsion_kBT": 10.,
    }
    cell = potential.cell
    finest = _ROOT_MESH * (1 if adaptive is None else 2)
    rng = np.random.default_rng(67012)
    # Avoid all possible dyadic faces, so the finite differences remain
    # in the same leaf even when the Cartesian axes are skew to the cell.
    frac = (rng.integers(finest, size=(256, 3)) + rng.uniform(.2, .8, (256, 3))) / finest
    points = frac @ cell
    with FastGCMC(
        molecule, potential, cell, temperature, [1e-4], sampling_mode="delayed",
        host_grid_mesh=_ROOT_MESH, host_grid_cap=6000., host_grid_steep=steep,
        host_grid_adaptive=adaptive,
    ) as sim:
        original_stats = sim.acceleration_profile["host_grid"]
        actual = sim.host_site_differentials(points, species=molecule.name)
        assert sim.acceleration_profile["host_grid"] == original_stats
        assert actual["interior"].dtype == np.bool_
        assert actual["interior"].shape == (len(points),)
        assert np.all(actual["interior"])
        assert actual["gradient_K_A"].shape == points.shape
        assert actual["laplacian_K_A2"].shape == (len(points),)

        def reference(x):
            return sim.host_site_energies(x, reference=True)

        np.testing.assert_array_equal(actual["energy_K"], reference(points))
        gradient, laplacian = finite_differences(reference, points)
        assert np.max(np.abs(gradient)) > 10.
        assert np.max(np.abs(laplacian)) > 10.
        np.testing.assert_allclose(actual["gradient_K_A"], gradient, atol=2e-5, rtol=3e-6)
        np.testing.assert_allclose(actual["laplacian_K_A2"], laplacian, atol=4e-4, rtol=3e-6)

        stats = sim.acceleration_profile["host_grid"]
        assert stats[f"{steep}_lookups"] > original_stats[f"{steep}_lookups"]
        if adaptive is not None:
            assert stats["adaptive_refined_cells"] > 0
        if layout == "hybrid":
            assert stats["hybrid_base_lookups"] > original_stats["hybrid_base_lookups"]
            assert stats["hybrid_fine_lookups"] > original_stats["hybrid_fine_lookups"]

        translated = sim.host_site_differentials(points + np.array([2, -1, 3]) @ cell)
        np.testing.assert_array_equal(translated["interior"], actual["interior"])
        for key in ("energy_K", "gradient_K_A", "laplacian_K_A2"):
            np.testing.assert_allclose(translated[key], actual[key], atol=2e-8, rtol=3e-11)

        faces = np.array([[0., .377, .572], [.5, .312, .613]]) @ cell
        boundary = sim.host_site_differentials(faces)
        assert not np.any(boundary["interior"])
        np.testing.assert_array_equal(boundary["energy_K"], reference(faces))


def test_uncapped_grid_marks_direct_fallback_derivatives_unavailable():
    molecule, potential, temperature = _ideal_lj_fixture()
    points = np.random.default_rng(50927).random((256, 3)) @ potential.cell
    with FastGCMC(
        molecule, potential, potential.cell, temperature, [1e-4],
        sampling_mode="delayed", host_grid_mesh=_ROOT_MESH, host_grid_cap=0.,
    ) as sim:
        actual = sim.host_site_differentials(points)
        missing = ~actual["interior"]
        assert 0 < missing.sum() < len(points)
        assert np.isnan(actual["gradient_K_A"][missing]).all()
        assert np.isnan(actual["laplacian_K_A2"][missing]).all()
        np.testing.assert_array_equal(actual["energy_K"], sim.host_site_energies(points, reference=True))
        np.testing.assert_allclose(actual["energy_K"][missing], sim.host_site_energies(points[missing]),
                                   rtol=1e-12, atol=1e-9)
