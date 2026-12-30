"""Numerical checks run explicitly against the test-only host-pose probe library."""

import ctypes as C

import numpy as np

from poremc.fast import FastGCMC
from test_rigid_factorized import ideal_diatomic_fixture


def direction(cosine, phi):
    t = np.sqrt(np.maximum(0., 1. - cosine**2))
    return np.column_stack((t * np.cos(phi), t * np.sin(phi), cosine))


def poses(frac, axes, length, cell):
    root = frac @ cell
    return np.ascontiguousarray(np.stack((root, root + length * axes), axis=1))


def log_density(sim, trial):
    pointer = C.POINTER(C.c_double)
    function = sim._lib.poremc_test_pose_logq
    function.argtypes = [C.c_void_p, C.c_size_t, C.c_size_t, pointer, pointer]
    function.restype = C.c_int
    out = np.empty(len(trial), dtype=np.float64)
    status = function(sim._handle, 0, len(trial), trial.ctypes.data_as(pointer), out.ctypes.data_as(pointer))
    assert status == 0
    return out


def test_joint_pose_density_is_normalized_positive_and_periodic():
    molecule, p = ideal_diatomic_fixture()
    length = molecule.rigid_positions[1, 0]
    shape = (16, 16, 16, 4, 8)
    indices = np.indices(shape).reshape(5, -1).T
    cell_centers = (indices[:, :3] + .5) / 16
    cos_centers = (indices[:, 3] + .5) / 2 - 1
    phi_centers = (indices[:, 4] + .5) * np.pi / 4
    settings = dict(sampling_mode="reference-mh", rigid_proposal="host-pose",
                    grid_root_bias=.93, host_grid_mesh=8, host_grid_cap=2500.)
    with FastGCMC(molecule, p, p.cell, 400., [.0001], **settings) as sim:
        axes = direction(cos_centers, phi_centers)
        centers = poses(cell_centers, axes, length, p.cell)
        logq = log_density(sim, centers).reshape(shape)
        q = np.exp(logq)
        np.testing.assert_allclose(q.mean(), 1., rtol=0., atol=4e-15)
        assert q.min() >= .07 - 1e-15
        assert np.max(np.ptp(q.reshape(16**3, 32), axis=1)) > .01

        eps = 1e-9
        frac = np.array([[1. - eps, .34, .59], [-eps, .34, .59],
                         [1. + eps, .34, .59], [eps, .34, .59],
                         [.34, -1. - eps, .59], [.34, 1. + eps, .59]])
        cs = np.array([-1. + eps, -1. + eps, 1. - eps, 1. - eps, -.5 - eps, -.5 + eps])
        phis = np.array([-eps, 2*np.pi - eps, eps, 2*np.pi + eps, -eps, eps])
        expected_indices = [(15, 5, 9, 0, 7), (15, 5, 9, 0, 7),
                            (0, 5, 9, 3, 0), (0, 5, 9, 3, 0),
                            (5, 15, 9, 0, 7), (5, 0, 9, 1, 0)]
        expected = np.array([logq[index] for index in expected_indices])
        probe = poses(frac, direction(cs, phis), length, p.cell)
        np.testing.assert_array_equal(log_density(sim, probe), expected)
        displaced = np.ascontiguousarray(probe + np.array([-2., 3., -1.]) @ p.cell)
        np.testing.assert_array_equal(log_density(sim, displaced), expected)
