"""Compare identical probes across the native short-range launch boundaries."""
import numpy as np
import pytest

from poremc.fast import FastGCMC
from poremc.potentials import ClassicalPotential
from poremc.topology import Molecule
from test_short_range_cuda import cuda_plugin


@pytest.mark.parametrize(("algorithm", "n_host"), [
    ("direct", 767), ("direct", 768), ("cached", 897),
])
def test_dense_pair_dispatch_matches_cpu_and_buffered_cuda(cuda_plugin, algorithm, n_host):
    cell = np.array([[27., 0., 0.], [4.2, 25., 0.], [-2.7, 3.4, 26.]])
    rng = np.random.default_rng(1925)
    frac = rng.random((n_host, 3))
    if algorithm == "cached":
        # Put 800 framework sites in one bin, so at least one CSR list meets
        # the 768-neighbour threshold. Others exercise a different CSR span.
        frac[:800] = .445 + .009*frac[:800]
    bodies = [np.zeros((1, 3)), np.array([[0., 0., 0.], [1.15, -.17, .24]])]
    species = [Molecule("single", [.64], [.31], charge=[.025]),
               Molecule("dipole", [.58, .78], [.42, .37], charge=[.04, -.04],
                        rigid_positions=bodies[1])]
    potential = ClassicalPotential(
        species, cell, 8., algorithm=algorithm, coulomb="dsf", shifted="force", alpha=.24,
        host_positions=frac @ cell, host_sigma=rng.uniform(.45, .8, n_host),
        host_epsilon=rng.uniform(.2, .6, n_host), host_charge=rng.uniform(-.03, .03, n_host),
    )
    origins = rng.random((33, 3)) @ cell
    origins[0] = [13.7, 12.9, 13.2]  # Near the middle guest, with no exact site overlap.
    origins[1] = [.45, .45, .45] @ cell + cell[2]
    args = (species, potential, cell, 350., [1e-4, 1e-4])
    with FastGCMC(*args) as cpu, FastGCMC(
        *args, cuda_library=cuda_plugin, short_range_backend="cuda", short_range_min_batch=1
    ) as gpu:
        for sim in (cpu, gpu):
            sim.add_particle(0, bodies[0]+[5., 6., 7.])
            sim.add_particle(1, bodies[1]+[12.8, 13., 13.])
            sim.add_particle(0, bodies[0]+[17., 15., 13.])
        for sid, body in enumerate(bodies):
            # Q = batches * sites per molecule. Cross Q=16 and Q=32 from
            # either side, including the separate single-site result path.
            counts = (1, 16, 17, 32, 33) if sid == 0 else (1, 8, 9, 16, 17)
            trials = origins[:counts[-1], None, :] + body
            first = []
            for exclude in (None, 1):
                opts = dict(species=sid, exclude=exclude)
                expected = cpu.trial_molecule_energies(trials, **opts)
                assert np.isfinite(expected).all()
                before = gpu.short_range_profile
                buffered = gpu.trial_molecule_energies(trials, **opts)
                np.testing.assert_allclose(buffered, expected, rtol=5e-11, atol=5e-8)
                first.append(buffered[0])
                for n in counts[:-1]:
                    actual = gpu.trial_molecule_energies(trials[:n], **opts)
                    # All three GPU paths retain the same FP64 addition tree.
                    np.testing.assert_array_equal(actual, buffered[:n])
                after = gpu.short_range_profile
                for key in ("framework_batches", "guest_batches"):
                    assert after[key]-before[key] == len(counts)
            assert abs(first[0]-first[1]) > 1e-3
