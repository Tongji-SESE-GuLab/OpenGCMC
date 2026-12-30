"""Continuous dense exchange, full-state energies and deterministic restarts."""
import json
import numpy as np
import pytest

from poremc.cli import construct_case
from poremc.fast import FastGCMC
from poremc.kernels import _load_native
from poremc.potentials import ClassicalPotential
from poremc.statistics import chain_mean_interval
from poremc.topology import Molecule

KERNELS = ['cpp', 'reference']
if hasattr(_load_native(), 'poremc_dense_rust'):
    KERNELS.append('rust')


def model(shifted=True):
    mol = Molecule('site', [3.72], [158.5])
    cell = np.array([[26., 0., 0.], [4., 27., 0.], [-2., 3., 25.]])
    gen = np.random.default_rng(13)
    p = ClassicalPotential([mol], cell, 10., host_positions=gen.random((81, 3)) @ cell,
                           host_sigma=gen.uniform(2., 3.8, 81), host_epsilon=gen.uniform(0., 99., 81),
                           algorithm='cached', shifted=shifted)
    return mol, p


def run(mol, p, **kw):
    return FastGCMC(mol, p, p.cell, 298., [0.002], sampling_mode='dense', **kw)


@pytest.mark.parametrize('kernel', KERNELS)
@pytest.mark.parametrize('shifted', [True, False])
def test_replay_full_energy_and_restart(kernel, shifted, tmp_path):
    mol, p = model(shifted)
    opts = dict(seed=742, move_weights=dict(insert=.30, delete=.40, translate=.30))
    with run(mol, p, dense_kernel=kernel, **opts) as sim:
        # Preload across a periodic boundary, then pass many block and swap boundaries.
        sim.add_particle(0, [[26.1, 1., 1.]])
        sim.run(15771, sample_every=53)
        path = tmp_path / 'dense.json'
        sim.save_checkpoint(path)
        cp = json.loads(path.read_text())
        with FastGCMC.from_checkpoint(path, p) as resumed:
            for n in (133, 520, 5000):
                a = sim.run(n, sample_every=1)
                b = resumed.run(n, sample_every=1)
                assert a['counts'] == b['counts']
                assert a['energies_kelvin'] == b['energies_kelvin']
                assert a['acceptance'] == b['acceptance']
                assert a['acceleration'] == b['acceleration']
                assert a['acceleration']['cavity']['kernel'] == kernel
                assert a['energies_kelvin'][-1] == pytest.approx(sim.total_energy(), abs=1e-7)
                np.testing.assert_array_equal([x for _, x in sim.entries()], [x for _, x in resumed.entries()])
        with FastGCMC.from_checkpoint(cp, p, configuration_only=True, seed=2) as fresh:
            assert fresh.step_count == 0
            assert fresh.acceleration_profile['cavity']['tracked_energy_K'] == pytest.approx(fresh.total_energy(), abs=1e-7)
        cp['dense_energy_K'] += 5.
        with pytest.raises(RuntimeError, match='energy disagrees'):
            FastGCMC.from_checkpoint(cp, p)


def test_pair_kernels_track_same_mh_decisions():
    mol, p = model()
    records = []
    for kernel in KERNELS:
        with run(mol, p, dense_kernel=kernel, seed=1234) as sim:
            r = sim.run(75000, burnin=5000, sample_every=1)
            records.append((r, sim.checkpoint()['particles']))
            assert all(sim.counters[m]['accepted'] > 100 for m in ('insert','delete','translate'))
    for other, final in records[1:]:
        base, positions = records[0]
        assert base['counts'] == other['counts']
        assert base['acceptance'] == other['acceptance']
        assert positions == final
        np.testing.assert_allclose(base['energies_kelvin'], other['energies_kelvin'], rtol=1e-11, atol=1e-7)


def test_ideal_number_fluctuations_nonuniform_moves():
    # Retain occupancy bias even when all interactions vanish.
    mol = Molecule('ideal', [3.72], [0.])
    pot = ClassicalPotential([mol], np.eye(3)*26., 12.)
    mu = 90.
    draws = []
    for seed in (4561, 4711, 4793, 4987):
        with FastGCMC(mol, pot, pot.cell, 298., [mu/26**3], seed=seed, sampling_mode='dense',
                      move_weights=dict(insert=.44, delete=.36, translate=.20)) as sim:
            out = sim.run(1200000, burnin=30000, sample_every=10, record_energy=False)
            draws.append(np.asarray(out['counts']).ravel())
            assert sim.total_energy() == 0.
    x = np.asarray(draws, float)
    for key, data in [('mean', x), ('second moment about target', (x-mu)**2)]:
        info = chain_mean_interval(data)
        print(key, info)
        assert abs(info['mean'] - mu) < 4*info['mcse']
        assert info['rank_split_rhat'] < 1.01


def test_zero_activity_and_uniform_limit():
    mol, p = model()
    with run(mol, p, grid_root_bias=0.) as sim:
        sim.run(5000, record_energy=False)
        assert sim.counts[0] > 0
        with pytest.raises(RuntimeError, match='occupied zero-activity'):
            sim.set_activities([0.])
        sim.set_activities([1e-30])
        sim.run(10000, sample_every=100)
        assert sim.counts[0] == 0
        sim.set_activities([0.])
        out = sim.run(100, sample_every=10)
        assert out['final_counts'] == [0]
        assert out['energies_kelvin'][-1] == 0.
        profile = sim.acceleration_profile['cavity']
        assert profile['available'] == profile['eligible']


@pytest.mark.parametrize('opts', [
    dict(trials=2), dict(move_weights={'insert':1.,'delete':1.,'rotate':1.}),
    dict(guest_update='rebuild'), dict(grid_root_bias=1.), dict(short_range_backend='cuda',dense_kernel='cpp'),
    dict(dense_kernel='bad'), dict(host_field_cache='invalid'), dict(partial_regrowth=True)
])
def test_incompatible_inputs(opts):
    with pytest.raises(ValueError):
        run(*model(), **opts)


def test_components_charges_and_force_shift():
    mol, p = model()
    with pytest.raises(ValueError, match='single neutral'):
        run([mol, Molecule('other', [3.], [100.])], p)
    with pytest.raises(ValueError, match='single neutral'):
        run(Molecule('ion', [3.], [100.], charge=[1.]), p)
    with pytest.raises(ValueError, match='single neutral'):
        run(*model('force'))


def test_cli_freezes_kernel_and_bias():
    config = dict(temperature_K=298., cell_A=[26.]*3, species=[Molecule('s', [3.], [50.]).to_dict()],
                  potential={'kind':'classical','cutoff_A':10.,'coulomb':'none'},
                  reservoir={'activities_A3_inverse':[.001]},
                  sampling={'driver':'cpp', 'sampling_mode':'dense'})
    sim, _, _, signature, _ = construct_case(config)
    with sim:
        sim.run(10000, sample_every=200)
        state = dict(sim.checkpoint(), physics_id=signature)
        assert sim.dense_kernel == 'cpp' and sim.grid_root_bias == .95
    with construct_case(config, checkpoint=state)[0] as resumed:
        assert resumed.step_count == 10000
    config['sampling']['grid_root_bias'] = .7
    with pytest.raises(ValueError, match='grid_root_bias'):
        construct_case(config, checkpoint=state)
