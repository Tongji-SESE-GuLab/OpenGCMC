"""Independent energies, molecular reverse proposals and per-point Ewald dispatch."""
import copy
import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy.special import erf, erfc

from poremc import sampling_policy as policy
from poremc.cli import construct_case
from poremc.fast import FastGCMC
from poremc.potentials import ClassicalPotential
from poremc.scheduling import RunStore, _read, make_plan, run_block
from poremc.statistics import chain_mean_interval
from poremc.topology import Molecule


def model():
    # Non-centred body coordinates and distinct component sizes exercise
    # removal of the same molecule from every species-specific cavity.
    mol = Molecule('Q', [3.1, 2.8, 3.1], [65., 22., 65.], charge=[-.3, .6, -.3],
                   rigid_positions=[[0., 0., 0.], [0., 0., 1.1], [0., 0., 2.2]])
    other = Molecule('B', [3.5], [100.])
    cell = np.array([[18., 0., 0.], [2., 17., 0.], [-1., 2., 18.]])
    return ClassicalPotential([mol, other], cell, 7.5, [[3., 2., 5.], [7., 10., 8.]],
                              [3., 3.3], [33., 71.], [.23, -.23],
                              coulomb='ewald', alpha=.31, kmax=3, algorithm='cached')


def full_energy(p, entries):
    """Full +/- k-space sum and every pair in Cartesian coordinates, relative to the host."""
    const = 167100.94689828736
    cell, alpha, rc = p.cell, p.alpha, p.cutoff
    inv = np.linalg.inv(cell)
    limits = [range(-int(k), int(k)+1) for k in p.ewald.kmax]
    k = np.array(list(itertools.product(*limits))) @ (2*np.pi*inv.T)
    k = k[np.any(k != 0., axis=1)]
    k2 = np.sum(k*k, axis=1)
    weight = 2*np.pi*const/np.linalg.det(cell) * np.exp(-k2/(4*alpha**2))/k2
    x, q, sig, eps = p.host_positions, p.host_charge, p.host_sigma, p.host_epsilon
    sh = q @ np.exp(1j*x@k.T)
    energy = 0.
    for sid, xyz in entries:
        m = p.species[sid]
        d = (xyz[:, None, :] - x) @ inv
        r = np.linalg.norm((d - np.rint(d)) @ cell, axis=2)
        i, j = np.where(r < rc)
        r = r[i, j]
        s = .5*(m.sigma[i]+sig[j])
        t, c = (s/r)**6, (s/rc)**6
        energy += np.sum(4*np.sqrt(m.epsilon[i]*eps[j])*(t*(t-1.)-c*(c-1.)))
        energy += const*np.sum(m.charge[i]*q[j]*erfc(alpha*r)/r)
        for a, b in itertools.combinations(range(m.n_atoms), 2):
            dist = np.linalg.norm(xyz[a]-xyz[b])
            energy -= const*m.charge[a]*m.charge[b]*erf(alpha*dist)/dist
        energy -= const*alpha/np.sqrt(np.pi)*np.dot(m.charge, m.charge)
        x, q = np.vstack((x, xyz)), np.r_[q, m.charge]
        sig, eps = np.r_[sig, m.sigma], np.r_[eps, m.epsilon]
    st = q @ np.exp(1j*x@k.T)
    return energy + weight @ (abs(st)**2 - abs(sh)**2)


@pytest.mark.parametrize('k,half', [(1, True), (3, False)])
def test_ewald_increment_retrace_and_restart(k, half):
    p = model()
    options = dict(trials=k, grid_root_bias=.89, host_grid_mesh=16, seed=8323,
                   ewald_half_spectrum=half, sampling_mode='dense-ewald',
                   move_weights=dict(insert=.25, delete=.28, translate=.16, rotate=.12, regrow=.19))
    with FastGCMC(p.species, p, p.cell, 305., [.001, .0007], **options) as sim:
        sim.add_particle(0, np.array([1., 6., 17.8]) + p.species[0].rigid_positions)
        sim.add_particle(1, [[11., 11., 10.]])
        for length in (1, 5, 67, 109, 1403, 14200):
            a = sim.run(length, sample_every=1, record_energy=True)
            ref = full_energy(p, sim.entries())
            assert sim.total_energy() == pytest.approx(ref, abs=1.e-7)
            assert a['energies_kelvin'][-1] == pytest.approx(ref, abs=1.e-7)
            assert a['delayed_acceptance']
            assert a['acceleration']['sampling_mode'] == 'dense-ewald'
        assert all(v['accepted'] for v in sim.counters.values())
        cp = sim.checkpoint()
        with FastGCMC.from_checkpoint(cp, p) as resumed:
            assert sim.acceleration_profile['cavity'] == resumed.acceleration_profile['cavity']
            a = sim.run(1500, sample_every=1)
            b = resumed.run(1500, sample_every=1)
            for key in ('counts', 'energies_kelvin', 'acceptance'):
                assert a[key] == b[key]
            # Grid build timings and lookup totals are local to each process.
            for key in ('stages', 'cavity', 'stage1_passed', 'stage2_accepted', 'exact_evaluations'):
                assert a['acceleration'][key] == b['acceleration'][key]
            for key in ('particles', 'rng_state', 'long_range_state', 'counters'):
                assert sim.checkpoint()[key] == resumed.checkpoint()[key]
            assert a['energies_kelvin'][-1] == pytest.approx(full_energy(p, sim.entries()), abs=1.e-7)
        cp['dense_energy_K'] += 1.
        with pytest.raises(RuntimeError, match='disagrees'):
            FastGCMC.from_checkpoint(cp, p)


@pytest.mark.parametrize('k', [1, 3])
def test_molecular_reverse_law_ideal_gas(k):
    # The cavity changes on every exchange even though the target is Poisson.
    m = Molecule('ideal', [3., 3.], [0., 0.], rigid_positions=[[0., 0., 0.], [1., 0., 0.]])
    p = ClassicalPotential([m], np.eye(3)*16., 7., coulomb='ewald', kmax=1)
    mean = 12.
    draws = []
    for seed in (7419, 7951, 8327, 9091):
        with FastGCMC(m, p, p.cell, 300., [mean/16**3], trials=k, sampling_mode='dense-ewald',
                      seed=seed, host_grid_mesh=8, grid_root_bias=.83,
                      move_weights=dict(insert=.4, delete=.35, regrow=.25)) as sim:
            out = sim.run(90000, burnin=4000, sample_every=10, record_energy=False)
            draws.append(np.ravel(out['counts']))
            assert sim.total_energy() == 0.
    x = np.asarray(draws, float)
    for data in (x, (x-mean)**2):
        info = chain_mean_interval(data)
        assert abs(info['mean']-mean) < 4*info['mcse']
        assert info['rank_split_rhat'] < 1.01


def case():
    p = model()
    return dict(temperature_K=305., cell_A=p.cell.tolist(), species=[p.species[0].to_dict()],
                potential=dict(kind='classical', cutoff_A=7.5, coulomb='ewald', kmax=3, algorithm='cached'),
                host=dict(positions_A=p.host_positions.tolist(), sigma_A=p.host_sigma.tolist(),
                          epsilon_K=p.host_epsilon.tolist(), charge_e=p.host_charge.tolist()),
                reservoir=dict(pressure_Pa=1.e7, mole_fractions=[1.]),
                sampling=dict(driver='cpp', sampling_mode='delayed', trials=8, steps=500000,
                              host_grid_mesh=16, burnin=2000, sample_every=20, record_energy=True))


@pytest.mark.parametrize('override', [dict(reciprocal_method='pme'), dict(guest_update='rebuild'),
                                      dict(short_range_backend='cuda'), dict(reciprocal_backend='cuda'),
                                      dict(host_grid_adaptive={}), dict(rigid_proposal='factorized'),
                                      dict(partial_regrowth=True), dict(dense_kernel='rust')])
def test_mode_rejects_conflicts(override):
    deck = case()
    deck['sampling'].update(sampling_mode='dense-ewald', **override)
    with pytest.raises(ValueError, match='dense'):
        construct_case(deck)


def test_policy_preserves_low_pressure_and_dispatches_frozen_blocks(tmp_path, monkeypatch):
    pilot_calls = []
    def pilot(plan, work, cache, point, dense, **kw):
        pilot_calls.append((point, dense))
        return dict(projected_chain_s=5. if dense else 30., steps=80000,
                    reduced_density=.4, reduced_volume=150., rank_split_rhat=1.003, mean=50.,
                    mcse=.1, ess=150., tau_steps=1000.)
    monkeypatch.setattr(policy, '_pilot', pilot)
    d = case()
    store = RunStore(tmp_path)
    low = dict(pressure_Pa=1.e5, mole_fractions=[1.])
    a = store.plan(d, reservoirs=[low])
    assert a == store.plan(d, reservoirs=[low], sampling_policy='input')
    assert 'sampling_policy' not in a and not pilot_calls
    for settings in [dict(reciprocal_method='pme'), dict(sampling_mode='reference-mh'),
                     dict(reciprocal_backend='cuda'), dict(trials=5)]:
        alt = copy.deepcopy(d)
        alt['sampling'].update(settings)
        assert policy.screen(make_plan(alt), True) is None
    plan = store.plan(d, reservoirs=[d['reservoir'], low, d['reservoir']], block_steps=20000)
    assert pilot_calls == [(0, False), (0, True)]
    assert [r['selected'] for r in plan['sampling_policy']['points']] == ['dense-ewald','input','dense-ewald']
    assert store.plan(d, reservoirs=[d['reservoir'], low, d['reservoir']], block_steps=20000) == plan
    assert len(pilot_calls) == 2
    run = store.submit(plan['plan_id'], 812197, 'ewald')['run_id']
    ticket = store.claim(run)
    run_block(ticket)
    folder = Path(ticket['attempt'])
    cp = _read(folder/'checkpoint.json')
    sample = _read(folder/'samples.json')
    assert cp['acceleration_options']['sampling_mode'] == 'dense-ewald'
    assert sample['acceleration']['sampling_mode'] == 'dense-ewald'
    with pytest.raises(ValueError, match='sampling_mode'):
        construct_case(d, checkpoint=cp)
    d['sampling'].update(plan['sampling_policy']['dense_options'])
    # Reproduce the first block including the independent production seed.
    d['sampling']['seed'] = ticket['seed']
    with construct_case(d)[0] as sim:
        direct = sim.run(20000, burnin=2000, sample_every=20)
        assert direct['counts'] == sample['counts']
        assert direct['energies_kelvin'] == sample['energies_kelvin']


def test_ewald_requires_matching_physics_and_charge():
    d = case()
    d['sampling']['sampling_mode'] = 'dense-ewald'
    d['potential']['coulomb'] = 'none'
    with pytest.raises(ValueError, match='dense-ewald'):
        construct_case(d)
    d['potential'].update(coulomb='ewald', allow_charge_background=True)
    d['species'][0]['charge'][0] += .1
    with pytest.raises(ValueError, match='neutral'):
        construct_case(d)


def test_large_ewald_budget_and_inconclusive_input(tmp_path, monkeypatch):
    d = case()
    d['sampling']['steps'] = 250000
    assert policy.screen(make_plan(d), True) is None
    d['sampling']['steps'] = 3200000
    d['cell_A'] = [52., 52., 52.]
    d['reservoir'] = dict(activities_A3_inverse=[.0003])
    screened = policy.screen(make_plan(d), True)
    assert screened['points'][0]['trigger'] == 'large_box'
    calls = []

    def unstable(plan, work, cache, point, dense, **kw):
        calls.append(dense)
        return dict(projected_chain_s=100., reduced_density=.3, reduced_volume=3000.,
                    rank_split_rhat=1.25, mean=900., mcse=2., ess=16., tau_steps=90000.)

    monkeypatch.setattr(policy, '_pilot', unstable)
    report = RunStore(tmp_path).plan(d)['sampling_policy']
    assert calls == [False]
    assert report['points'][0]['selected'] == 'input'
    assert report['points'][0]['reason'] == 'inconclusive_pilot'


@pytest.mark.parametrize('n', [2, 3, 4])
def test_cached_pairs_against_direct_sum_and_restart(n):
    p = model()
    if n == 2:
        mol = Molecule('AB', [3.5]*2, [95.]*2, charge=[-.05,.05],
                       rigid_positions=[[0.,0.,0.],[1.2,0.,0.]])
    elif n == 3:
        mol = p.species[0]
    else:
        mol = Molecule('C2H2', [3.8,3.8,0.,0.], [57.5,57.5,0.,0.],
                       charge=[-.278,-.278,.278,.278],
                       rigid_positions=[[x,0.,0.] for x in [.6055,-.6055,1.6767,-1.6767]])
    cell = p.cell if n != 4 else np.diag([18.,17.,18.])
    pot = ClassicalPotential([mol], cell, p.cutoff, p.host_positions, p.host_sigma, p.host_epsilon,
                             p.host_charge, coulomb='ewald', alpha=.31, kmax=3, algorithm='cached')
    opts = dict(sampling_mode='dense-ewald', seed=13613, host_grid_mesh=16,
                move_weights=dict(insert=.31,delete=.32,translate=.14,rotate=.12,regrow=.11))
    with FastGCMC(mol,pot,cell,311.,[.002],**opts) as sim:
        assert sim.acceleration_profile['cavity']['cached_pairs']
        sim.add_particle(0, np.array([17.98,4.1,6.]) + mol.rigid_positions)
        for count in (7, 112, 431, 2300, 13002):
            result = sim.run(count,sample_every=1)
            assert result['energies_kelvin'][-1] == pytest.approx(full_energy(pot,sim.entries()),abs=1.e-7)
        assert all(v['accepted'] > 0 for v in sim.counters.values())
        cp = sim.checkpoint()
        with FastGCMC.from_checkpoint(cp,pot) as resumed:
            a, b = [x.run(1900, sample_every=1) for x in (sim,resumed)]
            for k in ('energies_kelvin','counts','acceptance'):
                assert a[k] == b[k]
            for k in ('particles','rng_state','long_range_state','acceleration_counters'):
                assert sim.checkpoint()[k] == resumed.checkpoint()[k]
            assert a['energies_kelvin'][-1] == pytest.approx(full_energy(pot,sim.entries()),abs=1.e-7)
        with FastGCMC(mol,pot,cell,311.,[.002],dense_kernel='reference',**opts) as ref:
            for sid,x in sim.entries():
                ref.add_particle(sid,x)
            assert not ref.acceleration_profile['cavity']['cached_pairs']
            assert sim.total_energy() == pytest.approx(ref.total_energy(),abs=1.e-7)
