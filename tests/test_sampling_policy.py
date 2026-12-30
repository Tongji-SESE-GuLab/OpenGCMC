"""Per-pressure sampler scheduling, including unaltered low-pressure traces."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from poremc import mcp, sampling_policy as policy
from poremc.cli import construct_case
from poremc.scheduling import RunStore, _read, make_plan, run_block


def case():
    return dict(
        temperature_K=298., cell_A=[26.]*3,
        species=[dict(name='methane', sigma=[3.72], epsilon=[158.5])],
        potential=dict(kind='classical', cutoff_A=12., coulomb='none', algorithm='cached'),
        host=dict(positions_A=[[1., 1., 1.]], sigma_A=[3.3], epsilon_K=[45.]),
        reservoir=dict(pressure_Pa=1e7, mole_fractions=[1.]),
        sampling=dict(driver='cpp', sampling_mode='delayed', trials=10, grid_root_bias=.6,
                      steps=500000, burnin=50000, sample_every=50, record_energy=False))


def no_pilot(*args, **kwargs):
    pytest.fail('pilot should not be dispatched')


def test_default_preserves_plans_and_explicit_modes(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, '_pilot', no_pilot)
    store = RunStore(tmp_path)
    deck = case()
    deck['reservoir']['pressure_Pa'] = 1e5
    original = store.plan(deck, block_steps=100000)
    assert 'sampling_policy' not in original
    assert store.plan(deck, block_steps=100000, sampling_policy='input') == original
    assert not (tmp_path/'sampling-policy').exists()
    with pytest.raises(ValueError, match='sampling_policy'):
        store.plan(deck, sampling_policy='switch')
    deck['reservoir']['pressure_Pa'] = 1e7
    assert 'sampling_policy' not in store.plan(deck, sampling_policy='input')
    for override in (dict(sampling_mode='exact'), dict(sampling_mode='reference-mh'),
                     dict(sampling_mode='dense'), dict(driver='python'), dict(trials=3),
                     dict(move_weights={'translate':1.}), dict(guest_update='rebuild'),
                     dict(short_range_backend='cuda',trials=1), dict(grid_root_bias=.8)):
        d = copy.deepcopy(deck)
        d['sampling'].update(override)
        out = store.plan(d, block_steps=100000, sampling_policy='auto')
        assert 'sampling_policy' not in out


def test_auto_respects_physics_and_work_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, '_pilot', no_pilot)
    for kind in ('mixture', 'charged', 'multi-site', 'adaptive', 'root', 'force', 'empty', 'ewald'):
        d = case()
        if kind == 'mixture':
            d['species'].append(dict(name='B', sigma=[3.], epsilon=[50.]))
        if kind == 'charged':
            d['species'][0]['charge'] = [.1]
        if kind == 'multi-site':
            d['species'][0].update(sigma=[3., 3.], epsilon=[20., 20.], rigid_positions=[[0,0,0],[1,0,0]])
        if kind == 'adaptive':
            d['sampling']['host_grid_adaptive'] = {'max_depth':1, 'tolerance_K':20.}
        if kind == 'root':
            d['root_bias'] = {'kind':'host'}
        if kind == 'force':
            d['potential']['shifted'] = 'force'
        if kind == 'empty':
            del d['host']
        if kind == 'ewald':
            d['potential']['coulomb'] = 'ewald'
        assert policy._eligible_guest(make_plan(d, block_steps=100000)) is None
    store = RunStore(tmp_path)
    for kwargs in [{'replicas':1, 'block_steps':100000}, {'block_steps':10000}]:
        assert store.plan(case(), **kwargs) == store.plan(case(), sampling_policy='input', **kwargs)


def test_activity_screen_uses_the_reservoir_and_never_times_dilute_points(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, '_pilot', no_pilot)
    reservoirs = [
        dict(pressure_Pa=1e7, mole_fractions=[1.], fugacity_coefficients=[.1]),
        dict(pressure_Pa=1e7, mole_fractions=[.1]),
        dict(fugacities_Pa=[1e6]), dict(activities_A3_inverse=[0.]),
        dict(activities_A3_inverse=[.02499/3.72**3])]
    plan = RunStore(tmp_path).plan(case(), sampling_policy='auto', block_steps=100000,
                                   reservoirs=reservoirs)
    assert 'sampling_policy' not in plan
    reservoirs.append(dict(fugacities_Pa=[9e6]))
    mixed = make_plan(case(), reservoirs=reservoirs, block_steps=100000)
    rows = policy.screen(mixed,False)['points'][:-1]
    assert all(row['selected']=='input' and row['reason']=='low_activity' for row in rows)
    assert rows[0]['reduced_activity'] == rows[1]['reduced_activity'] == rows[2]['reduced_activity']


def test_single_component_reservoir_broadcasting_matches_native_driver(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, '_pilot', no_pilot)
    deck = case()
    del deck['sampling']['sampling_mode']
    del deck['sampling']['grid_root_bias']
    plan = RunStore(tmp_path)
    for fraction, coeff in ((.1, [1.]), ([1.], .1)):
        deck['reservoir'] = dict(pressure_Pa=1e7, mole_fractions=fraction,
                                 fugacity_coefficients=coeff)
        assert plan.plan(deck) == plan.plan(deck, sampling_policy='input')
        with construct_case(deck)[0] as sim:
            assert sim.sampling_mode == 'exact'
            z = policy._activity(deck['reservoir'], deck['temperature_K'], sim.species[0])
            assert z == sim.activities[0]


def stats(dense):
    return dict(projected_chain_s=1. if dense else 8., steps=240000 if dense else 80000,
                reduced_density=.3, reduced_volume=350., rank_split_rhat=1.01, mean=103., mcse=.4,
                ess=150. if dense else 50., tau_steps=3200.)


def test_noisy_pilots_and_repeated_setup_are_charged():
    def decide(overrides=None, seconds=.5):
        row = stats(True)
        row.update(overrides or {})
        report = dict(input=stats(False), dense=row, pilot_seconds=seconds)
        return policy._decide(report), report
    reason, report = decide()
    assert reason == 'dense_selected'
    assert report['projected_ess_gain'] == pytest.approx(8./1.5)
    assert decide(seconds=6.)[0] == 'insufficient_gain'
    assert decide(dict(ess=15.))[0] == 'insufficient_gain'
    assert decide(dict(rank_split_rhat=1.2))[0] == 'inconclusive_pilot'
    assert decide(dict(ess=float('nan')))[0] == 'inconclusive_pilot'
    assert decide(dict(mean=84.))[0] == 'pilot_disagreement'
    assert decide(dict(reduced_density=.12))[0] == 'low_loading'
    assert decide(dict(tau_steps=2e4))[0] == 'insufficient_gain'


@pytest.mark.parametrize('change,expected', [
    ({}, 'dense_selected'),
    ({'batch_tau_steps': 1e4}, 'insufficient_gain'),
    ({'rank_split_rhat': 1.02}, 'inconclusive_pilot'),
    ({'tau_steps': 13000}, 'inconclusive_pilot'),
    ({'mean': 90.}, 'pilot_disagreement'),
])
def test_conflicting_pilot_has_only_one_independent_confirmation(tmp_path, monkeypatch, change, expected):
    calls = []

    def pilot(plan, work, cache, point, dense, *, confirm=False):
        calls.append((point, dense, confirm))
        row = dict(stats(dense), tau_steps=1500., batch_tau_steps=1500.)
        if dense:
            row['ess'] = 18.
        if confirm:
            row.update(steps=480000, rank_split_rhat=1.001)
            row.update(change)
        return row

    monkeypatch.setattr(policy, '_pilot', pilot)
    store = RunStore(tmp_path)
    plan = store.plan(case(), pressure_pa=[1e4, 1e7, 1e7])
    assert calls == [(1, False, False), (1, True, False), (1, True, True)]
    points = _read(tmp_path/plan['sampling_policy']['report'])['points']
    assert 'confirmation' not in points[0]
    assert points[1]['initial_ess_gain'] < 1.5
    assert points[1]['reason'] == points[2]['reason'] == expected
    assert (points[1]['selected'] == 'dense') == (expected == 'dense_selected')


def test_nonoverlapping_batches_account_for_chain_offsets():
    runs = np.array([np.repeat(np.arange(8), 5), np.repeat(np.arange(8,16), 5)])
    expected = 5 * np.var(np.arange(16), ddof=1) / np.var(runs, ddof=1)
    assert policy._batch_tau(runs) == pytest.approx(expected * policy._EVERY)
    assert np.isnan(policy._batch_tau(np.ones((2, 40))))


@pytest.mark.parametrize('reason', ['low_loading', 'dense_unavailable'])
def test_fallback_after_screen(tmp_path, monkeypatch, reason):
    def pilot(plan, work, cache, point, dense):
        if dense:
            assert reason == 'dense_unavailable'
            raise RuntimeError('no dense kernel')
        return dict(stats(False), reduced_density=.03 if reason=='low_loading' else .3)
    monkeypatch.setattr(policy, '_pilot', pilot)
    plan = RunStore(tmp_path).plan(case(), sampling_policy='auto', block_steps=100000)
    row = plan['sampling_policy']['points'][0]
    assert row['reason'] == reason and row['selected'] == 'input'


def test_frozen_decisions_survive_cancel_resume_and_match_direct_chains(tmp_path, monkeypatch):
    calls = []
    def pilot(plan, work, cache, point, dense):
        calls.append((point,dense))
        return stats(dense)
    monkeypatch.setattr(policy, '_pilot', pilot)
    monkeypatch.setattr(policy, '_MIN_WORK', 1)
    monkeypatch.setattr(policy, '_MIN_BLOCK', 1)
    deck = case()
    deck['sampling'].update(steps=6000, burnin=1500, record_energy=True)
    original = copy.deepcopy(deck)
    store = RunStore(tmp_path)
    options = dict(sampling_policy='auto', pressure_pa=[1e7, 1e4, 1e7], block_steps=3000, replicas=1)
    plan = store.plan(deck, **options)
    decisions = plan['sampling_policy']['points']
    assert calls == [(0,False),(0,True)]
    assert [r['selected'] for r in decisions] == ['dense','input','dense']
    assert original == deck
    monkeypatch.setattr(policy, '_pilot', no_pilot)
    assert RunStore(tmp_path).plan(deck, **options) == plan
    run = store.submit(plan['plan_id'],701,'mixed')['run_id']
    t = store.claim(run)
    run_block(t)
    assert store.finish(t)
    store.cancel(run)
    store = RunStore(tmp_path)
    store.resume(run)
    assert store.run_local(run,workers=2)['status']=='completed'
    result = store.result(run)
    assert [r['sampling_decision'] for r in result['points']] == decisions
    for i in range(3):
        paths = result['artifacts'][2*i:2*i+2]
        chunks = [_read(name) for name in paths]
        state = _read(Path(paths[-1]).with_name('checkpoint.json'))
        d = copy.deepcopy(deck)
        d['reservoir']['pressure_Pa'] = options['pressure_pa'][i]
        d['sampling']['seed'] = int(np.random.SeedSequence([701,i,0]).generate_state(1,dtype=np.uint64)[0])
        if i != 1:
            d['sampling'].update(plan['sampling_policy']['dense_options'])
            assert state['acceleration_options']['host_field_cache'] is None
        else:
            assert state['acceleration_options']['host_field_cache'] is not None
        sim, kwargs, *_ = construct_case(d)
        with sim:
            direct = sim.run(**kwargs)
            expected = sim.checkpoint()
        for key in ('counts','energies_kelvin','sample_steps'):
            assert sum([b[key] for b in chunks], []) == direct[key]
        for key in ('rng_state','particles','counters','trials','move_weights'):
            assert state[key] == expected[key]


def test_cli_reservoir_file_and_default_routing(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(policy, '_pilot', lambda plan, work, cache, point, dense: stats(dense))
    deck = tmp_path/'input.json'
    points = tmp_path/'points.json'
    deck.write_text(json.dumps(case()))
    points.write_text(json.dumps([dict(pressure_Pa=1e7, mole_fractions=[1.], fugacity_coefficients=[.1]),
                                  dict(pressure_Pa=1e7, mole_fractions=[1.])]))
    assert mcp.main(['--root',str(tmp_path/'runs'),'submit',str(deck),'--seed','1','--key','test',
                     '--reservoirs-json',str(points)]) == 0
    report = json.loads(capsys.readouterr().out)
    decisions = report['sampling_policy']['points']
    assert [r['selected'] for r in decisions]==['input','dense']
    assert [r['block_steps'] for r in decisions]==[10000,200000]


def test_large_box_needs_occupancy_and_initial_load_only_triggers_a_probe(tmp_path, monkeypatch):
    deck = case()
    deck['cell_A'] = [48.] * 3
    probes = []
    def pilot(plan, work, cache, point, dense):
        probes.append((point,dense))
        return dict(stats(dense), mean=320., reduced_density=.15, reduced_volume=2100.)
    monkeypatch.setattr(policy, '_pilot', pilot)
    result = RunStore(tmp_path).plan(deck, pressure_pa=[1e4,1.5e6])
    decisions = result['sampling_policy']['points']
    assert [r['trigger'] for r in decisions] == ['low_activity','large_box']
    assert [r['selected'] for r in decisions] == ['input','dense']
    assert probes == [(1,False),(1,True)]
    assert not policy._loaded(dict(mean=30., reduced_volume=2100., reduced_density=.014))
    deck['initial_particles'] = [dict(species=0,positions_A=[[1,1,1]])]*300
    assert policy.screen(make_plan(deck, pressure_pa=[1e4]),True)['points'][0]['trigger']=='preload'


def test_default_intervals_and_last_partial_block(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, '_pilot', lambda plan, work, cache, point, dense: stats(dense))
    monkeypatch.setattr(policy, '_MIN_WORK', 1)
    d = case()
    d['sampling'].update(steps=25000,burnin=1000)
    store = RunStore(tmp_path)
    plan = store.plan(d, replicas=1, pressure_pa=[1e4,1e7])
    run = store.submit(plan['plan_id'],43512,'different-intervals')['run_id']
    assert store.run_local(run)['status']=='completed'
    result = store.result(run)
    chunks = [_read(path) for path in result['artifacts']]
    assert [x['steps'] for x in chunks]==[10000,10000,5000,25000]
    assert [x['acceleration']['sampling_mode'] for x in chunks]==['delayed']*3+['dense']
    assert [chunks[i]['sample_steps'][-1] for i in (2,3)]==[26000,26000]


def test_cif_supercell_size():
    d = case()
    del d['cell_A']
    d['host'] = {'cif':'framework.cif', 'replicas':[2,2,2]}
    cif = 'data_x\n_cell_length_a 24\n_cell_length_b 24\n_cell_length_c 24\n'
    assert policy._volume(dict(config=d,framework=cif))==pytest.approx(48.**3)


@pytest.mark.parametrize('ewald',[False,True])
def test_cuda_plan_isolated_by_device_and_no_probe_for_low_activity(tmp_path,monkeypatch,ewald):
    d=case()
    if ewald:
        from test_dense_ewald import case as ewald_case
        d=ewald_case()
        d['sampling'].update(reciprocal_backend='cuda-tensor')
    d['sampling'].update(short_range_backend='cuda',steps=3200000)
    low=dict(pressure_Pa=1.e5,mole_fractions=[1.])
    store=RunStore(tmp_path)
    monkeypatch.setattr(policy,'_device',no_pilot)
    assert store.plan(d,reservoirs=[low])==store.plan(d,reservoirs=[low],sampling_policy='input')
    assert 'sampling_policy' not in store.plan(d,sampling_policy='input')
    monkeypatch.setattr(policy,'_device',lambda:None)
    assert store.plan(d)==store.plan(d,sampling_policy='input')
    called=[]
    def pilot(plan,work,cache,point,dense,**kw):
        called.append((point,dense))
        return stats(dense)
    monkeypatch.setattr(policy,'_pilot',pilot)
    device=dict(name='A',native='a',plugin='b',ordinal=0)
    monkeypatch.setattr(policy,'_device',lambda:dict(device))
    def plan():
        return store.plan(d,reservoirs=[low,d['reservoir'],d['reservoir']])
    a=plan()
    assert a==plan()
    rule=a['sampling_policy']
    assert rule['cuda_device']==device
    assert [r['selected'] for r in rule['points']]==['input']+['dense-ewald' if ewald else 'dense']*2
    assert rule['dense_options']['dense_kernel']=='cuda'
    assert rule['dense_options']['short_range_min_batch']==1
    if ewald:assert rule['dense_options']['reciprocal_backend']=='cuda-resident'
    assert called==[(1,False),(1,True)]
    device.update(name='B')
    assert plan()['plan_id']!=a['plan_id']
    assert len(called)==4
    device.update(plugin='c')
    assert plan()['plan_id']!=a['plan_id']
    assert len(called)==6


def test_existing_gpu_replicas_get_batched():
    from poremc.scheduling import _local_workers
    plan=make_plan(case(),replicas=12)
    assert _local_workers(plan)==1
    plan['config']['sampling'].update(sampling_mode='dense',dense_kernel='cuda',trials=1)
    assert _local_workers(plan)==12
    plan['replicas']=120
    assert _local_workers(plan)==96
    plan['replicas']=3
    assert _local_workers(plan)==3
    plan['sampling_policy']=dict(dense_options=dict(policy._DENSE,dense_kernel='cuda'),
                                 points=[dict(selected='input'),dict(selected='dense')])
    assert _local_workers(plan)==1
    plan['sampling_policy']['points'][0]['selected']='dense'
    assert _local_workers(plan)==3


def test_cuda_width_respects_grid_and_requested_chain_count():
    from poremc.scheduling import _cuda_width
    source = Path(__file__).resolve().parents[1]/'examples/dense/IRMOF-1_CO2_CUDA.json'
    plan = make_plan(_read(source),replicas=96,block_steps=200000)
    assert _cuda_width(plan)==96
    plan['config']['sampling']['host_grid_mesh']=[128,128,128]
    assert 1 < _cuda_width(plan) < 24
    plan['replicas']=1
    assert _cuda_width(plan)==1


def test_device_batch_reuse_resume_and_partial_block(tmp_path,monkeypatch):
    # Use independent native CPU chains as the numerical oracle while
    # exercising the same batch publication/lease path without CUDA.
    from poremc import scheduling
    from poremc.fast import FastGCMC
    d=case()
    d['sampling'].update(policy._DENSE,steps=650,burnin=70,record_energy=True)
    store=RunStore(tmp_path)
    plan=store.plan(d,replicas=3,block_steps=250)
    oracle=store.submit(plan['plan_id'],832,'oracle')['run_id']
    assert store.run_local(oracle)['status']=='completed'
    calls=[]
    def batch(sims,**options):
        calls.append((list(sims),options))
        assert all(not sim.count_trace and not sim.energy_trace and not sim.sample_steps for sim in sims)
        return [sim.run(**options) for sim in sims]
    monkeypatch.setattr(scheduling,'_device_plan',lambda plan,point=None:True)
    monkeypatch.setattr(FastGCMC,'run_replicas',staticmethod(batch))
    for restart in (False,True):
        calls.clear()
        run=store.submit(plan['plan_id'],832,'batch'+str(restart))['run_id']
        if restart:
            first=store.claim(run)
            run_block(first)
            assert store.finish(first)
            store.cancel(run)
            store.resume(run)
        assert store.run_local(run)['status']=='completed'
        if not restart:
            assert [opt['steps'] for _,opt in calls]==[250,250,150]
            assert calls[0][0]==calls[1][0]==calls[2][0]
        assert all(sim._closed for sims,_ in calls for sim in sims)
        files=[store.result(key)['artifacts'] for key in (oracle,run)]
        for a,b in zip(*files,strict=True):
            for key in ('counts','energies_kelvin','acceptance','sample_steps'):
                assert _read(a)[key]==_read(b)[key]
            assert _read(Path(a).with_name('checkpoint.json'))==_read(Path(b).with_name('checkpoint.json'))


def test_mixed_device_points_batch_only_high_and_isolate_failure(tmp_path,monkeypatch):
    from poremc import scheduling
    from poremc.fast import FastGCMC
    monkeypatch.setattr(policy, '_pilot', lambda plan, work, cache, point, dense: stats(dense))
    monkeypatch.setattr(policy, '_MIN_WORK', 1)
    d=case()
    d['sampling'].update(steps=1500,burnin=500,record_energy=True)
    store=RunStore(tmp_path)
    plan=store.plan(d,replicas=4,pressure_pa=[1e5,1e7])
    first=store.submit(plan['plan_id'],997,'ordinary')['run_id']
    assert store.run_local(first)['status']=='completed'
    groups=[]
    def batch(sims,**options):
        assert all(sim.sampling_mode=='dense' for sim in sims)
        groups.append(len(sims))
        if len(groups)==1:
            raise RuntimeError('batch capacity exceeded')
        return [sim.run(**options) for sim in sims]
    monkeypatch.setattr(scheduling,'_device_plan',lambda plan,point=None:point==1)
    monkeypatch.setattr(FastGCMC,'run_replicas',staticmethod(batch))
    second=store.submit(plan['plan_id'],997,'mixed')['run_id']
    assert store.run_local(second,workers=2)['status']=='completed'
    assert groups==[2,2]
    for a,b in zip(*(store.result(run)['artifacts'] for run in (first,second)),strict=True):
        assert _read(a)['counts']==_read(b)['counts']
        assert _read(a)['energies_kelvin']==_read(b)['energies_kelvin']
