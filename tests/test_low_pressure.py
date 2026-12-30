"""Defaults must agree between a direct deck and frozen scheduler tickets."""
import json
from pathlib import Path

import pytest

from poremc.cli import construct_case, main, run_configuration
from poremc.low_pressure import defaults
from poremc.scheduling import RunStore, run_block


def mixture():
    return dict(temperature_K=298., cell_A=[20.] * 3,
                species=[dict(name='A', sigma=[3.4], epsilon=[120.]),
                         dict(name='B', sigma=[3., 2.8, 3.], epsilon=[65., 22., 65.],
                              charge=[-.3, .6, -.3], rigid_positions=[[0,0,-1.1],[0,0,0],[0,0,1.1]])],
                host=dict(positions_A=[[1,1,1],[8,8,8]], sigma_A=[3., 3.], epsilon_K=[50., 50.],
                          charge_e=[.1, -.1]),
                potential=dict(cutoff_A=8., coulomb='ewald', kmax=2, algorithm='cached'),
                reservoir=dict(pressure_Pa=100000, mole_fractions=[.8, .2]),
                sampling=dict(steps=80, burnin=0, sample_every=5, seed=327))


def test_installed_defaults_and_restart(tmp_path, capsys):
    deck = mixture()
    (tmp_path/'guest.json').write_text(json.dumps(deck['species'][1]))
    deck['species'][1] = {'file': 'guest.json'}
    model = tmp_path / 'model.json'
    model.write_text(json.dumps(deck))
    assert main(['validate', str(model)]) == 0
    settings = json.loads(capsys.readouterr().out)['sampling']
    assert settings['guided_species'] == ['B']
    assert settings['trials'] == [[10], [10, 10, 10]]
    result = run_configuration(deck, tmp_path/'run', tmp_path)
    assert json.loads((tmp_path/'run'/'result.json').read_text())['metadata']['sampling'] == settings
    assert result['metadata']['driver'] == 'cpp'
    cp = tmp_path/'run'/'checkpoint.json'
    options = json.loads(cp.read_text())['acceleration_options']
    assert options['sampling_mode'] == 'delayed' and options['grid_root_bias'] == .6
    assert options['rigid_proposal'] == 'host-pose' and options['host_grid_mesh'] == [64]*3
    assert options['host_grid_steep'] == 'linear'
    resumed = run_configuration(deck, tmp_path/'resume', tmp_path, cp)
    assert resumed['metadata']['driver'] == 'cpp'
    assert resumed['metadata']['sampling'] == settings
    assert 'driver' not in deck['sampling']
    # Old checkpoints whose deck omitted the Python driver must still resume.
    deck['sampling']['driver'] = 'python'
    run_configuration(deck, tmp_path/'legacy', tmp_path)
    del deck['sampling']['driver']
    legacy = run_configuration(deck, tmp_path/'continue', tmp_path, tmp_path/'legacy'/'checkpoint.json')
    assert legacy['metadata']['driver'] == 'python'
    assert legacy['metadata']['sampling'] == {'driver': 'python'}


def test_freeze_each_pressure_and_pin_input(tmp_path):
    deck = mixture()
    store = RunStore(tmp_path)
    plan = store.plan(deck, replicas=1, pressure_pa=[10000, 100000, 100001, 0])
    rows = plan['sampling_policy']['points']
    assert [r['selected'] for r in rows] == ['delayed','delayed','input','input']
    assert rows[0]['options']['trials'] == 10 and rows[1]['options']['host_grid_mesh'] == 64
    for name, submission, expected in [
            ('automatic', plan, 'poremc-fast-mixture-v1'),
            ('pinned', store.plan(deck, replicas=1, sampling_policy='input'), 'poremc-gcmc-checkpoint-v1')]:
        ticket = store.claim(store.submit(submission['plan_id'], 314, name)['run_id'])
        run_block(ticket)
        cp = json.loads((Path(ticket['attempt'])/'checkpoint.json').read_text())
        assert cp['schema'] == expected
        if name == 'automatic':
            assert cp['acceleration_options']['rigid_proposal'] == 'host-pose'


def test_uncharged_and_unknown_pressure():
    d = mixture()
    d['species'][1].pop('charge')
    d['sampling'].update(trials=3, grid_root_bias=.45)
    with construct_case(d)[0] as sim:
        assert sim.sampling_mode == 'delayed' and sim.host_grid_mesh == (32,)*3
        assert sim.rigid_proposal == 'whole' and sim.host_grid_steep == 'boltzmann'
        assert sim.grid_root_bias == .45 and sim.trials[0][0] == 3
    d['sampling']['driver'] = 'cpp'
    del d['sampling']['grid_root_bias']
    d['reservoir'] = {'fugacities_Pa': [8000., 2000.]}
    with construct_case(d)[0] as sim:
        assert sim.sampling_mode == 'exact'


@pytest.mark.parametrize('settings', [
    dict(driver='python'), dict(sampling_mode='exact'), dict(sampling_mode='reference-mh'),
    dict(sampling_mode='dense'), dict(sampling_mode='dense-ewald'), dict(reciprocal_method='pme'),
    dict(short_range_backend='cuda'), dict(reciprocal_backend='cuda'),
    dict(sampling_mode='delayed', host_grid_mesh=16, driver='cpp'),
    dict(host_residual_mlp={'file': 'model.json'}), dict(adapt=True)])
def test_preserve_user_protocols(settings):
    deck = mixture()
    deck['sampling'].update(settings)
    assert not defaults(deck)


def test_no_dense_pilot_for_loaded_low_pressure(tmp_path, monkeypatch):
    from poremc import sampling_policy
    deck = mixture()
    deck['species'] = deck['species'][1:]
    deck['reservoir']['mole_fractions'] = [1.]
    deck['sampling'].update(driver='cpp', steps=2_000_000)
    deck['initial_particles'] = [dict(species=0, positions_A=deck['species'][0]['rigid_positions'])]*300
    calls = []
    def pilot(plan, work, cache, point, dense):
        calls.append(point)
        return dict(mean=1., reduced_density=.01, reduced_volume=100.)
    monkeypatch.setattr(sampling_policy, '_pilot', pilot)
    plan = RunStore(tmp_path).plan(deck, pressure_pa=[1e5, 1e7])
    assert calls == [1]
    assert plan['sampling_policy']['points'][0]['options']['rigid_proposal'] == 'host-pose'


def test_preserve_explicit_grid_with_implicit_driver():
    d = mixture()
    d['sampling'].update(sampling_mode='delayed', host_grid_mesh=16, trials=4)
    with construct_case(d)[0] as sim:
        assert sim.host_grid_mesh == (16,)*3 and sim.trials[0][0] == 4
        assert sim.rigid_proposal == 'whole'
